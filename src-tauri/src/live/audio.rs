//! Аудио-конвейер live-режима (шаг 2 PRP): сегменты без рекламы скармливаются
//! в потоковый ffmpeg-pipe (код пайпа — плагин tauri-plugin-ffmpeg, указание
//! юзера), выход — f32 16 kHz mono в кольцо, STT-поток тянет сэмплы в
//! realtime-WS crispasr и пересылает финалы фраз наружу событием `live-subs`.
//!
//! Протокол STT (проба на crispasr 0.8.43 реальным аудио bogur, 12.11.26):
//! корневой WS плагина (`SttWsClient`, бинарные f32) в 0.8.43 МЁРТВ — сервер
//! отвечает «GET / → 404 (no matching route)». Рабочий вход — vLLM Realtime
//! `ws://127.0.0.1:{ws_port+1}/v1/realtime` (JSON-кадры, аудио — base64 s16le
//! в `input_audio_buffer.append`; dedicated флага порта нет — движок
//! авто-стартует его на ws_port+1). События в порядке фразы:
//! `input_audio_buffer.speech_started` (пусто) → `speech_stopped` (пусто) →
//! `...transcription.delta` (промежуточный текст — игнорируем) →
//! `...transcription.completed` {transcript, audio_duration_ms, ...}.
//! Времени t0/t1 в событиях НЕТ — реконструируем: счётчик отправленных
//! сэмплов даёт аудио-время потока (приём ≈ аудио-время: бэклог движка ~0,
//! realtime_factor ≈ 30–100), t0 = abs_ms на приёме speech_started (чуть
//! позднее реального онсета — для оверлея/озвучки безопасно), t1 =
//! t0 + audio_duration_ms (audio_duration_ms квантован движком по ~секунде —
//! погрешность ±0.5 с, известная граница). На EOF блока дописываем 0.6 с
//! тишины: VAD закрывает открытую фразу → completed доезжает в drain-окно.
//!
//! Один ffmpeg-pipe на блок непрерывности (правило №2 специалиста): на
//! DISCONTINUITY / рекламе / дыре сегментов аудио-блок закрывается (stdin →
//! EOF → ffmpeg дописывает хвост), WS-сессия переоткрывается с новым блоком —
//! время фразы t0/t1 считается от начала аудио блока, и PDT фразы =
//! pdt0 блока + t (t0 == currentTime запрещено, правило №3 PRP: потребитель
//! фронта сверяет PDT-время фразы с hls.playingDate).
//!
//! Потоки на блок (самоочищаются, join из async не нужен):
//! - писец: сегменты из очереди → PipeStdin; разрыв очереди = закрытие stdin;
//! - читатель: PipeStdout → кольцо f32 (хвост + счётчик base); PipeGuard
//!   гасит ffmpeg, когда вывод дочитан;
//! - STT: ждёт готовности движка, шлёт сэмплы, читает финалы, эмитит событие.
//!
//! Каскад остановки блока: дроп Sender<SegMsg> → recv() Err у писца →
//! stdin закрыт → ffmpeg дописывает хвост → Ok(0) у читателя → set_eof →
//! STT дочитывает финалы FINAL_DRAIN_SECS → потоки сами завершаются.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use base64::Engine as _;
use tauri::Emitter;
use tungstenite::stream::MaybeTlsStream;
use tungstenite::{Message, WebSocket};

/// Частота аудио на выходе пайпа (гц).
pub const SAMPLE_RATE: u32 = 16000;
/// Сколько секунд аудио держать в кольце (антиутечка; STT вычитывает живьём).
const RING_CAP_SAMPLES: usize = 60 * SAMPLE_RATE as usize;
/// Порция отправки в WS (сэмплы): 0.5 с.
const SEND_CHUNK: usize = SAMPLE_RATE as usize / 2;
/// Буфер чтения stdout пайпа: 4096 сэмплов = 0.25 с.
const READ_BUF_BYTES: usize = 4096 * 4;
/// Сколько секунд ждать готовности движка в STT-потоке блока.
const ENGINE_WAIT_SECS: u64 = 120;
/// Сколько секунд после EOF пайпа дочитывать финалы (VAD-закрытие + redecode).
const FINAL_DRAIN_SECS: u64 = 3;
/// Бэкпрешер файлового источника: файл идёт в 30–100× реалтайма, и пока STT
/// не вычитал хвост кольца, читатель пайпа ждёт — иначе push сбрасывал бы
/// старейшие сэмплы (потеря начала фраз) вместо естественной паузы.
const BACKPRESSURE_LIMIT: usize = RING_CAP_SAMPLES - 5 * SAMPLE_RATE as usize;
/// Двойной размер кольца держим (`RING_CAP_SAMPLES`), а фронт «прочитано минус
/// распознано» ограничивает бэкпрешер: пока STT не вычитал хвост, читатель
/// ждёт. Снятый пейсинг по playhead здесь больше не нужен (ТЗ спеца 1.1).
/// Сколько аудио уже отдано читателем в кольцо (для отчёта и статуса).
/// `AtomicU64` в сэмплах: читатель пишет, управляющий конвейер читает.
static AUDIO_FED: AtomicU64 = AtomicU64::new(0);

/// Публичный счётчик распознанных фраз (для env-селфтеста live-режима).
pub static SUBS_N: AtomicU64 = AtomicU64::new(0);

// --- Забор аудио для авто-клона голоса --------------------------------------
//
// Live раньше требовал ручной WAV-референс, и без него озвучки не было вовсе.
// Офлайн-пайплайн клонирует голос спикера из САМОГО видео (`pick_ref_segment`
// → `--voice`), и Live обязан вести себя так же: референс берётся из первых
// секунд аудиопотока сессии. `Ring` для этого не годится — он выбрасывает
// вычитанный STT-префикс, поэтому рядом живёт отдельный накопитель.

/// Сколько секунд аудио накапливать как материал для авто-клона.
pub const REF_TAP_MAX_SECS: f64 = 12.0;

/// Накопитель первых секунд аудио сессии (независим от Ring и STT).
#[derive(Default)]
pub struct RefTap {
    buf: Mutex<Vec<f32>>,
}

impl RefTap {
    /// Дописать хвост; больше `REF_TAP_MAX_SECS` не держим — головы ролика
    /// для референса достаточно, дальше идут реклама/музыка.
    pub fn push(&self, samples: &[f32]) {
        let max = (REF_TAP_MAX_SECS * SAMPLE_RATE as f64) as usize;
        let mut g = lock(&self.buf);
        if g.len() >= max {
            return;
        }
        let take = (max - g.len()).min(samples.len());
        g.extend_from_slice(&samples[..take]);
    }

    pub fn snapshot(&self) -> Vec<f32> {
        lock(&self.buf).clone()
    }

    pub fn len(&self) -> usize {
        lock(&self.buf).len()
    }
}

fn ref_tap_slot() -> &'static Mutex<Option<Arc<RefTap>>> {
    static S: std::sync::OnceLock<Mutex<Option<Arc<RefTap>>>> = std::sync::OnceLock::new();
    S.get_or_init(|| Mutex::new(None))
}

/// Новая сессия — новый накопитель (старое аудио не наследник).
pub fn reset_ref_tap() {
    *ref_tap_slot().lock().unwrap() = Some(Arc::new(RefTap::default()));
}

/// Сессия закрыта — буфер освобождаем.
pub fn clear_ref_tap() {
    *ref_tap_slot().lock().unwrap() = None;
}

/// Сколько сэмплов накоплено (дешёвая проверка без копирования).
pub fn ref_tap_len() -> usize {
    ref_tap_slot()
        .lock()
        .unwrap()
        .as_ref()
        .map(|t| t.len())
        .unwrap_or(0)
}

/// Копия накопленного аудио (для построения референса).
pub fn ref_tap_snapshot() -> Option<Vec<f32>> {
    ref_tap_slot()
        .lock()
        .unwrap()
        .as_ref()
        .map(|t| t.snapshot())
}

fn ref_tap_push(samples: &[f32]) {
    if let Some(t) = ref_tap_slot().lock().unwrap().clone() {
        t.push(samples);
    }
}

/// Достать до `max_secs` секунд моно 16 кГц из файла через ffmpeg.
///
/// Фолбэк авто-клона, когда живого аудиопотока нет: кэш-воспроизведение играет
/// готовый `source.mp4` без конвейера, а голос движку всё равно нужен.
/// `-t` ограничивает декодирование головой ролика — референсу хватает.
pub fn extract_ref_samples(input: &Path, max_secs: f64) -> Result<Vec<f32>, String> {
    let ffmpeg = crate::ffmpeg::resolve(&crate::config::load().ffmpeg_path);
    let args: Vec<String> = vec![
        "-hide_banner".into(),
        "-loglevel".into(),
        "error".into(),
        "-i".into(),
        input.to_string_lossy().to_string(),
        "-vn".into(),
        "-ac".into(),
        "1".into(),
        "-ar".into(),
        SAMPLE_RATE.to_string(),
        "-t".into(),
        format!("{max_secs:.1}"),
        "-f".into(),
        "f32le".into(),
        "pipe:1".into(),
    ];
    let pipe = plugin_ffmpeg_wrapper::engine::pipe::FfmpegPipe::spawn(Path::new(&ffmpeg), &args)
        .map_err(|e| format!("ffmpeg-pipe не стартовал: {e}"))?;
    let (pipe_in, mut pipe_out, guard) = pipe.split();
    drop(pipe_in);
    let mut out: Vec<f32> = Vec::new();
    let mut buf = vec![0u8; READ_BUF_BYTES];
    let mut carry: Vec<u8> = Vec::new();
    let limit = ((max_secs + 1.0) * SAMPLE_RATE as f64) as usize;
    loop {
        match pipe_out.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                carry.extend_from_slice(&buf[..n]);
                let whole = carry.len() - carry.len() % 4;
                if whole > 0 {
                    out.extend_from_slice(&le_bytes_to_f32(&carry[..whole]));
                    carry.drain(..whole);
                }
                if out.len() >= limit {
                    break;
                }
            }
        }
    }
    drop(pipe_out);
    drop(guard);
    if out.len() < SAMPLE_RATE as usize {
        return Err(format!(
            "мало аудио: {:.1} с",
            out.len() as f64 / SAMPLE_RATE as f64
        ));
    }
    Ok(out)
}

/// Команды конвейера (FIFO — порядок фида = порядок сегментов).
enum Cmd {
    /// Явное открытие блока с t0-якорем (PDT первого МЕДИА-сегмента; init
    /// PDT не имеет и в фиде идёт следом — иначе якорь терялся).
    OpenBlock { pdt_secs: Option<f64> },
    Feed { bytes: Arc<Vec<u8>>, pdt_secs: Option<f64> },
    /// Файловый источник (шаг 5 PRP): ffmpeg сам читает файл с диска, один
    /// блок на весь файл. `start_at` — секунда, с которой продолжается STT
    /// (начало уже в кэше), она же якорь шкалы t0.
    OpenFile { path: PathBuf, start_at: f64 },
    /// YouTube-VOD (12.11.26): как файловый, но вход — удалённый URL с
    /// заголовками от yt-dlp. Прокси нужен ffmpeg: googlevideo напрямую
    /// рвёт соединение там, где yt-dlp резолвил через прокси (WSAECONNRESET).
    OpenUrl {
        url: String,
        headers: Vec<(String, String)>,
        proxy: Option<String>,
        start_at: f64,
    },
    Restart,
}

/// Сообщения писцу блока: сегмент на запись в ffmpeg.
enum SegMsg {
    Seg(Arc<Vec<u8>>),
}

/// Аудио-конвейер сессии: отправитель команд; таск живёт до drop Sender'а.
pub struct AudioPipeline {
    cmd_tx: tokio::sync::mpsc::Sender<Cmd>,
}

impl AudioPipeline {
    /// Запуск таска конвейера. `engine_port` — порт WS crispasr (0 = грузится);
    /// `mt_tx` — очередь переводчика (шаг 3): финалы фраз уходят в MT.
    /// `cancel` — флаг остановки сессии: конвейер обязан реагировать на него
    /// в блокирующих циклах (бэкпрешер читателя, ожидание движка, отправка в
    /// WS), иначе Stop оставляет вечно живые потоки и ffmpeg-зомби.
    pub fn start(
        app: tauri::AppHandle,
        engine_port: Arc<AtomicU64>,
        mt_tx: Option<std::sync::mpsc::Sender<super::mt::PhraseJob>>,
        cancel: Arc<AtomicBool>,
    ) -> Self {
        let (cmd_tx, cmd_rx) = tokio::sync::mpsc::channel::<Cmd>(64);
        tauri::async_runtime::spawn(conveyor(app, engine_port, cmd_rx, mt_tx, cancel));
        Self { cmd_tx }
    }

    /// Явно открыть блок с t0-якорем `pdt_secs` (эпоха, с) — вызывается ПЕРЕД
    /// первым фидом блока (медиа-сегмент несёт PDT, init — нет).
    pub async fn open_block(&self, pdt_secs: Option<f64>) {
        let _ = self.cmd_tx.send(Cmd::OpenBlock { pdt_secs }).await;
    }

    /// Файловый источник: один непрерывный блок на весь файл. `start_at` —
    /// секунда продолжения (начало уже в кэше; 0 — с начала файла).
    pub async fn open_file(&self, path: PathBuf, start_at: f64) {
        let _ = self.cmd_tx.send(Cmd::OpenFile { path, start_at }).await;
    }

    /// Удалённый медиа-блок (YouTube-VOD): ffmpeg читает URL с заголовками
    /// yt-dlp; остальная механика идентична файловому блоку.
    pub async fn open_url(
        &self,
        url: String,
        headers: Vec<(String, String)>,
        proxy: Option<String>,
        start_at: f64,
    ) {
        let _ = self
            .cmd_tx
            .send(Cmd::OpenUrl { url, headers, proxy, start_at })
            .await;
    }

    /// Сегмент без рекламы скармливается в текущий блок (если блок ещё не
    /// открыт — откроется с pdt этого фида как фолбэк).
    /// `pdt_secs` — PDT сегмента (эпоха, с); нужен блоку как t0-якорь фраз.
    pub async fn feed(&self, bytes: Arc<Vec<u8>>, pdt_secs: Option<f64>) {
        let _ = self
            .cmd_tx
            .send(Cmd::Feed { bytes, pdt_secs })
            .await;
    }

    /// Закрыть текущий блок (разрыв/реклама/дыра): следующий Feed откроет новый.
    pub async fn restart(&self) {
        let _ = self.cmd_tx.send(Cmd::Restart).await;
    }
}

/// Цикл конвейера: владеет состоянием блока, раздаёт пайп потокам блока.
async fn conveyor(
    app: tauri::AppHandle,
    engine_port: Arc<AtomicU64>,
    mut cmd_rx: tokio::sync::mpsc::Receiver<Cmd>,
    mt_tx: Option<std::sync::mpsc::Sender<super::mt::PhraseJob>>,
    cancel: Arc<AtomicBool>,
) {
    // Блок = писец сегментов. Drop Sender'а → писец закрывает stdin → ffmpeg
    // дописывает хвост → читатель видит EOF → STT дочитывает и выходит.
    let mut block: Option<std::sync::mpsc::Sender<SegMsg>> = None;

    while let Some(cmd) = cmd_rx.recv().await {
        // Остановленная сессия не должна открывать новые блоки (каждый блок —
        // это ffmpeg.exe + поток STT; Stop обязан гасить их сразу).
        if cancel.load(Ordering::SeqCst) {
            break;
        }
        match cmd {
            Cmd::Restart => block = None,
            Cmd::OpenBlock { pdt_secs } => {
                if block.is_none() {
                    // Э0.1: Ok(seg_tx) ОБЯЗАН лечь в блок. Раньше результат
                    // терялся, block оставался None, и каждый следующий Feed
                    // открывал НОВЫЙ блок — у Twitch (fMP4 + PDT) это теряло
                    // якорь времени и плодило ffmpeg на каждый сегмент.
                    match open_block(&app, &engine_port, pdt_secs, mt_tx.clone(), &cancel) {
                        Ok(seg_tx) => block = Some(seg_tx),
                        Err(e) => log::error!("Live-audio: блок не открыт: {e}"),
                    }
                }
            }
            Cmd::OpenFile { path, start_at } => {
                // Файловый блок сам тянет аудио из файла; фидов не будет.
                if let Err(e) =
                    open_file_block(&app, &engine_port, path, start_at, mt_tx.clone(), &cancel)
                {
                    log::error!("Live-audio: файловый блок не открыт: {e}");
                }
            }
            Cmd::OpenUrl { url, headers, proxy, start_at } => {
                // URL-блок (YouTube-VOD): тот же pipeline, вход — сеть.
                if let Err(e) = open_url_block(
                    &app,
                    &engine_port,
                    url,
                    headers,
                    proxy,
                    start_at,
                    mt_tx.clone(),
                    &cancel,
                ) {
                    log::error!("Live-audio: URL-блок не открыт: {e}");
                }
            }
            Cmd::Feed { bytes, pdt_secs } => {
                if block.is_none() {
                    match open_block(&app, &engine_port, pdt_secs, mt_tx.clone(), &cancel) {
                        Ok(seg_tx) => block = Some(seg_tx),
                        Err(e) => {
                            log::error!("Live-audio: блок не открыт: {e}");
                            continue;
                        }
                    }
                }
                if let Some(b) = &block {
                    if b.send(SegMsg::Seg(bytes)).is_err() {
                        log::warn!("Live-audio: писец блока умер — сегмент потерян");
                        block = None;
                    }
                }
            }
        }
    }
    // Канал закрыт (сессия остановлена): блок закрывается дропом.
    drop(block);
}

/// Открыть блок непрерывности: ffmpeg-pipe + 3 потока (писец/читатель/STT).
/// Вход пайпа — конкатенация init-сегмента (CMAF) и медиа-сегментов; формат
/// пусть определяет проба ffmpeg по содержимому (fMP4 или TS-режим).
fn open_block(
    app: &tauri::AppHandle,
    engine_port: &Arc<AtomicU64>,
    pdt_secs: Option<f64>,
    mt_tx: Option<std::sync::mpsc::Sender<super::mt::PhraseJob>>,
    cancel: &Arc<AtomicBool>,
) -> Result<std::sync::mpsc::Sender<SegMsg>, String> {
    let ffmpeg = crate::ffmpeg::resolve(&crate::config::load().ffmpeg_path);
    let args: Vec<String> = vec![
        "-hide_banner".into(),
        "-loglevel".into(),
        "error".into(),
        "-i".into(),
        "pipe:0".into(),
        // Только звук под сабы/озвучку: mono 16 кГц, сырой f32.
        "-vn".into(),
        "-ac".into(),
        "1".into(),
        "-ar".into(),
        SAMPLE_RATE.to_string(),
        "-f".into(),
        "f32le".into(),
        "pipe:1".into(),
    ];
    log::info!("Live-audio: открываю аудио-блок (pdt0={pdt_secs:?})");
    let pipe = plugin_ffmpeg_wrapper::engine::pipe::FfmpegPipe::spawn(Path::new(&ffmpeg), &args)
        .map_err(|e| format!("ffmpeg-pipe не стартовал: {e}"))?;
    let (mut pipe_in, mut pipe_out, guard) = pipe.split();

    let ring = Arc::new(Ring::default());
    let (seg_tx, seg_rx) = std::sync::mpsc::channel::<SegMsg>();

    // Писец: сегменты из очереди в stdin. Разрыв очереди = конец блока.
    let _ = std::thread::Builder::new().name("live-writer".into()).spawn(move || {
        while let Ok(msg) = seg_rx.recv() {
            let SegMsg::Seg(bytes) = msg;
            if let Err(e) = pipe_in.write(&bytes) {
                // ffmpeg умер (битые данные / убит сессией) — писать больше некуда.
                log::warn!("Live-audio: запись в ffmpeg прервана ({e}) — блок закрыт");
                break;
            }
        }
        pipe_in.close();
    });

    // Читатель: stdout → кольцо f32; EOF или смерть процесса = конец вывода.
    // Незавершённое слово f32 переносится на следующее чтение (read может
    // вернуться на середине float — выравнивание обязано сохраняться).
    let ring_reader = Arc::clone(&ring);
    let _ = std::thread::Builder::new().name("live-reader".into()).spawn(move || {
        let _guard = guard; // Drop гасит ffmpeg, когда вывод дочитан
        let mut buf = vec![0u8; READ_BUF_BYTES];
        let mut carry: Vec<u8> = Vec::new();
        loop {
            match pipe_out.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    carry.extend_from_slice(&buf[..n]);
                    let whole = carry.len() - carry.len() % 4;
                    if whole > 0 {
                        let samples = le_bytes_to_f32(&carry[..whole]);
                        // Авто-клон: те же сэмплы, что идут в STT, копятся
                        // в отдельный накопитель (референс будущего голоса).
                        ref_tap_push(&samples);
                        ring_reader.push(&samples);
                        carry.drain(..whole);
                    }
                }
            }
        }
        ring_reader.set_eof();
    });

    // STT: сэмплы кольца → WS crispasr, финалы → событие live-subs + очередь MT.
    // Сегментный блок live-потока: гейт по длине ролика неприменим (None).
    spawn_stt_thread(
        app.clone(),
        ring,
        engine_port.clone(),
        pdt_secs,
        mt_tx,
        None,
        cancel.clone(),
    );

    Ok(seg_tx)
}

/// Открыть файловый блок: ffmpeg читает сам файл (`-i <path>`, не pipe:0),
/// читатель вычитывает stdout в кольцо с бэкпрешером. Якорь t0 = 0 — шкала
/// Общая механика файл/URL-блоков: ffmpeg читает `input` (файл или URL),
/// читатель с бэкпрешером → кольцо, STT с якорем 0 (шкала фраз — секунды).
fn open_media_block(
    app: &tauri::AppHandle,
    engine_port: &Arc<AtomicU64>,
    input: String,
    http_args: Vec<String>,
    label: &str,
    total_secs: Option<f64>,
    // С какой секунды продолжать STT. Начало ролика может быть уже в кэше
    // (горизонт STT при повторном открытии) — тогда ffmpeg стартует с этого
    // места, а шкала фраз получает тот же якорь. Без этого каждый перезаход
    // распознавал ролик с нуля: дубли с дрейфом времени → бесконечные
    // MT/TTS по «новым» фразам (инцидент 04.12.26: 524 фразы, счётчик рос,
    // горизонт стоял).
    start_at: f64,
    mt_tx: Option<std::sync::mpsc::Sender<super::mt::PhraseJob>>,
    cancel: &Arc<AtomicBool>,
) -> Result<(), String> {
    let ffmpeg = crate::ffmpeg::resolve(&crate::config::load().ffmpeg_path);
    // Входные опции ffmpeg (http-заголовки/прокси) — общие для всех попыток.
    let base: Vec<String> = {
        let mut v = vec!["-hide_banner".into(), "-loglevel".into(), "error".into()];
        // http-опции ffmpeg должны идти ПЕРЕД -i (это входные опции).
        v.extend(http_args);
        v
    };
    // `-ss <start>` перед `-i` — seek на входе; применяется только при
    // переподключении (start > 0).
    let make_args = {
        let base = base.clone();
        let input = input.clone();
        move |start: f64| -> Vec<String> {
            let mut v = base.clone();
            if start > 0.0 {
                v.extend(["-ss".into(), format!("{start:.3}")]);
            }
            v.extend([
                "-i".into(),
                input.clone(),
                // Только звук под сабы/озвучку: mono 16 кГц, сырой f32.
                "-vn".into(),
                "-ac".into(),
                "1".into(),
                "-ar".into(),
                SAMPLE_RATE.to_string(),
                "-f".into(),
                "f32le".into(),
                "pipe:1".into(),
            ]);
            v
        }
    };
    log::info!("Live-audio: блок {} (STT продолжается с {start_at:.1} с)", label);
    let pipe =
        plugin_ffmpeg_wrapper::engine::pipe::FfmpegPipe::spawn(Path::new(&ffmpeg), &make_args(start_at))
            .map_err(|e| format!("ffmpeg-pipe не стартовал: {e}"))?;
    let (pipe_in, pipe_out, guard) = pipe.split();
    // ffmpeg с `-i <файл|url>` stdin не читает — конец пайпа закрываем сразу.
    drop(pipe_in);

    // Э2.3: новый блок — новый счётчик отданного аудио (шкала отчёта
    // абсолютная, как и у фраз: начало уже в кэше).
    AUDIO_FED.store((start_at * SAMPLE_RATE as f64) as u64, Ordering::SeqCst);

    let ring = Arc::new(Ring::default());

    // Читатель: stdout → кольцо с бэкпрешером (источник идёт в 30–100×
    // реалтайма; пока STT не вычитал хвост, ждём — иначе push терял бы
    // старейшие сэмплы).
    let _ = std::thread::Builder::new().name("live-reader".into()).spawn({
        // Кольцо уходит и в STT-поток — читателю отдаём клон Arc.
        let ring = ring.clone();
        let cancel = cancel.clone();
        let ffmpeg = ffmpeg.clone();
        let make_args = make_args;
        let start_at = start_at;
        move || {
            let mut buf = vec![0u8; READ_BUF_BYTES];
            let mut carry: Vec<u8> = Vec::new();
            let mut total_read = 0u64;
            // Э2.3: позиция в аудио (с), отданная в кольцо. Пейсинг сверяет её
            // с playhead: VOD/файл идут быстрее реалтайма, и без тормоза STT
            // убегал на минуты вперёд (в логах 21 мин реального времени =
            // 42 мин шкалы ролика), сжигая GPU на непросмотренное.
            let mut fed_secs = 0.0f64;
            let mut out = Some(pipe_out);
            let mut guard = Some(guard);
            // Переподключение сетевого потока (04.12.26): googlevideo рвёт
            // соединение на середине (1001 с из 2546), и раньше это молча
            // объявлялось «концом ролика». Теперь дочитываем с места обрыва
            // `-ss <fed>`, сохраняя непрерывность шкалы для STT.
            const MAX_RESUME: u32 = 3;
            let mut attempt = 0u32;
            loop {
                let mut pipe_out = match out.take() {
                    Some(p) => p,
                    None => break,
                };
                let mut g = match guard.take() {
                    Some(g) => g,
                    None => break,
                };
                loop {
                    // Э0.2: backpressure обязан слушать cancel. Иначе Stop при
                    // полном кольце оставлял читателя в вечном сне (STT уже убит,
                    // вычитывать некому) — живой поток + ffmpeg.exe на каждую
                    // сессию (STT-цикл умирал, а этот нет).
                    while ring.pending() > BACKPRESSURE_LIMIT {
                        if cancel.load(Ordering::SeqCst) {
                            log::info!("Live-audio: остановка по cancel в бэкпрешере читателя");
                            ring.set_eof();
                            return;
                        }
                        std::thread::sleep(Duration::from_millis(100));
                    }
                    // Пейсинг по playhead УБРАН (спец, ТЗ 1.1): юзер смотрит с
                    // головы, а ролик тем временем прогревается ЦЕЛИКОМ в кэш —
                    // искусственный тормоз «не дальше 45 с впереди» прямо
                    // запрещал это. Единственный ограничитель — кольцо
                    // (BACKPRESSURE_LIMIT): оно держит разрыв «прочитано минус
                    // распознано», а не «прочитано минус просмотрено».
                    match pipe_out.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            total_read += n as u64;
                            carry.extend_from_slice(&buf[..n]);
                            let whole = carry.len() - carry.len() % 4;
                            if whole > 0 {
                                let samples = le_bytes_to_f32(&carry[..whole]);
                                // Авто-клон: голова ролика копится для референса
                                // (тот же поток, что и в STT — второй ffmpeg не нужен).
                                ref_tap_push(&samples);
                                ring.push(&samples);
                                carry.drain(..whole);
                                fed_secs += whole as f64 / 4.0 / SAMPLE_RATE as f64;
                                // Шкала абсолютная: start_at — уже покрытая
                                // кэшем часть ролика.
                                AUDIO_FED.store(
                                    ((start_at + fed_secs) * SAMPLE_RATE as f64) as u64,
                                    Ordering::SeqCst,
                                );
                            }
                        }
                    }
                }
                // ffmpeg этой попытки кончился: забираем причину и гасим его.
                let exit = g.try_wait().and_then(|s| s.code());
                let tail = g.stderr_tail();
                let last = tail
                    .lines()
                    .rev()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or("")
                    .to_string();
                drop(g);
                drop(pipe_out);

                // EOF раньше длины ролика = обрыв сети/подписи, а НЕ конец.
                // Позиция абсолютная: start_at — секунда старта блока.
                let expected = total_secs.unwrap_or(0.0);
                let abs_now = start_at + fed_secs;
                let early = expected > 1.0 && abs_now + 2.0 < expected;
                if early && !cancel.load(Ordering::SeqCst) && attempt < MAX_RESUME {
                    attempt += 1;
                    log::warn!(
                        "Live-audio: поток оборвался на {abs_now:.1} с из {expected:.1} \
                         (exit={exit:?}: {last}) — переподключаюсь #{attempt} с {abs_now:.1} с"
                    );
                    match plugin_ffmpeg_wrapper::engine::pipe::FfmpegPipe::spawn(
                        Path::new(&ffmpeg),
                        // fed_secs считается от старта блока — к нему якорь.
                        &make_args(start_at + fed_secs),
                    ) {
                        Ok(p) => {
                            let (pin, pout, pguard) = p.split();
                            drop(pin);
                            out = Some(pout);
                            guard = Some(pguard);
                            continue;
                        }
                        Err(e) => {
                            log::error!("Live-audio: переподключение не стартовало: {e}");
                        }
                    }
                } else if early {
                    log::error!(
                        "Live-audio: источник оборвался на {abs_now:.1} с из {expected:.1} и не \
                         восстановился (exit={exit:?}: {last}) — STT неполный"
                    );
                }
                // Ранний EOF (меньше секунды аудио): ffmpeg умер — 403 googlevideo
                // при бот-проверке, битый файл, нет кодека. Раньше было МОЛЧА:
                // -loglevel error пишет только в stderr пайпа, и сабы просто
                // обрывались без единой строки в логе.
                if total_read < SAMPLE_RATE as u64 * 4 {
                    log::error!(
                        "Live-audio: ffmpeg-подача умерла сразу (exit={exit:?}, {total_read} байт): {last}"
                    );
                }
                break;
            }
            ring.set_eof();
        }
    });

    // STT тот же, что у сегментного блока: якорь start_at → t0/t1 продолжают
    // шкалу ролика с того места, где кончился кэш.
    // Гейт полноты: только для сетевого входа (total_secs=None у файла — там
    // EOF честный, а аудио-дорожка может быть короче контейнера: 04.12.26
    // test4min.mp4 дал 251 с аудио при 264 с видео и ложное «STT не полный»).
    spawn_stt_thread(
        app.clone(),
        ring,
        engine_port.clone(),
        Some(start_at),
        mt_tx,
        total_secs,
        cancel.clone(),
    );
    Ok(())
}

/// Файловый блок (шаг 5 PRP): ffmpeg сам читает файл с диска. `start_at` —
/// секунда продолжения STT (начало уже в кэше).
fn open_file_block(
    app: &tauri::AppHandle,
    engine_port: &Arc<AtomicU64>,
    path: PathBuf,
    start_at: f64,
    mt_tx: Option<std::sync::mpsc::Sender<super::mt::PhraseJob>>,
    cancel: &Arc<AtomicBool>,
) -> Result<(), String> {
    open_media_block(
        app,
        engine_port,
        path.to_string_lossy().to_string(),
        Vec::new(),
        &path.display().to_string(),
        // Локальный файл: EOF = настоящий конец, переподключение не нужно.
        None,
        start_at,
        mt_tx,
        cancel,
    )
}

/// URL-блок (YouTube-VOD, 12.11.26): вход — сеть. http-опции ffmpeg: UA
/// отдельным флагом, прочие заголовки через `-headers` (ожидает строки,
/// завершённые CRLF).
fn open_url_block(
    app: &tauri::AppHandle,
    engine_port: &Arc<AtomicU64>,
    url: String,
    headers: Vec<(String, String)>,
    proxy: Option<String>,
    start_at: f64,
    mt_tx: Option<std::sync::mpsc::Sender<super::mt::PhraseJob>>,
    cancel: &Arc<AtomicBool>,
) -> Result<(), String> {
    let mut ua: Option<String> = None;
    let mut extra: Vec<String> = Vec::new();
    for (k, v) in &headers {
        if k.eq_ignore_ascii_case("User-Agent") {
            ua = Some(v.clone());
        } else {
            // Э0.2: ffmpeg -headers принимает ТОЛЬКО CRLF. Литерал "\n"
            // склеивал все заголовки в один, и ffmpeg видел один мусорный
            // заголовок (Cookie/Referer терялись молча).
            extra.push(format!("{k}: {v}\r\n"));
        }
    }
    let mut http_args: Vec<String> = Vec::new();
    // Прокси обязателен и для ffmpeg: yt-dlp резолвит URL через прокси,
    // а прямое соединение с googlevideo там, где он нужен, рвётся
    // (WSAECONNRESET / «Error number -10054»).
    //
    // И ffmpeg принимает прокси ТОЛЬКО ссылкой со схемой: голое
    // «host:port» (как yt-dlp и reqwest) он молча игнорирует и идёт
    // напрямую — замер 02.12: `-http_proxy 127.0.0.1:7897` дал ту же
    // -10054, что без прокси, а `http://127.0.0.1:7897` открыл поток.
    if let Some(p) = proxy.map(|p| p.trim().to_string()).filter(|p| !p.is_empty()) {
        let p = if p.contains("://") { p } else { format!("http://{p}") };
        http_args.extend(["-http_proxy".into(), p]);
    }
    if let Some(ua) = ua {
        http_args.extend(["-user_agent".into(), ua]);
    }
    if !extra.is_empty() {
        http_args.extend(["-headers".into(), extra.concat()]);
    }
    // Длина ролика (yt-dlp/ffprobe): по ней отличаем «дочитал до конца» от
    // «сеть оборвалась на середине» (04.12.26: 1001 с из 2546).
    let total = crate::live::cache::current_duration();
    open_media_block(
        app,
        engine_port,
        url,
        http_args,
        "URL (удалённый медиа)",
        if total > 1.0 { Some(total) } else { None },
        start_at,
        mt_tx,
        cancel,
    )
}

/// STT-поток блока: ожидание движка, отправка сэмплов, пересылка финалов
/// (событие live-subs + мост в очередь переводчика, шаг 3).
/// Сторож конца STT-потока: любой терминальный выход (честный EOF, обрыв WS,
/// ошибка отправки), кроме cancel, значит «новых фраз не будет». Слой может
/// остаться НЕ помеченным полным (аудио-дорожка короче длительности из
/// метаданных), но политика прогрева обязана узнать, что работы больше нет —
/// иначе STT/LLM/TTS висят в VRAM вечно (инцидент 04.12.26: источник кончился
/// на 2535.5 из 2546 с, а TTS 93 раза подряд опрашивал пустую очередь).
struct SttEofGuard {
    cancel: Arc<AtomicBool>,
}

impl Drop for SttEofGuard {
    fn drop(&mut self) {
        if !self.cancel.load(Ordering::SeqCst) {
            crate::live::cache::mark_stt_eof();
        }
    }
}

fn spawn_stt_thread(
    app: tauri::AppHandle,
    ring: Arc<Ring>,
    engine_port: Arc<AtomicU64>,
    pdt_secs: Option<f64>,
    mt_tx: Option<std::sync::mpsc::Sender<super::mt::PhraseJob>>,
    // Длина ролика для проверки полноты (только сетевой источник).
    // None — доверяем EOF (локальный файл: аудио-дорожка может быть короче
    // контейнера, и тогда гейт по длине даёт ложное «STT не полный»).
    gate_until: Option<f64>,
    cancel: Arc<AtomicBool>,
) {
    let _ = std::thread::Builder::new().name("live-stt".into()).spawn(move || {
        // Любой выход из потока, кроме cancel, = новых фраз не будет (см.
        // SttEofGuard). Guard первым: он сработает и на ранних `return`.
        let _eof_guard = SttEofGuard { cancel: cancel.clone() };
        // Ждём готовности движка (модель грузится десятки секунд; ready
        // выставляется только после проверки realtime-порта — engine.rs).
        // Э0.2: ожидание слушает cancel — иначе Stop во время загрузки модели
        // оставлял поток висеть до 120 с и он потом подключался к мёртвому WS.
        let mut waited = 0u64;
        while engine_port.load(Ordering::SeqCst) == 0 {
            if cancel.load(Ordering::SeqCst) {
                log::info!("Live-audio: STT-поток остановлен до готовности движка");
                return;
            }
            if waited >= ENGINE_WAIT_SECS * 10 {
                log::warn!("Live-audio: движок STT не поднялся за {ENGINE_WAIT_SECS} с — сабы блока пропущены");
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
            waited += 1;
        }
        let port = engine_port.load(Ordering::SeqCst) as u16;
        // Realtime-сервер движка авто-стартует на ws_port+1 (проба 0.8.43);
        // корневой WS плагина мёртв — см. док модуля.
        let rt_port = port + 1;

        let mut ws = {
            let mut connected = None;
            let mut last_err = String::new();
            for attempt in 0..10 {
                if cancel.load(Ordering::SeqCst) {
                    log::info!("Live-audio: STT-поток остановлен при подключении WS");
                    return;
                }
                match RtClient::connect(rt_port) {
                    Ok(c) => {
                        connected = Some(c);
                        break;
                    }
                    Err(e) => {
                        last_err = e;
                        log::warn!("Live-audio: realtime-WS connect (попытка {attempt}): {last_err}");
                    }
                }
                std::thread::sleep(Duration::from_millis(500));
            }
            match connected {
                Some(c) => c,
                None => {
                    log::error!("Live-audio: realtime-WS crispasr не открылся за 5 с ({last_err}) — сабы блока пропущены");
                    return;
                }
            }
        };
        ws.set_read_timeout(Duration::from_millis(25));

        let block_pdt0 = pdt_secs.unwrap_or(0.0);
        log::info!("Live-audio: STT-поток блока подключён (realtime :{rt_port})");
        let mut sent_abs: u64 = 0;
        let mut drain_deadline: Option<Instant> = None;
        let mut pending_t0_ms: Option<f64> = None;
        let mut eof_silence_sent = false;
        // Сторож подачи: если кольцо пусто и новых сэмплов нет N секунд (а EOF
        // не наступил), это дедлок читателя/движка — раньше он был МОЛЧА и
        // выглядел как «сабы исчезли» (инцидент 02.12.26). Логируем раз в 10 с.
        let mut last_data_at = Instant::now();
        let mut stall_logged_at: Option<Instant> = None;

        loop {
            // Э0.2: выход STT-цикла по cancel (Stop сессии). Без этого поток
            // продолжал слать сэмплы в WS и ждать финалы после teardown.
            if cancel.load(Ordering::SeqCst) {
                log::info!("Live-audio: STT-поток остановлен по cancel");
                return;
            }
            // Шаг отправки = ОДИН чанк (0.5 с), а не 2 с (спец, ТЗ 1.2).
            // Раньше за итерацию уходило 4 чанка, и `sent_abs` уезжал на 2 с
            // вперёд: TCP-буфер движка проглатывал их молча, а t0/t1 фраз
            // считались по `sent_abs` → систематический дрейф до 2 с.
            let new = ring.take_new(&mut sent_abs, SEND_CHUNK);
            if !new.is_empty() {
                last_data_at = Instant::now();
                stall_logged_at = None;
                let s16 = f32_to_s16_le_bytes(&new);
                let t_send = Instant::now();
                if let Err(e) = ws.append(&s16) {
                    log::warn!("Live-audio: отправка в realtime-WS оборвалась ({e}) — сабы блока остановлены");
                    return;
                }
                let dt = t_send.elapsed();
                if dt > Duration::from_secs(2) {
                    log::warn!(
                        "Live-audio: ws.append занял {:.1}с (аудио {:.2}с) — движок не успевает",
                        dt.as_secs_f64(),
                        sent_abs as f64 / SAMPLE_RATE as f64
                    );
                }
            }
            // Неблокирующе вычитываем события; Err = соединение умерло.
            let events = match ws.poll_events() {
                Ok(evs) => evs,
                Err(e) => {
                    log::warn!("Live-audio: realtime-WS разорван ({e}) — сабы блока остановлены");
                    return;
                }
            };
            for ev in &events {
                match ev {
                    RtEvent::SpeechStarted => {
                        // Приёмное время ≈ аудио-время потока (бэклог движка ~0);
                        // t0 чуть позднее реального онсета — для оверлея/озвучки
                        // безопасно (поздний старт ждёт, ранний бы резал соседа).
                        // Лог: после пауз (реклама/музыка) движок может НЕ прислать
                        // started — тогда финал уходит в фолбэк t0 и таймкоды
                        // поплывут; последовательность событий видна здесь.
                        log::info!(
                            "Live-subs: speech_started @ {:.2}s",
                            sent_abs as f64 / SAMPLE_RATE as f64
                        );
                        pending_t0_ms = Some(sent_abs as f64 * 1000.0 / SAMPLE_RATE as f64);
                    }
                    RtEvent::SpeechStopped => {} // t1 считается от t0 + длительность
                    RtEvent::Completed { transcript, audio_duration_ms } => {
                        let t0_ms = pending_t0_ms.take().unwrap_or_else(|| {
                            // Фолбэк: финал без начатия — считаем от хвоста.
                            (sent_abs as f64 * 1000.0 / SAMPLE_RATE as f64) - audio_duration_ms
                        });
                        let t1_ms = t0_ms + audio_duration_ms;
                        if !transcript.trim().is_empty() {
                            // Мега-фраза движка (быстрая речь без пауз) дробится
                            // по предложениям — каждый кусок = свой суб, своя
                            // MT-джоба и свой юнит дубляжа.
                            for (s0, s1, txt) in split_phrase(t0_ms, t1_ms, &transcript) {
                                SUBS_N.fetch_add(1, Ordering::SeqCst);
                                log::info!(
                                    "Live-subs: фраза [{:.2}..{:.2}] {}",
                                    s0 / 1000.0,
                                    s1 / 1000.0,
                                    txt
                                );
                                if let Err(e) = app.emit(
                                    "live-subs",
                                    serde_json::json!({
                                        "t0": block_pdt0 + s0 / 1000.0,
                                        "t1": block_pdt0 + s1 / 1000.0,
                                        "en": txt,
                                    }),
                                ) {
                                    log::warn!("Live-subs: не отправить событие: {e}");
                                }
                                // Э3: фраза уходит в STT-слой кэша (общий для
                                // всех LLM и голосов).
                                crate::live::cache::record_stt(
                                    block_pdt0 + s0 / 1000.0,
                                    block_pdt0 + s1 / 1000.0,
                                    &txt,
                                );
                                // Мост в переводчик (шаг 3). Полный буфер блокирует
                                // STT-поток — сознательный бэкпрешер файлового
                                // режима (MT ~0.3-1 с на фразу, это > темпа речи).
                                if let Some(tx) = &mt_tx {
                                    let job = super::mt::PhraseJob {
                                        t0: block_pdt0 + s0 / 1000.0,
                                        t1: block_pdt0 + s1 / 1000.0,
                                        en: txt,
                                    };
                                    let _ = tx.send(job);
                                }
                            }
                        }
                    }
                    RtEvent::Other => {}
                }
            }
            // Конец блока: после EOF дописываем 0.6 с тишины — VAD закрывает
            // открытую фразу (финал после 500 мс тишины), completed доезжает в drain.
            if ring.is_eof() && !eof_silence_sent {
                eof_silence_sent = true;
                let silence = vec![0u8; SAMPLE_RATE as usize / 1000 * 600 * 2];
                let _ = ws.append(&silence);
            }
            // После EOF дочитываем финалы FINAL_DRAIN_SECS.
            if ring.is_eof() {
                let dl = drain_deadline.get_or_insert_with(|| {
                    Instant::now() + Duration::from_secs(FINAL_DRAIN_SECS)
                });
                if Instant::now() >= *dl {
                    break;
                }
            }
            if new.is_empty() && events.is_empty() {
                // Сторож: 10 с без данных при живом (не EOF) кольце — сигнал
                // дедлока подачи. Пишем, чтобы это не выглядело как «сабы
                // просто исчезли» в логе.
                if !ring.is_eof()
                    && last_data_at.elapsed() > Duration::from_secs(10)
                    && stall_logged_at.map(|t| t.elapsed() > Duration::from_secs(10)).unwrap_or(true)
                {
                    stall_logged_at = Some(Instant::now());
                    log::warn!(
                        "Live-audio: подача аудио встала — 10+ с нет новых сэмплов (в кольце {}, отправлено {:.2}с, eof={})",
                        ring.pending(),
                        sent_abs as f64 / SAMPLE_RATE as f64,
                        ring.is_eof()
                    );
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        }
        log::info!("Live-audio: STT-поток блока завершён");
        // Э3: слой STT полный ТОЛЬКО если распознан весь ролик. EOF ≠ конец:
        // 04.12.26 сеть оборвалась на 1001 с из 2546, безусловный
        // mark_stt_complete объявил ролик переведённым на 40% и заморозил
        // прогрев. Длину знает читатель сетевого потока (yt-dlp); для файла
        // gate_until=None — EOF честный, а аудио бывает короче видео.
        if !cancel.load(Ordering::SeqCst) && ring.is_eof() {
            // Позиция абсолютная: блок мог начаться с `start_at` (кэш уже
            // распознал начало), а `sent_abs` считается от старта блока.
            let abs_secs = block_pdt0 + sent_abs as f64 / SAMPLE_RATE as f64;
            match gate_until {
                Some(total) if total > 1.0 && abs_secs + 2.0 < total => {
                    log::error!(
                        "Live-audio: источник оборвался на {abs_secs:.1} с из {total:.1} — \
                         слой STT НЕ полный, перевод не завершён"
                    );
                }
                _ => crate::live::cache::mark_stt_complete(),
            }
        }
    });
}

/// Событие realtime-протокола, значимое для сабов.
#[derive(Debug, PartialEq)]
pub enum RtEvent {
    SpeechStarted,
    SpeechStopped,
    Completed {
        transcript: String,
        audio_duration_ms: f64,
    },
    /// session.created, delta (промежуточный текст), ping и пр.
    Other,
}

/// Разбор события realtime-протокола из JSON-кадра (чистая функция — тестируется).
pub fn parse_rt_event(v: &serde_json::Value) -> RtEvent {
    let typ = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
    match typ {
        "input_audio_buffer.speech_started" => RtEvent::SpeechStarted,
        "input_audio_buffer.speech_stopped" => RtEvent::SpeechStopped,
        "conversation.item.input_audio_transcription.completed" => RtEvent::Completed {
            transcript: v
                .get("transcript")
                .and_then(|t| t.as_str())
                .unwrap_or("")
                .to_string(),
            audio_duration_ms: v
                .get("audio_duration_ms")
                .and_then(|d| d.as_f64())
                .unwrap_or(0.0),
        },
        _ => RtEvent::Other,
    }
}

/// Жёсткий кап фразы для сабов/дубляжа. Движок склеивает быструю речь без
/// пауз (замер q1v4IuOoWiI: merge-gap 350 давал фразу 63 с / 1104 символа —
/// суб-«простыня» на весь экран и один гигантский юнит дубляжа; см. док
/// engine.rs). Всё длиннее капа дробим по предложениям (пунктуация в финалах
/// есть — FireRedPunc), таймкоды пропорциональны весу символов.
const MAX_PHRASE_SEC: f64 = 12.0;
const MAX_PHRASE_CHARS: usize = 220;
/// Хвост меньше этого доезжает до предыдущего куска (не плодим огрызки «Uh»).
const MIN_TAIL_CHARS: usize = 40;

/// Границы предложений: [.!?], затем необязательные закрывающие кавычки/скобки
/// и пробел/конец строки. Десятичные «10.5» не рвём: после точки цифра — не
/// граница. Возвращает спаны (байтовые индексы) по обрезанному тексту.
fn sentence_spans(text: &str) -> Vec<(usize, usize)> {
    let b = text.as_bytes();
    let mut spans = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < b.len() {
        if matches!(b[i], b'.' | b'!' | b'?') {
            let mut j = i + 1;
            while j < b.len() && matches!(b[j], b'"' | b'\'' | b')' | b']') {
                j += 1;
            }
            if j >= b.len() || matches!(b[j], b' ' | b'\n') {
                spans.push((start, j));
                start = j;
                i = j;
            }
        }
        i += 1;
    }
    if start < b.len() {
        spans.push((start, b.len()));
    }
    spans
}

/// Слишком длинное предложение (без внутренней пунктуации) — рвём по словам.
fn word_split_span(text: &str, start: usize, end: usize) -> Vec<(usize, usize)> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut piece = start;
    for i in start..end {
        if b[i] == b' ' && i - piece >= MAX_PHRASE_CHARS {
            out.push((piece, i));
            piece = i + 1;
        }
    }
    if piece < end {
        out.push((piece, end));
    }
    out
}

/// Нарезка финальной фразы движка на куски не длиннее капа. Короткая фраза
/// возвращается как есть (один элемент). Чистая функция — тестируется.
pub fn split_phrase(t0_ms: f64, t1_ms: f64, text: &str) -> Vec<(f64, f64, String)> {
    let trimmed = text.trim();
    let dur = (t1_ms - t0_ms).max(0.0);
    let chars = trimmed.chars().count();
    if trimmed.is_empty() || (dur <= MAX_PHRASE_SEC * 1000.0 && chars <= MAX_PHRASE_CHARS) {
        return vec![(t0_ms, t1_ms, trimmed.to_string())];
    }

    // Предложения; слишком длинные дополнительно рвём по словам.
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    for (s, e) in sentence_spans(trimmed) {
        if e - s > MAX_PHRASE_CHARS {
            pieces.extend(word_split_span(trimmed, s, e));
        } else {
            pieces.push((s, e));
        }
    }

    // Упаковка: накапливаем предложения, пока не выйдем за кап по символам
    // или по пропорциональной длительности.
    let total: usize = trimmed.chars().count().max(1);
    let mut chunks: Vec<(usize, usize)> = Vec::new();
    let mut cur: Option<(usize, usize)> = None;
    let mut cur_chars = 0usize;
    for (s, e) in pieces {
        let n = trimmed[s..e].chars().count();
        if let Some((cs, _)) = cur {
            let est_dur = dur * (cur_chars + n) as f64 / total as f64;
            if cur_chars + n > MAX_PHRASE_CHARS || est_dur > MAX_PHRASE_SEC * 1000.0 {
                chunks.push(cur.take().unwrap());
                cur = Some((s, e));
                cur_chars = n;
                continue;
            }
            cur = Some((cs, e));
            cur_chars += n;
        } else {
            cur = Some((s, e));
            cur_chars = n;
        }
    }
    if let Some(c) = cur {
        // Маленький хвост присоединяем к предыдущему (лёгкое превышение капа
        // лучше огрызка «Uh» отдельной строкой).
        if let Some(last) = chunks.last_mut() {
            if trimmed[c.0..c.1].chars().count() < MIN_TAIL_CHARS {
                last.1 = c.1;
            } else {
                chunks.push(c);
            }
        } else {
            chunks.push(c);
        }
    }

    // Таймкоды: пропорционально весу символов каждого куска.
    let mut out = Vec::with_capacity(chunks.len());
    let mut consumed = 0usize;
    for (s, e) in &chunks {
        let n = trimmed[*s..*e].chars().count();
        let a = t0_ms + dur * consumed as f64 / total as f64;
        consumed += n;
        let b = t0_ms + dur * consumed as f64 / total as f64;
        out.push((a, b, trimmed[*s..*e].trim().to_string()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_phrase_short_passes_through() {
        let out = split_phrase(1000.0, 5000.0, "Hello there. General Kenobi!");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0], (1000.0, 5000.0, "Hello there. General Kenobi!".to_string()));
    }

    #[test]
    fn split_phrase_empty_text() {
        assert_eq!(split_phrase(0.0, 1000.0, "   ").len(), 1);
    }

    #[test]
    fn split_phrase_long_splits_at_sentences() {
        let text = "First sentence here. Second one follows it. Third sentence is a bit longer than the others, yes. Fourth wraps it up nicely!";
        // 127 символов — по символам влезает, но форсируем по времени:
        let out = split_phrase(0.0, 30_000.0, text);
        assert!(out.len() >= 2, "должна разбиться по капу 12 с, got {out:?}");
        // Таймкоды стыкуются и покрывают весь исходный диапазон.
        assert!((out[0].0 - 0.0).abs() < 1e-6);
        assert!((out.last().unwrap().1 - 30_000.0).abs() < 1e-6);
        for w in out.windows(2) {
            assert!((w[0].1 - w[1].0).abs() < 1e-6, "дыра в таймкодах: {w:?}");
        }
        // Текст без потерь (по конкатенации с учётом trim/пробелов).
        let joined: String = out.iter().map(|c| c.2.clone()).collect::<Vec<_>>().join(" ");
        assert_eq!(joined.split_whitespace().count(), text.split_whitespace().count());
    }

    #[test]
    fn split_phrase_keeps_decimals() {
        let text = "The rating is 9.5 out of ten and the season is season ten point five overall really.";
        let out = split_phrase(0.0, 40_000.0, text);
        for c in &out {
            assert!(!c.2.ends_with('.') || c.2.contains("really"), "порвано 9.5: {}", c.2);
        }
        let joined = out.iter().map(|c| c.2.clone()).collect::<Vec<_>>().join(" ");
        assert!(joined.contains("9.5"), "десятичное число разорвано: {joined}");
    }

    #[test]
    fn split_phrase_oversized_sentence_word_split() {
        // Одно предложение без точек, 300+ символов — рвётся по словам.
        let text = "a ".repeat(180).trim_end().to_string();
        let out = split_phrase(0.0, 20_000.0, &text);
        assert!(out.len() >= 2);
        for c in &out {
            assert!(c.2.chars().count() <= MAX_PHRASE_CHARS + 8, "кусок длиннее капа: {}", c.2.chars().count());
        }
    }

    #[test]
    fn split_phrase_tiny_tail_merged() {
        let text = "This is a reasonably long first sentence that keeps going. Hi.";
        let out = split_phrase(0.0, 30_000.0, text);
        // Хвост «Hi.» (3 симв.) не должен стать отдельной строкой.
        assert!(out.len() >= 1 && out.last().unwrap().2.ends_with("Hi."), "хвост оторван: {out:?}");
    }
}

/// WS-клиент vLLM Realtime протокола crispasr (см. док модуля: корневой WS
/// плагина в 0.8.43 мёртв, рабочий вход — /v1/realtime на ws_port+1).
struct RtClient {
    ws: WebSocket<MaybeTlsStream<std::net::TcpStream>>,
}

impl RtClient {
    /// Подключение к /v1/realtime (subprotocol серверу не нужен — проба).
    fn connect(port: u16) -> Result<Self, String> {
        let url = format!("ws://127.0.0.1:{port}/v1/realtime");
        let (ws, _resp) =
            tungstenite::connect(&url).map_err(|e| format!("{url}: {e}"))?;
        Ok(Self { ws })
    }

    /// Таймаут чтения для неблокирующего опроса: Err(WouldBlock/TimedOut) в
    /// tungstenite не фатален — кадр дорезюмируется на следующем read.
    fn set_read_timeout(&self, d: Duration) {
        if let MaybeTlsStream::Plain(s) = self.ws.get_ref() {
            let _ = s.set_read_timeout(Some(d));
        }
    }

    /// Порция s16le-PCM → input_audio_buffer.append (base64, JSON-кадр).
    fn append(&mut self, s16_bytes: &[u8]) -> Result<(), String> {
        let audio = base64::engine::general_purpose::STANDARD.encode(s16_bytes);
        let msg = serde_json::json!({ "type": "input_audio_buffer.append", "audio": audio }).to_string();
        self.ws
            .send(Message::Text(msg))
            .map_err(|e| format!("append: {e}"))
    }

    /// Неблокирующе вычитать накопившиеся события. Ok(пусто) = «пока тишина»;
    /// Err = соединение умерло (сабы блока останавливаются).
    fn poll_events(&mut self) -> Result<Vec<RtEvent>, String> {
        let mut out = Vec::new();
        loop {
            match self.ws.read() {
                Ok(Message::Text(t)) => match serde_json::from_str::<serde_json::Value>(&t) {
                    Ok(v) => out.push(parse_rt_event(&v)),
                    Err(e) => log::warn!("Live-audio: кривой JSON события realtime: {e}"),
                },
                Ok(_) => {} // Binary/Ping/Pong — протокол их не шлёт
                Err(tungstenite::Error::Io(e))
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut =>
                {
                    break;
                }
                Err(e) => return Err(format!("WS: {e}")),
            }
        }
        Ok(out)
    }
}

/// Кольцо f32-сэмплов одного блока: читатель пушит, STT вычитывает.
/// Абсолютные индексы переживают подрезку спереди (счётчик `base`): если STT
/// отстал больше ёмкости кольца (60 с), недочитанный хвост сбрасывается —
/// поток продолжается с актуального места, утечки нет.
///
/// `pending()` — это НЕВЫЧИТАННЫЙ хвост (`end - taken`), а не `buf.len()`:
/// раньше бэкпрешер читателя сравнивал с лимитом общий размер буфера, который
/// при потреблении не уменьшался (`take_new` только сдвигал счётчик), и
/// читатель залипал навсегда на 55-й секунде аудио: VOD наливался быстрее
/// реалтайма, кольцо доходило до лимита, STT дочитывал остаток — и тишина
/// без ошибок и EOF (сабы «исчезали» после ~54 с, 02.12.26).
#[derive(Default)]
pub struct Ring {
    inner: Mutex<RingIn>,
}

#[derive(Default)]
struct RingIn {
    /// Сэмплы, начиная с абсолютного индекса `base` (только невычитанный
    /// хвост: вычитанный префикс выбрасывается на push).
    buf: Vec<f32>,
    /// Абсолютный индекс первого сэмпла в `buf`.
    base: u64,
    /// Абсолютный индекс сэмпла, который потребитель возьмёт следующим
    /// (`take_new`). Инвариант: base <= taken <= base + buf.len().
    taken: u64,
    eof: bool,
}

impl Ring {
    /// Дописать сэмплы в хвост; уже вычитанный префикс и переполнение
    /// подрезаются спереди.
    pub fn push(&self, samples: &[f32]) {
        let mut g = lock(&self.inner);
        // Потреблённое больше не нужно: держим в buf только невычитанный
        // хвост, иначе память и pending() растут независимо от STT.
        let consumed = g.taken.max(g.base) - g.base;
        if consumed > 0 {
            g.buf.drain(..consumed as usize);
            g.base += consumed;
        }
        g.buf.extend_from_slice(samples);
        if g.buf.len() > RING_CAP_SAMPLES {
            let drop = g.buf.len() - RING_CAP_SAMPLES;
            g.buf.drain(..drop);
            g.base += drop as u64;
            // Сброшенный хвост мог быть невычитан — двигаем и позицию.
            g.taken = g.taken.max(g.base);
        }
    }

    /// Пометить конец вывода пайпа (читатель дошёл до EOF).
    pub fn set_eof(&self) {
        lock(&self.inner).eof = true;
    }

    pub fn is_eof(&self) -> bool {
        lock(&self.inner).eof
    }

    /// Сколько НЕВЫЧИТАННЫХ сэмплов в кольце (бэкпрешер файлового/URL-источника:
    /// источник идёт в 30–100× реалтайма — без паузы читатель терял бы хвост).
    pub fn pending(&self) -> usize {
        let g = lock(&self.inner);
        let end = g.base + g.buf.len() as u64;
        end.saturating_sub(g.taken.max(g.base)) as usize
    }

    /// Взять новые сэмплы, начиная с абсолютного индекса `*consumed`
    /// (не больше `max`); сдвинуть `*consumed` вперёд.
    pub fn take_new(&self, consumed: &mut u64, max: usize) -> Vec<f32> {
        let mut g = lock(&self.inner);
        let start = (*consumed).max(g.base);
        let end = g.base + g.buf.len() as u64;
        if start >= end {
            *consumed = end;
            return Vec::new();
        }
        let from = (start - g.base) as usize;
        let to = g.buf.len().min(from + max);
        let out = g.buf[from..to].to_vec();
        *consumed = g.base + to as u64;
        g.taken = g.taken.max(*consumed);
        out
    }
}

/// Лок с подстраховкой от паники в другом потоке (потоки живут дольше).
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// Сырые little-endian f32 → вектор сэмплов. Хвост < 4 байт отбрасывается —
/// выравнивание обязан поддерживать вызывающий (carry в читателе).
pub fn le_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// f32 [-1..1] → байты little-endian s16le (PCM16 для realtime-протокола).
/// Зажим в диапазон: сэмплы ffmpeg f32le почти всегда внутри [-1..1],
/// но не гарантированы.
pub fn f32_to_s16_le_bytes(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// PDT-строка сегмента (RFC 3339) → секунды эпохи. None = не распарсилось
/// (блок получит t0-якорь 0.0 — фразы не совпадут с playingDate, без падения).
pub fn pdt_to_epoch_secs(pdt: &str) -> Option<f64> {
    chrono::DateTime::parse_from_rfc3339(pdt)
        .ok()
        .map(|dt| dt.timestamp_millis() as f64 / 1000.0)
}
