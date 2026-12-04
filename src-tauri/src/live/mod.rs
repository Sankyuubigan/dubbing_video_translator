//! Live-режим: HLS-конвейер Twitch с задержкой показа D секунд (PRP
//! «11.11.26 Live-режим Twitch.md» v2, шаг 1 — без STT/MT/TTS).
//!
//! Архитектура (поправки специалиста v2): даунлоадер качает сегменты в момент
//! их появления в weaver-плейлисте, а плеер показывает их через D секунд —
//! рассинхрон невозможен структурно, т.к. весь запас времени уходит на буфер.
//! Скользящее окно = D + 20 с запаса (rebuffer + рестарт hls.js).
//!
//! SSOT: один Session (static SESSION), один STATUS (static). Рекламные
//! сегменты (is_ad) качаются и показываются плееру, но на шаге 2+ не пойдут в
//! STT/MT/TTS. Любая сетевая ошибка логируется с доменом (net_log).

pub mod audio;
pub mod cache;
pub mod digits;
pub mod engine;
mod hls;
pub mod mt;
pub mod net_log;
pub mod playlist;
pub mod server;
pub mod tts;
pub mod warm;
pub mod ytdlp;

use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::Serialize;
use tauri::Emitter;

use playlist::ServedSeg;

/// Задержка показа по умолчанию (слайдер 10-60 с).
const DEFAULT_DELAY_SECS: f64 = 20.0;
/// Запас окна сзади за playhead: rebuffer + рестарт hls.js.
const BACK_MARGIN_SECS: f64 = 20.0;
/// Сколько ошибок опроса подряд → состояние degraded (+ событие live-error).
const DEGRADED_AFTER_FAILS: u32 = 10;
/// Сколько ошибок подряд → попытка перерезолвить поток (usher-токен протух).
const RERESOLVE_AFTER_FAILS: u32 = 30;
/// Нет новых сегментов N секунд → состояние offline (стрим кончился).
const OFFLINE_AFTER_SECS: u64 = 30;
/// Удалять файл сегмента через N секунд после выхода из окна (гонка 404 у
/// hls.js: он мог запросить сегмент уже после выпадения из плейлиста).
const DELETE_LAG_SECS: u64 = 10;

/// Пребуфер (спец, ТЗ 2.2): сколько секунд ДУБЛЯЖА должно быть готово, чтобы
/// плеер стартовал с озвучкой. Меньше — слышимый разрыв на старте, больше —
/// юзер ждёт впустую (он и так платит ~20 с на подъём движков).
const PREBUFFER_DUB_MIN_UNTIL: f64 = 5.0;
/// Пребуфер без дубляжа: перевести голову ролика (первую фразу) достаточно.
/// Порог — не «t0 <= 3 с», а фактическое покрытие перевода в секундах.
const PREBUFFER_MT_MIN_UNTIL: f64 = 1.0;
/// Окно приоритета прогрева впереди playhead: столько секунд ролика
/// догреваем ПЕРВЫМИ (юзер дойдёт до них раньше, чем до остального).
pub const SAFETY_AHEAD_SECS: f64 = 35.0;
/// Позади playhead: столько секунд считаем «в окне» (перемотка назад).
pub const SAFETY_BEHIND_SECS: f64 = 2.0;
/// Э2.2: страховка пребуфера. Ролик может начинаться с музыки/тишины, движок
/// может упасть — плеер не должен стоять вечно. По таймауту стартуем как есть
/// (сабы/озвучка догонят по ходу), причина уходит в лог.
const PREBUFFER_TIMEOUT_SECS: u64 = 25;

/// Э2.1: стратегия воспроизведения. VOD и Twitch-Live ведут себя по-разному,
/// и смешивать их в одном `if` нельзя: правки таймлайна VOD не должны
/// касаться скользящего окна стрима (и наоборот).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayMode {
    /// Twitch HLS: задержка показа D, скользящее окно, вытеснение файлов.
    LiveStream,
    /// YouTube-VOD: прогрессивный таймлайн в шкале ролика, без вытеснения.
    Vod,
    /// Локальный файл: как Vod, но вход — диск.
    File,
}

impl PlayMode {
    pub fn as_str(self) -> &'static str {
        match self {
            PlayMode::LiveStream => "live",
            PlayMode::Vod => "vod",
            PlayMode::File => "file",
        }
    }

    /// Время источника VOD/файла — шкала самого ролика (0..N), поэтому
    /// конвейеру можно управляемо отставать от плеера (Э2.3). У стрима своя
    /// шкала PDT и естественный 1× темп — тормозить нечего.
    pub fn is_progressive(self) -> bool {
        matches!(self, PlayMode::Vod | PlayMode::File)
    }
}

/// Позиция плеера (мс), которую фронт шлёт раз в секунду. Нужна ПОЛИТИКЕ
/// ПРОГРЕВА: окно приоритета `[playhead-2, playhead+SAFETY_AHEAD]` идёт
/// первым, бэкфилл — с начала. Пейсинга по ней больше нет (ТЗ спеца 1.1).
/// `u64::MAX` = позиция неизвестна.
pub fn player_time_slot() -> &'static AtomicU64 {
    static PT: OnceLock<AtomicU64> = OnceLock::new();
    PT.get_or_init(|| AtomicU64::new(u64::MAX))
}

/// Позиция плеера в секундах; None — неизвестна.
pub fn player_position_secs() -> Option<f64> {
    let v = player_time_slot().load(Ordering::SeqCst);
    if v == u64::MAX {
        None
    } else {
        Some(v as f64 / 1000.0)
    }
}

/// Команда фронта — текущая позиция playhead (секунды шкалы видео).
#[tauri::command]
pub fn live_player_time(secs: f64) {
    if !secs.is_finite() || secs < 0.0 {
        return;
    }
    player_time_slot().store((secs * 1000.0).round() as u64, Ordering::SeqCst);
}

/// SSOT пребуфера (спец, ТЗ 2.2). Раньше условие было жёстко `t0 <= 3.0`:
/// ролик, у которого первая фраза на 4-й секунде, морозил плеер все 25 с.
/// Теперь готовность — по фактическому покрытию:
/// - дубляж: озвучено ≥ `PREBUFFER_DUB_MIN_UNTIL` секунд;
/// - без дубляжа: переведено > `PREBUFFER_MT_MIN_UNTIL` секунд И в голове
///   нет непереведённой речи.
/// Плюс жёсткий таймаут: если источник начинается с музыки/тишины, речь
/// может начаться на 30-й секунде — ждать её в пребуфере бессмысленно.
fn prebuffer_ready_by_coverage() -> bool {
    let p = cache::progress();
    let head_speech = p.translated_until < PREBUFFER_MT_MIN_UNTIL;
    let st = status_slot();
    let s = st.lock().unwrap();
    if s.prebuffer_ready {
        return true;
    }
    if s.dub_enabled {
        p.dub_until >= PREBUFFER_DUB_MIN_UNTIL
    } else {
        p.mt_until > PREBUFFER_MT_MIN_UNTIL || (head_speech && p.mt_until > 0.0 && p.stt_complete)
    }
}

/// Проверить и выставить пребуфер (идемпотентно, зовётся из воркеров).
fn try_release_prebuffer(reason: &str) {
    if !prebuffer_ready_by_coverage() {
        return;
    }
    let st = status_slot();
    let mut s = st.lock().unwrap();
    if s.prebuffer_ready || !s.running {
        return;
    }
    s.prebuffer_ready = true;
    log::info!("Live: пребуфер готов ({reason}) — плеер может стартовать");
}

/// SSOT пребуфера: перевод «головной» фразы готов.
pub fn prebuffer_mt_done(t0: f64) {
    let _ = t0;
    try_release_prebuffer("перевод головы");
}

/// SSOT пребуфера: озвучка «головной» фразы готова.
pub fn prebuffer_tts_done(t0: f64) {
    let _ = t0;
    try_release_prebuffer("озвучка головы");
}

/// Сторож пребуфера. Если покрытие так и не набралось (ролик начинается с
/// музыки, STT/MT/TTS упали, тишина) — через `PREBUFFER_TIMEOUT_SECS`
/// отпускаем плеер принудительно, с явной причиной в логе и флагом
/// `prebuffer_forced` в статусе: фронт показывает «движки догоняют», а не
/// бесконечное «Подготовка…».
fn spawn_prebuffer_timeout(cancel: Arc<AtomicBool>) {
    let _ = std::thread::Builder::new()
        .name("live-prebuffer-guard".into())
        .spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(PREBUFFER_TIMEOUT_SECS);
            while Instant::now() < deadline {
                if cancel.load(Ordering::SeqCst) {
                    return;
                }
                if try_release_prebuffer_now() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(500));
            }
            let st = status_slot();
            let mut s = st.lock().unwrap();
            if s.prebuffer_ready || !s.running {
                return;
            }
            s.prebuffer_ready = true;
            s.prebuffer_forced = true;
            log::warn!(
                "Live: пребуфер не собрался за {PREBUFFER_TIMEOUT_SECS} с (головная фраза \
                 не переведена/не озвучена) — стартую плеер как есть, сабы догонят по ходу"
            );
        });
}

/// Отпустить пребуфер по покрытию (из сторожа); true — уже готов.
fn try_release_prebuffer_now() -> bool {
    let ok = prebuffer_ready_by_coverage();
    if ok {
        try_release_prebuffer("покрытие набралось");
    }
    ok
}

/// Снимок состояния live-сессии для фронта (поля snake_case в JSON).
#[derive(Clone, Debug, Serialize)]
pub struct LiveStatus {    pub running: bool,
    /// starting | playing | degraded | offline | stopped
    pub state: String,
    pub port: u16,
    pub channel: String,
    pub variant: String,
    pub delay_s: f64,
    pub segments_downloaded: u64,
    pub segments_failed: u64,
    /// Суммарная длительность сегментов в скользящем окне.
    pub served_window_secs: f64,
    pub target_duration: f64,
    /// EXT-X-PROGRAM-DATE-TIME последнего скачанного сегмента (правда времени
    /// потока; замер задержки и будущий маппинг озвучки — по нему).
    pub live_edge_pdt: String,
    /// Состояние STT-движка шага 2: off | loading | ready | failed: …
    pub stt_state: String,
    /// Источник сессии (шаг 5 PRP): twitch | url | file.
    pub source_kind: String,
    /// Режим сессии (13.11.26): "dub" — полный комбайн (сабы+перевод+озвучка),
    /// "watch" — только плеер (медиа-сервер + прокси, ноль движков).
    pub mode: String,
    /// Состояние переводчика (шаг 3): off | loading | ready | failed: …
    pub mt_state: String,
    /// Состояние озвучки (шаг 4): off | loading | ready | failed: …
    pub tts_state: String,
    /// Включён ли дубляж (голос-референс выбран).
    pub dub_enabled: bool,
    /// Почему дубляж НЕ запущен, если dub_enabled=false (пусто в watch и при
    /// работающем дубляже). Фронт показывает это юзеру как причину.
    pub dub_reason: String,
    /// Тип плеера фронтенда: "hls" (hls.js на /live.m3u8) или "file"
    /// (<video src=/media>; file-источник и YouTube-VOD).
    pub player_kind: String,
    /// Э2.1: стратегия воспроизведения — live | vod | file. Фронт по ней
    /// решает, вытеснять ли таймлайн и как стартовать плеер (пребуфер).
    pub play_mode: String,
    /// Э2.2: готов ли пребуфер старта (головные фразы переведены/озвучены).
    /// В режимах live поток всегда true; VOD/файл — по фактическому покрытию.
    pub prebuffer_ready: bool,
    /// Пребуфер отпущен СТОРОЖЕМ по таймауту, а не по готовности: фронт
    /// показывает «движки догоняют» вместо бесконечного «Подготовка…».
    pub prebuffer_forced: bool,
    /// Режим фонового прогрева (`live/warm.rs`): off | catchup | bulk | done.
    /// Одновременно с `done` движки гаснут, а плеер продолжает играть.
    pub warm_state: String,
    /// Длительность ролика в секундах (0 — неизвестна): база для процентов
    /// «переведено N%» / «озвучено M%». Источник — `KeyMeta.duration_s`.
    pub video_duration: f64,
    /// До какой секунды ролика есть ПЕРЕВОД (горизонт MT-слоя).
    pub translated_until: f64,
    /// До какой секунды ролика есть ОЗВУЧКА (горизонт dub-слоя).
    pub voiced_until: f64,
    /// Удалённый источник с раздельным аудио: фронт синхронизирует второй
    /// <audio> с /audio (оригинальный звук VOD).
    pub remote_audio: bool,
    /// Headless-диагностика (env DEEDUB_LIVE_MUTE=1): фронт держит громкость 0.
    /// Нужен для селфтестов звука на машине разработчика — проверяем, что
    /// <audio> реально играет, не выводя звук в колонки.
    pub muted: bool,
    /// Э3: ключ слоёного кэша ("" — стрим/без кэша).
    pub cache_key: String,
    /// Э3: source.mp4 уже в кэше (этот ролик открывали раньше).
    pub cache_source: bool,
    /// Э3: переведённых фраз в кэше (фронт заливает их в таймлайн).
    pub cache_phrases: u32,
    /// Э3: все слои готовы (source + полный перевод) — кнопка «Сохранить».
    pub cache_complete: bool,
    /// Э3: сколько занимает ролик в кэше.
    pub cache_size_bytes: u64,
    /// Э3: лимит кэша (ГиБ) — показывается в UI рядом с размером.
    pub cache_max_gb: f64,
    /// Э3: сколько фраз уже озвучено и лежит в dub-слое.
    pub cache_dub_count: u32,
    /// До какого момента ролика ЕСТЬ перевод (t1 последней фразы MT-слоя).
    /// Это честный прогресс «переведено N из длины ролика»: конвейер бежит
    /// впереди playhead (бэкпрешер держит разрыв ≤ AHEAD_LIMIT_SECS), поэтому
    /// 100% наступает раньше конца просмотра.
    pub cache_translated_until: f64,
    pub last_error: String,
}

impl Default for LiveStatus {
    fn default() -> Self {
        Self {
            running: false,
            state: "stopped".into(),
            port: 0,
            channel: String::new(),
            variant: String::new(),
            delay_s: DEFAULT_DELAY_SECS,
            segments_downloaded: 0,
            segments_failed: 0,
            served_window_secs: 0.0,
            target_duration: 0.0,
            live_edge_pdt: String::new(),
            stt_state: "off".into(),
            source_kind: String::new(),
            mode: "dub".into(),
            mt_state: "off".into(),
            tts_state: "off".into(),
            dub_enabled: false,
            dub_reason: String::new(),
            player_kind: "hls".into(),
            play_mode: "live".into(),
            prebuffer_ready: true,
            prebuffer_forced: false,
            warm_state: "off".into(),
            video_duration: 0.0,
            translated_until: 0.0,
            voiced_until: 0.0,
            remote_audio: false,
            muted: false,
            cache_key: String::new(),
            cache_source: false,
            cache_phrases: 0,
            cache_complete: false,
            cache_size_bytes: 0,
            cache_max_gb: 20.0,
            cache_dub_count: 0,
            cache_translated_until: 0.0,
            last_error: String::new(),
        }
    }
}

struct Session {
    cancel: Arc<AtomicBool>,
    /// Отдельный флаг ПРОГРЕВА (спец, ТЗ 1.3/2.5). На `WarmMode::Done` он
    /// взводится, воркеры STT/MT/TTS выходят и гасят свои движки, а сессия,
    /// сервер, плеер и экспорт продолжают жить. `cancel` (Стоп) гасит всё.
    warm_cancel: Arc<AtomicBool>,
    dir: PathBuf,
    tasks: Vec<tauri::async_runtime::JoinHandle<()>>,
    /// STT-движок live-сессии (шаг 2): хранится здесь, teardown гасит
    /// процесс через Drop — VRAM освобождается (desktop §6.5).
    engine: Option<engine::SttEngine>,
    /// Очередь озвучки (шаг 4): live_synth кладёт фразы, TTS-воркер
    /// синтезирует. None = дубляж выключен (голос не выбран). Дроп сессии
    /// закрывает канал — воркер выходит.
    tts_tx: Option<std::sync::mpsc::Sender<tts::TtsJob>>,
    /// Потоки прогрева (MT/TTS) — teardown ждёт их выхода до 5 с, иначе
    /// `llama-server.exe`/CosyVoice3 остаются в VRAM после Стопа.
    warm_threads: Vec<std::thread::JoinHandle<()>>,
}

fn session_slot() -> &'static Mutex<Option<Session>> {
    static S: OnceLock<Mutex<Option<Session>>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(None))
}

/// Единственный источник правды статуса: живёт пережизни Session, чтобы
/// live_status отвечал и после остановки (running=false).
pub(crate) fn status_slot() -> Arc<Mutex<LiveStatus>> {
    static S: OnceLock<Arc<Mutex<LiveStatus>>> = OnceLock::new();
    S.get_or_init(|| Arc::new(Mutex::new(LiveStatus::default()))).clone()
}

fn emit_live_error(app: &tauri::AppHandle, message: &str) {
    if let Err(e) = app.emit("live-error", serde_json::json!({ "message": message })) {
        log::warn!("Live: не отправить событие live-error: {e}");
    }
}

/// Параметры слоёв кэша — ЕДИНСТВЕННЫЙ источник для ключей (спец, ТЗ 0.3).
///
/// Раньше `tts_model` брался из env `DEEDUB_TTS_PRESET` с хардкод-дефолтом, а
/// реальный движок поднимался по `tts_settings.preset` — смена пресета в
/// настройках давала другой backend при ТОМ ЖЕ ключе кэша. `prompt_style`
/// уходил сырым (`auto`), тогда как перевод рендерится резолвленным
/// (`chat`/`insttrans`) — смена модели без смены настройки оставляла старое
/// имя слоя. Теперь оба резолвятся здесь и только здесь.
#[derive(Clone, Debug)]
struct LayerParams {
    stt_model: String,
    mt_model: String,
    prompt: String,
    tts_model: String,
}

fn layer_params() -> LayerParams {
    let cfg = crate::config::load();
    let stt_model = crate::resolve_stt_model()
        .map(|p| {
            std::path::Path::new(&p)
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or(p)
        })
        .unwrap_or_else(|_| "stt".into());
    let mt_path = crate::llm::resolve_model_path().unwrap_or_default();
    let mt_model = if mt_path.trim().is_empty() {
        "mt".to_string()
    } else {
        // `unwrap_or_else`, а не `unwrap_or(mt_path)`: второй съел бы mt_path
        // до резолва стиля ниже (E0382).
        std::path::Path::new(&mt_path)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| mt_path.clone())
    };
    // Стиль промпта — тот, которым РЕАЛЬНО рендерится перевод: резолв по
    // настройке и имени модели, ровно как в mt.rs/translation.
    let style = crate::translation::PromptStyle::resolve(
        Some(cfg.prompt_style.as_str()),
        &mt_path,
    );
    let prompt = format!("{style:?}").to_lowercase();
    // Модель TTS — как в `tts.rs::ensure_engine`: env → настройки плагина →
    // дефолт пресета. Один резолв на обе стороны (запись слоя и движок).
    let tss = crate::live::tts::resolved_tts_preset();
    LayerParams { stt_model, mt_model, prompt, tts_model: tss }
}

/// `https://twitch.tv/Chan_1?x` / `  Chan_1  ` → `chan_1`. Пустой → Err.
fn sanitize_channel(input: &str) -> Result<String, String> {
    let s = input.trim();
    let s = match s.to_ascii_lowercase().find("twitch.tv/") {
        Some(i) => &s[i + "twitch.tv/".len()..],
        None => s,
    };
    let s = s.split(['/', '?', '#']).next().unwrap_or(s);
    let cleaned: String = s
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect::<String>()
        .to_ascii_lowercase();
    if cleaned.is_empty() {
        Err("Укажите имя канала Twitch".into())
    } else {
        Ok(cleaned)
    }
}

/// Имя папки live-сессии: channel_display бывает ЛЮБОЙ (канал twitch, имя
/// файла, сырая URL). URL содержит `:/?&=` — `create_dir_all` на Windows
/// падает os error 123 (13.11.26: юзер вбил YouTube-ссылку, папка сессии не
/// создалась). Оставляем буквы/цифры/`-_.`, прочее → `_`, повторные `_`
/// схлопываем, длина ≤ 48, хвостовые точки/пробелы срезаем (Windows-квирк),
/// пусто → «session».
fn session_slug(input: &str) -> String {
    let mapped: String = input
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let mut out = String::with_capacity(mapped.len());
    let mut prev_underscore = false;
    for c in mapped.chars() {
        let u = c == '_';
        if !(u && prev_underscore) {
            out.push(c);
        }
        prev_underscore = u;
    }
    let mut out: String = out.chars().take(48).collect();
    while out.ends_with('.') || out.ends_with(' ') {
        out.pop();
    }
    if out.is_empty() {
        "session".into()
    } else {
        out
    }
}

#[tauri::command]
pub async fn live_start(
    app: tauri::AppHandle,
    channel: String,
    delay_s: Option<f64>,
    quality: Option<String>,
    proxy: Option<String>,
    oauth_token: Option<String>,
    // Шаг 5 PRP: источник (twitch|url|file), ссылка/файл, голос дубляжа.
    source_kind: Option<String>,
    url: Option<String>,
    file_path: Option<String>,
    voice_wav: Option<String>,
    dub_enabled: Option<bool>,
    // Режим сессии (13.11.26): "watch" — только плеер (медиа-сервер + прокси
    // /media /audio, ноль движков: ни llama-server, ни CrispASR); "dub" —
    // полный комбайн (сабы EN/RU + перевод + озвучка). Дефолт "dub" —
    // селфтесты и старые вызовы работают без правок.
    mode: Option<String>,
) -> Result<serde_json::Value, String> {
    let source_kind = source_kind.unwrap_or_else(|| "twitch".into());
    if !matches!(source_kind.as_str(), "twitch" | "url" | "file") {
        return Err(format!(
            "Неизвестный источник live: {source_kind} (twitch|url|file)"
        ));
    }
    let mode = mode.unwrap_or_else(|| "dub".into());
    if !matches!(mode.as_str(), "watch" | "dub") {
        return Err(format!("Неизвестный режим live: {mode} (watch|dub)"));
    }
    let watch = mode == "watch";
    let delay_s = delay_s.unwrap_or(DEFAULT_DELAY_SECS).clamp(10.0, 60.0);
    let quality = quality.unwrap_or_else(|| "source".into());
    let voice = voice_wav.unwrap_or_default().trim().to_string();
    // Э1.2/Э1.4: причина отказа дубляжа — чистая функция (тестируется
    // бинарником test-live-playlist). Строится ТОЛЬКО здесь (SSOT): раньше
    // фронт склеивал `dub && voice!=""` в один bool, и при пустом голосе
    // бэкенд писал «выключен переключателем» — ложь.
    let dub_reason = dub_reason_for(watch, dub_enabled, &voice);
    let dub = !watch && dub_reason.is_none();
    if let Some(reason) = &dub_reason {
        log::warn!("Live: дубляж не запущен: {reason}");
    } else if dub {
        log::info!("Live: дубляж включён (голос {voice})");
    }

    if session_slot().lock().unwrap().is_some() {
        return Err("Live-сессия уже запущена — сначала нажмите Стоп".into());
    }
    // Э0.6: взаимоисключение с офлайн-пайплайном. Оба используют llama-server
    // и CosyVoice3 в одной VRAM; параллельный запуск = OOM либо тихая подмена
    // модели перевода (движок один, его перезапускает второй владелец).
    if crate::pipeline_busy() {
        return Err(
            "Идёт обработка файла (офлайн-пайплайн). Дождитесь окончания или отмените её: \
             движки (LLM/TTS) не могут работать в двух пайплайнах одновременно (VRAM)"
                .into(),
        );
    }

    let mut client = hls::build_client(proxy.as_deref())?;
    // Заголовки yt-dlp для медиа-прокси (`/media`, `/audio`): у googlevideo
    // Range-запрос идёт с теми же заголовками, что и resolve.
    let mut media_headers: Vec<(String, String)> = Vec::new();

    // Резолв media-плейлиста по источнику (шаг 5): twitch — GQL/usher,
    // url — yt-dlp -J (live/VOD известны до fetch), file — плейлиста нет.
    let mut media_url = String::new();
    let mut variant = String::new();
    let mut oauth: Option<String> = None;
    let mut file: Option<PathBuf> = None;
    // YouTube-VOD (12.11.26): прямой медиа-URL вместо HLS-плейлиста.
    let mut vod: Option<ytdlp::UrlInfo> = None;
    // Э3: ключ слоёного кэша. Стримы (twitch/живой YouTube) не кэшируются —
    // у них нет «готового ролика», который можно досмотреть завтра.
    let mut cache_key: Option<String> = None;
    let mut cache_title = String::new();
    // Э3: исходная ссылка VOD — нужна `set_source`/фоновой докачке кэша.
    // Параметр `url` выше съедается в первой ветке match, поэтому фиксируем
    // значение ДО этого.
    let mut source_url = String::new();
    // Э3: ролик целиком в кэше (source + STT + MT) — играем локальный файл и
    // НЕ запускаем ни yt-dlp, ни движки STT/MT. Это и есть «0 запусков
    // yt-dlp, старт < 1 с» из ревью. TTS остаётся: он озвучивает уже
    // переведённый текст (слой MT), движок ему нужен свой.
    let mut cache_playback = false;
    // Длительность источника, если её уже знает резолвер (yt-dlp VOD). Для
    // локального файла и кэш-воспроизведения берётся из ffprobe ниже.
    let mut known_duration = 0.0f64;
    let channel_display = match source_kind.as_str() {
        "twitch" => {
            let ch = sanitize_channel(&channel)?;
            oauth = oauth_token
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty());
            let r = hls::resolve_with_quality(&client, &ch, &quality, oauth.as_deref()).await?;
            media_url = r.media_url;
            variant = r.variant;
            ch
        }
        "url" => {
            let u = url
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .ok_or("Укажите ссылку на поток/видео")?;
            source_url = u.clone();
            // Э3: ДО yt-dlp проверяем, не лежит ли ролик целиком в кэше.
            // Канонизация ссылки — локальная (yt:<id>), сеть не нужна; это и
            // есть «0 запусков yt-dlp» при повторном открытии. Если слои
            // полные — играем source.mp4 из кэша без STT/MT (см. engines ниже).
            let key = cache::resolve_key(&u);
            // Параметры слоёв — ОДИН резолв на всю сессию (SSOT, ТЗ 0.3):
            // проверка кэша и `start_session` обязаны смотреть те же имена.
            let lp = layer_params();
            if cache::is_playable_from_cache(&key, &lp.stt_model, &lp.mt_model, &lp.prompt) {
                cache_key = Some(key.clone());
                cache_playback = true;
                cache_title = cache::meta(&key).map(|m| m.title).unwrap_or_default();
                // Плеер: /media раздаёт локальный файл. Приоритет — source.mp4
                // в кэше; фолбэк — исходник юзера (file-режим, source.mp4 нет).
                let src = if cache::media_file(&key).is_file() {
                    cache::media_file(&key)
                } else {
                    cache::meta(&key)
                        .map(|m| PathBuf::from(m.source_path))
                        .filter(|p| p.is_file())
                        .unwrap_or_else(|| cache::media_file(&key))
                };
                file = Some(src);
                log::info!(
                    "Cache: ролик целиком в кэше — старт без yt-dlp/STT/MT (ключ {key})"
                );
                if cache_title.trim().is_empty() { u.clone() } else { cache_title.clone() }
            } else {
                let info = ytdlp::resolve_url_info(&app, &u, proxy.as_deref()).await?;
                // Заголовки yt-dlp (если есть) — во все запросы этой сессии:
                // fetch манифеста и сегментов идут тем же клиентом.
                if !info.headers.is_empty() {
                    client = hls::build_client_with(proxy.as_deref(), &info.headers)?;
                    media_headers = info.headers.clone();
                }
                if info.is_live {
                    let direct = info
                        .hls_url
                        .clone()
                        .ok_or("Живой стрим вернулся без HLS-манифеста")?;
                    let head = hls::fetch_text(&client, "url-resolve", &direct).await?;
                    if head.contains("#EXT-X-STREAM-INF") {
                        // Master-плейлист: yt-dlp вернул список качеств — выбрать
                        // вариант; URL может быть относительным (Url::join).
                        let variants = playlist::parse_master(&head);
                        let v = playlist::pick_variant(&variants, &quality)
                            .ok_or("В master-плейлисте нет подходящего варианта")?;
                        media_url = url_resolve(&direct, &v.url);
                        variant = v.name.clone();
                    } else {
                        media_url = direct;
                    }
                } else {
                    // VOD: fetch_text на прямом mp4 тянул бы гигабайты в память —
                    // не делаем. Аудио пойдёт в ffmpeg-читалку, видео/звук —
                    // через reverse-proxy (см. VOD-ветку ниже).
                    // Э3: ключ кэша — локальная канонизация URL, НЕ по ответу
                    // yt-dlp: повторное открытие должно находить кэш до запуска
                    // yt-dlp (иначе «кэш» экономит только STT, но не сеть).
                cache_key = Some(key);
                cache_title = info.title.clone();
                known_duration = info.duration_s;
                vod = Some(info);
                }
                u
            }
        }
        _ => {
            let p = file_path
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .ok_or("Укажите файл")?;
            let pb = PathBuf::from(&p);
            if !pb.is_file() {
                return Err(format!("Файл не найден: {p}"));
            }
            let key = cache::file_key(&pb);
            // Э3: файл уже смотрели и все слои полные — STT/MT не нужны,
            // фразы заливаются из кэша (перемотка/сабы доступны сразу).
            let lp = layer_params();
            if cache::is_playable_from_cache(&key, &lp.stt_model, &lp.mt_model, &lp.prompt) {
                cache_playback = true;
                log::info!("Cache: файл целиком в кэше — старт без STT/MT (ключ {key})");
            }
            cache_key = Some(key);
            cache_title = pb
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| p.clone());
            file = Some(pb.clone());
            pb.file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or(p)
        }
    };

    // Резервирование слота до асинхронного старта сервера: вторая попытка
    // live_start не проскочит, а при ошибке ниже — самоочистка.
    let live_root = crate::paths::temp_dir().join("live");
    let _ = std::fs::create_dir_all(&live_root);
    clean_old_sessions(&live_root);

    let dir = live_root.join(format!(
        "{}_{}",
        chrono::Utc::now().format("%Y%m%d_%H%M%S%3f"),
        session_slug(&channel_display)
    ));
    std::fs::create_dir_all(&dir).map_err(|e| format!("Не создать папку сессии: {e}"))?;

    let cancel = Arc::new(AtomicBool::new(false));
    // Флаг прогрева: отдельный от `cancel` (Стоп). На Done политика прогрева
    // взводит его — движки гаснут, а плеер/сервер/экспорт живут дальше.
    let warm_cancel = Arc::new(AtomicBool::new(false));
    // Э2.3: позиция плеера сбрасывается — прошлая сессия не «тормозит» новую.
    player_time_slot().store(u64::MAX, Ordering::SeqCst);
    // Авто-клон: новая сессия — новый накопитель аудио. Иначе референс
    // строился бы из голоса ПРЕДЫДУЩЕГО ролика (и клон был бы чужим).
    audio::reset_ref_tap();
    let play_mode = match source_kind.as_str() {
        // Э3: кэш-воспроизведение VOD — та же прогрессивная шкала ролика
        // (плеер на /media из source.mp4), но без конвейера.
        _ if cache_playback => PlayMode::Vod,
        "file" => PlayMode::File,
        "url" if vod.is_some() => PlayMode::Vod,
        _ => PlayMode::LiveStream,
    };
    // Медиа-прокси — СВОЙ клиент: дедлайн 120 с на Range-тело, а не 15 с как
    // у манифестов (см. `hls::build_media_client`).
    let media_http = hls::build_media_client(proxy.as_deref(), &media_headers)?;
    let reserved = {
        let mut slot = session_slot().lock().unwrap();
        if slot.is_some() {
            let _ = std::fs::remove_dir_all(&dir);
            return Err("Live-сессия уже запущена — сначала нажмите Стоп".into());
        }
        let shared = Arc::new(server::ServerShared {
            playlist: tokio::sync::RwLock::new(String::new()),
            dir: dir.clone(),
            ready: tokio::sync::Notify::new(),
            local_file: tokio::sync::RwLock::new(file.clone()),
            remote: tokio::sync::RwLock::new(None),
            http: media_http.clone(),
        });
        let st = status_slot();
        *st.lock().unwrap() = LiveStatus {
            running: true,
            state: "starting".into(),
            port: 0,
            channel: channel_display.clone(),
            variant: variant.clone(),
            delay_s,
            source_kind: source_kind.clone(),
            mode: mode.clone(),
            play_mode: play_mode.as_str().into(),
            // Стрим играет сразу (у него нет «головы» ролика); VOD/файл ждут
            // пребуфер — фронт не запускает play() до этого флага (Э2.2).
            // Watch-режим — ноль движков, ждать нечего: играем сразу.
            // Э3: кэш-воспроизведение — все фразы уже в памяти, ждать нечего.
            prebuffer_ready: watch || cache_playback || !play_mode.is_progressive(),
            dub_enabled: dub,
            dub_reason: dub_reason.clone().unwrap_or_default(),
            muted: std::env::var("DEEDUB_LIVE_MUTE").as_deref() == Ok("1"),
            cache_key: cache_key.clone().unwrap_or_default(),
            mt_state: if cache_playback { "cached".into() } else { "off".into() },
            stt_state: if cache_playback { "cached".into() } else { "off".into() },
            ..LiveStatus::default()
        };
        *slot = Some(Session {
            cancel: cancel.clone(),
            warm_cancel: warm_cancel.clone(),
            dir: dir.clone(),
            tasks: Vec::new(),
            engine: None,
            tts_tx: None,
            warm_threads: Vec::new(),
        });
        shared
    };

    let port = match server::spawn(reserved.clone(), cancel.clone()).await {
        Ok(p) => p,
        Err(e) => {
            cleanup_aborted(&cancel, &dir);
            return Err(e);
        }
    };
    // Э3: открыть сессию кэша для VOD/файла. Слои читаются СРАЗУ (без движков):
    // при повторном открытии ролика фразы уже в памяти, и STT/MT не нужны для
    // головы. `pin` защищает ролик от LRU-чистки, пока он смотрится.
    if let Some(key) = &cache_key {
        let cfg = crate::config::load();
        let lp = layer_params();
        cache::start_session(
            key,
            &cache_title,
            &lp.stt_model,
            &lp.mt_model,
            &lp.prompt,
            &lp.tts_model,
            &cache::voice_hash(&voice),
        );
        cache::pin(Some(key));
        cache::touch(key, &cache_title);
        // Длительность ролика (Р4): без неё UI не может показать проценты, а
        // экспорт без длины с фронта ломается. VOD — из yt-dlp; файл и
        // кэш-воспроизведение — ffprobe по локальному медиа (один раз).
        let mut dur = known_duration;
        if dur <= 0.0 {
            let media = file.clone().unwrap_or_else(|| cache::media_file(key));
            if media.is_file() {
                dur = probe_duration_secs(cfg.ffmpeg_path.as_deref().unwrap_or(""), &media);
            }
        }
        if dur > 0.0 {
            cache::set_duration(key, dur);
            log::info!("Cache: длительность ролика {dur:.1} с");
        } else {
            log::warn!("Cache: длительность ролика неизвестна — проценты прогрева будут от горизонта STT");
        }
        // Источник для кнопки «Сохранить на диск»: VOD — ссылка (докачаем в
        // кэш при экспорте), файл — путь юзера (копировать гигабайты незачем).
        cache::set_source(
            key,
            &source_url,
            file.as_ref().map(|p| p.to_string_lossy().to_string()).unwrap_or_default().as_str(),
        );
        let n = cache::cached_phrases().len();
        log::info!("Cache: ключ {key} — закэшированных фраз {n}");
        // LRU-чистка сразу: место освобождаем ДО того, как начнём писать.
        let rep = cache::evict_to_limit(cfg.cache_max_gb);
        if !rep.removed.is_empty() {
            log::info!(
                "Cache: LRU освободил {:.1} МБ ({} ролик(ов))",
                rep.freed_bytes as f64 / 1048576.0,
                rep.removed.len()
            );
        }
    }
    // STT продолжается с горизонта кэша (04.12.26): при повторном открытии
    // ролика начало уже распознано, и подавать аудио с нуля нельзя — каждый
    // перезаход писал дубли фраз с дрейфом времени (524 фразы на ролик 2546 с),
    // MT/TTS пересчитывали их заново, «озвучено» росло при стоящем прогрессе.
    // Горизонт ограничен длительностью: битые данные не должны уводить seek
    // за конец ролика.
    let stt_resume = if cache_key.is_some() && !watch && !cache_playback {
        let h = cache::stt_horizon().max(0.0);
        let dur = cache_key.as_deref().map(cache::duration_of).unwrap_or(0.0);
        if dur > 1.0 { h.min(dur) } else { h }
    } else {
        0.0
    };
    if stt_resume > 0.0 {
        log::info!("Cache: STT продолжается с {stt_resume:.1} с (начало уже распознано)");
    }
    // Э2.2: страховка пребуфера — VOD/файл не должны ждать «головную фразу»
    // вечно, если её нет (музыка/тишина/упавший движок).
    if play_mode.is_progressive() && !watch {
        spawn_prebuffer_timeout(cancel.clone());
    }
    // Порт в статус НЕ ставится до готовности манифеста: опросер фронта на
    // смонтированной вкладке цепляет плеер по running+port (Live.tsx), и
    // ранний порт давал гонку — hls.js получал ещё пустой манифест →
    // fatal manifestParsingError («no EXTM3U delimiter»), без восстановления.

    // Шаг 3 (PRP): переводчик на сессию — сабы ядро, заводится всегда; шаг 4:
    // TTS-воркер только с голосом (dub). Канал закрывается дропом Session.
    // Watch-режим: ноль движков — ни MT-очереди, ни TTS-воркера.
    //
    // vod|file (спец, ТЗ 1.4/2.4): MT и TTS читают работу ИЗ КЭША (SttLayer \
    // MtLayer и MT-слой соответственно) — это единственный производитель,
    // фронт ничего не триггерит. LiveStream остаётся на mpsc + live_synth.
    let progressive = play_mode.is_progressive();
    let (mt_tx, tts_tx, warm_threads) = if watch {
        (None, None, Vec::new())
    } else if progressive {
        if !cache_playback {
            mt::start_cache(app.clone(), cancel.clone(), warm_cancel.clone());
        }
        // Дубляж: TTS — ФОНОВЫЙ ПРОГРЕВ из кэша, не очередь фронта (ТЗ 2.4).
        // Фронт для vod|file ничего не триггерит: он только читает
        // `live_cache_phrases` и играет готовые WAV. `warm_cancel` гасит
        // движок на Done, `cancel` — на Стопе.
        let mut threads: Vec<std::thread::JoinHandle<()>> = Vec::new();
        if dub {
            threads.push(tts::start_bulk(
                app.clone(),
                cancel.clone(),
                warm_cancel.clone(),
                dir.clone(),
                voice.clone(),
                file.clone(),
            ));
        }
        // Политика прогрева крутится ВСЕГДА для progressive (и без дубляжа):
        // именно она решает, когда всё готово и пора гасить STT/LLM. Без неё
        // «Done» не наступает вовсе, и холостой сервер живёт до Стопа.
        let stop_stt: Arc<dyn Fn() + Send + Sync> = Arc::new(|| {
            if let Some(s) = session_slot().lock().unwrap().as_mut() {
                if s.engine.take().is_some() {
                    log::info!("Live-warm: STT-движок остановлен (VRAM освобождена)");
                }
            }
            // Статус обязан честно сказать «движка нет»: иначе UI до самого
            // Стопа показывал `stt=ready`, и «гашу движки» в логе расходилось
            // с тем, что видит юзер.
            crate::live::status_slot().lock().unwrap().stt_state = "off".into();
        });
        let warm_thread = {
            // Поток-контроллер не join-ится в teardown (он сам выходит по
            // `cancel` не позже секунды); JoinHandle храним для единообразия.
            let cancel_w = cancel.clone();
            let warm_cancel_w = warm_cancel.clone();
            Some(warm::start(cancel_w, warm_cancel_w, dub, stop_stt))
        };
        if let Some(h) = warm_thread {
            threads.push(h);
        }
        (None, None, threads)
    } else {
        let mt_tx = mt::start(app.clone(), cancel.clone());
        // LiveStream: синтез по требованию фронта — единственно верная модель:
        // у стрима нет «будущего», которое можно догреть заранее.
        let tts_tx = if dub {
            Some(tts::start_on_demand(
                app.clone(),
                cancel.clone(),
                dir.clone(),
                voice.clone(),
                delay_s,
                false,
                file.clone(),
            ))
        } else {
            None
        };
        (Some(mt_tx), tts_tx, Vec::new())
    };
    {
        let mut slot = session_slot().lock().unwrap();
        if let Some(s) = slot.as_mut() {
            s.tts_tx = tts_tx;
            s.warm_threads = warm_threads;
        }
    }

    // Шаг 2 (PRP): STT-движок поднимается в фоне — не блокирует старт плеера;
    // аудио-конвейер получает сегменты от даунлоадера и пишет фразы в
    // live-subs, финалы уходят мостом в очередь MT (шаг 3).
    // Watch-режим (13.11.26): ни STT-движка, ни аудио-конвейера — подача
    // аудио в STT не нужна, stt_state остаётся "off", CrispASR не стартует.
    let (audio_pipe, engine_handle) = if watch || cache_playback {
        // Э3: кэш-воспроизведение — сабы/перевод уже в памяти, STT-движок и
        // аудио-конвейер не нужны вовсе. stt_state="cached" для статуса.
        if cache_playback {
            status_slot().lock().unwrap().stt_state = "cached".into();
        }
        (None, None)
    } else {
        let engine_port = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let audio_pipe =
            audio::AudioPipeline::start(app.clone(), engine_port.clone(), mt_tx, cancel.clone());
        {
            let st = status_slot();
            st.lock().unwrap().stt_state = "loading".into();
        }
        let status_for_engine = status_slot();
        let engine_handle = tauri::async_runtime::spawn_blocking(move || {
            match engine::SttEngine::spawn() {
                Ok(eng) => {
                    engine_port.store(eng.ws_port as u64, std::sync::atomic::Ordering::SeqCst);
                    status_for_engine.lock().unwrap().stt_state = "ready".into();
                    // Движок хранится в Session: teardown погасит его через Drop.
                    // Если сессия уже остановлена (слот пуст) — eng просто
                    // дропнется здесь, VRAM освободится.
                    if let Some(s) = session_slot().lock().unwrap().as_mut() {
                        s.engine = Some(eng);
                    }
                }
                Err(e) => {
                    status_for_engine.lock().unwrap().stt_state = format!("failed: {e}");
                    log::error!("{e}");
                }
            }
        });
        (Some(audio_pipe), Some(engine_handle))
    };

    if let Some(info) = vod {
        // YouTube-VOD (12.11.26): как файловый режим, но медиа удалённое —
        // ffmpeg тянет звук с бэкпрешером (30–100× реалтайм), видео/ориг.
        // звук плееру отдают reverse-proxy /media и /audio.
        let video = info.video_url.clone().ok_or("yt-dlp не вернул видео-поток")?;
        let audio_sep = match info.audio_url.as_ref() {
            Some(a) => *a != video,
            None => false,
        };
        *reserved.remote.write().await = Some(server::RemoteMedia {
            video_url: video,
            audio_url: if audio_sep { info.audio_url.clone() } else { None },
            headers: info.headers.clone(),
        });
        // Аудио-конвейер (STT/MT/TTS) — только в dub-режиме; в watch прокси
        // /media /audio уже настроены выше, ориг. звук идёт плееру.
        if let Some(pipe) = &audio_pipe {
            let audio_src = info
                .audio_url
                .clone()
                .unwrap_or_else(|| info.video_url.clone().unwrap_or_default());
            pipe.open_url(audio_src, info.headers.clone(), proxy.clone(), stt_resume)
                .await;
        }
        // Э3: source.mp4 докачивается в кэш ФОНОМ на полной скорости, пока
        // ролик смотрится (ревью: «фоновая докачка во время просмотра»).
        // Только когда ключ кэша есть (любой VOD) и файла ещё нет.
        if let Some(key) = &cache_key {
            if !cache::media_file(key).is_file() {
                let app_bg = app.clone();
                let key_bg = key.clone();
                let url_bg = source_url.clone();
                let cancel_bg = cancel.clone();
                // Прокси сессии — тот же, через который резолвили URL и который
                // отдаёт плееру /media и /audio. Без него докачка шла напрямую,
                // а YouTube API с этой сети отдаёт RST 10054 (лог 22:15:38).
                let proxy_bg = proxy.clone();
                let handle = tauri::async_runtime::spawn(async move {
                    if let Err(e) = download_source_to_cache_bg(
                        &app_bg, &key_bg, &url_bg, &cancel_bg, proxy_bg,
                    )
                    .await
                    {
                        log::warn!("Cache: фоновая докачка source не удалась: {e}");
                    }
                });
                push_session_task(Some(handle));
            }
        }
        {
            let slot = status_slot();
            let mut st = slot.lock().unwrap();
            st.port = port;
            st.state = "playing".into();
            st.player_kind = "file".into();
            st.remote_audio = audio_sep;
        }
        log::info!(
            "Live: VOD {} — плеер /media{} (режим: {mode})",
            channel_display,
            if audio_sep { " + /audio (ориг. звук)" } else { "" }
        );
        // Э0.4: спавн-блок STT-движка ОБЯЗАН попасть в Session до return:
        // иначе быстрый Stop не абортит загрузку модели (движок доехал бы
        // в фоне и остался в VRAM), а teardown не увидел бы задачу вовсе.
        push_session_task(engine_handle);
        return Ok(serde_json::json!({
            "port": port,
            "channel": channel_display,
            "variant": "",
            "mode": mode,
        }));
    }

    if let Some(fpath) = &file {
        // Файл (шаг 5 PRP): манифеста нет — порт и «playing» сразу; плеер
        // фронтенда идёт на /media, аудио-конвейер тянет файл с бэкпрешером
        // (30–100× реалтайм → STT/MT естественным образом отстают на минуты,
        // что и есть «буфер» файлового режима). В watch-режиме конвейер не
        // заводится: файл отдаёт /media-прокси из shared.local_file.
        if let Some(pipe) = &audio_pipe {
            pipe.open_file(fpath.clone(), stt_resume).await;
        }
        {
            let slot = status_slot();
            let mut st = slot.lock().unwrap();
            st.port = port;
            st.state = "playing".into();
            st.player_kind = "file".into();
        }
        log::info!(
            "Live: файл {} — плеер http://127.0.0.1:{port}/media (режим: {mode})",
            fpath.display()
        );
        push_session_task(engine_handle);
        return Ok(serde_json::json!({
            "port": port,
            "channel": channel_display,
            "variant": "",
            "mode": mode,
        }));
    }

    let ctx = LoopCtx {
        app: app.clone(),
        client,
        media_url,
        channel: channel_display.clone(),
        quality: quality.clone(),
        oauth: oauth.clone(),
        delay_s,
        cancel: cancel.clone(),
        status: status_slot(),
        shared: reserved.clone(),
        dir: dir.clone(),
        audio: audio_pipe,
        source_kind: source_kind.clone(),
    };
    let handle = tauri::async_runtime::spawn(downloader_loop(ctx));

    {
        let mut slot = session_slot().lock().unwrap();
        if let Some(s) = slot.as_mut() {
            s.tasks.push(handle);
        }
    }
    push_session_task(engine_handle);

    // Ждём первый собранный плейлист: плеер, получив пустой манифест, падает
    // с manifestParsingError и не восстанавливается. На таймауте — teardown.
    if tokio::time::timeout(Duration::from_secs(30), reserved.ready.notified())
        .await
        .is_err()
    {
        teardown_session();
        return Err(
            "Поток не поднялся за 30 с — проверьте сеть; домены и причины ошибок в логе \
             (gql.twitch.tv, usher.ttvnw.net, video-weaver.*.hls.ttvnw.net)"
                .into(),
        );
    }

    // Порт в статус — только ПОСЛЕ готовности манифеста: опросер фронта
    // цепляет плеер по running+port, ранний порт давал гонку (hls.js получал
    // ещё пустой манифест → fatal manifestParsingError, без восстановления).
    status_slot().lock().unwrap().port = port;

    log::info!(
        "Live: стартовал {source_kind} «{channel_display}» (вариант {variant}), режим {mode}, задержка {delay_s} с, плейлист http://127.0.0.1:{port}/live.m3u8"
    );
    Ok(serde_json::json!({ "port": port, "channel": channel_display, "variant": variant, "mode": mode }))
}

/// Синтез фразы дубляжа (шаг 4 PRP): триггерит ФРОНТ, когда playhead дошёл до/// t0−LEAD (правило №7 — очередь дубляжа на фронте). Готовый WAV прилетит
/// событием `live-dub {id, t0, dur, url}`.
#[tauri::command]
pub fn live_synth(id: u64, t0: f64, t1: f64, ru: String) -> Result<(), String> {
    let tx = {
        let slot = session_slot().lock().unwrap();
        let s = slot.as_ref().ok_or("Live-сессия не запущена")?;
        s.tts_tx
            .as_ref()
            .ok_or("Озвучка выключена — выберите голос-референс WAV на вкладке Live")?
            .clone()
    };
    tx.send(tts::TtsJob { id, t0, t1, ru })
        .map_err(|e| format!("Очередь озвучки недоступна ({e})"))
}

/// Относительный URI сегмента/MAP → абсолютный URL (master-варианты yt-dlp и
/// часть CDN ссылаются относительно плейлиста). Абсолютный вход — как есть.
pub fn url_resolve(base: &str, uri: &str) -> String {
    if uri.contains("://") {
        return uri.to_string();
    }
    match reqwest::Url::parse(base) {
        Ok(b) => b
            .join(uri)
            .map(|u| u.to_string())
            .unwrap_or_else(|_| uri.to_string()),
        Err(_) => uri.to_string(),
    }
}

/// Есть ли живая Live-сессия (для взаимоисключения с офлайн-пайплайном:
/// оба используют одни движки в VRAM — desktop §6.5).
pub fn is_running() -> bool {
    session_slot().lock().unwrap().is_some()
}

/// Причина, по которой дубляж НЕ будет запущен (`None` — запускается).
///
/// Э1.2 SSOT: это единственное место, где решается и объясняется отказ.
/// - `watch` — осознанный режим только-просмотр, не ошибка → None;
/// - переключатель выключен → прямая причина;
/// - голос ПУСТОЙ — не отказ: референс строится из самого ролика
///   (`live/tts.rs::auto_clone_reference`), как в офлайн-пайплайне;
/// - файл голоса не найден (путь протух: localStorage пережил удаление
///   файла) → причина с путём, иначе юзер видит «ВЫКЛ» без объяснения.
pub fn dub_reason_for(watch: bool, dub_enabled: Option<bool>, voice: &str) -> Option<String> {
    if watch {
        return None;
    }
    if dub_enabled == Some(false) {
        return Some("дубляж выключен переключателем".into());
    }
    // Пустой голос — штатный путь авто-клона, а не ошибка. Раньше здесь стоял
    // отказ «голос не выбран», и без ручного WAV озвучки не было ВООБЩЕ:
    // Live был единственным местом, где голос приходилось выбирать руками,
    // хотя офлайн-пайплайн клонирует голос спикера из самого видео.
    if !voice.trim().is_empty() && !std::path::Path::new(voice).is_file() {
        return Some(format!("файл голоса не найден: {voice}"));
    }
    None
}

#[tauri::command]
pub async fn live_stop() -> Result<(), String> {    teardown_session();
    let status = status_slot();
    let mut st = status.lock().unwrap();
    *st = LiveStatus { running: false, state: "stopped".into(), ..LiveStatus::default() };
    Ok(())
}

/// Гасит сессию: отмена, аборт задач, удаление папки (с ретраями на Windows-лок).
///
/// Порядок критичен (Э0.4): сначала выставляется cancel (его слушают
/// аудио-конвейер, TTS-воркер, loopback-сервер), затем дропаются движок и
/// очередь TTS (Drop SttEngine убивает процесс, Drop Sender закрывает воркер —
/// он успевает вызвать tts.stop() и освободить VRAM), и только ПОСЛЕ этого
/// удаляется папка сессии: раньше remove_dir_all гонялся с живыми писателями
/// (TTS дописывал WAV, сервер читал файлы) и на Windows падал os error 32.
fn teardown_session() {
    let taken = { session_slot().lock().unwrap().take() };
    // Э3: досбросить накопленные слои кэша и снять пин (ролик больше не
    // смотрится — LRU снова вправе его вытеснить).
    cache::finish_session();
    cache::pin(None);
    // Авто-клон: буфер аудио сессии (до 12 с f32) больше не нужен.
    audio::clear_ref_tap();
    if let Some(mut s) = taken {
        s.cancel.store(true, Ordering::SeqCst);
        // Флаг прогрева тоже: bulk-воркеры выходят на ближайшей итерации и
        // гасят свои движки. Без этого Стоп на середине прогрева оставлял
        // CosyVoice3 в VRAM до следующего запуска.
        s.warm_cancel.store(true, Ordering::SeqCst);
        // Закрываем очередь озвучки и гасим движки ДО удаления папки.
        s.tts_tx = None;
        s.engine = None;
        // Задачи абортим после drop движков: спавн-блок движка мог ещё
        // держать session_slot — слот уже пуст, он просто дропнет eng.
        for t in &s.tasks {
            t.abort();
        }
        // Потоки прогрева (MT/TTS/warm) ждём до 5 с: каждый из них на выходе
        // зовёт stop() своего движка, и удалять папку сессии раньше нельзя —
        // TTS ещё может дописывать WAV (Windows: os error 32).
        let deadline = Instant::now() + Duration::from_secs(5);
        for t in s.warm_threads.drain(..) {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                log::warn!("Live: потоки прогрева не уложились в 5 с — не ждём дальше");
                break;
            }
            // JoinHandle::join блокирующий; «таймаут» здесь — бюджет на весь
            // набор: каждый следующий поток получает остаток. Потоки выходят
            // по флагам за ≤1 с, кроме синтеза в процессе (~2 с).
            let _ = t.join();
        }
        // TTS-воркер видит cancel и выходит с tts.stop() — даём ему долю
        // секунды, иначе remove_dir_all снова встретит открытый WAV.
        std::thread::sleep(Duration::from_millis(150));
        // Файл мог быть захвачен убитой записью — 3 попытки с паузой.
        for i in 0..3 {
            match std::fs::remove_dir_all(&s.dir) {
                Ok(_) => break,
                Err(e) if i < 2 => {
                    log::warn!("Live: папка {} ещё занята ({e}), повтор", s.dir.display());
                    std::thread::sleep(Duration::from_millis(300));
                }
                Err(e) => log::warn!(
                    "Live: не удалить папку {} — подчистит следующий запуск: {e}",
                    s.dir.display()
                ),
            }
        }
        log::info!("Live: сессия остановлена");
    }
}

#[tauri::command]
pub fn live_status() -> LiveStatus {
    let mut st = status_slot().lock().unwrap().clone();
    // Э3/Р8: поля кэша — O(1) из памяти сессии и TTL-кэша размера. Раньше
    // каждый poll (1 с, вкладка смонтирована всегда) делал рекурсивный обход
    // четырёх слоёв, клон+сортировку всех фраз и повторный проход по диску —
    // на 20 ГБ кэша это заметная работа вхолостую.
    let key = st.cache_key.clone();
    if !key.is_empty() {
        let cfg = crate::config::load();
        let p = cache::progress();
        st.cache_max_gb = cfg.cache_max_gb;
        st.cache_size_bytes = cache::key_size_cached(&key, Duration::from_secs(5));
        // «Источник есть»: VOD — source.mp4 в кэше, file — файл юзера по
        // `source_path` (гигабайты в кэш не копируются, и раньше file-ролик
        // никогда не становился `cache_complete`, кнопка «Сохранить» врала).
        st.cache_source = cache::media_file(&key).is_file()
            || cache::meta(&key)
                .map(|m| !m.source_path.trim().is_empty() && std::path::Path::new(&m.source_path).is_file())
                .unwrap_or(false);
        st.cache_phrases = p.mt_count as u32;
        st.cache_dub_count = p.dub_count as u32;
        // Две шкалы (ТЗ 2.4): «переведено» и «озвучено» — горизонты слоёв,
        // а не длина ролика в `cache_translated_until` (там был смысл
        // «докуда есть перевод»); имя оставлено для совместимости фронта.
        st.translated_until = p.mt_until;
        st.voiced_until = p.dub_until;
        st.cache_translated_until = p.mt_until;
        st.video_duration = cache::duration_of(&key);
        // «Полный» для кнопки «Сохранить» — по слоям текущих параметров, а не
        // по флагу KeyMeta: флаг не привязан к моделям и врал после их смены.
        st.cache_complete = p.mt_complete
            && (!st.dub_enabled || p.dub_complete)
            && st.cache_source;
        if st.warm_state.is_empty() {
            st.warm_state = warm::current_mode().as_str().to_string();
        }
    }
    st
}

/// Э3: закэшированные фразы для фронта. Фронт заливает их в таймлайн при
/// повторном открытии ролика — сабы/озвучка видны сразу, ещё до STT/MT.
#[tauri::command]
pub fn live_cache_phrases() -> serde_json::Value {
    let phrases = cache::cached_phrases();
    serde_json::json!({
        "phrases": phrases,
        "dub": cache::dub_manifest(),
    })
}

/// Э3: «Сохранить на диск». Собирает готовый файл в выбранную папку:
/// source + SRT + микс дубляжа с даком оригинала (`-c:v copy`, секунды).
///
/// Источник: кэшированный source.mp4; для file-режима — сам файл юзера
/// (копировать гигабайты в кэш незачем); для VOD без source — ошибка с
/// понятным действием (сначала докачать source в кэш).
#[tauri::command]
pub async fn live_save_to_disk(
    app: tauri::AppHandle,
    dest_dir: String,
    duration_s: Option<f64>,
    proxy: Option<String>,
) -> Result<cache::SaveReport, String> {
    let key = {
        let st = status_slot();
        let s = st.lock().unwrap();
        s.cache_key.clone()
    };
    if key.is_empty() {
        return Err("Кэш не активен: сохранить можно только VOD или файл".into());
    }
    let meta = cache::meta(&key).ok_or("Нет метаданных кэша для этого ролика")?;

    // Источник: кэш → локальный файл юзера → докачка VOD в кэш.
    let mut source = cache::media_file(&key);
    if !source.is_file() {
        if !meta.source_path.trim().is_empty() && std::path::Path::new(&meta.source_path).is_file() {
            source = PathBuf::from(&meta.source_path);
        } else if !meta.url.trim().is_empty() {
            log::info!("Cache: source.mp4 нет — качаю в кэш по ссылке {}", meta.url);
            download_source_to_cache(&app, &key, &meta.url, proxy).await?;
        } else {
            return Err("Нет источника для экспорта (кэш пуст, ссылка неизвестна)".into());
        }
    }

    let dur = duration_s.filter(|d| *d > 0.0).unwrap_or_else(|| cache::duration_of(&key));
    if dur <= 0.0 {
        return Err("Длительность ролика неизвестна — дождитесь, пока STT обработает начало".into());
    }
    let cfg = crate::config::load();
    let fmt = cfg.output_format.to_lowercase();
    // Мукс — блокирующий ffmpeg: уводим в spawn_blocking, UI не должен мерзнуть.
    let dest = PathBuf::from(dest_dir);
    let src = source.clone();
    let ff = cfg.ffmpeg_path.clone();
    let mix = cfg.mix_volume;
    let dub_vol = cfg.dub_volume;
    tauri::async_runtime::spawn_blocking(move || {
        cache::export_to(&key, &dest, &src, dur, &fmt, mix, dub_vol, &ff)
    })
    .await
    .map_err(|e| format!("экспорт прерван: {e}"))?
}

/// Докачать `source.mp4` в кэш (Э3). Используется код плагина — второй
/// реализации скачивания в проекте нет (словарь и прокси/куки — SSOT плагина).
async fn download_source_to_cache(
    app: &tauri::AppHandle,
    key: &str,
    url: &str,
    proxy: Option<String>,
) -> Result<(), String> {
    download_source_to_cache_inner(app, key, url, proxy).await?;
    cache::set_source_cached(key);
    Ok(())
}

/// Фоновая докачка во время просмотра: та же загрузка, но с проверкой отмены
/// сессии после завершения (Stop Live не должен «дописывать» кэш). Плагин не
/// умеет отменять по нашему флагу — при Stop вызов просто не отмечает слой.
async fn download_source_to_cache_bg(
    app: &tauri::AppHandle,
    key: &str,
    url: &str,
    cancel: &Arc<AtomicBool>,
    proxy: Option<String>,
) -> Result<(), String> {
    if url.trim().is_empty() {
        return Err("ссылка источника неизвестна".into());
    }
    download_source_to_cache_inner(app, key, url, proxy).await?;
    if cancel.load(Ordering::SeqCst) {
        log::info!("Cache: сессия остановлена — source докачан, но слой не отмечен");
        return Ok(());
    }
    if cache::set_source_cached(key) {
        log::info!("Cache: source.mp4 докачан — ролик готов (complete)");
    } else {
        log::info!("Cache: source.mp4 докачан — ждём полный перевод для complete");
    }
    Ok(())
}

async fn download_source_to_cache_inner(
    app: &tauri::AppHandle,
    key: &str,
    url: &str,
    session_proxy: Option<String>,
) -> Result<(), String> {
    let target = cache::media_file(key);
    let dir = target
        .parent()
        .ok_or("Cache: у media-файла нет родительской папки")?
        .to_path_buf();
    std::fs::create_dir_all(&dir).map_err(|e| format!("cache media dir: {e}"))?;
    let cfg = plugin_ytdlp_wrapper::engine::load_config(app);
    // Прокси: сессионный (поле «Прокси» на вкладке Live) приоритетнее — через
    // него уже прошли резолв URL и медиа-клиенты, и YouTube API доступен именно
    // через него. Конфиг плагина — фолбэк (прокси задан в его панели движка).
    let proxy = session_proxy
        .filter(|p| !p.trim().is_empty())
        .or_else(|| cfg.proxy.clone().filter(|p| !p.trim().is_empty()));
    match proxy.as_deref() {
        Some(p) => log::info!("Cache: докачка source через прокси {p}"),
        None => log::info!("Cache: докачка source напрямую (прокси не задан)"),
    }
    let cookies = cfg.cookies_file.clone().filter(|p| std::path::Path::new(p).is_file());
    let auth = if cookies.is_some() {
        "browser".to_string()
    } else {
        cfg.auth_mode.clone().unwrap_or_else(|| "none".into())
    };
    // Движок yt-dlp — только из папки плагина (без PATH). Если его там нет,
    // ensure_engine ставит его штатным установщиком плагина (GitHub → папка
    // плагина): у юзера всё работает без системных зависимостей.
    let app_engine = app.clone();
    tauri::async_runtime::spawn_blocking(move || ytdlp::ensure_engine(&app_engine))
        .await
        .map_err(|e| format!("yt-dlp: поток установки движка: {e}"))??;
    let ytdlp_dir = ytdlp::engine_dir(app);
    let out_dir = dir.to_string_lossy().replace('\\', "/");
    // yt-dlp сам выбирает имя по title; после скачивания переименовываем в
    // канонический source.mp4 (кэш адресуется ключом, а не именем файла).
    plugin_ytdlp_wrapper::engine::downloader::start_download(
        app.clone(),
        ytdlp_dir,
        url.to_string(),
        "mp4".to_string(),
        "max".to_string(),
        out_dir,
        auth,
        None,
        cookies,
        proxy,
    )
    .await?;
    let rd = std::fs::read_dir(&dir).map_err(|e| format!("cache media: {e}"))?;
    let mut found: Option<PathBuf> = None;
    for e in rd.flatten() {
        let p = e.path();
        if p.is_file()
            && matches!(
                p.extension().and_then(|x| x.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
                Some("mp4") | Some("mkv") | Some("webm")
            )
        {
            found = Some(p);
        }
    }
    let found = found.ok_or("yt-dlp не оставил медиафайл в папке кэша")?;
    if found != target {
        std::fs::rename(&found, &target).map_err(|e| format!("переименовать в source.mp4: {e}"))?;
    }
    log::info!("Cache: source.mp4 скачан ({})", target.display());
    Ok(())
}

/// Длительность медиа через ffprobe (с). 0.0 — не удалось (тогда проценты
/// считаются от горизонта STT). Один вызов на сессию: ffprobe читает только
/// заголовки, сеть не нужна.
fn probe_duration_secs(ffmpeg_path: &str, media: &std::path::Path) -> f64 {
    // ffprobe лежит рядом с ffmpeg (тулкит плагина ставит их парой).
    let local = std::path::Path::new(ffmpeg_path)
        .with_file_name(if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" });
    let exe = if local.is_file() {
        local
    } else {
        std::path::PathBuf::from(if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" })
    };
    match plugin_ffmpeg_wrapper::engine::probe_json(&exe, media) {
        Ok(v) => v
            .get("format")
            .and_then(|f| f.get("duration"))
            .and_then(|d| d.as_str())
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|d| d.is_finite() && *d > 0.0)
            .unwrap_or(0.0),
        Err(e) => {
            log::warn!("Live: ffprobe не дал длительность {}: {e}", media.display());
            0.0
        }
    }
}

fn cleanup_aborted(cancel: &Arc<AtomicBool>, dir: &PathBuf) {
    cancel.store(true, Ordering::SeqCst);
    if let Err(e) = std::fs::remove_dir_all(dir) {
        log::warn!("Live: не удалить папку {} при откате: {e}", dir.display());
    }
}

/// Э0.4: положить задачу (движок STT) в Session, если сессия ещё жива.
/// Если сессию уже остановили — задача просто дропается: spawn-блок сам
/// увидит пустой слот и не удержит движок.
fn push_session_task(handle: Option<tauri::async_runtime::JoinHandle<()>>) {
    if let Some(h) = handle {
        if let Some(s) = session_slot().lock().unwrap().as_mut() {
            s.tasks.push(h);
        }
    }
}

fn clean_old_sessions(live_root: &std::path::Path) {
    if let Ok(rd) = std::fs::read_dir(live_root) {
        for e in rd.flatten() {
            if e.path().is_dir() {
                if let Err(err) = std::fs::remove_dir_all(e.path()) {
                    log::warn!("Live: не подчистить старую сессию {}: {err}", e.path().display());
                }
            }
        }
    }
}

/// Всё, что нужно циклу даунлоадера (двигается by value в async move).
struct LoopCtx {
    app: tauri::AppHandle,
    client: reqwest::Client,
    media_url: String,
    channel: String,
    quality: String,
    oauth: Option<String>,
    delay_s: f64,
    cancel: Arc<AtomicBool>,
    status: Arc<Mutex<LiveStatus>>,
    shared: Arc<server::ServerShared>,
    dir: PathBuf,
    /// Шаг 2: аудио-конвейер (ffmpeg-pipe → кольцо → crispasr → live-subs).
    /// None в watch-режиме (13.11.26): сегменты качаются только для плеера,
    /// аудио в STT не подаётся.
    audio: Option<audio::AudioPipeline>,
    /// Шаг 5: источник (twitch|url) — GQL-перерезолв только для twitch.
    source_kind: String,
}

/// Даунлоадер: опрос weaver-плейлиста, докачка новых сегментов, скользящее
/// окно W = D + 20 с, инкремент MEDIA-SEQUENCE, отложенное удаление файлов.
/// Сетевые ошибки — через net_log (домен+причина), падение poll'ов → degraded,
/// тишина 30 с → offline, протухший usher-токен → перерезолв.
async fn downloader_loop(mut ctx: LoopCtx) {
    let window_secs = ctx.delay_s + BACK_MARGIN_SECS;
    let mut seen: HashSet<String> = HashSet::new();
    let mut window: VecDeque<ServedSeg> = VecDeque::new();
    let mut served_seq: u64 = 0;
    let mut media_sequence: u64 = 0;
    let mut target_dur: f64 = 2.0;
    let mut force_disc_next = false;
    let mut consecutive_fails: u32 = 0;
    let mut degraded_announced = false;
    let mut offline_announced = false;
    let mut last_new_at = Instant::now();
    let mut live_edge_pdt = String::new();
    let mut segments_failed: u64 = 0;
    let mut pending_delete: Vec<(String, Instant)> = Vec::new();
    // fMP4/CMAF: активный init (EXT-X-MAP) и его локальный файл. Смена MAP —
    // новый init-файл + разрыв перед следующим сегментом.
    let mut cur_map_uri: Option<String> = None;
    let mut cur_map_file: Option<String> = None;
    let mut cur_map_bytes: Option<Arc<Vec<u8>>> = None;
    let mut init_seq: u64 = 0;
    // Шаг 2: открыт ли аудио-блок (init подаётся в пайп первым — без него
    // fMP4-проба не распознает moov, и блок умрёт на первом сегменте).
    let mut audio_block_open = false;
    // PDT-инференс: последний явный PDT + сумма длительностей сегментов после
    // него. Явный PDT → ресинк; без него якорь достраивается (после рекламы
    // первый контентный сегмент может не иметь явного PDT — прогон 02:55).
    let mut last_pdt: Option<f64> = None;
    let mut pdt_acc = 0.0f64;

    while !ctx.cancel.load(Ordering::SeqCst) {
        let text = match hls::fetch_text(&ctx.client, "weaver-media", &ctx.media_url).await {
            Ok(t) => {
                consecutive_fails = 0;
                degraded_announced = false;
                t
            }
            Err(e) => {
                consecutive_fails += 1;
                ctx.status.lock().unwrap().last_error = e.clone();
                if consecutive_fails == DEGRADED_AFTER_FAILS && !degraded_announced {
                    degraded_announced = true;
                    ctx.status.lock().unwrap().state = "degraded".into();
                    emit_live_error(
                        &ctx.app,
                        &format!("Связь с Twitch прерывается ({consecutive_fails} ошибок опроса подряд): {e}"),
                    );
                }
                if consecutive_fails >= RERESOLVE_AFTER_FAILS
                    && consecutive_fails % RERESOLVE_AFTER_FAILS == 0
                    && ctx.source_kind == "twitch"
                {
                    // usher-токен живёт часами, но не вечно: перерезолв раз в
                    // ~минуту. Только twitch (url-источники рестартом сессии).
                    match hls::resolve_with_quality(
                        &ctx.client,
                        &ctx.channel,
                        &ctx.quality,
                        ctx.oauth.as_deref(),
                    )
                    .await
                    {
                        Ok(r) => {
                            log::info!("Live: поток перерезолвлен после {consecutive_fails} ошибок");
                            ctx.media_url = r.media_url;
                            consecutive_fails = 0;
                        }
                        Err(_) => log::warn!("Live: перерезолв не удался (попытка через минуту)"),
                    }
                }
                tokio::time::sleep(Duration::from_secs(2)).await;
                continue;
            }
        };

        let (td, segs) = playlist::parse_media(&text);
        if td > 0.0 {
            target_dur = td;
        }
        let mut new_segs = Vec::new();
        for s in segs {
            if !seen.contains(&s.uri) {
                new_segs.push(s);
            }
        }
        if !new_segs.is_empty() {
            last_new_at = Instant::now();
            offline_announced = false;
        }

        for s in new_segs {
            // Init для fMP4/CMAF: у сегмента свой EXT-X-MAP (или первый сегмент).
            // (Some(uri), prev) покрывает и prev=None (первый MAP) — отдельная
            // рука (Some(_), None) была недостижима.
            let need_init = match (&s.map_uri, &cur_map_uri) {
                (Some(uri), prev) => prev.as_deref() != Some(uri.as_str()),
                (None, None) => false,
                (None, Some(_)) => true,
            };
            let mut seg_map_file: Option<String> = None;
            if need_init {
                match &s.map_uri {
                    Some(uri) => {
                        let fname = format!("init_{init_seq:06}.m4s");
                        let uri_abs = url_resolve(&ctx.media_url, uri);
                        match hls::fetch_bytes(&ctx.client, "cdn-init", &uri_abs).await {
                            Ok(bytes) => {
                                if let Err(e) =
                                    tokio::fs::write(ctx.dir.join(&fname), &bytes).await
                                {
                                    log::error!("Live: не записать init {fname}: {e}");
                                    continue; // сегменты без init бесполезны
                                }
                                log::info!(
                                    "Live: fMP4 init скачан ({fname}, {} КБ)",
                                    bytes.len() / 1024
                                );
                                init_seq += 1;
                                cur_map_uri = Some(uri.clone());
                                cur_map_file = Some(fname.clone());
                                cur_map_bytes = Some(Arc::new(bytes));
                                seg_map_file = Some(fname);
                                force_disc_next = true;
                            }
                            Err(e) => {
                                // Init не скачался: эти сегменты в окно не берём;
                                // НЕ помечаем seen — ретрай на следующем опросе.
                                segments_failed += 1;
                                ctx.status.lock().unwrap().last_error = e;
                                continue;
                            }
                        }
                    }
                    None => {
                        // Плейлист перестал объявлять MAP (TS-режим?) — просто
                        // разрыв, плеер перейдёт на TS-демуксер.
                        cur_map_uri = None;
                        cur_map_file = None;
                        cur_map_bytes = None;
                        seg_map_file = None;
                        force_disc_next = true;
                    }
                }
            }

            let bytes = match hls::fetch_bytes(&ctx.client, "cdn-segment", &url_resolve(&ctx.media_url, &s.uri)).await {
                Ok(bytes) => bytes,
                Err(e) => {
                    // Дыра в окне — следующий сегмент начинаем с разрыва,
                    // иначе декодер плеера рвётся на пропавшем куске.
                    seen.insert(s.uri.clone());
                    force_disc_next = true;
                    segments_failed += 1;
                    ctx.status.lock().unwrap().last_error = e;
                    continue;
                }
            };
            // Расширение по сниффу: MPEG-TS начинается с 0x47, fMP4 —
            // с ftyp/styp (ISO-BMFF). hls.js/ffmpeg сниффят контент,
            // но корректное расширение упрощает дебаг ffprobe'ом.
            let ext = if bytes.first() == Some(&0x47) { "ts" } else { "m4s" };
            let fname = format!("seg_{served_seq:06}.{ext}");
            if let Err(e) = tokio::fs::write(ctx.dir.join(&fname), &bytes).await {
                log::error!("Live: не записать сегмент {fname}: {e}");
                seen.insert(s.uri.clone());
                continue;
            }
            seen.insert(s.uri.clone());
            let disc = s.discontinuity || force_disc_next;
            force_disc_next = false;

            // PDT-инференс: тег EXT-X-PROGRAM-DATE-TIME стоит не на каждом
            // сегменте — якорь блока достраивается: явный PDT → ресинк, иначе
            // последний явный + сумма длительностей прошедших сегментов.
            // (Заметено на прогоне 02:55: второй блок открылся с pdt0=None.)
            let anchor: Option<f64> =
                if let Some(p) = s.pdt.as_deref().and_then(audio::pdt_to_epoch_secs) {
                    last_pdt = Some(p);
                    pdt_acc = s.duration;
                    Some(p)
                } else if let Some(p) = last_pdt {
                    let a = p + pdt_acc;
                    pdt_acc += s.duration;
                    Some(a)
                } else {
                    None
                };

            // Шаг 2: аудио-конвейер (dub-режим; в watch его нет — сегменты
            // качаются только для плеера). Разрыв/реклама/дыра закрывают блок,
            // следующий не-рекламный сегмент открывает новый — с init впереди
            // (без moov проба ffmpeg не распознает fMP4, блок умрёт).
            if let Some(audio) = &ctx.audio {
                if disc || s.is_ad {
                    audio_block_open = false;
                    audio.restart().await;
                }
                if !s.is_ad {
                    if !audio_block_open {
                        // Якорь блока = PDT (явный или достроенный) первого МЕДИА-
                        // сегмента; у init PDT нет, init пишется следом (порядок в
                        // пайпе обязателен: без moov проба ffmpeg не распознает fMP4).
                        audio.open_block(anchor).await;
                        if let Some(init) = &cur_map_bytes {
                            audio.feed(Arc::clone(init), None).await;
                        }
                        audio_block_open = true;
                    }
                    audio.feed(Arc::new(bytes), anchor).await;
                }
            }

            window.push_back(ServedSeg {
                seq: served_seq,
                file: fname,
                duration: s.duration,
                discontinuity: disc,
                is_ad: s.is_ad,
                map_file: seg_map_file,
                // PDT якоря блока: явный или достроенный (см. выше) — уходит
                // в плейлист тегом EXT-X-PROGRAM-DATE-TIME для playingDate.
                pdt: anchor,
            });
            served_seq += 1;
            if let Some(p) = &s.pdt {
                live_edge_pdt = p.clone();
            }
            if s.is_ad {
                log::info!("Live: рекламный сегмент скачан (в STT/MT/TTS не пойдёт)");
            }
        }

        // Обрезка окна: держим новейшие сегменты суммарно ≥ window_secs.
        let mut acc = 0.0f64;
        let mut keep_start = window.len();
        for (i, s) in window.iter().enumerate().rev() {
            acc += s.duration;
            keep_start = i;
            if acc >= window_secs {
                break;
            }
        }
        let drop = keep_start;
        for _ in 0..drop {
            let s = window.pop_front().expect("окно не пусто, пока drop > 0");
            media_sequence += 1;
            pending_delete.push((s.file, Instant::now() + Duration::from_secs(DELETE_LAG_SECS)));
        }
        let now = Instant::now();
        let expired: Vec<String> = pending_delete
            .iter()
            .filter(|(_, dl)| now >= *dl)
            .map(|(f, _)| f.clone())
            .collect();
        pending_delete.retain(|(_, dl)| now < *dl);
        for f in expired {
            if let Err(e) = tokio::fs::remove_file(ctx.dir.join(&f)).await {
                log::warn!("Live: не удалить сегмент {f}: {e}");
            }
        }

        let win_secs: f64 = window.iter().map(|s| s.duration).sum();
        let flat: Vec<ServedSeg> = window.iter().cloned().collect();
        let m3u8 = playlist::build_media_m3u8(
            &flat,
            media_sequence,
            target_dur.ceil().max(1.0) as u64,
        );
        *ctx.shared.playlist.write().await = m3u8;
        // Разрешаем живой_start: манифест готов (notify_one копит один
        // разрешающий билет — повторные вызовы его не ломают).
        ctx.shared.ready.notify_one();

        let offline = last_new_at.elapsed() > Duration::from_secs(OFFLINE_AFTER_SECS);
        {
            let mut st = ctx.status.lock().unwrap();
            st.segments_downloaded = served_seq;
            st.segments_failed = segments_failed;
            st.served_window_secs = win_secs;
            st.target_duration = target_dur;
            st.live_edge_pdt = live_edge_pdt.clone();
            st.state = if offline {
                "offline".into()
            } else {
                "playing".into()
            };
        }
        if offline && !offline_announced {
            offline_announced = true;
            emit_live_error(
                &ctx.app,
                "Новые сегменты не приходят 30 с — трансляция, вероятно, завершилась",
            );
        }

        let sleep = (target_dur / 2.0).clamp(0.8, 3.0);
        tokio::time::sleep(Duration::from_secs_f64(sleep)).await;
    }
    log::info!("Live: цикл даунлоадера завершён");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_channel_forms() {
        assert_eq!(sanitize_channel("Papich").unwrap(), "papich");
        assert_eq!(sanitize_channel("  https://twitch.tv/Chan_1?x ").unwrap(), "chan_1");
        assert_eq!(sanitize_channel("www.twitch.tv/some_name/").unwrap(), "some_name");
        assert!(sanitize_channel("!!!").is_err());
        assert!(sanitize_channel("").is_err());
    }

    #[test]
    fn session_slug_makes_valid_windows_name() {
        // YouTube-ссылка (реальный кейс 13.11.26): `:/?&=` недопустимы в имени
        // папки Windows — os error 123.
        let slug = session_slug("https://www.youtube.com/watch?v=q1v4IuOoWiI");
        assert!(!slug.contains([':', '/', '?', '&', '=']));
        assert!(slug.len() <= 48);
        assert!(!slug.is_empty());
        // Схема схлопнулась, вопрос-параметры заменены.
        assert!(slug.starts_with("https_"));
        // Имя файла и канал не искажаются.
        assert_eq!(session_slug("test_TTS_dubbing.mp4"), "test_TTS_dubbing.mp4");
        assert_eq!(session_slug("bogur"), "bogur");
        // Хвостовые точки запрещены Windows; пусто → дефолт.
        assert_eq!(session_slug("name..."), "name");
        assert_eq!(session_slug("///"), "session");
        assert_eq!(session_slug(""), "session");
    }
}
