//! Озвучка live-режима (шаг 4 PRP): RU-фразы → WAV через CosyVoice3.
//!
//! Один движок на live-сессию (cosyvoice3-tts-rl). Голос — клон-референс WAV:
//! если юзер выбрал файл на вкладке, берём его, иначе референс строится из
//! САМОГО ролика (первые секунды аудиопотока сессии) — ровно как в офлайн-
//! пайплайне (`tts::pick_ref_segment`), где ручной WAV никогда не требовался.
//! Один запуск движка = один голос (tts/mod.rs PASS 1). Движок поднимается в
//! фоне; синтез блокирует ~1–2 с на фразу — очередь mpsc.
//!
//! Кто триггерит синтез: ФРОНТ (правило №7 PRP — очередь дубляжа на фронте).
//! Когда playhead подходит к фразе (t0 − LEAD), фронт зовёт команду
//! `live_synth`; готовый WAV отдаётся событием `live-dub {id, t0, dur, url}`,
//! фронт ставит его в свою очередь воспроизведения с skip-правилом и даком.
//! Файлы `tts_<id>.wav` лежат в папке сессии и раздаются loopback-сервером
//! (/tts/<name>); удаляются через delay+30 с (гонка с воспроизведением).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use tauri::{Emitter, Manager};

/// Публичный счётчик синтезированных реплик (для env-селфтеста).
pub static DUB_N: AtomicU64 = AtomicU64::new(0);

/// Минимум аудио для авто-клона: короче секунды тембровый эмбеддинг
/// неустойчив (тот же порог, что `comm::MIN_CLONE_REF_SEC` в офлайне).
const AUTO_REF_MIN_SECS: f64 = crate::comm::MIN_CLONE_REF_SEC;
/// Сколько ждать живого аудиопотока, прежде чем взять голову файла с диска.
const AUTO_REF_WAIT_SECS: u64 = 20;
/// Длина окна референса: как `pick_ref_segment` в офлайне (3–10 с).
const AUTO_REF_SECS: f64 = 7.0;

/// Запрос на синтез (от команды live_synth).
pub struct TtsJob {
    pub id: u64,
    pub t0: f64,
    pub t1: f64,
    pub ru: String,
}

/// Запуск TTS-воркера ON-DEMAND (LiveStream и vod|file по требованию фронта).
/// `voice_wav` пуст → озвучка выключена (tts_state="off", канал жив).
/// `delay_s` — задержка показа: файлы живут delay+30 c, потом удаляются.
/// `progressive` — режим VOD/файла: таймлайн НЕ вытесняется, WAV не удаляются
/// по таймеру (иначе seek назад = тишина).
pub fn start_on_demand(
    app: tauri::AppHandle,
    cancel: Arc<AtomicBool>,
    session_dir: PathBuf,
    voice_wav: String,
    delay_s: f64,
    progressive: bool,
    source_media: Option<PathBuf>,
) -> mpsc::Sender<TtsJob> {
    // Без ограничения ёмкости: очередь дренажится в самом воркере (устаревшие
    // фразы файлового режима выбрасываются), лимит здесь только мешал бы.
    let (tx, rx) = mpsc::channel::<TtsJob>();
    let _ = std::thread::Builder::new().name("live-tts".into()).spawn(move || {
        worker_on_demand(app, cancel, rx, session_dir, voice_wav, delay_s, progressive, source_media);
    });
    tx
}

/// Запуск ФОНОВОГО ПРОГРЕВА озвучки (vod|file, спец ТЗ 2.4): очередь берётся
/// из кэша (MT-слой без WAV), правило приоритета — окно вокруг playhead, затем
/// бэкфилл с начала. WAV пишется СРАЗУ в dub-слой (`p_<t0ms>.wav`), манифест
/// флашится пачкой; фронт ничего не триггерит — он только читает кэш.
/// Выходит по `warm_cancel` (Done) или `cancel` (Стоп), гася движок.
pub fn start_bulk(
    app: tauri::AppHandle,
    cancel: Arc<AtomicBool>,
    warm_cancel: Arc<AtomicBool>,
    session_dir: PathBuf,
    voice_wav: String,
    source_media: Option<PathBuf>,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("live-tts-bulk".into())
        .spawn(move || {
            worker_bulk(app, cancel, warm_cancel, session_dir, voice_wav, source_media);
        })
        .expect("spawn live-tts-bulk")
}

/// Общая подготовка воркера: голос (ручной WAV или авто-клон) + движок.
/// `None` — голос недоступен или отмена: воркер обязан выйти.
fn prepare_engine(
    app: &tauri::AppHandle,
    cancel: &Arc<AtomicBool>,
    session_dir: &Path,
    voice_wav: String,
    source_media: Option<&Path>,
) -> Option<String> {
    let set_state = |s: &str| crate::live::status_slot().lock().unwrap().tts_state = s.into();
    let voice_wav = if voice_wav.trim().is_empty() {
        set_state("loading");
        match auto_clone_reference(cancel, session_dir, source_media) {
            Some(path) => path,
            None => {
                let msg = if cancel.load(Ordering::SeqCst) {
                    "отменено".to_string()
                } else {
                    format!(
                        "авто-клон: не набралось {AUTO_REF_MIN_SECS:.0} с речи в начале ролика — \
                         выберите WAV-референс на вкладке Live"
                    )
                };
                log::warn!("Live-TTS: голос недоступен ({msg}) — озвучка выключена, сабы работают");
                set_state("off");
                return None;
            }
        }
    } else {
        set_state("loading");
        voice_wav
    };
    if let Err(e) = ensure_engine(app, &voice_wav) {
        log::error!("Live-TTS: движок не поднялся: {e}");
        set_state(&format!("failed: {e}"));
        return None;
    }
    if cancel.load(Ordering::SeqCst) {
        // Движок УЖЕ поднят — гасим его, иначе CosyVoice3 остаётся в VRAM.
        stop_engine(app);
        return None;
    }
    set_state("ready");
    log::info!("Live-TTS: движок готов (голос {voice_wav})");
    Some(voice_wav)
}

/// Синтез одной фразы в WAV-байты. `None` — ошибка/отмена.
fn synth(app: &tauri::AppHandle, text: &str) -> Option<Vec<u8>> {
    let state = app.state::<plugin_speech_gen_engine::PluginState>();
    let speak_fut = state.tts.speak(text, "", "", "", 1.0, true, "ru", "en", None);
    match crate::block_on(speak_fut) {
        Ok((bytes, _timing)) => Some(bytes),
        Err(e) => {
            log::warn!("Live-TTS: синтез '{text}' не удался: {e}");
            None
        }
    }
}

fn worker_on_demand(
    app: tauri::AppHandle,
    cancel: Arc<AtomicBool>,
    rx: mpsc::Receiver<TtsJob>,
    session_dir: PathBuf,
    voice_wav: String,
    delay_s: f64,
    progressive: bool,
    source_media: Option<PathBuf>,
) {
    let Some(_voice) = prepare_engine(&app, &cancel, &session_dir, voice_wav, source_media.as_deref())
    else {
        // Канал жив до teardown: live_synth отвечает ошибкой, фронт подскажет.
        while !cancel.load(Ordering::SeqCst) {
            match rx.recv_timeout(Duration::from_millis(500)) {
                Ok(_) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
        }
        return;
    };
    let set_state = |s: &str| crate::live::status_slot().lock().unwrap().tts_state = s.into();
    let _ = set_state;

    let mut pending_delete: Vec<(String, Instant)> = Vec::new();
    let lifetime = Duration::from_secs((delay_s + 30.0).max(30.0) as u64);

    loop {
        // Удаление озвученных файлов (не блокирует очередь). Только для
        // LiveStream — у VOD/файла seek назад обязан находить готовый WAV.
        if !progressive {
            let now = Instant::now();
            let expired: Vec<String> = pending_delete
                .iter()
                .filter(|(_, dl)| now >= *dl)
                .map(|(f, _)| f.clone())
                .collect();
            pending_delete.retain(|(_, dl)| now < *dl);
            for f in expired {
                if let Err(e) = std::fs::remove_file(session_dir.join(&f)) {
                    log::warn!("Live-TTS: не удалить {f}: {e}");
                }
            }
        }

        let job = match rx.recv_timeout(Duration::from_millis(300)) {
            Ok(j) => j,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if cancel.load(Ordering::SeqCst) {
                    // Единственная точка выхода из главного цикла —
                    // здесь и гасим движок (VRAM), см. desktop §6.5.
                    stop_engine(&app);
                    return;
                }
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                stop_engine(&app);
                return;
            }
        };
        if cancel.load(Ordering::SeqCst) {
            stop_engine(&app);
            return;
        }

        // Дренаж устаревших задач: ТОЛЬКО LiveStream. Стрим идёт в 1×, и если
        // конвейер отстал, фраза физически уже ушла из эфира. У VOD/файла
        // шкала — сам ролик: фраза с t0=5 с никуда не делась.
        let mut job = job;
        if !progressive {
            loop {
                match rx.try_recv() {
                    Ok(next) => {
                        log::info!("Live-TTS: пропуск устаревшей фразы [{:.2}] (дренаж)", job.t0);
                        emit_dub_empty(&app, &job);
                        job = next;
                    }
                    Err(_) => break,
                }
            }
        }

        // Цифры → слова (CosyVoice3 цифры не читает; промпт-правило уже было,
        // конвертер ловит хвост — PRP шаг 4).
        let text = super::digits::digits_to_words(&job.ru);
        let t_start = Instant::now();
        let Some(wav) = synth(&app, &text) else { continue };
        let dt = t_start.elapsed().as_secs_f64();
        let dur = crate::tts::wav_sr_and_duration_bytes(&wav)
            .map(|(_, d)| d)
            .unwrap_or(0.0);

        let fname = format!("tts_{}.wav", job.id);
        if let Err(e) = std::fs::write(session_dir.join(&fname), &wav) {
            log::error!("Live-TTS: не записать {fname}: {e}");
            continue;
        }
        DUB_N.fetch_add(1, Ordering::SeqCst);
        if !progressive {
            pending_delete.push((fname.clone(), Instant::now() + lifetime));
        }
        log::info!(
            "Live-TTS: [{:.2}] '{}…' → {} ({:.1} с аудио, {:.1} с синтез)",
            job.t0,
            text.chars().take(40).collect::<String>(),
            fname,
            dur,
            dt
        );

        // URL файла на loopback-сервере: порт берём из статуса.
        let port = crate::live::status_slot().lock().unwrap().port;
        if port == 0 {
            log::warn!("Live-TTS: порт сервера ещё 0 — событие live-dub не отправлено");
            continue;
        }
        if let Err(e) = app.emit(
            "live-dub",
            serde_json::json!({
                "id": job.id,
                "t0": job.t0,
                "t1": job.t1,
                "t0_ms": (job.t0 * 1000.0).round() as i64,
                "dur": dur,
                "url": format!("http://127.0.0.1:{port}/tts/{fname}"),
            }),
        ) {
            log::warn!("Live-TTS: не отправить live-dub: {e}");
        }
        // Э2.2: головная фраза озвучена → пребуфер дубляжа готов.
        crate::live::prebuffer_tts_done(job.t0);
        // Э3: озвучка копируется в dub-слой кэша.
        crate::live::cache::record_dub(job.t0, job.t1, dur, &session_dir.join(&fname));
    }
}

/// Фоновый прогрев озвучки: очередь из кэша, окно приоритета, WAV сразу в
/// dub-слой. Движок гасится на `warm_cancel`/`cancel`.
fn worker_bulk(
    app: tauri::AppHandle,
    cancel: Arc<AtomicBool>,
    warm_cancel: Arc<AtomicBool>,
    session_dir: PathBuf,
    voice_wav: String,
    source_media: Option<PathBuf>,
) {
    // Дубляж уже полный — движок НЕ поднимаем вовсе. Проверка ДО
    // `prepare_engine`: иначе повторное открытие прогретого ролика грузило бы
    // CosyVoice3 в VRAM только чтобы сразу погасить (ТЗ: «не держать сервер
    // вхолостую»). Слой читается с диска при `start_session`.
    if crate::live::cache::dub_complete() {
        log::info!("Live-TTS: дубляж в кэше полный — движок не нужен");
        crate::live::status_slot().lock().unwrap().tts_state = "cached".into();
        return;
    }
    // `session_dir` — папка сессии (не "."): авто-клон пишет туда временный
    // `live_ref_16k.wav`, и писать его в корень репо запрещено (core §1.2).
    //
    // Повторы: голос может не собраться с первой попытки (гонка с аудиопотоком,
    // медленный старт прокси). Раньше первый провал убивал воркер на весь
    // ролик — 42-мин VOD оставался без озвучки вообще (инцидент 04.12.26).
    // 4 попытки × 10 с: конвейер за это время гарантированно подаёт голову.
    let mut voice: Option<String> = None;
    for attempt in 1..=4u32 {
        voice = prepare_engine(
            &app,
            &cancel,
            &session_dir,
            voice_wav.clone(),
            source_media.as_deref(),
        );
        if voice.is_some() {
            break;
        }
        if cancel.load(Ordering::SeqCst) || warm_cancel.load(Ordering::SeqCst) {
            return;
        }
        if attempt < 4 {
            log::info!(
                "Live-TTS: голос/движок не готов — повтор через 10 с (попытка {attempt}/4)"
            );
            let until = Instant::now() + Duration::from_secs(10);
            while Instant::now() < until {
                if cancel.load(Ordering::SeqCst) || warm_cancel.load(Ordering::SeqCst) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    }
    let Some(_voice) = voice else {
        return;
    };
    let Some(dub_dir) = crate::live::cache::current_dub_dir() else {
        stop_engine(&app);
        return;
    };
    if let Err(e) = std::fs::create_dir_all(&dub_dir) {
        log::error!("Live-TTS: не создать dub-слой {}: {e}", dub_dir.display());
        stop_engine(&app);
        return;
    }

    let mut idle = 0u32;
    loop {
        if cancel.load(Ordering::SeqCst) || warm_cancel.load(Ordering::SeqCst) {
            log::info!("Live-TTS: прогрев остановлен — движок гасится");
            stop_engine(&app);
            return;
        }
        let playhead = crate::live::player_position_secs();
        let next = crate::live::cache::next_dub_job(
            playhead,
            crate::live::SAFETY_BEHIND_SECS,
            crate::live::SAFETY_AHEAD_SECS,
            // Политика прогрева: в `Catchup` бэкфилл запрещён — TTS не должен
            // отнимать GPU у STT/MT, пока перевод не обогнал playhead.
            super::warm::backfill_allowed(),
        );
        let Some((t0, t1, ru)) = next else {
            // Работы нет: либо всё озвучено, либо MT ещё не нагнал. Ждём
            // коротко и проверяем, не пора ли фиксировать слой.
            if crate::live::cache::try_mark_dub_complete() {
                log::info!("Live-TTS: слой дубляжа зафиксирован полным — движок гасится");
                stop_engine(&app);
                return;
            }
            idle += 1;
            if idle % 20 == 0 {
                // Раз в 10 с — честная строка, чтобы «тишина» в логе не
                // выглядела как зависание.
                let p = crate::live::cache::progress();
                log::info!(
                    "Live-TTS: очередь пуста (MT {:.1} с, озвучено {:.1} с, mt_complete={})",
                    p.mt_until,
                    p.dub_until,
                    p.mt_complete
                );
            }
            std::thread::sleep(Duration::from_millis(500));
            continue;
        };
        idle = 0;

        let text = super::digits::digits_to_words(&ru);
        let t_start = Instant::now();
        let Some(wav) = synth(&app, &text) else {
            // Не смогли — помечаем «пустой» записью нельзя (это навсегда
            // заблокирует фразу); просто идём дальше, следующий проход добьёт.
            std::thread::sleep(Duration::from_millis(200));
            continue;
        };
        let dt = t_start.elapsed().as_secs_f64();
        let dur = crate::tts::wav_sr_and_duration_bytes(&wav)
            .map(|(_, d)| d)
            .unwrap_or(0.0);
        let fname = format!("p_{:08}.wav", (t0 * 1000.0).round() as u64);
        let path = dub_dir.join(&fname);
        if let Err(e) = std::fs::write(&path, &wav) {
            log::error!("Live-TTS: не записать {}: {e}", path.display());
            continue;
        }
        DUB_N.fetch_add(1, Ordering::SeqCst);
        if !crate::live::cache::record_dub_in_place(t0, t1, dur) {
            log::warn!("Live-TTS: WAV {fname} записан, но сессия кэша уже закрыта");
        }
        // Фронт должен узнать о готовой фразе СРАЗУ, не дожидаясь поллинга
        // манифеста: иначе озвучка приходила бы с задержкой в секунды.
        // URL — `/dub/`, а не `/tts/`: файл `p_<ms>.wav` лежит в dub-слое, и
        // `tts_handler` такие имена отвергает (404) — озвучка молчала бы.
        let port = crate::live::status_slot().lock().unwrap().port;
        if port > 0 {
            if let Err(e) = app.emit(
                "live-dub",
                serde_json::json!({
                    "t0": t0,
                    "t1": t1,
                    "t0_ms": (t0 * 1000.0).round() as i64,
                    "dur": dur,
                    "url": format!("http://127.0.0.1:{port}/dub/{fname}"),
                }),
            ) {
                log::warn!("Live-TTS(bulk): не отправить live-dub: {e}");
            }
        }
        log::info!(
            "Live-TTS(bulk): [{:.2}..{:.2}] '{}…' → {fname} ({:.1} с аудио, {:.1} с синтез)",
            t0,
            t1,
            text.chars().take(40).collect::<String>(),
            dur,
            dt
        );
        crate::live::prebuffer_tts_done(t0);
    }
}

/// Отдача задачи без озвучки (дренаж): пустой url → фронт помечает failed.
fn emit_dub_empty(app: &tauri::AppHandle, job: &TtsJob) {
    let port = crate::live::status_slot().lock().unwrap().port;
    if port == 0 {
        return;
    }
    let _ = app.emit(
        "live-dub",
        serde_json::json!({
            "id": job.id,
            "t0": job.t0,
            "t1": job.t1,
            "dur": 0.0,
            "url": "",
        }),
    );
}

/// Авто-клон: референс голоса из самого ролика — как в офлайн-пайплайне.
///
/// Источники по приоритету:
/// 1. Живой аудиопоток сессии (`live::audio::ref_tap_*`) — те же сэмплы, что
///    уходят в STT, второй ffmpeg не нужен. Ждём до `AUTO_REF_WAIT_SECS`.
/// 2. Голова файла с диска (`audio::extract_ref_samples`) — кэш-воспроизведение
///    играет `source.mp4` без конвейера, накопитель пуст.
///
/// Выбор окна — не «первые N секунд», а самый насыщенный речью участок: у
/// роликов начало часто занято музыкой/заставкой, и эмбеддинг по ней даёт
/// случайный голос. Тон и непрерывность меряются общим `comm::voice`.
fn auto_clone_reference(
    cancel: &Arc<AtomicBool>,
    session_dir: &Path,
    source_media: Option<&Path>,
) -> Option<String> {
    // Повторное открытие ролика: авто-клон уже лежит в dub-слое — второй
    // проход ffmpeg и выбор окна не нужны, голос обязан быть ТЕМ ЖЕ, иначе
    // voice_hash изменится и весь dub-слой станет невалидным.
    if let Some(dir) = crate::live::cache::current_dub_dir() {
        let cached = dir.join("auto_ref_24k.wav");
        if cached.is_file() {
            log::info!("Live-TTS: авто-клон взят из кэша — {}", cached.display());
            return Some(cached.to_string_lossy().to_string());
        }
    }
    let samples = wait_ref_audio(cancel, source_media)?;
    let sr = super::audio::SAMPLE_RATE;
    let total_secs = samples.len() as f64 / sr as f64;
    if total_secs < AUTO_REF_MIN_SECS {
        log::warn!(
            "Live-TTS: авто-клон: всего {total_secs:.1} с аудио — меньше порога {AUTO_REF_MIN_SECS:.0} с"
        );
        return None;
    }

    // Окно референса: сканируем дорожку шагом 1 с и берём участок с лучшей
    // комбинацией «речь + длина». Ровно тот же критерий, что в офлайне
    // (`pick_ref_segment`): voiced_ratio доминирует, близость к 7 с — тай-брейк.
    let win = AUTO_REF_SECS.min(total_secs);
    let best = pick_best_window(&samples, sr, win);

    let start = (best * sr as f64) as usize;
    let end = ((best + win) * sr as f64) as usize;
    if start >= end {
        log::warn!("Live-TTS: авто-клон: пустое окно референса");
        return None;
    }
    let i16_samples: Vec<i16> = samples[start..end.min(samples.len())]
        .iter()
        .map(|v| (v.clamp(-1.0, 1.0) * 32767.0) as i16)
        .collect();

    let ref16 = session_dir.join("live_ref_16k.wav");
    if let Err(e) = crate::tts::write_segment_wav(
        &ref16.to_string_lossy(),
        sr,
        &i16_samples,
    ) {
        log::warn!("Live-TTS: авто-клон: не записать референс: {e}");
        return None;
    }
    // Цель — dub-слой (если сессия кэша открыта), иначе папка сессии: при
    // догреве того же ролика референс обязан переиспользоваться, а не
    // выбираться заново (другой выбор окна = другой голос = другой voice_hash).
    let ref24 = crate::live::cache::current_dub_dir()
        .map(|d| {
            let _ = std::fs::create_dir_all(&d);
            d.join("auto_ref_24k.wav")
        })
        .unwrap_or_else(|| session_dir.join("live_ref_24k.wav"));
    if let Err(e) = crate::tts::fit_and_resample_wav(
        &ref16.to_string_lossy(),
        &ref24.to_string_lossy(),
        1.0,
        24000,
        &crate::config::load().ffmpeg_path,
    ) {
        log::warn!("Live-TTS: авто-клон: ресемплинг не удался: {e}");
        return None;
    }
    let _ = std::fs::remove_file(&ref16);

    log::info!(
        "Live-TTS: голос не выбран — авто-клон из ролика (окно {best:.1}–{:.1} с, {} с аудио) → {}",
        best + win,
        total_secs,
        ref24.display()
    );
    Some(ref24.to_string_lossy().to_string())
}

/// Ждёт, пока накопитель наберёт достаточно аудио; при отсутствии потока
/// (кэш-воспроизведение) сразу берёт голову файла с диска.
///
/// БАГ (спец): при cache_playback конвейера нет вовсе, `ref_tap_len()` всегда
/// 0, и воркер спал все `AUTO_REF_WAIT_SECS`=20 с вхолостую, только потом
/// шёл на диск. Теперь: если потока нет СЕЙЧАС и есть файл — идём на диск
/// сразу. Ждём только когда поток реально подаётся (в накопителе уже что-то
/// есть) — тогда он вот-вот доберёт окно.
fn wait_ref_audio(cancel: &Arc<AtomicBool>, source_media: Option<&Path>) -> Option<Vec<f32>> {
    let sr = super::audio::SAMPLE_RATE;
    let need = (AUTO_REF_MIN_SECS.max(AUTO_REF_SECS) * sr as f64) as usize;
    let from_file = |media: Option<&Path>| -> Option<Vec<f32>> {
        let media = media?;
        if !media.is_file() {
            return None;
        }
        match super::audio::extract_ref_samples(media, super::audio::REF_TAP_MAX_SECS) {
            Ok(s) => {
                log::info!(
                    "Live-TTS: авто-клон: поток не подавался — взял {} ({:.1} с)",
                    media.display(),
                    s.len() as f64 / sr as f64
                );
                Some(s)
            }
            Err(e) => {
                log::warn!("Live-TTS: авто-клон: не вырезать аудио из файла: {e}");
                None
            }
        }
    };

    // Гонка старта (инцидент 04.12.26): TTS-воркер поднимается ОДНОВРЕМЕННО с
    // аудиоконвейером, и накопитель пуст первые сотни миллисекунд. Раньше
    // первый же замер len==0 уводил на диск, а у URL-ролика диска нет
    // (yt-dlp не докачал source) → авто-клон возвращал None, и озвучка
    // умирала на ВЕСЬ ролик: «озвучено 0%» на 42-минутном VOD. Теперь
    // ждём накопитель; диск — только если файл реально есть и поток так и
    // не начался за грацию.
    let file_ready = source_media.map(|m| m.is_file()).unwrap_or(false);
    const TAP_GRACE: Duration = Duration::from_secs(3);
    let started = Instant::now();
    let deadline = started + Duration::from_secs(AUTO_REF_WAIT_SECS);
    loop {
        if cancel.load(Ordering::SeqCst) {
            return None;
        }
        let len = super::audio::ref_tap_len();
        if len >= need {
            return super::audio::ref_tap_snapshot();
        }
        // Потока нет вовсе (кэш-воспроизведение без конвейера) — только там
        // и можно сразу идти на диск: ждём короткую грацию, чтобы не спутать
        // «ещё не начался» с «не будет никогда».
        if len == 0 && file_ready && started.elapsed() >= TAP_GRACE {
            return from_file(source_media);
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    // Поток был, но медленный (стрим идёт в 1×) — берём что есть, если хватает
    // на минимальный референс; иначе файл.
    if let Some(snap) = super::audio::ref_tap_snapshot() {
        if (snap.len() as f64 / sr as f64) >= AUTO_REF_MIN_SECS {
            return Some(snap);
        }
    }
    from_file(source_media)
}

/// Смещение окна референса с максимальной вокализацией (шаг 1 с).
///
/// `voiced_ratio` сам по себе обманчив на тишине: гейт по энергии считается
/// ВНУТРИ окна, и в почти-бесшумном участке «выше 70-го перцентиля» — тот же
/// шум, который YIN иногда принимает за тон. Поэтому к вокализации
/// подмешивается абсолютная громкость окна: речь в ролике всегда громче
/// заставки/паузы, а порог не зависит от самого материала.
fn pick_best_window(samples: &[f32], sr: u32, win: f64) -> f64 {
    let total = samples.len() as f64 / sr as f64;
    if total <= win {
        return 0.0;
    }
    let mut best_start = 0.0f64;
    let mut best_score = f64::NEG_INFINITY;
    let mut t = 0.0f64;
    while t + win <= total + 1e-9 {
        let track = crate::voice::voice_track_window(samples, sr, t, t + win);
        let s = (t * sr as f64) as usize;
        let e = (((t + win) * sr as f64) as usize).min(samples.len());
        let rms = if e > s {
            let sum: f64 = samples[s..e].iter().map(|v| (*v as f64) * (*v as f64)).sum();
            (sum / (e - s) as f64).sqrt()
        } else {
            0.0
        };
        let score = track.voiced_ratio + rms.min(1.0) * 0.5;
        if score > best_score {
            best_score = score;
            best_start = t;
        }
        t += 1.0;
    }
    best_start
}

/// Э0.3: остановка TTS-движка live-сессии. Вызывается на ЛЮБОМ выходе воркера
/// после успешного ensure — иначе CosyVoice3 висит в VRAM после Stop (в
/// офлайн-пайплайне это делает tts/mod.rs, у Live такой остановки не было).
fn stop_engine(app: &tauri::AppHandle) {
    let state = app.state::<plugin_speech_gen_engine::PluginState>();
    crate::block_on(state.tts.stop());
    // Статус — часть контракта: после Done UI обязан видеть «движка нет», а
    // не `tts=ready` (иначе «гашу движки» в логе не совпадает с экраном).
    crate::live::status_slot().lock().unwrap().tts_state = "off".into();
    log::info!("Live-TTS: движок остановлен (VRAM освобождена)");
}

/// Пресет TTS — ЕДИНЫЙ резолв для движка и для ключа кэша (спец, ТЗ 0.3):
/// env `DEEDUB_TTS_PRESET` → настройки плагина (`tts_settings.preset`) →
/// дефолт `cosyvoice3-tts-rl`. Раньше ключ кэша брал env+хардкод, а движок —
/// ещё и настройки, и смена пресета в UI не меняла слой кэша.
pub fn resolved_tts_preset() -> String {
    if let Ok(s) = std::env::var("DEEDUB_TTS_PRESET") {
        if !s.trim().is_empty() {
            return s;
        }
    }
    if let Some(app) = crate::app_handle() {
        let tss = plugin_speech_gen_engine::tts_settings::load(app);
        let s = tss.preset.trim();
        if !s.is_empty() {
            return s.to_string();
        }
    }
    "cosyvoice3-tts-rl".to_string()
}

/// Подъём TTS-движка: resolve пресета/моделей как в файловом пайплайне
/// (tts/mod.rs:640-680), затем ensure плагина speech с клон-референсом.
fn ensure_engine(app: &tauri::AppHandle, voice_wav: &str) -> Result<(), String> {
    let state = app.state::<plugin_speech_gen_engine::PluginState>();
    let tss = plugin_speech_gen_engine::tts_settings::load(app);
    let models_dir = if tss.models_dir.trim().is_empty() {
        plugin_speech_gen_engine::download::default_models_dir()
    } else {
        std::path::PathBuf::from(tss.models_dir.clone())
    };
    let engine_exe = crate::pick_engine_exe()?;
    let preset_id = resolved_tts_preset();
    let tts_backend = plugin_speech_gen_engine::download::preset_backend(&preset_id)
        .map(|b| b.to_string())
        .unwrap_or_else(|| preset_id.clone());
    log::info!(
        "Live-TTS: движок {} / модели {} / пресет {} (backend {})",
        engine_exe,
        models_dir.display(),
        preset_id,
        tts_backend
    );
    crate::block_on(state.tts.ensure(
        &engine_exe,
        &tts_backend,
        &models_dir.to_string_lossy().to_string(),
        &preset_id,
        voice_wav,
    ))
    .map_err(|e| format!("{e}"))
}
