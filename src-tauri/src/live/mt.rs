//! Перевод фраз live-режима (шаг 3 PRP): финалы STT → RU-текст.
//!
//! Один LlmSession на live-сессию (как в файловом пайплайне: translate и
//! verify жили в одной сессии ради отсутствия повторной загрузки модели).
//!
//! **Два источника работы:**
//! - `StartMode::Stream` (LiveStream / twitch HLS): фразы приходят из mpsc
//!   от STT-конвейера в реальном времени, как раньше;
//! - `StartMode::Cache` (vod|file): очередь читается ИЗ КЭША — `SttLayer \
//!   MtLayer`. Раньше здесь был mpsc, и после рестарта с `stt_complete`
//!   очередь оказывалась пуста навсегда: кэшированный STT лежал, а MT его не
//!   видел. Теперь воркер добирает всё недопереведённое (включая хвост,
//!   оставшийся от прошлого прогона), а `record_stt` будит его через
//!   `cache::wait_stt`.
//!
//! Промпт — ССОТ выбранного формата (`prompt_style` из config.toml, тот же
//! механизм, что у файлового пайплайна): chat (system + предыдущие пары
//! EN/RU, гендер «unknown») или insttrans (канонический формат семейства
//! Index-Translate). Ответ прогоняется через `translation::clean_output`
//! — та же постобработка, что в пайплайне (CoT-блоки, префиксы, цензурные
//! маски `*`).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

use tauri::Emitter;

/// Публичный счётчик переведённых фраз (для env-селфтеста live-режима).
pub static RU_N: AtomicU64 = AtomicU64::new(0);

/// Фраза на перевод (t0/t1 — та же шкала, что в live-subs: эпоха для
/// HLS-источников с PDT, секунды файла для file/VOD-источников).
pub struct PhraseJob {
    pub t0: f64,
    pub t1: f64,
    pub en: String,
}

/// Откуда воркер берёт фразы.
pub enum StartMode {
    /// Живой поток: mpsc от STT (фразы приходят постепенно, порядок задан).
    Stream,
    /// VOD|файл: очередь строится по кэшу (`cache::next_mt_job`). mpsc не
    /// нужен: STT пишет фразы в кэш, `record_stt` будит воркер.
    /// `warm_cancel` взводится политикой прогрева на Done.
    CacheWithStop(Arc<AtomicBool>),
}

/// Запуск переводчика для живого потока. Возвращает очередь STT → MT.
pub fn start(app: tauri::AppHandle, cancel: Arc<AtomicBool>) -> mpsc::Sender<PhraseJob> {
    // Без ограничения ёмкости: MT (~0.3-1 с/фраза) быстрее речи, а в
    // файловом режиме STT гонит фразы в 30-100× реалтайма — очередь сама
    // рассасывается, и ограничитель только ломал бы порядок.
    let (tx, rx) = mpsc::channel::<PhraseJob>();
    let _ = std::thread::Builder::new().name("live-mt".into()).spawn(move || {
        worker(app, cancel, Some(rx), StartMode::Stream);
    });
    tx
}

/// Запуск переводчика по кэшу (vod|file): без канала, работа из слоёв.
/// `warm_cancel` — отдельный флаг прогрева: на Done (`WarmMode::Done`) он
/// взводится, воркер выходит, Drop `LlmSession` гасит `llama-server.exe` и
/// освобождает VRAM, при этом сессия/плеер/сервер продолжают жить.
pub fn start_cache(app: tauri::AppHandle, cancel: Arc<AtomicBool>, warm_cancel: Arc<AtomicBool>) {
    let _ = std::thread::Builder::new().name("live-mt".into()).spawn(move || {
        worker(app, cancel, None, StartMode::CacheWithStop(warm_cancel));
    });
}

fn worker(
    app: tauri::AppHandle,
    cancel: Arc<AtomicBool>,
    rx: Option<mpsc::Receiver<PhraseJob>>,
    mode: StartMode,
) {
    {
        let st = crate::live::status_slot();
        st.lock().unwrap().mt_state = "loading".into();
    }

    // В режиме кэша движок не нужен вовсе, если переводить нечего: пустая
    // очередь при `mt_complete` — это готовый ролик, и поднимать 6.5 ГиБ
    // в VRAM ради нуля фраз нельзя.
    if matches!(mode, StartMode::CacheWithStop(_)) && crate::live::cache::mt_complete() {
        crate::live::status_slot().lock().unwrap().mt_state = "cached".into();
        log::info!("Live-MT: перевод в кэше полный — движок не поднимаем");
        return;
    }

    // LlmSession::open блокирует на десятки секунд (грузит GGUF) — сам поток
    // и есть «spawn_blocking», tokio не занят.
    let session = match crate::llm::LlmSession::open(&app) {
        Ok(s) => s,
        Err(e) => {
            log::error!("Live-MT: сессия LLM не открылась: {e}");
            crate::live::status_slot().lock().unwrap().mt_state = format!("failed: {e}");
            return;
        }
    };
    if cancel.load(Ordering::SeqCst) {
        return;
    }

    let cfg = crate::config::load();
    let style = crate::translation::PromptStyle::resolve(
        Some(cfg.prompt_style.as_str()),
        session.model_path(),
    );
    log::info!(
        "Live-MT: переводчик готов ({:?}, модель {})",
        style,
        session.model_path()
    );
    crate::live::status_slot().lock().unwrap().mt_state = "ready".into();

    // Контекст: последние 6 пар EN/RU (как в пайплайне; source-side контекст
    // важнее целевого — research_tower_plus_9b).
    let mut history: Vec<(String, String)> = Vec::new();

    loop {
        if cancel.load(Ordering::SeqCst) {
            log::info!("Live-MT: остановлен");
            return;
        }
        if let StartMode::CacheWithStop(warm) = &mode {
            if warm.load(Ordering::SeqCst) {
                log::info!("Live-MT: прогрев завершён — движок LLM гасится");
                // Сессия LLM роняется здесь (Drop), но статус сам не
                // обновится: без этого UI показывал `mt=ready`, хотя движка
                // уже нет (desktop §6.5 — VRAM освобождена).
                crate::live::status_slot().lock().unwrap().mt_state = "off".into();
                return;
            }
        }
        let job = match &mode {
            StartMode::Stream => {
                let Some(rx) = rx.as_ref() else { return };
                match rx.recv_timeout(Duration::from_millis(500)) {
                    Ok(j) => j,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        crate::live::cache::try_mark_mt_complete();
                        continue;
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        log::info!("Live-MT: очередь закрыта — поток завершён");
                        return;
                    }
                }
            }
            StartMode::CacheWithStop(_) => match crate::live::cache::next_mt_job() {
                Some((t0, t1, en)) => PhraseJob { t0, t1, en },
                None => {
                    // Очередь пуста: слой мог стать полным (кнопка «Сохранить»).
                    crate::live::cache::try_mark_mt_complete();
                    // Спим до новой STT-фразы (или 500 мс): опрос диска в
                    // холостом цикле не нужен. Цикл заново проверит warm_cancel
                    // — поэтому Done срабатывает не позже 500 мс.
                    let seq = crate::live::cache::stt_seq();
                    crate::live::cache::wait_stt(seq, Duration::from_millis(500));
                    continue;
                }
            },
        };

        let messages = match style {
            crate::translation::PromptStyle::Chat => {
                crate::translation::build_messages(&job.en, &history, &[], "unknown")
            }
            crate::translation::PromptStyle::InstTrans => {
                crate::translation::build_messages_insttrans(&job.en, "unknown", &[])
            }
            crate::translation::PromptStyle::HyMt => {
                crate::translation::build_messages_hymt(&job.en, "unknown", &[])
            }
        };

        let t_start = std::time::Instant::now();
        // Э0.5: генерация обязана прерываться флагом СЕССИИ (Stop Live), а не
        // глобальным флагом офлайн-пайплайна: раньше Stop не останавливал
        // текущую фразу, а офлайн-отмена (из другой вкладки) рвала Live-MT.
        let ru = match session.generate_with_cancel(&messages, None, cancel.clone()) {
            Ok(res) => crate::translation::clean_output(&res.text),
            Err(e) => {
                log::warn!("Live-MT: фраза не переведена ({e}) — RU-саб пропущен");
                continue;
            }
        };
        let dt = t_start.elapsed().as_secs_f64();

        if ru.trim().is_empty() {
            log::warn!("Live-MT: пустой перевод фразы '{}' — пропущен", job.en);
            continue;
        }
        RU_N.fetch_add(1, Ordering::SeqCst);
        log::info!(
            "Live-MT: [{:.2}..{:.2}] {:.1}мс {} → {}",
            job.t0,
            job.t1,
            dt * 1000.0,
            job.en,
            ru
        );
        if let Err(e) = app.emit(
            "live-ru",
            serde_json::json!({ "t0": job.t0, "t1": job.t1, "ru": ru }),
        ) {
            log::warn!("Live-MT: не отправить live-ru: {e}");
        }
        // Э2.2: головная фраза переведена → пребуфер без дубляжа готов,
        // плеер может стартовать с 0:00 сразу с сабами.
        crate::live::prebuffer_mt_done(job.t0);
        // Э3: фраза уходит в MT-слой кэша (общий для всех голосов).
        crate::live::cache::record_mt(job.t0, job.t1, &job.en, &ru);

        history.push((job.en, ru));
        if history.len() > 6 {
            history.remove(0);
        }
    }
}
