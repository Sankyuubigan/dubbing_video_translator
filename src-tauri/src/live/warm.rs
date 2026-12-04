//! Политика фонового прогрева ролика (спец, ТЗ 1.3/2.5).
//!
//! # Зачем отдельный модуль
//!
//! Три движка (STT, LLM, CosyVoice3) живут в одной VRAM 16 ГБ. Если гнать всё
//! одновременно на полной скорости, первым деградирует realtime-STT: юзер
//! получает дыру в сабах там, где смотрит, ради озвучки где-то далеко. Политика
//! делает деградацию управляемой: сначала обеспечить смотрибельное окно вокруг
//! playhead, потом — запас на весь ролик, и в конце погасить всё.
//!
//! # Режимы
//!
//! | Режим | Условие | Что происходит |
//! |---|---|---|
//! | `Catchup` | `mt_horizon < playhead + SAFETY_AHEAD` | TTS синтезирует ТОЛЬКО окно `[ph-2, ph+35]`, бэкфилл запрещён |
//! | `Bulk` | иначе | TTS догревает всё недостающее с начала |
//! | `Done` | `mt_complete && (!dub_enabled \|\| dub_complete)` | `warm_cancel` взведён: MT/TTS выходят и гасят движки, STT-движок дропается; плеер/сервер/экспорт живут |
//!
//! # Инвариант
//!
//! Бэкфилл (`Bulk`) разрешается ТОЛЬКО когда перевод уже обогнал playhead на
//! `SAFETY_AHEAD`. Иначе TTS отнимал бы GPU у STT/MT ровно в тот момент, когда
//! юзеру нужны сабы. Это то, что проверяет `test_warm_policy`.
//!
//! # Почему не отдельные флаги на каждый движок
//!
//! Режим — один на сессию: три независимых флага легко приводят к состоянию
//! «STT догоняет, TTS греет всё, LLM голодает», и никто не отвечает за
//! приоритет. Здесь решение принимается в ОДНОМ месте и раз в секунду.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde::Serialize;

/// Режим прогрева.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum WarmMode {
    /// Прогрев не ведётся (watch-режим, стрим, кэш уже полный).
    Off,
    /// Перевод отстаёт от playhead: TTS работает только в окне, бэкфилл запрещён.
    Catchup,
    /// Перевод обогнал playhead: можно догревать весь ролик с начала.
    Bulk,
    /// Всё готово: движки гасятся, остаётся плеер.
    Done,
}

impl WarmMode {
    pub fn as_str(self) -> &'static str {
        match self {
            WarmMode::Off => "off",
            WarmMode::Catchup => "catchup",
            WarmMode::Bulk => "bulk",
            WarmMode::Done => "done",
        }
    }
}

/// Вход политики — всё, что нужно для решения. Отдельная структура, чтобы
/// `decide` была чистой функцией и тестировалась без движков и диска.
#[derive(Clone, Copy, Debug)]
pub struct WarmInputs {
    /// Прогрев вообще включён (dub-режим и progressive-шкала).
    pub enabled: bool,
    /// Дубляж включён (иначе Done наступает по одному MT).
    pub dub_enabled: bool,
    pub mt_complete: bool,
    pub dub_complete: bool,
    /// Источник закрылся, новых STT-фраз не будет, и всё распознанное уже
    /// переведено/озвучено (см. `source_finished`). Это НЕ «ролик полный»:
    /// `complete`-флаги могут остаться false (источник короче метаданных), но
    /// держать движки в VRAM дальше бессмысленно.
    pub source_exhausted: bool,
    /// Последняя переведённая секунда ролика.
    pub mt_horizon: f64,
    /// Позиция плеера; None — фронт ещё не присылал (старт сессии).
    pub playhead: Option<f64>,
    /// Окно упреждения перевода относительно playhead.
    pub safety_ahead: f64,
}

/// Всё, что успели распознать, уже переведено и озвучено, а источник закрыт:
/// новых фраз не будет. Это не «ролик полный» (`complete`-флаги могут быть
/// false, если аудио-дорожка короче длительности из метаданных), но держать
/// STT/LLM/TTS в VRAM дальше не за чем — инцидент 04.12.26: прогрев дошёл до
/// 2536 из 2546 с, а `mt_complete=false` держал ~9 ГиБ VRAM вечно.
pub fn source_finished(
    stt_eof: bool,
    stt_count: usize,
    mt_count: usize,
    dub_count: usize,
    dub_enabled: bool,
) -> bool {
    stt_eof
        && stt_count > 0
        && mt_count >= stt_count
        && (!dub_enabled || dub_count >= mt_count)
}

/// Решение политики. Чистая функция — вся логика приоритетов здесь.
pub fn decide(i: WarmInputs) -> WarmMode {
    if !i.enabled {
        return WarmMode::Off;
    }
    if i.mt_complete && (!i.dub_enabled || i.dub_complete) {
        return WarmMode::Done;
    }
    // Источник кончился, работы больше не будет — даже если `complete` не
    // выставился. Иначе воркеры крутятся вечно и VRAM не освобождается.
    if i.source_exhausted {
        return WarmMode::Done;
    }
    match i.playhead {
        // Playhead неизвестен (плеер ещё на пребуфере): это НЕ повод запрещать
        // бэкфилл — наоборот, юзер вот-вот начнёт смотреть, и голову ролика
        // надо греть первой. Окно приоритета в `next_dub_job` и так идёт
        // первым даже с playhead=Some(0.0).
        None => WarmMode::Bulk,
        Some(ph) if i.mt_horizon < ph + i.safety_ahead => WarmMode::Catchup,
        Some(_) => WarmMode::Bulk,
    }
}

// --- Флаги, которые читают воркеры -----------------------------------------

/// Разрешён ли бэкфилл в dub-воркере. Выставляет политика: в `Catchup` — нет.
static BACKFILL: AtomicBool = AtomicBool::new(true);
/// Текущий режим — для статуса и лога (0=Off, 1=Catchup, 2=Bulk, 3=Done).
static MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn store_mode(m: WarmMode) {
    let v = match m {
        WarmMode::Off => 0,
        WarmMode::Catchup => 1,
        WarmMode::Bulk => 2,
        WarmMode::Done => 3,
    };
    MODE.store(v, Ordering::SeqCst);
    // В `Catchup` бэкфилл запрещён, во всех остальных — разрешён: `Bulk` обязан
    // догревать всё, `Done` уже ничего не делает (воркеры вышли).
    BACKFILL.store(m != WarmMode::Catchup, Ordering::SeqCst);
}

/// Выставить режим извне (тест-бинарь `test-warm-policy`). В продакшене режим
/// выставляет только поток-контроллер `start` — отдельного входа нет.
pub fn set_mode_for_test(m: WarmMode) {
    store_mode(m);
}

/// Разрешён ли бэкфилл озвучки с начала ролика (читается dub-воркером).
pub fn backfill_allowed() -> bool {
    BACKFILL.load(Ordering::SeqCst)
}

/// Текущий режим (для статуса, когда поток-контроллер ещё не стартовал).
pub fn current_mode() -> WarmMode {
    match MODE.load(Ordering::SeqCst) {
        1 => WarmMode::Catchup,
        2 => WarmMode::Bulk,
        3 => WarmMode::Done,
        _ => WarmMode::Off,
    }
}

/// Поток-контроллер: раз в секунду пересчитывает режим и на `Done` гасит
/// движки. `stop_stt` — колбэк, который дропает `SttEngine` из Session (модуль
/// `live` владеет слотом сессии, `warm` о нём не знает — так нет цикла
/// зависимостей и второй точки правды о движке).
pub fn start(
    cancel: Arc<AtomicBool>,
    warm_cancel: Arc<AtomicBool>,
    dub_enabled: bool,
    stop_stt: Arc<dyn Fn() + Send + Sync>,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("live-warm".into())
        .spawn(move || {
            let mut last: Option<WarmMode> = None;
            loop {
                if cancel.load(Ordering::SeqCst) {
                    return;
                }
                let p = crate::live::cache::progress();
                let exhausted = source_finished(
                    p.stt_eof,
                    p.stt_count,
                    p.mt_count,
                    p.dub_count,
                    dub_enabled,
                );
                let mode = decide(WarmInputs {
                    enabled: true,
                    dub_enabled,
                    mt_complete: p.mt_complete,
                    dub_complete: p.dub_complete,
                    source_exhausted: exhausted,
                    mt_horizon: p.mt_until,
                    playhead: crate::live::player_position_secs(),
                    safety_ahead: crate::live::SAFETY_AHEAD_SECS,
                });
                if last != Some(mode) {
                    log::info!(
                        "Live-warm: режим {} → {} (перевод {:.1} с, озвучено {:.1} с, \
                         playhead {:?}, mt_complete={}, dub_complete={})",
                        last.map(|m| m.as_str()).unwrap_or("—"),
                        mode.as_str(),
                        p.mt_until,
                        p.dub_until,
                        crate::live::player_position_secs(),
                        p.mt_complete,
                        p.dub_complete
                    );
                    store_mode(mode);
                    crate::live::status_slot().lock().unwrap().warm_state =
                        mode.as_str().to_string();
                    last = Some(mode);
                }
                if mode == WarmMode::Done {
                    // Движки гасим РОВНО ОДИН РАЗ: warm_cancel взводится, MT и
                    // TTS выходят на ближайшей итерации и зовут stop() сами;
                    // STT дропаем здесь (у него нет своего флагового цикла).
                    if !warm_cancel.swap(true, Ordering::SeqCst) {
                        let why = if p.mt_complete && (!dub_enabled || p.dub_complete) {
                            "всё переведено и озвучено"
                        } else {
                            "источник кончился — всё распознанное переведено и озвучено \
                             (слой не помечен полным)"
                        };
                        log::info!(
                            "Live-warm: ролик прогрет полностью — гашу STT/LLM/TTS ({why}); \
                             плеер, субтитры и экспорт продолжают работать"
                        );
                        stop_stt();
                    }
                    return;
                }
                std::thread::sleep(Duration::from_millis(1000));
            }
        })
        .expect("spawn live-warm")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> WarmInputs {
        WarmInputs {
            enabled: true,
            dub_enabled: true,
            mt_complete: false,
            dub_complete: false,
            source_exhausted: false,
            mt_horizon: 0.0,
            playhead: Some(0.0),
            safety_ahead: 35.0,
        }
    }

    #[test]
    fn disabled_is_off() {
        assert_eq!(decide(WarmInputs { enabled: false, ..base() }), WarmMode::Off);
    }

    #[test]
    fn translated_head_but_playhead_unknown_allows_backfill() {
        // Плеер ещё на пребуфере: греем голову, бэкфилл не запрещаем.
        assert_eq!(decide(WarmInputs { playhead: None, ..base() }), WarmMode::Bulk);
    }

    #[test]
    fn translation_behind_window_is_catchup() {
        // 10 с перевода < 0 + 35 → TTS не имеет права забирать GPU.
        let i = WarmInputs { mt_horizon: 10.0, playhead: Some(0.0), ..base() };
        assert_eq!(decide(i), WarmMode::Catchup);
    }

    #[test]
    fn translation_ahead_of_window_is_bulk() {
        let i = WarmInputs { mt_horizon: 40.0, playhead: Some(0.0), ..base() };
        assert_eq!(decide(i), WarmMode::Bulk);
    }

    #[test]
    fn playhead_jump_forward_returns_to_catchup() {
        // Инвариант: перемотка вперёд за горизонт перевода снова запрещает
        // бэкфилл — иначе bulk «съел» бы GPU у STT там, где юзер смотрит.
        let ahead = WarmInputs { mt_horizon: 40.0, playhead: Some(0.0), ..base() };
        assert_eq!(decide(ahead), WarmMode::Bulk);
        let jumped = WarmInputs { playhead: Some(600.0), ..ahead };
        assert_eq!(decide(jumped), WarmMode::Catchup);
    }

    #[test]
    fn done_requires_mt_and_dub_when_dubbing() {
        let mt_only = WarmInputs { mt_complete: true, dub_complete: false, ..base() };
        assert_ne!(decide(mt_only), WarmMode::Done);
        let both = WarmInputs { mt_complete: true, dub_complete: true, ..base() };
        assert_eq!(decide(both), WarmMode::Done);
    }

    #[test]
    fn done_without_dubbing_needs_mt_only() {
        let i = WarmInputs {
            dub_enabled: false,
            mt_complete: true,
            dub_complete: false,
            ..base()
        };
        assert_eq!(decide(i), WarmMode::Done);
    }

    #[test]
    fn done_wins_over_catchup() {
        // Полнота важнее позиции: если всё готово, гасим движки, даже когда
        // playhead далеко впереди горизонта (он и не может быть впереди —
        // mt_complete означает, что переведён весь ролик).
        let i = WarmInputs {
            mt_complete: true,
            dub_complete: true,
            mt_horizon: 10.0,
            playhead: Some(500.0),
            ..base()
        };
        assert_eq!(decide(i), WarmMode::Done);
    }

    #[test]
    fn exhausted_source_is_done_without_complete_flags() {
        // Инцидент 04.12.26: STT-гейт не признал полноту (источник 2535.5 из
        // 2546 с), `mt_complete=false` — политика обязана всё равно погасить
        // движки, когда переводить больше нечего.
        let i = WarmInputs {
            source_exhausted: true,
            mt_horizon: 2536.0,
            playhead: Some(2400.0),
            ..base()
        };
        assert_eq!(decide(i), WarmMode::Done);
    }

    #[test]
    fn source_finished_requires_every_layer_caught_up() {
        assert!(source_finished(true, 10, 10, 10, true));
        assert!(source_finished(true, 10, 10, 0, false));
        assert!(!source_finished(true, 10, 9, 10, true));
        assert!(!source_finished(true, 10, 10, 9, true));
        assert!(!source_finished(false, 10, 10, 10, true));
        assert!(!source_finished(true, 0, 0, 0, true));
    }

    #[test]
    fn backfill_flag_mirrors_mode() {
        store_mode(WarmMode::Catchup);
        assert!(!backfill_allowed(), "Catchup обязан запрещать бэкфилл");
        store_mode(WarmMode::Bulk);
        assert!(backfill_allowed(), "Bulk обязан разрешать бэкфилл");
        store_mode(WarmMode::Off);
        assert!(backfill_allowed());
    }
}
