//! Тест политики фонового прогрева (`live::warm::decide`) — автономный бинарник.
//!
//! Харнесс `cargo test` на этой машине не стартует (0xc0000139
//! STATUS_ENTRYPOINT_NOT_FOUND), поэтому проверки живут отдельным бинарником —
//! как `test-diar-merge`, `test-srt-filter` и остальные в этом проекте.
//!
//! Что проверяется (это ИНВАРИАНТ архитектуры, а не косметика):
//! 1. `Catchup` запрещает бэкфилл озвучки, `Bulk` — разрешает. Если бэкфилл
//!    разрешить в `Catchup`, TTS заберёт GPU у STT/MT ровно там, где юзер
//!    смотрит, и получится дыра в сабах вместо озвучки вдали.
//! 2. Перемотка вперёд за горизонт перевода снова включает `Catchup`.
//! 3. `Done` требует полноты MT, а при включённом дубляже — ещё и дубляжа.

use deedub_lib::live::warm::{
    backfill_allowed, decide, set_mode_for_test, source_finished, WarmInputs, WarmMode,
};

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

fn main() {
    let mut fail = 0;
    let mut check = |name: &str, got: WarmMode, want: WarmMode| {
        if got == want {
            println!("  OK   {name}: {}", got.as_str());
        } else {
            fail += 1;
            println!(
                "  FAIL {name}: получили {}, ждали {}",
                got.as_str(),
                want.as_str()
            );
        }
    };

    println!("test-warm-policy: таблица решений");

    check("watch/off", decide(WarmInputs { enabled: false, ..base() }), WarmMode::Off);
    check(
        "playhead неизвестен → Bulk (греем голову)",
        decide(WarmInputs { playhead: None, ..base() }),
        WarmMode::Bulk,
    );
    check(
        "перевод 10 с при playhead 0 → Catchup",
        decide(WarmInputs { mt_horizon: 10.0, ..base() }),
        WarmMode::Catchup,
    );
    check(
        "перевод 40 с при playhead 0 → Bulk",
        decide(WarmInputs { mt_horizon: 40.0, ..base() }),
        WarmMode::Bulk,
    );
    check(
        "перемотка на 600 с → снова Catchup",
        decide(WarmInputs {
            mt_horizon: 40.0,
            playhead: Some(600.0),
            ..base()
        }),
        WarmMode::Catchup,
    );
    check(
        "MT полон, дубляж нет → не Done",
        decide(WarmInputs { mt_complete: true, ..base() }),
        WarmMode::Catchup,
    );
    check(
        "MT+duб полны → Done",
        decide(WarmInputs {
            mt_complete: true,
            dub_complete: true,
            ..base()
        }),
        WarmMode::Done,
    );
    check(
        "без дубляжа MT полон → Done",
        decide(WarmInputs {
            dub_enabled: false,
            mt_complete: true,
            ..base()
        }),
        WarmMode::Done,
    );
    check(
        "Done важнее позиции",
        decide(WarmInputs {
            mt_complete: true,
            dub_complete: true,
            mt_horizon: 10.0,
            playhead: Some(500.0),
            ..base()
        }),
        WarmMode::Done,
    );
    // Инцидент 04.12.26: источник кончился на 2535.5 из 2546 с, STT-гейт не
    // выставил complete, и движки висели в VRAM вечно. «Всё распознанное
    // переведено и озвучено» при закрытом источнике обязано гасить движки.
    check(
        "источник кончился, всё переведено → Done",
        decide(WarmInputs {
            source_exhausted: true,
            mt_horizon: 2536.0,
            playhead: Some(2400.0),
            ..base()
        }),
        WarmMode::Done,
    );
    check(
        "источник кончился важнее Catchup",
        decide(WarmInputs {
            source_exhausted: true,
            mt_horizon: 10.0,
            playhead: Some(500.0),
            ..base()
        }),
        WarmMode::Done,
    );

    println!("test-warm-policy: признак «источник закрыт и всё готово»");
    let mut ex = |name: &str, got: bool, want: bool| {
        if got == want {
            println!("  OK   {name}: {got}");
        } else {
            fail += 1;
            println!("  FAIL {name}: получили {got}, ждали {want}");
        }
    };
    ex("stt_eof + всё совпало", source_finished(true, 10, 10, 10, true), true);
    ex("не весь MT", source_finished(true, 10, 9, 10, true), false);
    ex("не весь дубляж", source_finished(true, 10, 10, 9, true), false);
    ex("дубляж выключен — MT хватает", source_finished(true, 10, 10, 0, false), true);
    ex("источник ещё жив", source_finished(false, 10, 10, 10, true), false);
    ex("ничего не распознано", source_finished(true, 0, 0, 0, true), false);

    println!("test-warm-policy: флаг бэкфилла");
    set_mode_for_test(WarmMode::Catchup);
    if !backfill_allowed() {
        println!("  OK   Catchup запрещает бэкфилл");
    } else {
        fail += 1;
        println!("  FAIL Catchup РАЗРЕШИЛ бэкфилл — TTS заберёт GPU у STT");
    }
    set_mode_for_test(WarmMode::Bulk);
    if backfill_allowed() {
        println!("  OK   Bulk разрешает бэкфилл");
    } else {
        fail += 1;
        println!("  FAIL Bulk запретил бэкфилл — ролик не догреется целиком");
    }

    if fail == 0 {
        println!("test-warm-policy: PASS");
    } else {
        println!("test-warm-policy: FAIL ({fail})");
        std::process::exit(1);
    }
}
