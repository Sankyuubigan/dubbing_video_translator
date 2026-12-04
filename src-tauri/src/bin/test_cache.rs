//! Проверка слоёного кэша Live (Э3) — без Tauri, без сети, без движков.
//!
//! Отдельный бинарник, а не `cargo test`: харнесс на этой машине не стартует
//! (0xc0000139 STATUS_ENTRYPOINT_NOT_FOUND). Зовём production-функции
//! `live::cache` напрямую, чтобы тест не расходился с кодом.
//!
//! Что проверяется:
//! 1. Канонизация ссылок: один и тот же ролик в разных формах = один ключ,
//!    стримы и мусор — не кэшируются (`None`).
//! 2. `file_key` стабилен для неизменного файла и меняется при изменении.
//! 3. Атомарная запись/чтение JSON-слоя (tmp → rename) и отказ на битом JSON.
//! 4. SRT: нумерация сплошная, фразы без перевода в RU-дорожку не попадают,
//!    `SKIP_MARKER` не просачивается.
//! 5. `is_dub_file_name` — санитайзер имён `/dub/{file}`.
//!
//! Каталог кэша подменяется env `DEEDUB_CACHE_DIR` на проектную `temp/`
//! (core §1.2: системный %TEMP% запрещён).

use deedub_lib::live::cache;
use deedub_lib::live::cache::CachedPhrase;
use deedub_lib::live::server::is_dub_file_name;
use std::path::{Path, PathBuf};
use std::process::exit;
use std::sync::atomic::{AtomicBool, Ordering};

/// Служебная метка «чанк выкинут» — дублируется здесь намеренно: тест обязан
/// проверять ЛИТЕРАЛ, а не константу, иначе опечатка в константе пройдёт мимо.
const SKIP_MARKER: &str = "(-)";

static FAILED: AtomicBool = AtomicBool::new(false);

fn check(name: &str, ok: bool, detail: String) {
    if ok {
        println!("  ok   — {name}");
    } else {
        println!("  FAIL — {name}: {detail}");
        FAILED.store(true, Ordering::Relaxed);
    }
}

/// Проектная temp/ (core §1.2): кэш теста не должен трогать ни системный
/// %TEMP%, ни ~/.deedub пользователя.
fn sandbox_dir() -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("temp")
        .join("test_cache");
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn main() {
    println!("test-cache: слоёный кэш Live (ключи, JSON-слои, SRT, имена)\n");

    // Первым делом уводим корень кэша в проектную temp/: иначе тест писал бы в
    // настоящий кэш юзера (~/.deedub/cache/live) и следующий прогон видел бы
    // «уже закэшировано» от предыдущего. Env читается лениво в cache::root(),
    // так что ставить до первого обращения к cache::*.
    let sb = sandbox_dir();
    std::env::set_var("DEEDUB_CACHE_DIR", &sb);

    // --- 1. Канонизация URL -------------------------------------------------
    println!("canonical_key (без yt-dlp):");
    let id = "dQw4w9WgXcQ";
    let forms = [
        format!("https://www.youtube.com/watch?v={id}"),
        format!("https://youtube.com/watch?v={id}&t=42s"),
        format!("https://m.youtube.com/watch?v={id}&list=PL123"),
        format!("https://youtu.be/{id}"),
        format!("https://youtu.be/{id}?t=42"),
        format!("https://www.youtube.com/shorts/{id}"),
        format!("https://www.youtube.com/live/{id}"),
        format!("https://www.youtube-nocookie.com/embed/{id}"),
    ];
    for f in &forms {
        check(
            &format!("yt: {f}"),
            cache::canonical_key(f).as_deref() == Some(&format!("yt:{id}")),
            format!("{:?}", cache::canonical_key(f)),
        );
    }
    check(
        "youtube без v= (главная) → None",
        cache::canonical_key("https://www.youtube.com/").is_none(),
        "должно быть None".into(),
    );
    check(
        "youtube c коротким id → None",
        cache::canonical_key("https://youtu.be/short").is_none(),
        "должно быть None".into(),
    );
    check(
        "twitch VOD → tw:<id>",
        cache::canonical_key("https://www.twitch.tv/videos/1234567890").as_deref()
            == Some("tw:1234567890"),
        format!("{:?}", cache::canonical_key("https://www.twitch.tv/videos/1234567890")),
    );
    check(
        "twitch живой канал → None (стрим не кэшируется)",
        cache::canonical_key("https://www.twitch.tv/bogur").is_none(),
        "должно быть None".into(),
    );
    check(
        "произвольный сайт → None (idx-фолбэк в resolve_key)",
        cache::canonical_key("https://vimeo.com/12345").is_none(),
        "должно быть None".into(),
    );
    check(
        "мусор (пусто) → None",
        cache::canonical_key("   ").is_none(),
        "должно быть None".into(),
    );

    // resolve_key: канонический ключ, затем стабильность фолбэка.
    let k1 = cache::resolve_key("https://www.youtube.com/watch?v=dQw4w9WgXcQ");
    let k2 = cache::resolve_key("https://youtu.be/dQw4w9WgXcQ");
    check("resolve_key: две формы → один ключ", k1 == k2, format!("{k1} != {k2}"));
    let f1 = cache::resolve_key("https://vimeo.com/12345");
    let f2 = cache::resolve_key("https://vimeo.com/12345");
    check("resolve_key: фолбэк детерминирован", f1 == f2, format!("{f1} != {f2}"));
    check(
        "resolve_key: фолбэк ≠ канонический ключ YouTube",
        f1 != k1,
        "коллизия фолбэка".into(),
    );

    // --- 2. file_key --------------------------------------------------------
    println!("\nfile_key (имя+размер+mtime):");
    let fpath = sb.join("clip.mp4");
    std::fs::write(&fpath, b"0123456789").unwrap();
    let fk1 = cache::file_key(&fpath);
    let fk2 = cache::file_key(&fpath);
    check("неизменный файл → один ключ", fk1 == fk2, format!("{fk1} != {fk2}"));
    check("ключ начинается с file:", fk1.starts_with("file:"), fk1.clone());
    // Меняем содержимое (и размер) — ключ обязан измениться.
    std::fs::write(&fpath, b"0123456789abcdef").unwrap();
    let fk3 = cache::file_key(&fpath);
    check("изменённый файл → новый ключ", fk1 != fk3, format!("{fk1} == {fk3}"));

    // --- 3. Атомарная запись JSON -----------------------------------------
    println!("\nJSON-слои (tmp → rename):");
    let jpath = sb.join("layer.json");
    let val = serde_json::json!({"schema": 1, "phrases": [{"t0": 1.5, "en": "hi"}]});
    let w = cache::write_json_atomic(&jpath, &val);
    check("write_json_atomic пишет", w.is_ok(), format!("{w:?}"));
    let back: Option<serde_json::Value> = cache::read_json(&jpath);
    check(
        "read_json читает записанное",
        back.as_ref().and_then(|v| v.get("schema")).and_then(|v| v.as_u64()) == Some(1),
        format!("{back:?}"),
    );
    check(
        "временного .tmp рядом не осталось",
        !jpath.with_extension("json.tmp").exists() && !sb.join("layer.tmp").exists(),
        "tmp остался".into(),
    );
    std::fs::write(&jpath, b"{ not json").unwrap();
    let broken: Option<serde_json::Value> = cache::read_json(&jpath);
    check("битый JSON → None (не паника)", broken.is_none(), format!("{broken:?}"));

    // --- 4. SRT из кэшированных фраз --------------------------------------
    // build_srt читает SESSION процесса; в бинарнике сессии нет — проверяем
    // контракт пустой сессии (пустой SRT без паники) и чистое ядро build_srt_from.
    println!("\nSRT без сессии:");
    let srt = cache::build_srt(false);
    check(
        "пустая сессия → только BOM, ни одного cue",
        srt == "\u{FEFF}",
        format!("{:?}", srt.chars().take(30).collect::<String>()),
    );

    println!("\nbuild_srt_from (чистое ядро экспорта):");
    let phrases = vec![
        CachedPhrase { t0: 0.0, t1: 2.5, en: "Hello there".into(), ru: Some("Привет".into()) },
        CachedPhrase { t0: 3.0, t1: 5.0, en: "Second line".into(), ru: None },
        // Выкинутый чанк: метка стоит в ОБЕИХ дорожках — так её в кэше быть не
        // может, но сборщик обязан не пропустить её ни в одну.
        CachedPhrase { t0: 6.0, t1: 7.0, en: SKIP_MARKER.into(), ru: Some(SKIP_MARKER.into()) },
        CachedPhrase { t0: 8.0, t1: 9.0, en: "  ".into(), ru: None },
    ];
    let en = cache::build_srt_from(&phrases, false);
    check("EN: 2 cue (пустой текст и маркер не пишутся)", en.matches("-->").count() == 2, en.clone());
    check("EN: метка в EN-дорожку не попала", !en.contains(SKIP_MARKER), en.clone());
    check("EN: таймкод с запятой и 3 знаками", en.contains("00:00:00,000 --> 00:00:02,500"), en.clone());
    check(
        "EN: нумерация сплошная",
        // Cue 1 идёт сразу после BOM — поэтому проверяем `1\n` после BOM,
        // а не `\n1\n` (перед единицей нет перевода строки).
        en.contains("\u{FEFF}1\n") && en.contains("\n2\n") && !en.contains("\n3\n"),
        en.clone(),
    );
    let ru = cache::build_srt_from(&phrases, true);
    check("RU: только переведённые (1 cue)", ru.matches("-->").count() == 1, ru.clone());
    check("RU: SKIP_MARKER не попал", !ru.contains(SKIP_MARKER), ru.clone());
    check("RU: текст перевода на месте", ru.contains("Привет"), ru.clone());
    let empty = cache::build_srt_from(&[], true);
    check("пустой вход → только BOM", empty == "\u{FEFF}", format!("{empty:?}"));

    println!("\nmerge_phrases (STT+MT → таймлайн):");
    let stt = vec![
        CachedPhrase { t0: 0.0, t1: 2.0, en: "a".into(), ru: None },
        CachedPhrase { t0: 3.0, t1: 4.0, en: "b".into(), ru: None },
    ];
    let mt = vec![
        CachedPhrase { t0: 0.0, t1: 2.0, en: "a".into(), ru: Some("А".into()) },
        CachedPhrase { t0: 5.0, t1: 6.0, en: "c".into(), ru: Some("Ц".into()) },
    ];
    let merged = cache::merge_phrases(&stt, &mt);
    check("3 фразы (2 STT + 1 только-MT)", merged.len() == 3, format!("{}", merged.len()));
    check("порядок по t0", merged.iter().map(|p| p.t0).collect::<Vec<_>>() == vec![0.0, 3.0, 5.0], format!("{merged:?}"));
    check(
        "совпавшая фраза получила ru",
        merged[0].ru.as_deref() == Some("А") && merged[1].ru.is_none(),
        format!("{merged:?}"),
    );

    // --- 4a. Дедуп дублей STT по тексту и времени (инцидент 04.12.26) ------
    // Streaming-декодер CrispASR выдаёт ту же фразу со сдвигом ~0.4 с; старые
    // версии писали второй проход с дрейфом таймкодов до ~13 с. Решающее
    // условие — ТЕКСТ: разные одновременные реплики склеивать нельзя.
    println!("\nsame_phrase / dedupe_loaded_stt (дубли по тексту+времени):");
    let ph = |t0: f64, t1: f64, en: &str| CachedPhrase { t0, t1, en: en.into(), ru: None };
    let real_a = ph(49.1125, 54.3525, "Let's jump right in, because there is a lot to cover.");
    let real_b = ph(49.5325, 54.7725, "let s jump right in  because there is a lot to cover");
    check(
        "реальная пара из кэша юзера (сдвиг 0.4 с) → одна фраза",
        cache::same_phrase(&real_a, &real_b, false),
        "дубль redecode не пойман".into(),
    );
    let two_speakers_a = ph(215.5, 218.5, "Just don't get arrested and that'll be it.");
    let two_speakers_b = ph(216.0, 219.0, "Is it legal to be nude here?");
    check(
        "РАЗНЫЕ одновременные реплики (перекрытие 2.5 с) → НЕ дубль",
        !cache::same_phrase(&two_speakers_a, &two_speakers_b, true),
        "склеились реплики двух спикеров".into(),
    );
    check(
        "соседние касающиеся (0..2 / 2..4), разный текст → разные",
        !cache::same_phrase(&ph(0.0, 2.0, "Hello there"), &ph(2.0, 4.0, "Second line"), false),
        "склеились касающиеся фразы".into(),
    );
    check(
        "разные места ролика → разные",
        !cache::same_phrase(&ph(0.0, 2.0, "Hello"), &ph(3.0, 5.0, "Hello"), false),
        "склеились далёкие повторы".into(),
    );
    check(
        "короткая фраза ВНУТРИ длинной, текст вложен → дубль redecode",
        cache::same_phrase(
            &ph(84.0, 86.9, "And just to quickly show you this"),
            &ph(84.2, 90.5, "And just to quickly show you this, if you're doing this on RunPod and"),
            false,
        ),
        "вложенный redecode не склеился".into(),
    );
    check(
        "равный текст без перекрытия, разрыв 2 с → дубль только при загрузке",
        cache::same_phrase(&ph(136.5, 141.0, "We'll do some photos"), &ph(143.0, 147.5, "We'll do some photos"), true)
            && !cache::same_phrase(&ph(136.5, 141.0, "We'll do some photos"), &ph(143.0, 147.5, "We'll do some photos"), false),
        "allow_gap не различает загрузку и живую запись".into(),
    );
    check(
        "равный текст, разрыв 20 с → НЕ дубль даже при загрузке",
        !cache::same_phrase(&ph(10.0, 12.0, "Right."), &ph(32.0, 34.0, "Right."), true),
        "склеились легитимные повторы".into(),
    );
    let stt_with_dups = vec![
        ph(49.1125, 54.3525, "we re gonna pick out an outfit"),
        // Дубль, у которого уже есть ОЗВУЧКА: обязан выжить именно он.
        ph(49.5325, 54.7725, "we re gonna pick out an outfit"),
        ph(55.0, 57.0, "next line"),
        // Обратный порядок в файле не должен ломать сворачивание.
        ph(49.1325, 54.3725, "we re gonna pick out an outfit"),
    ];
    let mt_for_dup = vec![CachedPhrase {
        t0: 49.5325,
        t1: 54.7725,
        en: "we re gonna pick out an outfit".into(),
        ru: Some("выберем наряд".into()),
    }];
    let deduped = cache::dedupe_loaded_stt(stt_with_dups.clone(), &mt_for_dup, &[]);
    check("3 дубля свернулись в 1", deduped.len() == 2, format!("{}", deduped.len()));
    check(
        "выжил дубль с переводом",
        deduped.first().map(|p| p.t0) == Some(49.5325),
        format!("{:?}", deduped.first()),
    );
    check(
        "непересекающаяся фраза сохранена",
        deduped.iter().any(|p| (p.t0 - 55.0).abs() < 1e-6),
        format!("{deduped:?}"),
    );
    let deduped_no_mt = cache::dedupe_loaded_stt(stt_with_dups.clone(), &[], &[]);
    check(
        "без перевода/озвучки выживает первая по времени",
        deduped_no_mt.first().map(|p| p.t0) == Some(49.1125),
        format!("{:?}", deduped_no_mt.first()),
    );
    let deduped_with_dub = cache::dedupe_loaded_stt(stt_with_dups, &[], &[49.1325]);
    check(
        "озвучка приоритетнее перевода и времени",
        deduped_with_dub.first().map(|p| p.t0) == Some(49.1325),
        format!("{:?}", deduped_with_dub.first()),
    );

    // --- 4b. Экспорт после Стопа: чтение слоёв с диска ---------------------
    // Раньше export_to брал фразы/манифест из SESSION, а после Стопа он пуст —
    // кнопка «Сохранить» собрала бы ПУСТЫЕ SRT. Теперь читаем с диска по
    // параметрам из KeyMeta, которые пишет start_session.
    println!("\nphrases_of/dub_manifest_of (диск, без SESSION):");
    let ekey = "file:test-export-key";
    // Пока метаданных нет — пусто, без паники.
    check("без метаданных → 0 фраз", cache::phrases_of(ekey).is_empty(), "не пусто".into());
    check("без метаданных → нет манифеста", cache::dub_manifest_of(ekey).is_none(), "есть".into());
    check("без метаданных → duration 0", cache::duration_of(ekey) == 0.0, "не 0".into());
    // Пишем слои так же, как их пишет сессия.
    let layer_stt = serde_json::json!({
        "schema": cache::CACHE_SCHEMA_VERSION, "key": ekey, "stt_model": "parakeet",
        "complete": true, "duration_s": 4.0, "updated_at": 1,
        "phrases": [
            {"t0": 0.0, "t1": 2.0, "en": "hello", "ru": null},
            {"t0": 3.0, "t1": 4.0, "en": "bye", "ru": null}
        ]
    });
    let layer_mt = serde_json::json!({
        "schema": cache::CACHE_SCHEMA_VERSION, "key": ekey, "stt_model": "parakeet",
        "mt_model": "index9b", "prompt_style": "insttrans", "complete": true,
        "updated_at": 1,
        "phrases": [{"t0": 0.0, "t1": 2.0, "en": "hello", "ru": "привет"}]
    });
    cache::write_json_atomic(&cache::stt_file(ekey, "parakeet"), &layer_stt).unwrap();
    cache::write_json_atomic(&cache::mt_file(ekey, "parakeet", "index9b", "insttrans"), &layer_mt).unwrap();
    cache::start_session(ekey, "Test", "parakeet", "index9b", "insttrans", "cosyvoice3-tts-rl", "vh");
    let disk = cache::phrases_of(ekey);
    check("с диска 2 фразы", disk.len() == 2, format!("{}", disk.len()));
    check("перевод слит по t0", disk.first().and_then(|p| p.ru.clone()).as_deref() == Some("привет"), format!("{disk:?}"));
    check("duration по последней фразе", (cache::duration_of(ekey) - 4.0).abs() < 1e-6, format!("{}", cache::duration_of(ekey)));
    // Манифест дубляжа: папка вычисляется из mt_hash/voice_hash в KeyMeta.
    let m = cache::meta(ekey).expect("метаданные ключа после start_session");
    let ddir = cache::dub_dir(ekey, &m.mt_hash, &m.voice_hash, &m.tts_model);
    let manifest = serde_json::json!({
        "schema": cache::CACHE_SCHEMA_VERSION, "key": ekey, "mt_hash": m.mt_hash,
        "voice_hash": m.voice_hash, "tts_model": m.tts_model, "complete": false,
        "updated_at": 1, "entries": [{"t0": 0.0, "t1": 2.0, "dur": 1.8, "file": "p_000000000.wav"}]
    });
    cache::write_json_atomic(&ddir.join("manifest.json"), &manifest).unwrap();
    let dm = cache::dub_manifest_of(ekey);
    check("манифест найден по KeyMeta", dm.as_ref().map(|d| d.entries.len()) == Some(1), format!("{dm:?}"));
    // Экспорт во время просмотра: память сессии свежее диска, но берётся
    // только если сессия про ЭТОТ ключ (иначе чужие фразы уехали бы в файл).
    check(
        "phrases_for_export: сессия этого ключа → память",
        cache::phrases_for_export(ekey).len() == 2,
        format!("{}", cache::phrases_for_export(ekey).len()),
    );
    check(
        "phrases_for_export: чужой ключ → диск (пусто)",
        cache::phrases_for_export("file:some-other-key").is_empty(),
        "вернулись чужие фразы".into(),
    );
    check("пустой манифест → None", {
        let empty_manifest = serde_json::json!({
            "schema": cache::CACHE_SCHEMA_VERSION, "key": ekey, "mt_hash": m.mt_hash,
            "voice_hash": m.voice_hash, "tts_model": m.tts_model, "complete": false,
            "updated_at": 1, "entries": []
        });
        cache::write_json_atomic(&ddir.join("manifest.json"), &empty_manifest).unwrap();
        cache::dub_manifest_of(ekey).is_none()
    }, "пустой манифест вернулся Some".into());
    cache::finish_session();

    // --- 5. Имена файлов /dub/{file} ---------------------------------------
    println!("\nis_dub_file_name (санитайзер маршрута):");
    for (name, want) in [
        ("p_000012345.wav", true),
        ("p_000000000.wav", true),
        ("p_123.wav", false),
        ("p_abcdefgh.wav", false),
        ("p_000012345.mp3", false),
        ("../p_000012345.wav", false),
        ("tts_1.wav", false),
        ("p_000012345.WAV", false),
    ] {
        check(
            &format!("{name} → {want}"),
            is_dub_file_name(name) == want,
            format!("got {}", is_dub_file_name(name)),
        );
    }

    // --- Итог --------------------------------------------------------------
    let _ = std::fs::remove_dir_all(&sb);
    println!();
    if FAILED.load(Ordering::Relaxed) {
        println!("FAILED");
        exit(1);
    }
    println!("ALL PASS");
}
