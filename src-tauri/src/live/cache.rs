//! Слоёный кэш Live-режима (Этап 3, замечания 1–5 ревью спеца).
//!
//! Зачем слои вместо «одной папки на ролик»: ролик 40 мин — это source.mp4
//! ~1.5 ГБ, dub-аудио ~50 МБ, фразы ~100 КБ. Плоский ключ
//! `<sha(video|voice|model|prompt)>` заставлял бы при смене одного голоса
//! заново качать видео и заново гонять STT+MT (диск 3–4×, время 100%). Слои
//! развязывают это: медиа и STT общие для всех голосов и моделей, перевод
//! общий для всех голосов, дубляж зависит от перевода+голоса+TTS.
//!
//! ```text
//! <cache_root>/                     # ~/.deedub/cache/live или config.cache_dir
//!   media/yt_<id>/source.mp4        # скачивается 1 раз, общий
//!   stt/yt_<id>/<stt_model>.json    # фразы STT, общие для LLM и голосов
//!   mt/yt_<id>/<stt>_<mt>_<prompt>.json
//!   dub/yt_<id>/<mt_hash>_<voice_hash>_<tts>/manifest.json + *.wav
//!   keys/yt_<id>.json               # LRU-мета (last_access, размер)
//!   cache_index.json                # url -> key для сайтов без канон. ID
//! ```
//!
//! **`final.mp4` в кэше не хранится**: мукс `-c:v copy` + микс аудио + SRT
//! занимает секунды, а второй гигабайт видео на каждый ролик — нет. Кнопка
//! «Сохранить на диск» собирает файл сразу в выбранную папку через общий с
//! офлайн-пайплайном `output::mux_to_path`.
//!
//! **Ключ кэша не содержит версию приложения** (иначе любой минорный фикс UI
//! обнулял бы весь кэш): только `CACHE_SCHEMA_VERSION`, платформа и ID.
//! Поднимать константу — только при смене ФОРМАТА данных на диске.
//!
//! Всё, что здесь есть, — чистые функции над путями и JSON: тест-бинарь
//! (`build_test_cache.bat`) гоняет их без Tauri и без сети.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Версия формата кэша на диске. НЕ версия приложения: приложение обновляется
/// каждую сборку (YY.M.P), а формат меняется редко. Поднимать только когда
/// старые файлы перестают читаться.
pub const CACHE_SCHEMA_VERSION: u32 = 1;

const INDEX_FILE: &str = "cache_index.json";

// --- Канонизация URL -------------------------------------------------------

/// Канонический ключ ролика без единого запуска yt-dlp.
///
/// YouTube: `watch?v=ID`, `youtu.be/ID`, `/shorts/ID`, `/live/ID`, `/embed/ID`
/// (ID — 11 символов `[A-Za-z0-9_-]`). Twitch: `/videos/<id>` → VOD; живой
/// канал ID не имеет и в кэш не кладётся (у стрима нет «готового ролика»).
/// Прочие ссылки — `None`: для них работает idx-фолбэк (`resolve_key`).
pub fn canonical_key(url: &str) -> Option<String> {
    let u = url.trim();
    // Регистр ИЩЕМ по lowercase-копии, но ID режем из ОРИГИНАЛА: ID YouTube
    // регистрозависим (`dQw4w9WgXcQ` ≠ `dqw4w9wgxcq`), и приведение к нижнему
    // регистру склеило бы разные ролики в один ключ кэша (нашёл test-cache).
    let lower = u.to_ascii_lowercase();
    // Индекс вхождении маркера одинаков в `lower` и `u` (ASCII-lowercase
    // сохраняет длину в байтах), поэтому смещения переносимы.
    let mark = |marker: &str| -> Option<usize> { lower.find(marker).map(|i| i + marker.len()) };

    // youtu.be/<id>
    if let Some(pos) = mark("youtu.be/") {
        let id = u[pos..].split(['?', '&', '/', '#']).next().unwrap_or("");
        if let Some(id) = valid_youtube_id(id) {
            return Some(format!("yt:{id}"));
        }
    }

    let is_youtube = lower.contains("youtube.com/") || lower.contains("youtube-nocookie.com/");
    if is_youtube {
        // /watch?v=<id>&...
        if let Some(pos) = mark("watch?") {
            for pair in u[pos..].split(['&', '#', '?']) {
                if let Some((k, v)) = pair.split_once('=') {
                    if k.eq_ignore_ascii_case("v") {
                        if let Some(id) = valid_youtube_id(v) {
                            return Some(format!("yt:{id}"));
                        }
                    }
                }
            }
        }
        // /shorts/<id> | /live/<id> | /embed/<id>
        for marker in ["/shorts/", "/live/", "/embed/", "/v/"] {
            if let Some(pos) = mark(marker) {
                let id = u[pos..].split(['?', '&', '/', '#']).next().unwrap_or("");
                if let Some(id) = valid_youtube_id(id) {
                    return Some(format!("yt:{id}"));
                }
            }
        }
        return None;
    }

    // twitch.tv/videos/<digits>
    if lower.contains("twitch.tv/") {
        if let Some(pos) = mark("/videos/") {
            let id = u[pos..].split(['?', '&', '/', '#']).next().unwrap_or("");
            if !id.is_empty() && id.chars().all(|c| c.is_ascii_digit()) {
                return Some(format!("tw:{id}"));
            }
        }
        return None;
    }

    None
}

fn valid_youtube_id(s: &str) -> Option<&str> {
    let s = s.trim();
    if s.len() == 11 && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        Some(s)
    } else {
        None
    }
}

/// Ключ локального файла. Хэш по имени+размеру+mtime, а не по содержимому:
/// чтение 1.5 ГБ ради ключа — это секунды диска на каждом старте, а
/// (name,size,mtime) меняется ровно тогда, когда меняется сам файл.
pub fn file_key(path: &Path) -> String {
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let meta = std::fs::metadata(path).ok();
    let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
    let mtime = meta
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("file:{}", hash_str(&format!("{name}|{size}|{mtime}")))
}

/// Первые 16 hex SHA-256 строки. Полный хэш для ключей не нужен, а короткий
/// читаем глазами в имени папки.
pub fn hash_str(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    hex16(&h.finalize())
}

/// Хэш содержимого файла (voice.wav — эксперт требует именно содержимое:
/// переименование/перезапись файла не должны врать кэшу). None при ошибке
/// чтения — вызывающий решает, отключить кэш дубляжа или посчитать «пустым».
pub fn hash_file(path: &Path) -> Option<String> {
    let mut f = std::fs::File::open(path).ok()?;
    let mut h = Sha256::new();
    std::io::copy(&mut f, &mut h).ok()?;
    Some(hex16(&h.finalize()))
}

fn hex16(digest: &[u8]) -> String {
    digest.iter().take(8).map(|b| format!("{b:02x}")).collect()
}

// --- Корень и слои ---------------------------------------------------------

/// Корень кэша: `config.cache_dir`, иначе постоянная папка данных приложения
/// (`~/.deedub/cache/live`). **Не `temp/`**: кэш должен переживать перезапуск
/// (temp/ чистится), а многогигабайтный мусор в системном %TEMP% запрещён
/// core §1.2.
///
/// По умолчанию кэш уводится с системного диска: [`default_root`] выбирает
/// фиксированный диск с наибольшим свободным местом (C: — только если других
/// нет). Явный `cache_dir` в настройках и env `DEEDUB_CACHE_DIR` важнее.
///
/// Резолв кэшируется: слой спрашивается на каждую фразу, а `config::load()` —
/// чтение файла с диска. `cache_dir` меняется только в настройках, и те зовут
/// [`refresh_root`].
static ROOT_CACHE: Mutex<Option<PathBuf>> = Mutex::new(None);

pub fn root() -> PathBuf {
    let mut g = ROOT_CACHE.lock().unwrap();
    if let Some(p) = g.as_ref() {
        return p.clone();
    }
    // Env-переопределение — как у остальных наших тумблеров (DEEDUB_TTS_PRESET,
    // DEEDUB_LIVE_MUTE): тест-бинарник и headless-прогоны не должны писать в
    // настоящий кэш юзера (~/.deedub). Без этого test-cache оставлял в нём
    // мусорные ключи, и повторный прогон видел «уже закэшировано».
    let env_dir = std::env::var("DEEDUB_CACHE_DIR").ok().filter(|s| !s.trim().is_empty());
    let cfg = crate::config::load();
    let root = match env_dir {
        Some(p) => PathBuf::from(p),
        None => match cfg.cache_dir.as_deref() {
            Some(p) if !p.trim().is_empty() => PathBuf::from(p),
            _ => default_root(),
        },
    };
    if let Err(e) = std::fs::create_dir_all(&root) {
        log::warn!("Cache: не создать корень {}: {e}", root.display());
    }
    *g = Some(root.clone());
    root
}

/// Корень кэша по умолчанию, когда пользователь не выбрал папку.
///
/// Сначала — фиксированный диск с наибольшим свободным местом (кроме C:),
/// подкаталог `DeeDubCache/live`; если другого диска нет — прежний
/// `~/.deedub/cache/live`. Так кэш роликов (гигабайты) не съедает системный
/// диск, а на однодисковой машине поведение не меняется.
fn default_root() -> PathBuf {
    match best_cache_drive() {
        Some(drive) => drive.join("DeeDubCache").join("live"),
        None => crate::config::config_path().join("cache").join("live"),
    }
}

/// Фиксированный не-системный диск с наибольшим свободным местом.
/// `None` — Windows-API недоступен, других дисков нет или все они не фиксированные.
#[cfg(windows)]
fn best_cache_drive() -> Option<PathBuf> {
    use windows_sys::Win32::Storage::FileSystem::{
        GetDiskFreeSpaceExW, GetDriveTypeW, GetLogicalDrives,
    };

    /// `DRIVE_FIXED` из Win32 (лежит в `System::WindowsProgramming`, ради одной
    /// константы тянуть фичу не хочется).
    const DRIVE_FIXED: u32 = 3;

    let mask = unsafe { GetLogicalDrives() };
    if mask == 0 {
        return None;
    }
    let mut best: Option<(u64, PathBuf)> = None;
    for i in 0..26u32 {
        if mask & (1 << i) == 0 {
            continue;
        }
        let letter = (b'A' + i as u8) as char;
        if letter.eq_ignore_ascii_case(&'C') {
            continue; // системный диск не выбираем, пока есть альтернатива
        }
        let root = format!("{letter}:\\");
        let wide: Vec<u16> = root.encode_utf16().chain(std::iter::once(0)).collect();
        // Только локальные фиксированные диски: сетевые/съёмные/оптические
        // могут исчезнуть вместе с кэшем.
        if unsafe { GetDriveTypeW(wide.as_ptr()) } != DRIVE_FIXED {
            continue;
        }
        let mut free = 0u64;
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if ok == 0 {
            continue;
        }
        if best.as_ref().map_or(true, |(best_free, _)| free > *best_free) {
            best = Some((free, PathBuf::from(root)));
        }
    }
    best.map(|(_, drive)| drive)
}

#[cfg(not(windows))]
fn best_cache_drive() -> Option<PathBuf> {
    None
}

/// Сбросить закэшированный корень (после смены `cache_dir` в настройках).
pub fn refresh_root() {
    *ROOT_CACHE.lock().unwrap() = None;
}

/// `yt:dQw4w9WgXcQ` → `yt_dQw4w9WgXcQ` (безопасное имя папки на NTFS).
pub fn dir_name(key: &str) -> String {
    let s: String = key
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();
    if s.is_empty() {
        "unknown".into()
    } else {
        s
    }
}

/// Имя слоя-файла: модели и стиль промпта приходят строками с путями и
/// пробелами — в имени файла им не место.
fn layer_name(s: &str) -> String {
    let base = Path::new(s)
        .file_stem()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| s.to_string());
    let cleaned: String = base
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '.' { c } else { '_' })
        .collect();
    if cleaned.is_empty() {
        "default".into()
    } else {
        cleaned
    }
}

pub fn media_file(key: &str) -> PathBuf {
    root().join("media").join(dir_name(key)).join("source.mp4")
}

pub fn stt_file(key: &str, stt_model: &str) -> PathBuf {
    root()
        .join("stt")
        .join(dir_name(key))
        .join(format!("{}.json", layer_name(stt_model)))
}

pub fn mt_file(key: &str, stt_model: &str, mt_model: &str, prompt: &str) -> PathBuf {
    root().join("mt").join(dir_name(key)).join(format!(
        "{}_{}_{}.json",
        layer_name(stt_model),
        layer_name(mt_model),
        layer_name(prompt)
    ))
}

/// Папка дубляжа: зависит от перевода (mt_hash), содержимого голоса
/// (voice_hash) и TTS-модели. Смена голоса не трогает остальные слои.
pub fn dub_dir(key: &str, mt_hash: &str, voice_hash: &str, tts_model: &str) -> PathBuf {
    root().join("dub").join(dir_name(key)).join(format!(
        "{}_{}_{}",
        layer_name(mt_hash),
        layer_name(voice_hash),
        layer_name(tts_model)
    ))
}

fn meta_file(key: &str) -> PathBuf {
    root().join("keys").join(format!("{}.json", dir_name(key)))
}

/// Удалить все слои ключа (LRU-вытеснение). Кэш индекса не трогаем: запись
/// `url -> key` остаётся, следующий заход просто пересоберёт слои.
pub fn purge_key(key: &str) {
    let d = dir_name(key);
    for layer in ["media", "stt", "mt", "dub"] {
        let p = root().join(layer).join(&d);
        if p.exists() {
            if let Err(e) = std::fs::remove_dir_all(&p) {
                log::warn!("Cache: не удалить {}: {e}", p.display());
            }
        }
    }
    let m = meta_file(key);
    if m.exists() {
        let _ = std::fs::remove_file(&m);
    }
}

// --- Атомарная запись JSON -------------------------------------------------

/// Запись во временный `.tmp` рядом с целью + rename. Крэш посреди записи
/// оставляет `.tmp` (мусор), а не битый манифест: читатель видит либо старый
/// полный файл, либо новый полный. На Windows rename заменяет существующий
/// файл (MOVEFILE_REPLACE_EXISTING).
pub fn write_json_atomic<T: Serialize>(path: &Path, v: &T) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("json.tmp");
    let bytes = serde_json::to_vec_pretty(v)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

pub fn read_json<T: DeserializeOwned>(path: &Path) -> Option<T> {
    let bytes = std::fs::read(path).ok()?;
    match serde_json::from_slice(&bytes) {
        Ok(v) => Some(v),
        Err(e) => {
            log::warn!("Cache: битый JSON {}: {e} — считаю слой отсутствующим", path.display());
            None
        }
    }
}

// --- Фразы (стороны STT и MT) ----------------------------------------------

/// Фраза в кэше. `ru = None` — STT-слой (перевода ещё нет), `Some` — слой MT.
/// Схема одна на оба слоя: MT-файл — это те же фразы с заполненным `ru`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct CachedPhrase {
    pub t0: f64,
    pub t1: f64,
    pub en: String,
    #[serde(default)]
    pub ru: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SttLayer {
    pub schema: u32,
    pub key: String,
    pub stt_model: String,
    pub complete: bool,
    pub duration_s: f64,
    pub updated_at: u64,
    pub phrases: Vec<CachedPhrase>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct MtLayer {
    pub schema: u32,
    pub key: String,
    pub stt_model: String,
    pub mt_model: String,
    pub prompt_style: String,
    pub complete: bool,
    pub updated_at: u64,
    pub phrases: Vec<CachedPhrase>,
}

// --- LRU и пин активной сессии ---------------------------------------------

/// Ключ, который сейчас смотрится/пишется: LRU-чистка его не трогает.
/// Один активный ролик на приложение — сессия live тоже одна.
static PINNED: Mutex<Option<String>> = Mutex::new(None);

pub fn pin(key: Option<&str>) {
    *PINNED.lock().unwrap() = key.map(|s| s.to_string());
}

pub fn pinned() -> Option<String> {
    PINNED.lock().unwrap().clone()
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct KeyMeta {
    pub schema: u32,
    pub key: String,
    pub title: String,
    /// Исходная ссылка (VOD). Нужна кнопке «Сохранить на диск»: если source.mp4
    /// ещё не скачан в кэш, его докачиваем по этой ссылке, а не просим юзера
    /// заново вставить URL.
    #[serde(default)]
    pub url: String,
    /// Локальный исходник (file-режим): кэшу не нужно копировать гигабайты —
    /// мукс идёт прямо из файла юзера.
    #[serde(default)]
    pub source_path: String,
    /// Параметры слоёв: по ним «Сохранить на диск» находит файлы слоёв на
    /// диске, даже если сессия уже закрыта (иначе экспорт после Стопа
    /// собирал бы ПУСТЫЕ SRT — SESSION обнулён).
    #[serde(default)]
    pub stt_model: String,
    #[serde(default)]
    pub mt_model: String,
    #[serde(default)]
    pub prompt_style: String,
    #[serde(default)]
    pub tts_model: String,
    #[serde(default)]
    pub mt_hash: String,
    #[serde(default)]
    pub voice_hash: String,
    /// Unix-время последнего обращения (LRU-порядок).
    pub last_access: u64,
    pub size_bytes: u64,
    /// Длительность источника в секундах (yt-dlp `duration` для VOD, ffprobe
    /// для локального файла). Нужна для процентов прогресса, холста
    /// dub-дорожки и политики пребуфера. 0 — неизвестна.
    #[serde(default)]
    pub duration_s: f64,
    /// Перевод зафиксирован как полный (`mark_mt_complete`). Отдельный флаг от
    /// `complete`: полный перевод и наличие источника приходят в разное время
    /// (source.mp4 докачивается фоном), а «готов к экспорту/игре из кэша» —
    /// это ИХ произведение. Хранить только `complete` значило бы навсегда
    /// потерять факт «перевод готов», если source приехал позже.
    #[serde(default)]
    pub mt_complete: bool,
    /// Все слои собраны (source + полный перевод) — кнопка «Сохранить»
    /// активна, ролик играется из кэша без движков.
    #[serde(default)]
    pub complete: bool,
}

pub fn now_epoch() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Отметить обращение к ключу (LRU). Размер пересчитывается по диску.
pub fn touch(key: &str, title: &str) {
    let mut m: KeyMeta = read_json(&meta_file(key)).unwrap_or_default();
    m.schema = CACHE_SCHEMA_VERSION;
    m.key = key.to_string();
    if !title.trim().is_empty() {
        m.title = title.to_string();
    }
    m.last_access = now_epoch();
    m.size_bytes = key_size(key);
    let _ = write_json_atomic(&meta_file(key), &m);
}

/// Привязать к ключу источник: ссылку VOD или путь локального файла. Пишется
/// один раз на старте сессии — кнопка «Сохранить на диск» берёт источник отсюда.
pub fn set_source(key: &str, url: &str, source_path: &str) {
    let mut m: KeyMeta = read_json(&meta_file(key)).unwrap_or_default();
    m.schema = CACHE_SCHEMA_VERSION;
    m.key = key.to_string();
    if !url.trim().is_empty() {
        m.url = url.to_string();
    }
    if !source_path.trim().is_empty() {
        m.source_path = source_path.to_string();
    }
    if m.last_access == 0 {
        m.last_access = now_epoch();
    }
    let _ = write_json_atomic(&meta_file(key), &m);
}

pub fn set_complete(key: &str, complete: bool) {
    let mut m: KeyMeta = read_json(&meta_file(key)).unwrap_or_default();
    m.schema = CACHE_SCHEMA_VERSION;
    m.key = key.to_string();
    m.complete = complete;
    if m.last_access == 0 {
        m.last_access = now_epoch();
    }
    let _ = write_json_atomic(&meta_file(key), &m);
}

/// Перевод полный (MT-слой зафиксирован). `complete` пересчитывается от
/// наличия источника: у VOD source.mp4 может доехать позже перевода, и
/// раньше `complete` так и оставался false навсегда — кнопка не загоралась,
/// кэш-воспроизведение не включалось.
pub fn set_mt_complete(key: &str) {
    let mut m: KeyMeta = read_json(&meta_file(key)).unwrap_or_default();
    m.schema = CACHE_SCHEMA_VERSION;
    m.key = key.to_string();
    m.mt_complete = true;
    m.complete = m.complete || media_file(key).is_file() || meta_source_exists(key);
    if m.last_access == 0 {
        m.last_access = now_epoch();
    }
    let _ = write_json_atomic(&meta_file(key), &m);
}

/// source.mp4 появился в кэше (докачался фоном). Если перевод уже полный —
/// ролик стал `complete`. Возвращает true, если complete только что включился.
pub fn set_source_cached(key: &str) -> bool {
    let mut m: KeyMeta = read_json(&meta_file(key)).unwrap_or_default();
    if m.mt_complete && !m.complete {
        m.schema = CACHE_SCHEMA_VERSION;
        m.key = key.to_string();
        m.complete = true;
        if m.last_access == 0 {
            m.last_access = now_epoch();
        }
        let _ = write_json_atomic(&meta_file(key), &m);
        return true;
    }
    false
}

pub fn meta(key: &str) -> Option<KeyMeta> {
    read_json(&meta_file(key))
}

pub fn dir_size(path: &Path) -> u64 {
    let mut total = 0u64;
    let rd = match std::fs::read_dir(path) {
        Ok(r) => r,
        Err(_) => return 0,
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            total += dir_size(&p);
        } else if let Ok(m) = e.metadata() {
            total += m.len();
        }
    }
    total
}

/// Сколько занимают ВСЕ слои ключа (media+stt+mt+dub).
pub fn key_size(key: &str) -> u64 {
    let d = dir_name(key);
    ["media", "stt", "mt", "dub"]
        .iter()
        .map(|l| {
            let p = root().join(l).join(&d);
            if p.exists() { dir_size(&p) } else { 0 }
        })
        .sum()
}

/// `key_size` с TTL: рекурсивный обход папки на каждый poll статуса (1 Гц) —
/// это тысячи `stat` на ролике в 1.5 ГБ. Размер нужен только для индикатора,
/// пятисекундной свежести достаточно.
static SIZE_CACHE: Mutex<Option<(String, u64, Instant)>> = Mutex::new(None);

pub fn key_size_cached(key: &str, max_age: Duration) -> u64 {
    {
        let g = SIZE_CACHE.lock().unwrap();
        if let Some((k, sz, at)) = g.as_ref() {
            if k == key && at.elapsed() < max_age {
                return *sz;
            }
        }
    }
    let sz = key_size(key);
    *SIZE_CACHE.lock().unwrap() = Some((key.to_string(), sz, Instant::now()));
    sz
}

#[derive(Debug, Default, Clone)]
pub struct EvictReport {
    pub freed_bytes: u64,
    pub removed: Vec<String>,
}

/// LRU-вытеснение до лимита `max_gb` (0 = без лимита). Пиннутый ключ не
/// удаляется никогда — иначе чистка посреди просмотра убила бы source.mp4
/// под работающим плеером.
pub fn evict_to_limit(max_gb: f64) -> EvictReport {
    let mut report = EvictReport::default();
    if max_gb <= 0.0 {
        return report;
    }
    let limit = (max_gb * 1024.0 * 1024.0 * 1024.0) as u64;
    let mut metas: Vec<KeyMeta> = Vec::new();
    let keys_dir = root().join("keys");
    if let Ok(rd) = std::fs::read_dir(&keys_dir) {
        for e in rd.flatten() {
            if let Some(m) = read_json::<KeyMeta>(&e.path()) {
                metas.push(m);
            }
        }
    }
    let pinned = pinned();
    let mut total: u64 = metas.iter().map(|m| key_size(&m.key)).sum();
    if total <= limit {
        return report;
    }
    metas.sort_by_key(|m| m.last_access);
    for m in metas {
        if total <= limit {
            break;
        }
        if Some(&m.key) == pinned.as_ref() {
            continue;
        }
        let sz = key_size(&m.key);
        purge_key(&m.key);
        total = total.saturating_sub(sz);
        report.freed_bytes += sz;
        log::info!("Cache: LRU вытеснил {} ({:.1} МБ)", m.key, sz as f64 / 1048576.0);
        report.removed.push(m.key);
    }
    report
}

// --- Индекс URL → ключ (для сайтов без канонического ID) --------------------

#[derive(Serialize, Deserialize, Clone, Debug)]
struct UrlIndex {
    #[serde(default)]
    schema: u32,
    #[serde(default)]
    urls: BTreeMap<String, String>,
}

fn read_index() -> UrlIndex {
    read_json::<UrlIndex>(&root().join(INDEX_FILE)).unwrap_or(UrlIndex {
        schema: CACHE_SCHEMA_VERSION,
        urls: BTreeMap::new(),
    })
}

/// Ключ для произвольной ссылки: канонический ID, иначе запись в
/// `cache_index.json` (стабильна между запусками), иначе новый `url:<hash>`.
pub fn resolve_key(url: &str) -> String {
    if let Some(k) = canonical_key(url) {
        return k;
    }
    let url = url.trim();
    let mut idx = read_index();
    if let Some(k) = idx.urls.get(url) {
        return k.clone();
    }
    let key = format!("url:{}", hash_str(url));
    idx.schema = CACHE_SCHEMA_VERSION;
    idx.urls.insert(url.to_string(), key.clone());
    if let Err(e) = write_json_atomic(&root().join(INDEX_FILE), &idx) {
        log::warn!("Cache: не записать индекс: {e}");
    }
    key
}

// --- Публичный снимок для фронта -------------------------------------------

#[derive(Serialize, Clone, Debug, Default)]
pub struct CacheStatus {
    pub key: String,
    pub source_cached: bool,
    pub stt_cached: bool,
    pub mt_cached: bool,
    pub meta: Option<KeyMeta>,
    pub size_bytes: u64,
}

pub fn status(key: &str, stt_model: &str, mt_model: &str, prompt: &str) -> CacheStatus {
    CacheStatus {
        key: key.to_string(),
        source_cached: media_file(key).is_file(),
        stt_cached: stt_file(key, stt_model).is_file(),
        mt_cached: mt_file(key, stt_model, mt_model, prompt).is_file(),
        meta: meta(key),
        size_bytes: key_size(key),
    }
}

// --- Сессионный слой: запись по ходу просмотра -----------------------------

/// Запись дубляжа одной фразы: файл в папке dub-слоя + тайминг.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DubEntry {
    pub t0: f64,
    pub t1: f64,
    pub dur: f64,
    pub file: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct DubManifest {
    pub schema: u32,
    pub key: String,
    pub mt_hash: String,
    pub voice_hash: String,
    pub tts_model: String,
    pub complete: bool,
    pub updated_at: u64,
    pub entries: Vec<DubEntry>,
}

/// Состояние записи текущей сессии. Держит всё в памяти и сбрасывает на диск
/// пачками: запись JSON на каждую фразу — это fsync-и на каждые 3 секунды
/// речи, а потеря максимум 10 фраз при крэше не страшна (слой перезапишется).
pub struct SessionCache {
    pub key: String,
    pub title: String,
    pub stt_model: String,
    pub mt_model: String,
    pub prompt: String,
    pub tts_model: String,
    pub mt_hash: String,
    pub voice_hash: String,
    pub stt: Vec<CachedPhrase>,
    pub mt: Vec<CachedPhrase>,
    pub dub: Vec<DubEntry>,
    stt_dirty: usize,
    mt_dirty: usize,
    dub_dirty: usize,
    /// STT дочитал источник до EOF (`mark_stt_complete`). На старте берётся из
    /// `SttLayer.complete` ДИСКА: полнота привязана к слою текущей модели, а не
    /// к общему флагу KeyMeta (иначе смена модели давала ложный хит).
    pub stt_complete: bool,
    /// Источник аудио закончился, новых фраз НЕ будет (STT-поток вышел по EOF
    /// или обрыву WS). Не то же, что `stt_complete`: гейт полноты может не
    /// признать ролик полным (аудио-дорожка короче контейнера/длительности из
    /// метаданных), но держать движки уже незачем — прогрев обязан освободить
    /// VRAM, когда всё распознанное переведено и озвучено (инцидент 04.12.26:
    /// MT/dub 2536 из 2546 с, а `mt_complete=false` держал LLM+TTS в VRAM).
    pub stt_eof: bool,
    /// MT-слой зафиксирован как полный (идемпотентный `mark_mt_complete`).
    pub mt_complete: bool,
    /// Дубляж покрывает все переведённые фразы (`DubManifest.complete`).
    pub dub_complete: bool,
    /// Горизонты (максимальный `t1`) — O(1)-агрегаты для статуса и политики
    /// прогрева: пересчитывать `last()` по тысячам фраз на каждый poll нельзя.
    pub stt_horizon: f64,
    pub mt_horizon: f64,
    pub dub_horizon: f64,
    /// Курсор MT-очереди: всё до него переведено (или помечено SKIP_MARKER).
    mt_cursor: usize,
}

static SESSION: Mutex<Option<SessionCache>> = Mutex::new(None);

// --- Пробуждение MT-воркера -------------------------------------------------
//
// MT в vod|file читает очередь ИЗ КЭША (SttLayer \ MtLayer), а не из mpsc:
// после рестарта и при `stt_complete` mpsc пуст навсегда, и переведённые
// фразы не появлялись. `record_stt` будит воркер, чтобы он не ждал таймаут.

static STT_SEQ: Mutex<u64> = Mutex::new(0);
static STT_CV: Condvar = Condvar::new();

fn bump_stt_seq() {
    *STT_SEQ.lock().unwrap() += 1;
    STT_CV.notify_all();
}

/// Текущий номер изменения STT-слоя (для `wait_stt`).
pub fn stt_seq() -> u64 {
    *STT_SEQ.lock().unwrap()
}

/// Подождать новую STT-фразу не дольше `timeout`. Возвращает true, если
/// слой менялся (есть шанс, что появилась работа).
pub fn wait_stt(seq: u64, timeout: Duration) -> bool {
    let g = STT_SEQ.lock().unwrap();
    let (g, _) = STT_CV
        .wait_timeout_while(g, timeout, |s| *s == seq)
        .unwrap_or_else(|e| e.into_inner());
    *g != seq
}

/// Следующая фраза STT без перевода. Порядок — таймлайн. `None` — очередь
/// пуста (все распознанные фразы переведены или помечены).
pub fn next_mt_job() -> Option<(f64, f64, String)> {
    let mut g = SESSION.lock().unwrap();
    let s = g.as_mut()?;
    while s.mt_cursor < s.stt.len() {
        let p = &s.stt[s.mt_cursor];
        let done = s.mt.iter().any(|m| (m.t0 - p.t0).abs() < 1e-3);
        if done {
            s.mt_cursor += 1;
            continue;
        }
        return Some((p.t0, p.t1, p.en.clone()));
    }
    None
}

/// Есть ли у STT-фразы перевод (для политики прогрева).
pub fn mt_covers(t0: f64) -> bool {
    let g = SESSION.lock().unwrap();
    g.as_ref()
        .map(|s| s.mt.iter().any(|m| (m.t0 - t0).abs() < 1e-3))
        .unwrap_or(false)
}

/// Следующая фраза для ОЗВУЧКИ (правило спеца, ТЗ 2.4 — без планировщика):
/// сначала окно `[playhead - behind, playhead + ahead]`, внутри окна — по
/// возрастанию t0. `backfill` — разрешён ли бэкфилл с начала, когда в окне
/// работы нет. Политика прогрева выключает его в режиме `Catchup`: юзер
/// смотрит, перевод не догнал его окно, и TTS не имеет права забирать GPU
/// у STT/MT. В `Bulk` бэкфилл разрешён — ролик догревается целиком.
pub fn next_dub_job(
    playhead: Option<f64>,
    behind: f64,
    ahead: f64,
    backfill: bool,
) -> Option<(f64, f64, String)> {
    let g = SESSION.lock().unwrap();
    let s = g.as_ref()?;
    let has_dub = |t0: f64| s.dub.iter().any(|e| (e.t0 - t0).abs() < 1e-3);
    let pending = || {
        s.mt.iter()
            .filter(|p| p.ru.as_deref().map(|r| !r.trim().is_empty()).unwrap_or(false))
            .filter(|p| !has_dub(p.t0))
    };
    if let Some(ph) = playhead {
        let lo = (ph - behind).max(0.0);
        let hi = ph + ahead;
        if let Some(p) = pending().filter(|p| p.t0 >= lo && p.t0 <= hi).min_by(|a, b| {
            a.t0.partial_cmp(&b.t0).unwrap_or(std::cmp::Ordering::Equal)
        }) {
            return Some((p.t0, p.t1, p.ru.clone().unwrap_or_default()));
        }
    }
    if !backfill {
        return None;
    }
    pending()
        .min_by(|a, b| a.t0.partial_cmp(&b.t0).unwrap_or(std::cmp::Ordering::Equal))
        .map(|p| (p.t0, p.t1, p.ru.clone().unwrap_or_default()))
}

/// Зарегистрировать WAV, который воркер УЖЕ записал в dub-слой (bulk пишет
/// напрямую, без копирования через `record_dub`). Файл обязан лежать по
/// имени `p_<t0ms>.wav` — по нему его найдёт манифест и `/dub/{file}`.
pub fn record_dub_in_place(t0: f64, t1: f64, dur: f64) -> bool {
    let mut g = SESSION.lock().unwrap();
    let Some(s) = g.as_mut() else { return false };
    let fname = format!("p_{:08}.wav", (t0 * 1000.0).round() as u64);
    let path = dub_dir(&s.key, &s.mt_hash, &s.voice_hash, &s.tts_model).join(&fname);
    if !path.is_file() {
        return false;
    }
    if !s.dub.iter().any(|e| (e.t0 - t0).abs() < 1e-3) {
        s.dub.push(DubEntry { t0, t1, dur, file: fname });
        s.dub_horizon = s.dub_horizon.max(t1.max(t0));
        s.dub_dirty += 1;
        if s.dub_dirty >= 10 {
            flush_dub(s);
        }
    }
    true
}

/// Токены текста для сравнения фраз: нижний регистр, буквы/цифры.
fn text_tokens(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect()
}

fn token_jaccard(a: &[String], b: &[String]) -> f64 {
    use std::collections::HashSet;
    let sa: HashSet<&String> = a.iter().collect();
    let sb: HashSet<&String> = b.iter().collect();
    let union = sa.union(&sb).count();
    if union == 0 {
        0.0
    } else {
        sa.intersection(&sb).count() as f64 / union as f64
    }
}

fn token_containment(a: &[String], b: &[String]) -> f64 {
    use std::collections::HashSet;
    let sa: HashSet<&String> = a.iter().collect();
    let sb: HashSet<&String> = b.iter().collect();
    let min = sa.len().min(sb.len());
    if min == 0 {
        0.0
    } else {
        sa.intersection(&sb).count() as f64 / min as f64
    }
}

/// Дубль ли это — одна и та же речь в двух проходах STT. Только по времени
/// судить нельзя: два спикера говорят одновременно («Just don't get arrested»
/// и «Is it legal to be nude here?» перекрываются на 2.5 с, разные тексты), а
/// streaming-redecode выдаёт ту же фразу со сдвигом на доли секунды/секунды.
/// Поэтому время — необходимое условие, текст — решающее:
/// - тексты равны и есть перекрытие → дубль (redecode; YT-слой: 66 пар);
/// - перекрытие > 50% короткой фразы и тексты почти совпадают/один вложен в
///   другой → дубль (перегруппировка границ; YT-слой: 28 пар);
/// - перекрытия нет, но тексты равны и разрыв ≤ 15 с → дубль ТОЛЬКО при
///   загрузке (`allow_gap`): старые версии писали второй проход с дрейфом
///   таймкодов (FILE-слой: «We'll do some photos» 136.5-141 vs 143-147.5).
///   В живом `record_stt` такого быть не может, а глотать настоящие повторы
///   («No. No.» через паузу) нельзя.
pub fn same_phrase(a: &CachedPhrase, b: &CachedPhrase, allow_gap: bool) -> bool {
    let ta = text_tokens(&a.en);
    let tb = text_tokens(&b.en);
    let same_text = !ta.is_empty() && ta == tb;
    let overlap = a.t1.min(b.t1) - a.t0.max(b.t0);
    if overlap > 0.0 {
        if same_text {
            return true;
        }
        let min_dur = (a.t1 - a.t0).min(b.t1 - b.t0);
        if min_dur <= 0.0 {
            return false;
        }
        let ratio = overlap / min_dur;
        return ratio > 0.5
            && (token_jaccard(&ta, &tb) >= 0.5 || token_containment(&ta, &tb) >= 0.8);
    }
    if allow_gap && same_text {
        let gap = a.t0.max(b.t0) - a.t1.min(b.t1);
        return gap <= 15.0;
    }
    false
}

/// Свернуть дубли, уже накопленные в STT-слое (старые версии писали их при
/// каждом перезаходе, потому что STT начинался с нуля). Выжившую фразу
/// выбираем по объёму уже сделанной работы: озвучка > перевод > первая по
/// времени — иначе таймлайн потеряет готовый WAV/перевод и всё пересчитается.
pub fn dedupe_loaded_stt(
    stt: Vec<CachedPhrase>,
    mt: &[CachedPhrase],
    dub_t0s: &[f64],
) -> Vec<CachedPhrase> {
    let has_mt = |p: &CachedPhrase| mt.iter().any(|m| (m.t0 - p.t0).abs() < 1e-3);
    let has_dub = |p: &CachedPhrase| dub_t0s.iter().any(|t| (t - p.t0).abs() < 1e-3);
    let rank = |p: &CachedPhrase| (has_dub(p) as u8) * 2 + has_mt(p) as u8;
    let mut sorted = stt;
    sorted.sort_by(|a, b| a.t0.partial_cmp(&b.t0).unwrap_or(std::cmp::Ordering::Equal));
    let mut out: Vec<CachedPhrase> = Vec::with_capacity(sorted.len());
    for p in sorted {
        if let Some(i) = out.iter().position(|q| same_phrase(q, &p, true)) {
            if rank(&p) > rank(&out[i]) {
                out[i] = p;
            }
            continue;
        }
        out.push(p);
    }
    out
}

/// Открыть сессию кэша для ключа. Существующие слои подхватываются в память,
/// чтобы (а) не терять уже посчитанное, (б) отдать его фронту при повторном
/// открытии ролика. `voice_hash` — хэш СОДЕРЖИМОГО voice.wav (эксперт:
/// переименование/перезапись файла не должны врать кэшу).
pub fn start_session(
    key: &str,
    title: &str,
    stt_model: &str,
    mt_model: &str,
    prompt: &str,
    tts_model: &str,
    voice_hash: &str,
) {
    let stt_layer: Option<SttLayer> = read_json::<SttLayer>(&stt_file(key, stt_model))
        .filter(|l| l.schema == CACHE_SCHEMA_VERSION && l.stt_model == stt_model);
    let stt: Vec<CachedPhrase> = stt_layer.as_ref().map(|l| l.phrases.clone()).unwrap_or_default();
    let mut stt_complete = stt_layer.as_ref().map(|l| l.complete).unwrap_or(false);
    let mt_layer: Option<MtLayer> = read_json::<MtLayer>(&mt_file(key, stt_model, mt_model, prompt))
        .filter(|l| {
            l.schema == CACHE_SCHEMA_VERSION
                && l.stt_model == stt_model
                && l.mt_model == mt_model
                && l.prompt_style == prompt
        });
    let mt: Vec<CachedPhrase> = mt_layer.as_ref().map(|l| l.phrases.clone()).unwrap_or_default();
    let mut mt_complete = mt_layer.as_ref().map(|l| l.complete).unwrap_or(false);
    let mt_hash = hash_str(&format!("{stt_model}|{mt_model}|{prompt}"));
    let dub_manifest: Option<DubManifest> =
        read_json::<DubManifest>(&dub_dir(key, &mt_hash, voice_hash, tts_model).join("manifest.json"))
            .filter(|m| {
                m.schema == CACHE_SCHEMA_VERSION
                    && m.mt_hash == mt_hash
                    && m.voice_hash == voice_hash
                    && m.tts_model == tts_model
            });
    let dub_entries: Vec<DubEntry> =
        dub_manifest.as_ref().map(|m| m.entries.clone()).unwrap_or_default();
    // 04.12.26: дубли слоя сворачиваются ДО расчёта горизонтов/complete —
    // иначе фантомные фразы «новые» для MT, и прогрев вечно догоняет дубли.
    // Выжившую фразу выбираем по готовой работе: озвучка > перевод > первая
    // по времени (см. `dedupe_loaded_stt`), поэтому t0 дубляжа нужны здесь.
    let dub_t0s: Vec<f64> = dub_entries.iter().map(|e| e.t0).collect();
    let stt = dedupe_loaded_stt(stt, &mt, &dub_t0s);
    let mt: Vec<CachedPhrase> = mt
        .into_iter()
        .filter(|m| stt.iter().any(|p| (p.t0 - m.t0).abs() < 1e-3))
        .collect();
    // WAV дубля привязан к t0 перевода: если фраза-дубль отфильтрована выше,
    // её озвучку в таймлайн не вернуть — не оставляем сирот в манифесте.
    let dub: Vec<DubEntry> = dub_entries
        .into_iter()
        .filter(|e| mt.iter().any(|m| (m.t0 - e.t0).abs() < 1e-3))
        .collect();
    // `complete` манифеста валиден только если все WAV на месте: манифест мог
    // пережить ручное удаление файлов, и «готово» с дырами — это ложный хит.
    let dub_dir_path = dub_dir(key, &mt_hash, voice_hash, tts_model);
    let mut dub_complete = dub_manifest.as_ref().map(|m| m.complete).unwrap_or(false)
        && dub.iter().all(|e| dub_dir_path.join(&e.file).is_file())
        && !dub.is_empty();
    let stt_horizon = stt.iter().map(|p| p.t1.max(p.t0)).fold(0.0f64, f64::max);
    let mt_horizon = mt.iter().map(|p| p.t1.max(p.t0)).fold(0.0f64, f64::max);
    let dub_horizon = dub.iter().map(|e| e.t1.max(e.t0)).fold(0.0f64, f64::max);
    // 04.12.26: `complete` на диске мог записать старый баг («любой EOF = конец»:
    // в кэше 234 фразы до 1001 с при длине 2546). Флаг, противоречащий длине
    // ролика, нельзя принимать на веру — иначе прогрев «завершается» на 40%,
    // движки гаснут, и остаток ролика не переводится никогда.
    let meta_dur = read_json::<KeyMeta>(&meta_file(key))
        .map(|m| m.duration_s)
        .unwrap_or(0.0);
    if meta_dur > 1.0 {
        // Допуск: последняя фраза может закончиться до титров/тишины в конце.
        let slack = (meta_dur * 0.10).max(10.0);
        if stt_complete && stt_horizon + slack < meta_dur {
            stt_complete = false;
            log::warn!(
                "Cache: STT помечен полным, но фразы кончаются на {:.1} с из {:.1} — \
                 флаг сброшен, STT досчитает ролик",
                stt_horizon,
                meta_dur
            );
        }
        if mt_complete && mt_horizon + slack < meta_dur {
            mt_complete = false;
            log::warn!(
                "Cache: MT помечен полным, но перевод кончается на {:.1} с из {:.1} — \
                 флаг сброшен",
                mt_horizon,
                meta_dur
            );
        }
        // Дубляж из того же ложно-полного прохода: манифест «complete», но
        // фразы кончаются на середине — иначе TTS навсегда поверит манифесту.
        if dub_complete && dub_horizon + slack < meta_dur {
            dub_complete = false;
            log::warn!(
                "Cache: дубляж помечен полным, но фразы кончаются на {:.1} с из {:.1} — \
                 флаг сброшен, TTS добьёт остаток",
                dub_horizon,
                meta_dur
            );
        }
    }
    log::info!(
        "Cache: сессия {key} — в кэше фраз STT {} (complete={stt_complete}), MT {} (complete={mt_complete}), дубляжа {} (complete={dub_complete})",
        stt.len(),
        mt.len(),
        dub.len()
    );
    // Параметры слоёв — в мета-файл ключа: «Сохранить на диск» может нажаться
    // ПОСЛЕ Стопа, когда SESSION уже обнулён, и тогда имена файлов слоёв
    // взять неоткуда (получились бы пустые SRT).
    let mut m: KeyMeta = read_json(&meta_file(key)).unwrap_or_default();
    m.schema = CACHE_SCHEMA_VERSION;
    m.key = key.to_string();
    if !title.trim().is_empty() {
        m.title = title.to_string();
    }
    m.stt_model = stt_model.to_string();
    m.mt_model = mt_model.to_string();
    m.prompt_style = prompt.to_string();
    m.tts_model = tts_model.to_string();
    m.mt_hash = mt_hash.clone();
    m.voice_hash = voice_hash.to_string();
    if m.last_access == 0 {
        m.last_access = now_epoch();
    }
    let _ = write_json_atomic(&meta_file(key), &m);
    *SESSION.lock().unwrap() = Some(SessionCache {
        key: key.to_string(),
        title: title.to_string(),
        stt_model: stt_model.to_string(),
        mt_model: mt_model.to_string(),
        prompt: prompt.to_string(),
        tts_model: tts_model.to_string(),
        mt_hash,
        voice_hash: voice_hash.to_string(),
        stt,
        mt,
        dub,
        stt_dirty: 0,
        mt_dirty: 0,
        dub_dirty: 0,
        stt_complete,
        stt_eof: false,
        mt_complete,
        dub_complete,
        stt_horizon,
        mt_horizon,
        dub_horizon,
        mt_cursor: 0,
    });
}

/// Снимок закэшированных фраз (STT+MT) — фронт заливает их в таймлайн сразу,
/// не дожидаясь STT/MT движков. В порядке таймлайна.
pub fn cached_phrases() -> Vec<CachedPhrase> {
    let g = SESSION.lock().unwrap();
    let Some(s) = g.as_ref() else { return Vec::new() };
    merge_phrases(&s.stt, &s.mt)
}

pub fn dub_manifest() -> Option<DubManifest> {
    let g = SESSION.lock().unwrap();
    let s = g.as_ref()?;
    if s.dub.is_empty() {
        return None;
    }
    // Из ПАМЯТИ, а не с диска: флаш манифеста батчевый (каждые 10 фраз),
    // и чтение с диска отдавало бы фронту устаревший список.
    Some(DubManifest {
        schema: CACHE_SCHEMA_VERSION,
        key: s.key.clone(),
        mt_hash: s.mt_hash.clone(),
        voice_hash: s.voice_hash.clone(),
        tts_model: s.tts_model.clone(),
        complete: s.dub_complete,
        updated_at: now_epoch(),
        entries: s.dub.clone(),
    })
}

// --- Чтение слоёв С ДИСКА (экспорт после Стопа) ----------------------------
//
// SESSION живёт только пока открыт плеер. Кнопку «Сохранить на диск» можно
// нажать позже — или после Стопа, или на повторном открытии ролика до старта
// сессии. Поэтому экспорт читает фразы и манифест напрямую с диска, а имена
// файлов слоёв берёт из KeyMeta (start_session их туда пишет).

/// Слить STT и MT слои в один таймлайн (STT — основа, MT доливает `ru`).
/// Чистая функция: тестируется без диска и сессий.
pub fn merge_phrases(stt: &[CachedPhrase], mt: &[CachedPhrase]) -> Vec<CachedPhrase> {
    let mut out = stt.to_vec();
    for p in mt {
        if let Some(x) = out
            .iter_mut()
            .find(|q| (q.t0 - p.t0).abs() < 1e-3 && (q.t1 - p.t1).abs() < 0.25)
        {
            x.ru = p.ru.clone();
        } else if let Some(ru) = &p.ru {
            out.push(CachedPhrase { t0: p.t0, t1: p.t1, en: p.en.clone(), ru: Some(ru.clone()) });
        }
    }
    out.sort_by(|a, b| a.t0.partial_cmp(&b.t0).unwrap_or(std::cmp::Ordering::Equal));
    out
}

/// Фразы ключа с диска. Пустой список — кэш неполный/отсутствует.
pub fn phrases_of(key: &str) -> Vec<CachedPhrase> {
    let Some(m) = meta(key) else { return Vec::new() };
    if m.stt_model.trim().is_empty() {
        return Vec::new();
    }
    let stt: Vec<CachedPhrase> = read_json::<SttLayer>(&stt_file(key, &m.stt_model))
        .filter(|l| l.schema == CACHE_SCHEMA_VERSION && l.stt_model == m.stt_model)
        .map(|l| l.phrases)
        .unwrap_or_default();
    if stt.is_empty() {
        return Vec::new();
    }
    let mt: Vec<CachedPhrase> = if m.mt_model.trim().is_empty() {
        Vec::new()
    } else {
        read_json::<MtLayer>(&mt_file(key, &m.stt_model, &m.mt_model, &m.prompt_style))
            .filter(|l| {
                l.schema == CACHE_SCHEMA_VERSION
                    && l.stt_model == m.stt_model
                    && l.mt_model == m.mt_model
                    && l.prompt_style == m.prompt_style
            })
            .map(|l| l.phrases)
            .unwrap_or_default()
    };
    merge_phrases(&stt, &mt)
}

/// Манифест дубляжа с диска по параметрам из KeyMeta.
pub fn dub_manifest_of(key: &str) -> Option<DubManifest> {
    let m = meta(key)?;
    if m.mt_hash.trim().is_empty() || m.tts_model.trim().is_empty() {
        return None;
    }
    read_json::<DubManifest>(&dub_dir(key, &m.mt_hash, &m.voice_hash, &m.tts_model).join("manifest.json"))
        .filter(|d| d.schema == CACHE_SCHEMA_VERSION && !d.entries.is_empty())
}

/// Фразы для экспорта: память сессии, если она про ЭТОТ ключ, иначе диск.
/// Память свежее: `record_stt/record_mt` сбрасывают на диск пачками по 10
/// фраз, и нажатие «Сохранить» посреди просмотра иначе теряло бы хвост.
pub fn phrases_for_export(key: &str) -> Vec<CachedPhrase> {
    {
        let g = SESSION.lock().unwrap();
        if let Some(s) = g.as_ref() {
            if s.key == key {
                return merge_phrases(&s.stt, &s.mt);
            }
        }
    }
    phrases_of(key)
}

/// Длительность источника (для процентов и холста dub-дорожки): сначала
/// `KeyMeta.duration_s` (yt-dlp/ffprobe), иначе горизонт STT (после полного
/// распознавания он равен длине ролика).
pub fn duration_of(key: &str) -> f64 {
    if let Some(d) = meta(key).map(|m| m.duration_s).filter(|d| *d > 0.0) {
        return d;
    }
    phrases_for_export(key).last().map(|p| p.t1.max(p.t0)).unwrap_or(0.0)
}

/// Записать длительность источника (один раз на старте сессии).
pub fn set_duration(key: &str, duration_s: f64) {
    if duration_s <= 0.0 {
        return;
    }
    let mut m: KeyMeta = read_json(&meta_file(key)).unwrap_or_default();
    m.schema = CACHE_SCHEMA_VERSION;
    m.key = key.to_string();
    m.duration_s = duration_s;
    if m.last_access == 0 {
        m.last_access = now_epoch();
    }
    let _ = write_json_atomic(&meta_file(key), &m);
}

/// Длительность ТЕКУЩЕГО ролика сессии (0.0 — неизвестна). Нужна конвейеру:
/// полноту STT нельзя ставить по одному EOF — источник может оборваться на
/// середине (04.12.26: 1001 с из 2546), а слой объявлялся «полным».
pub fn current_duration() -> f64 {
    let key = SESSION
        .lock()
        .unwrap()
        .as_ref()
        .map(|s| s.key.clone())
        .unwrap_or_default();
    if key.is_empty() {
        0.0
    } else {
        duration_of(&key)
    }
}

/// Прогресс слоёв для UI и политики прогрева — O(1) из SESSION.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct Progress {
    /// Последняя распознанная секунда.
    pub translated_until: f64,
    /// Последняя переведённая секунда.
    pub mt_until: f64,
    /// Последняя озвученная секунда.
    pub dub_until: f64,
    pub stt_complete: bool,
    /// Источник кончился, новых STT-фраз не будет (см. `SessionCache::stt_eof`).
    pub stt_eof: bool,
    pub mt_complete: bool,
    pub dub_complete: bool,
    pub stt_count: usize,
    pub mt_count: usize,
    pub dub_count: usize,
}

pub fn progress() -> Progress {
    let g = SESSION.lock().unwrap();
    match g.as_ref() {
        Some(s) => Progress {
            translated_until: s.stt_horizon,
            mt_until: s.mt_horizon,
            dub_until: s.dub_horizon,
            stt_complete: s.stt_complete,
            stt_eof: s.stt_eof,
            mt_complete: s.mt_complete,
            dub_complete: s.dub_complete,
            stt_count: s.stt.len(),
            mt_count: s.mt.len(),
            dub_count: s.dub.len(),
        },
        None => Progress::default(),
    }
}

/// Слой STT текущей сессии полон? Пайплайн по этому флагу не поднимает
/// STT-движок вообще (повторное открытие ролика).
pub fn stt_complete() -> bool {
    SESSION.lock().unwrap().as_ref().map(|s| s.stt_complete).unwrap_or(false)
}

/// Сколько секунд источника уже покрыто STT (для пропуска при частичном
/// рестарте: `t1 <= horizon - 0.3` считается распознанным).
pub fn stt_horizon() -> f64 {
    SESSION.lock().unwrap().as_ref().map(|s| s.stt_horizon).unwrap_or(0.0)
}

/// MT-слой текущей сессии полон?
pub fn mt_complete() -> bool {
    SESSION.lock().unwrap().as_ref().map(|s| s.mt_complete).unwrap_or(false)
}

/// Дубляж текущей сессии полон?
pub fn dub_complete() -> bool {
    SESSION.lock().unwrap().as_ref().map(|s| s.dub_complete).unwrap_or(false)
}

/// Папка dub-слоя текущей сессии — из неё `/dub/{file}` сервер отдаёт уже
/// синтезированные WAV повторного просмотра (без нового TTS).
pub fn current_dub_dir() -> Option<PathBuf> {
    let g = SESSION.lock().unwrap();
    let s = g.as_ref()?;
    Some(dub_dir(&s.key, &s.mt_hash, &s.voice_hash, &s.tts_model))
}

/// Путь WAV озвучки фразы с `t0` в текущем dub-слое (для переиспользования
/// готовых файлов при прогреве и кэш-воспроизведении).
pub fn dub_file_for(t0: f64) -> Option<PathBuf> {
    let g = SESSION.lock().unwrap();
    let s = g.as_ref()?;
    let e = s.dub.iter().find(|e| (e.t0 - t0).abs() < 1e-3)?;
    let p = dub_dir(&s.key, &s.mt_hash, &s.voice_hash, &s.tts_model).join(&e.file);
    if p.is_file() { Some(p) } else { None }
}

/// Ролик можно играть из кэша: есть источник и MT-слой ТЕКУЩИХ параметров
/// полный. Флаг `complete` KeyMeta не используется: он не привязан к моделям
/// и после смены модели/голоса давал ложный хит с пустыми субтитрами.
/// Параметры передаются явно — meta хранит значения ПРОШЛОГО прогона.
pub fn is_playable_from_cache(key: &str, stt_model: &str, mt_model: &str, prompt: &str) -> bool {
    if !(media_file(key).is_file() || meta_source_exists(key)) {
        return false;
    }
    if stt_model.trim().is_empty() || mt_model.trim().is_empty() {
        return false;
    }
    // Слои читаем с диска: проверка вызывается ДО start_session, и SESSION
    // ещё пуст. Два маленьких JSON — дешевле, чем ложный хит.
    let stt_ok = read_json::<SttLayer>(&stt_file(key, stt_model))
        .map(|l| l.schema == CACHE_SCHEMA_VERSION && l.stt_model == stt_model && l.complete)
        .unwrap_or(false);
    let mt_ok = read_json::<MtLayer>(&mt_file(key, stt_model, mt_model, prompt))
        .map(|l| {
            l.schema == CACHE_SCHEMA_VERSION
                && l.stt_model == stt_model
                && l.mt_model == mt_model
                && l.prompt_style == prompt
                && l.complete
        })
        .unwrap_or(false);
    stt_ok && mt_ok
}

/// Есть ли готовый dub-слой ТЕКУЩИХ параметров (для кэш-воспроизведения без
/// TTS-движка). Смотрит только манифест: WAV-файлы проверяются в
/// `start_session` при загрузке сессии.
pub fn dub_available(key: &str, stt_model: &str, mt_model: &str, prompt: &str, voice_hash: &str, tts_model: &str) -> bool {
    let mt_hash = hash_str(&format!("{stt_model}|{mt_model}|{prompt}"));
    read_json::<DubManifest>(&dub_dir(key, &mt_hash, voice_hash, tts_model).join("manifest.json"))
        .map(|m| {
            m.schema == CACHE_SCHEMA_VERSION
                && m.mt_hash == mt_hash
                && m.voice_hash == voice_hash
                && m.tts_model == tts_model
                && !m.entries.is_empty()
        })
        .unwrap_or(false)
}

fn meta_source_exists(key: &str) -> bool {
    meta(key)
        .map(|m| !m.source_path.trim().is_empty() && Path::new(&m.source_path).is_file())
        .unwrap_or(false)
}

/// Сколько фраз закрыто дубляжом (для статуса на фронте) — O(1).
pub fn dub_count() -> usize {
    SESSION.lock().unwrap().as_ref().map(|s| s.dub.len()).unwrap_or(0)
}

/// Дописать dub-манифест на диск немедленно (после bulk-прогрева, чтобы
/// повторное открытие сразу видело готовые WAV, не дожидаясь 10 фраз).
pub fn flush_dub_now() {
    let mut g = SESSION.lock().unwrap();
    if let Some(s) = g.as_mut() {
        s.dub_dirty = s.dub_dirty.max(1);
        flush_dub(s);
    }
}

/// Пересобрать манифест по фактическим WAV в dub-слое (после bulk, когда
/// файлы писались напрямую и в память не попадали).
pub fn rebuild_dub_manifest() {
    let mut g = SESSION.lock().unwrap();
    let Some(s) = g.as_mut() else { return };
    let dir = dub_dir(&s.key, &s.mt_hash, &s.voice_hash, &s.tts_model);
    let Ok(rd) = std::fs::read_dir(&dir) else { return };
    let mut entries: Vec<DubEntry> = Vec::new();
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let Some(ms) = name
            .strip_prefix("p_")
            .and_then(|r| r.strip_suffix(".wav"))
            .and_then(|r| r.parse::<u64>().ok())
        else {
            continue;
        };
        let t0 = ms as f64 / 1000.0;
        let dur = hound::WavReader::open(e.path())
            .ok()
            .map(|r| r.duration() as f64 / r.spec().sample_rate as f64)
            .unwrap_or(0.0);
        let t1 = s
            .mt
            .iter()
            .find(|p| (p.t0 - t0).abs() < 1e-3)
            .map(|p| p.t1)
            .unwrap_or(t0 + dur);
        entries.push(DubEntry { t0, t1, dur, file: name });
    }
    entries.sort_by(|a, b| a.t0.partial_cmp(&b.t0).unwrap_or(std::cmp::Ordering::Equal));
    s.dub = entries;
    s.dub_horizon = s.dub.iter().map(|e| e.t1.max(e.t0)).fold(0.0f64, f64::max);
    s.dub_dirty = 1;
    flush_dub(s);
}

fn flush_stt(s: &mut SessionCache) {
    if s.stt_dirty == 0 {
        return;
    }
    let layer = SttLayer {
        schema: CACHE_SCHEMA_VERSION,
        key: s.key.clone(),
        stt_model: s.stt_model.clone(),
        // Флаг берётся из сессии, а не хардкодится: запись ПОСЛЕ
        // mark_stt_complete иначе стёрла бы complete обратно в false.
        complete: s.stt_complete,
        duration_s: s.stt.last().map(|p| p.t1).unwrap_or(0.0),
        updated_at: now_epoch(),
        phrases: s.stt.clone(),
    };
    if let Err(e) = write_json_atomic(&stt_file(&s.key, &s.stt_model), &layer) {
        log::warn!("Cache: не записать STT-слой: {e}");
    } else {
        s.stt_dirty = 0;
    }
}

fn flush_mt(s: &mut SessionCache) {
    if s.mt_dirty == 0 {
        return;
    }
    let layer = MtLayer {
        schema: CACHE_SCHEMA_VERSION,
        key: s.key.clone(),
        stt_model: s.stt_model.clone(),
        mt_model: s.mt_model.clone(),
        prompt_style: s.prompt.clone(),
        complete: s.mt_complete,
        updated_at: now_epoch(),
        phrases: s.mt.clone(),
    };
    if let Err(e) = write_json_atomic(&mt_file(&s.key, &s.stt_model, &s.mt_model, &s.prompt), &layer) {
        log::warn!("Cache: не записать MT-слой: {e}");
    } else {
        s.mt_dirty = 0;
    }
}

fn flush_dub(s: &mut SessionCache) {
    if s.dub_dirty == 0 {
        return;
    }
    let dir = dub_dir(&s.key, &s.mt_hash, &s.voice_hash, &s.tts_model);
    let manifest = DubManifest {
        schema: CACHE_SCHEMA_VERSION,
        key: s.key.clone(),
        mt_hash: s.mt_hash.clone(),
        voice_hash: s.voice_hash.clone(),
        tts_model: s.tts_model.clone(),
        // Из сессии: запись ПОСЛЕ mark_dub_complete иначе стёрла бы флаг.
        complete: s.dub_complete,
        updated_at: now_epoch(),
        entries: s.dub.clone(),
    };
    if let Err(e) = write_json_atomic(&dir.join("manifest.json"), &manifest) {
        log::warn!("Cache: не записать манифест дубляжа: {e}");
    } else {
        s.dub_dirty = 0;
    }
}

/// Фраза от STT: дописывается в STT-слой. Дубль = та же речь по тексту и
/// времени (см. `same_phrase`); без `allow_gap` — настоящие повторы фраз
/// через паузу не глотаются.
pub fn record_stt(t0: f64, t1: f64, en: &str) {
    {
        let mut g = SESSION.lock().unwrap();
        let Some(s) = g.as_mut() else { return };
        let candidate = CachedPhrase { t0, t1, en: en.to_string(), ru: None };
        if s.stt.iter().any(|p| same_phrase(p, &candidate, false)) {
            return;
        }
        s.stt.push(candidate);
        s.stt_horizon = s.stt_horizon.max(t1.max(t0));
        s.stt_dirty += 1;
        if s.stt_dirty >= 10 {
            flush_stt(s);
        }
    }
    // Будим MT-воркер: он читает очередь из кэша и без сигнала спал бы до
    // таймаута на каждой фразе.
    bump_stt_seq();
}

/// Фраза от MT: дописывается в MT-слой (дедуп по t0).
pub fn record_mt(t0: f64, t1: f64, en: &str, ru: &str) {
    let mut g = SESSION.lock().unwrap();
    let Some(s) = g.as_mut() else { return };
    if s.mt.iter().any(|p| (p.t0 - t0).abs() < 1e-3) {
        return;
    }
    s.mt.push(CachedPhrase { t0, t1, en: en.to_string(), ru: Some(ru.to_string()) });
    s.mt_horizon = s.mt_horizon.max(t1.max(t0));
    s.mt_dirty += 1;
    if s.mt_dirty >= 10 {
        flush_mt(s);
    }
}

/// Озвучка фразы: WAV копируется в dub-слой (у Live TTS один файл на фразу),
/// манифест сбрасывается пачкой (`flush_dub`) или на фиксации сессии.
/// Файл `src` может быть удалён после сессии — в кэше остаётся своя копия.
pub fn record_dub(t0: f64, t1: f64, dur: f64, src: &Path) {
    let mut g = SESSION.lock().unwrap();
    let Some(s) = g.as_mut() else { return };
    if s.dub.iter().any(|e| (e.t0 - t0).abs() < 1e-3) {
        return;
    }
    let dir = dub_dir(&s.key, &s.mt_hash, &s.voice_hash, &s.tts_model);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        log::warn!("Cache: не создать {}: {e}", dir.display());
        return;
    }
    let fname = format!("p_{:08}.wav", (t0 * 1000.0).round() as u64);
    let dst = dir.join(&fname);
    if let Err(e) = std::fs::copy(src, &dst) {
        log::warn!("Cache: не скопировать озвучку {} → {}: {e}", src.display(), dst.display());
        return;
    }
    s.dub.push(DubEntry { t0, t1, dur, file: fname });
    s.dub_horizon = s.dub_horizon.max(t1.max(t0));
    s.dub_dirty += 1;
    if s.dub_dirty >= 10 {
        flush_dub(s);
    }
}

/// STT дочитал поток (EOF + drain): слой полный, фиксируем на диске.
pub fn mark_stt_complete() {
    {
        let mut g = SESSION.lock().unwrap();
        let Some(s) = g.as_mut() else { return };
        s.stt_complete = true;
        s.stt_dirty = s.stt_dirty.max(1);
        flush_stt(s);
        let mut layer: SttLayer = read_json(&stt_file(&s.key, &s.stt_model)).unwrap_or(SttLayer {
            schema: CACHE_SCHEMA_VERSION,
            key: s.key.clone(),
            stt_model: s.stt_model.clone(),
            complete: false,
            duration_s: 0.0,
            updated_at: now_epoch(),
            phrases: Vec::new(),
        });
        layer.complete = true;
        layer.updated_at = now_epoch();
        layer.phrases = s.stt.clone();
        let _ = write_json_atomic(&stt_file(&s.key, &s.stt_model), &layer);
    }
    // MT-воркер ждёт сигнала, чтобы добрать последние фразы и зафиксировать слой.
    bump_stt_seq();
}

/// STT-поток закончился, но полноту гейт не признал (источник короче
/// метаданных; аудио-дорожка YouTube нередко короче видеоряда). Новых фраз не
/// будет — политика прогрева по этому флагу гасит движки, когда всё
/// распознанное переведено и озвучено. Флаг НЕ пишется на диск: `complete`
/// по-прежнему честно false, и при следующем открытии STT дошлёт хвост, если
/// источник станет доступен целиком.
pub fn mark_stt_eof() {
    let mut g = SESSION.lock().unwrap();
    if let Some(s) = g.as_mut() {
        s.stt_eof = true;
    }
}

/// MT закончил очередь и STT полон → фиксируем MT-слой и обновляем complete.
pub fn mark_mt_complete() {
    let key = {
        let mut g = SESSION.lock().unwrap();
        match g.as_mut() {
            Some(s) => mark_mt_complete_locked(s),
            None => None,
        }
    };
    if let Some(key) = key {
        set_mt_complete(&key);
        touch(&key, "");
    }
}

/// Внутренняя фиксация MT-слоя ПОД уже взятым замком SESSION (mark_mt_complete
/// и finish_session зовут её, второй замок взять нельзя — Mutex не реентрантный).
/// Возвращает ключ, если слой ТОЛЬКО ЧТО зафиксирован.
fn mark_mt_complete_locked(s: &mut SessionCache) -> Option<String> {
    if s.mt_complete {
        return None;
    }
    s.mt_complete = true;
    s.mt_dirty = s.mt_dirty.max(1);
    flush_mt(s);
    let mut layer: MtLayer =
        read_json(&mt_file(&s.key, &s.stt_model, &s.mt_model, &s.prompt)).unwrap_or(MtLayer {
            schema: CACHE_SCHEMA_VERSION,
            key: s.key.clone(),
            stt_model: s.stt_model.clone(),
            mt_model: s.mt_model.clone(),
            prompt_style: s.prompt.clone(),
            complete: false,
            updated_at: now_epoch(),
            phrases: Vec::new(),
        });
    layer.complete = true;
    layer.updated_at = now_epoch();
    layer.phrases = s.mt.clone();
    let _ = write_json_atomic(&mt_file(&s.key, &s.stt_model, &s.mt_model, &s.prompt), &layer);
    Some(s.key.clone())
}

/// MT-слой можно считать полным? Вызывается MT-воркером, когда очередь
/// простояла таймаут: STT уже дочитал источник (слой STT `complete`) и каждая
/// распознанная фраза переведена (`mt.len() >= stt.len()`). Тогда ролик
/// целиком в кэше и кнопка «Сохранить на диск» загорается — без ожидания
/// закрытия сессии (раньше `complete` появлялся только в teardown).
///
/// Возвращает `true`, если слой ТОЛЬКО ЧТО зафиксирован как полный.
pub fn try_mark_mt_complete() -> bool {
    let key = {
        let mut g = SESSION.lock().unwrap();
        match g.as_mut() {
            Some(s) if s.stt_complete
                && !s.mt_complete
                && s.mt.len() >= s.stt.len()
                && !s.stt.is_empty() =>
            {
                mark_mt_complete_locked(s)
            }
            _ => None,
        }
    };
    let Some(key) = key else { return false };
    set_mt_complete(&key);
    touch(&key, "");
    log::info!("Cache: перевод и STT полные — слой MT зафиксирован, ролик готов к экспорту");
    true
}

/// Дубляж полный? Вызывается TTS-воркером, когда очередь озвучки простояла
/// таймаут: MT-слой полон и у КАЖДОЙ переведённой фразы есть WAV на диске.
/// Флаг живёт в `DubManifest.complete` (привязан к mt_hash+voice_hash+
/// tts_model), а не в KeyMeta: смена голоса не должна находить «готовый»
/// дубляж от другого голоса.
pub fn try_mark_dub_complete() -> bool {
    let key = {
        let mut g = SESSION.lock().unwrap();
        let Some(s) = g.as_mut() else { return false };
        let Some(key) = mark_dub_complete_locked(s) else { return false };
        flush_dub(s);
        key
    };
    touch(&key, "");
    log::info!("Cache: дубляж покрывает все переведённые фразы — слой dub зафиксирован");
    true
}

/// Внутренняя фиксация дубляжа под уже взятым замком SESSION. Возвращает
/// ключ, если флаг ТОЛЬКО ЧТО включился.
fn mark_dub_complete_locked(s: &mut SessionCache) -> Option<String> {
    if s.dub_complete || !s.mt_complete || s.mt.is_empty() {
        return None;
    }
    let dir = dub_dir(&s.key, &s.mt_hash, &s.voice_hash, &s.tts_model);
    let all = s.mt.iter().all(|p| {
        s.dub
            .iter()
            .any(|e| (e.t0 - p.t0).abs() < 1e-3 && dir.join(&e.file).is_file())
    });
    if !all {
        return None;
    }
    s.dub_complete = true;
    s.dub_dirty = s.dub_dirty.max(1);
    Some(s.key.clone())
}

/// Сброс сессии (Stop Live): досбросить накопленное на диске. Если юзер
/// досмотрел до конца и сразу нажал Стоп (500-мс таймаут MT не успел
/// сработать), слой MT всё равно фиксируется полным — иначе повторное
/// открытие ролика снова поднимало бы движки ради одной фразы.
pub fn finish_session() {
    let key = {
        let mut g = SESSION.lock().unwrap();
        let key = match g.as_mut() {
            Some(s) => {
                flush_stt(s);
                flush_mt(s);
                if s.stt_complete && !s.mt_complete && s.mt.len() >= s.stt.len() && !s.stt.is_empty() {
                    mark_mt_complete_locked(s);
                }
                // Дубляж фиксируется ПОСЛЕ MT и ДО обнуления SESSION: проверка
                // смотрит на mt_complete и на файлы в dub-слое.
                mark_dub_complete_locked(s);
                flush_dub(s);
                if s.mt_complete { Some(s.key.clone()) } else { None }
            }
            None => None,
        };
        *g = None;
        key
    };
    if let Some(key) = key {
        set_mt_complete(&key);
        touch(&key, "");
        log::info!("Cache: на остановке перевод полный — слой MT зафиксирован");
    }
}

/// Размер WAV-входа для хэша голоса (см. `hash_file`).
pub fn voice_hash(path: &str) -> String {
    if path.trim().is_empty() {
        return "novoice".into();
    }
    hash_file(Path::new(path)).unwrap_or_else(|| "unreadable".into())
}

/// Собрать единую dub-дорожку из WAV-ов дубляжа: холст `duration_s` секунд,
/// каждая фраза кладётся на свой t0 (как в офлайн `tts::place_samples`, но
/// здесь дорожка потом идёт в мукс, а не в speaker-сегменты).
///
/// Почему не ffmpeg amix: фразы лежат во ВРЕМЕНИ, а amix складывает потоки
/// «с начала» — без `adelay` на каждую фразу это каша. Ручной холст дешевле
/// и не зависит от числа фильтров (ffmpeg упирается в лимит длины
/// filtergraph на сотнях фраз).
///
/// Формат: mono 44.1 кГц PCM16 — ровно то, что ждёт `amix` в mux_to_path
/// (перекодирование в aac дальше делает ffmpeg).
pub fn build_dub_track(manifest: &DubManifest, duration_s: f64, out: &Path) -> Result<(), String> {
    const OUT_SR: u32 = 44100;
    const BLOCK: usize = OUT_SR as usize; // 1 секунда
    const FADE: usize = 352; // 8 мс при 44.1 кГц
    let dir = dub_dir_of(manifest);
    let total = (duration_s.max(0.0) * OUT_SR as f64).ceil() as usize;
    if total == 0 {
        return Err("Длительность ролика неизвестна — dub-дорожку не собрать".into());
    }
    if let Some(p) = out.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    // Подготовленные фразы: (начало в 44.1к, сэмплы в 44.1к).
    let mut placed: Vec<(usize, Vec<f32>)> = Vec::new();
    for e in &manifest.entries {
        let path = dir.join(&e.file);
        let mut reader = match hound::WavReader::open(&path) {
            Ok(r) => r,
            Err(err) => {
                log::warn!("Cache: не открыть {}: {err}", path.display());
                continue;
            }
        };
        let sr = reader.spec().sample_rate;
        if reader.spec().bits_per_sample != 16 || reader.spec().channels != 1 {
            log::warn!("Cache: {} не mono/16-bit — пропущен", path.display());
            continue;
        }
        let samples: Vec<i16> = match reader.samples::<i16>().collect::<Result<_, _>>() {
            Ok(v) => v,
            Err(err) => {
                log::warn!("Cache: не прочитать {}: {err}", path.display());
                continue;
            }
        };
        let offset = (e.t0.max(0.0) * OUT_SR as f64).round() as usize;
        if offset >= total {
            continue;
        }
        let step = sr as f64 / OUT_SR as f64; // ресемплинг ближайшим сэмплом
        let n_out = ((samples.len() as f64) / step).floor() as usize;
        let n = n_out.min(total - offset);
        let mut buf = Vec::with_capacity(n);
        for i in 0..n {
            let src = ((i as f64) * step) as usize;
            if src >= samples.len() {
                break;
            }
            let mut v = samples[src] as f32 / 32768.0;
            // Фейд по краям фразы: сглаживает стык с тишиной и наложение.
            if i < FADE {
                v *= i as f32 / FADE as f32;
            }
            let left = n.saturating_sub(i);
            if left < FADE {
                v *= left as f32 / FADE as f32;
            }
            buf.push(v);
        }
        if !buf.is_empty() {
            placed.push((offset, buf));
        }
    }
    placed.sort_by_key(|(o, _)| *o);
    log::info!("Cache: dub-дорожка — {} фраз, {:.1} с", placed.len(), total as f64 / OUT_SR as f64);

    // СТРИМИНГ блоками по секунде: холст `vec![0f32; dur*44100]` на 2 часа —
    // это 1.27 ГБ ради дорожки, которая почти вся тишина. Наложения фраз
    // СМЕШИВАЮТСЯ (раньше поздняя перезаписывала хвост предыдущей — щелчок).
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: OUT_SR,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(out, spec).map_err(|e| format!("создание {}: {e}", out.display()))?;
    let mut block = vec![0f32; BLOCK];
    let mut b0 = 0usize;
    let mut first = 0usize; // первая фраза, которая ещё может попасть в блок
    while b0 < total {
        let b1 = (b0 + BLOCK).min(total);
        let n = b1 - b0;
        block[..n].iter_mut().for_each(|s| *s = 0.0);
        while first < placed.len() && placed[first].0 + placed[first].1.len() <= b0 {
            first += 1;
        }
        for (off, buf) in &placed[first..] {
            if *off >= b1 {
                break;
            }
            let s0 = off.max(&b0) - b0;
            let src0 = b0.saturating_sub(*off);
            let cnt = buf.len().saturating_sub(src0).min(n - s0);
            for i in 0..cnt {
                block[s0 + i] += buf[src0 + i];
            }
        }
        for s in &block[..n] {
            writer.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16).map_err(|e| e.to_string())?;
        }
        b0 = b1;
    }
    writer.finalize().map_err(|e| e.to_string())?;
    Ok(())
}

fn dub_dir_of(m: &DubManifest) -> PathBuf {
    dub_dir(&m.key, &m.mt_hash, &m.voice_hash, &m.tts_model)
}

// --- Экспорт «Сохранить на диск» -------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct SaveReport {
    pub output: String,
    pub with_dub: bool,
    pub duration_s: f64,
}

/// Собрать готовый файл в `dest_dir`: source.mp4 + EN/RU SRT + (если есть
/// дубляж) dub-дорожка с дакингом оригинала. `final.mp4` в кэше НЕ хранится —
/// он собирается здесь за секунды (`-c:v copy`).
///
/// `vid_dur` — длительность источника (для холста dub-дорожки и SRT-хвоста).
/// `fmt` — `mp4`/`mkv` (из настроек output_format).
pub fn export_to(
    key: &str,
    dest_dir: &Path,
    source: &Path,
    vid_dur: f64,
    fmt: &str,
    mix_volume: f64,
    dub_volume: f64,
    ffmpeg_cfg: &Option<String>,
) -> Result<SaveReport, String> {
    if !source.is_file() {
        return Err(format!("Источник для экспорта не найден: {}", source.display()));
    }
    let title = meta(key).map(|m| m.title).filter(|t| !t.trim().is_empty()).unwrap_or_else(|| dir_name(key));
    // Расширение из заголовка отбрасываем: `test1min.mp4` иначе станет
    // `test1min_mp4_subbed.mp4` (точка не проходит санитайзер). Формат выхода
    // задаёт `fmt`, а не имя источника.
    let stem = Path::new(&title)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| title.clone());
    let safe_title: String = stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == ' ' || (c as u32) > 127 { c } else { '_' })
        .collect();
    std::fs::create_dir_all(dest_dir).map_err(|e| format!("не создать {}: {e}", dest_dir.display()))?;
    let out = dest_dir.join(format!("{}_subbed.{}", safe_title.trim().replace(' ', "_"), fmt));

    // SRT — во временную папку (не в кэш: это производная, 100 КБ).
    // Фразы берём из сессии, если она про этот ключ, иначе с диска: кнопку
    // жмут и во время просмотра, и после Стопа (сессии уже нет).
    let phrases = phrases_for_export(key);
    if phrases.is_empty() {
        return Err("В кэше нет распознанных фраз — нечего сохранять".into());
    }
    let tmp = crate::paths::temp_dir().join("cache_export");
    let _ = std::fs::create_dir_all(&tmp);
    let srt_en = tmp.join("export_en.srt");
    let srt_ru = tmp.join("export_ru.srt");
    std::fs::write(&srt_en, build_srt_from(&phrases, false)).map_err(|e| format!("EN SRT: {e}"))?;
    std::fs::write(&srt_ru, build_srt_from(&phrases, true)).map_err(|e| format!("RU SRT: {e}"))?;

    // Дубляж: манифест с диска (не из SESSION — см. выше).
    let manifest = dub_manifest_of(key);
    let mut dub_track: Option<PathBuf> = None;
    if let Some(m) = manifest.as_ref().filter(|m| !m.entries.is_empty()) {
        let track = tmp.join("export_dub.wav");
        build_dub_track(m, vid_dur, &track)?;
        dub_track = Some(track);
    }

    crate::output::mux_to_path(
        &source.to_string_lossy(),
        &srt_en.to_string_lossy(),
        &srt_ru.to_string_lossy(),
        &out.to_string_lossy(),
        fmt,
        ffmpeg_cfg,
        mix_volume,
        dub_volume,
        dub_track.as_ref().map(|p| p.to_string_lossy().to_string()).as_deref(),
    )
    .map_err(|e| format!("мукс: {e}"))?;

    let _ = std::fs::remove_file(&srt_en);
    let _ = std::fs::remove_file(&srt_ru);
    if let Some(t) = &dub_track {
        let _ = std::fs::remove_file(t);
    }
    log::info!("Cache: сохранено {}", out.display());
    Ok(SaveReport { output: out.to_string_lossy().to_string(), with_dub: dub_track.is_some(), duration_s: vid_dur })
}

/// Построить SRT из закэшированных фраз. `ru=false` — EN-дорожка (текст
/// `en`), `ru=true` — RU (только фразы с переводом). Спикеров в Live нет,
/// поэтому префикса `[Speaker]` не ставим (в отличие от офлайн-SRT).
pub fn build_srt(ru: bool) -> String {
    build_srt_from(&cached_phrases(), ru)
}

/// Чистое ядро SRT: тестируется без SESSION и без диска.
pub fn build_srt_from(phrases: &[CachedPhrase], ru: bool) -> String {
    let mut content = String::from("\u{FEFF}");
    let mut idx = 0;
    for p in phrases {
        // SKIP_MARKER фильтруется на ОБЕИХ дорожках: контракт метки — «не
        // показывать юзеру нигде» (AGENTS.md), а сборщик SRT один на всё.
        // В EN-дорожку метка сегодня попасть не может (она приходит из ASR,
        // а метка — артефакт перевода), но фильтр бесплатный и закрывает
        // дыру на будущее.
        let text = if ru {
            match p.ru.as_deref() {
                Some(t) if !t.trim().is_empty() && t.trim() != crate::comm::SKIP_MARKER => t.trim(),
                _ => continue,
            }
        } else {
            let t = p.en.trim();
            if t.is_empty() || t == crate::comm::SKIP_MARKER {
                continue;
            }
            t
        };
        idx += 1;
        content.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            idx,
            srt_ts(p.t0),
            srt_ts(p.t1),
            text
        ));
    }
    content
}

fn srt_ts(secs: f64) -> String {
    let total_ms = (secs.max(0.0) * 1000.0 + 0.5) as u64;
    let h = total_ms / 3_600_000;
    let m = (total_ms % 3_600_000) / 60_000;
    let s = (total_ms % 60_000) / 1_000;
    let ms = total_ms % 1_000;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_youtube_forms() {
        assert_eq!(canonical_key("https://www.youtube.com/watch?v=dQw4w9WgXcQ").as_deref(), Some("yt:dQw4w9WgXcQ"));
        assert_eq!(canonical_key("https://youtu.be/dQw4w9WgXcQ?t=42").as_deref(), Some("yt:dQw4w9WgXcQ"));
        assert_eq!(canonical_key("https://www.youtube.com/shorts/dQw4w9WgXcQ").as_deref(), Some("yt:dQw4w9WgXcQ"));
        assert_eq!(canonical_key("https://www.youtube.com/live/dQw4w9WgXcQ").as_deref(), Some("yt:dQw4w9WgXcQ"));
        assert_eq!(canonical_key("https://m.youtube.com/watch?app=desktop&v=dQw4w9WgXcQ").as_deref(), Some("yt:dQw4w9WgXcQ"));
    }

    #[test]
    fn canonical_twitch_vod() {
        assert_eq!(canonical_key("https://www.twitch.tv/videos/1234567890").as_deref(), Some("tw:1234567890"));
        // живой канал — не ролик
        assert_eq!(canonical_key("https://www.twitch.tv/somechannel"), None);
    }

    #[test]
    fn canonical_unknown_hash_stable() {
        // resolve_key пишет индекс на диск: без изоляции теста он трогает
        // реальный ~/.deedub. Проверяем только стабильность канонизации.
        let a = canonical_key("https://example.com/a");
        let b = canonical_key("https://example.com/a");
        assert_eq!(a, b);
        assert_eq!(a, None);
    }

    #[test]
    fn srt_ts_formats() {
        assert_eq!(srt_ts(0.0), "00:00:00,000");
        assert_eq!(srt_ts(65.5), "00:01:05,500");
        assert_eq!(srt_ts(3661.25), "01:01:01,250");
    }
}

