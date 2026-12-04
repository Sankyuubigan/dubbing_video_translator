//! Loopback HTTP-сервер для плеера вкладки Live (поправка специалиста №4:
//! axum на 127.0.0.1:0 вместо кастомного URI-протокола — WebView2 глючит на
//! медиа через WebResourceRequested: Range/206, CORS preflight, IPC-мост).
//!
//! Отдаёт:
//! - `/live.m3u8` — текущий скользящий плейлист (генерирует даунлоадер);
//! - `/seg_NNNNNN.ts` — сегменты из папки сессии.
//!
//! CORS `*` обязателен: hls.js делает XHR из webview-ориджина (dev —
//! http://localhost:5173, prod — http://tauri.localhost) на 127.0.0.1:порт.

use axum::extract::{Path, State};
use axum::http::{header, StatusCode};
use axum::response::Response;
use axum::routing::get;
use axum::Router;
use std::path::{Path as FsPath, PathBuf};
use std::sync::Arc;
use tokio::sync::RwLock;

/// Удалённый медиа-источник (YouTube-VOD): ffmpeg тянет с него звук для
/// сабов/озвучки, а плеер получает видео/звук через наш reverse-proxy с Range.
#[derive(Debug, Clone)]
pub struct RemoteMedia {
    /// Видео (мукс, если есть, иначе video-only поток).
    pub video_url: String,
    /// Отдельный аудио-поток (None, когда видео мукс со звуком).
    pub audio_url: Option<String>,
    /// Заголовки от yt-dlp (UA и пр.) — проксируются насквозь.
    pub headers: Vec<(String, String)>,
}

pub struct ServerShared {
    /// Текст текущего скользящего плейлиста; пишет даунлоадер, читает сервер.
    pub playlist: RwLock<String>,
    /// Папка сессии temp/live/<session>/ с файлами seg_*.ts.
    pub dir: PathBuf,
    /// Сигнал «первый плейлист собран»: live_start ждёт его, чтобы не отдать
    /// фронту пустой манифест (hls.js на пустом ответе даёт
    /// manifestParsingError и не восстанавливается).
    pub ready: tokio::sync::Notify,
    /// Файловый источник (шаг 5 PRP): путь к локальному видео для /media.
    /// None → /media отвечает 404 (twitch/url сессии).
    pub local_file: RwLock<Option<PathBuf>>,
    /// YouTube-VOD (12.11.26): прокси-цели для /media и /audio.
    pub remote: RwLock<Option<RemoteMedia>>,
    /// HTTP-клиент прокси (прокси-настройки юзера учтены при сборке).
    pub http: reqwest::Client,
}

pub async fn spawn(shared: Arc<ServerShared>, cancel: Arc<std::sync::atomic::AtomicBool>) -> Result<u16, String> {
    let app = Router::new()
        .route("/live.m3u8", get(playlist_handler))
        .route("/seg/{file}", get(seg_handler))
        .route("/tts/{file}", get(tts_handler))
        .route("/dub/{file}", get(dub_handler))
        .route("/audio", get(audio_proxy_handler))
        .route("/media", get(media_handler))
        .with_state(shared);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .map_err(|e| format!("Не занять порт для loopback-сервера: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Не узнать порт loopback-сервера: {e}"))?
        .port();

    tauri::async_runtime::spawn(async move {
        // Э0.4: сервер обязан УМЕРЕТЬ вместе с сессией. Раньше задача
        // `axum::serve` жила вечно (JoinHandle выбрасывался), и каждый
        // Start/Stop оставлял слушающий сокет + держал Arc<ServerShared>
        // с папкой сессии. Graceful shutdown по cancel закрывает accept-loop
        // и даёт доиграть текущим ответам.
        let shutdown = async move {
            use std::sync::atomic::Ordering;
            loop {
                if cancel.load(Ordering::SeqCst) {
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            }
        };
        if let Err(e) = axum::serve(listener, app)
            .with_graceful_shutdown(shutdown)
            .await
        {
            log::error!("Live: loopback-сервер упал: {e}");
        } else {
            log::info!("Live: loopback-сервер остановлен");
        }
    });
    log::info!("Live: loopback-сервер на 127.0.0.1:{port}");
    Ok(port)
}

async fn playlist_handler(State(sh): State<Arc<ServerShared>>) -> Response {
    let text = sh.playlist.read().await.clone();
    Response::builder()
        .status(StatusCode::OK)
        .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
        .header(header::CONTENT_TYPE, "application/vnd.apple.mpegurl")
        .header(header::CACHE_CONTROL, "no-store")
        .body(axum::body::Body::from(text))
        .unwrap_or_else(|_| empty_500())
}

async fn seg_handler(State(sh): State<Arc<ServerShared>>, Path(file): Path<String>) -> Response {
    // Санитизация: только наши имена — seg_NNNNNN.ts / seg_NNNNNN.m4s (сегменты,
    // расширение по сниффу контента: fMP4 Twitch сохраняется как .m4s) и
    // init_NNNNNN.m4s (fMP4/CMAF init из EXT-X-MAP). Никакого path traversal.
    let ok = is_media_file_name(&file);
    if !ok {
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .body(axum::body::Body::from("bad segment name"))
            .unwrap_or_else(|_| empty_500());
    }
    let content_type = if file.ends_with(".m4s") {
        "video/iso.segment"
    } else {
        "video/mp2t"
    };
    match tokio::fs::read(sh.dir.join(&file)).await {
        Ok(bytes) => Response::builder()
            .status(StatusCode::OK)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .header(header::CONTENT_TYPE, content_type)
            .body(axum::body::Body::from(bytes))
            .unwrap_or_else(|_| empty_500()),
        Err(_) => {
            // Сегмент мог быть удалён скользящим окном (крайний случай гонки) —
            // это нормальный 404 для плеера, не ошибка лога.
            Response::builder()
                .status(StatusCode::NOT_FOUND)
                .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
                .body(axum::body::Body::from("segment gone"))
                .unwrap_or_else(|_| empty_500())
        }
    }
}

/// `seg_NNNNNN.ts` / `seg_NNNNNN.m4s` / `init_NNNNNN.m4s` — имена файлов сессии.
pub fn is_media_file_name(f: &str) -> bool {
    let (stem, ext) = match (f.strip_suffix(".ts"), f.strip_suffix(".m4s")) {
        (Some(s), _) => (s, "ts"),
        (_, Some(s)) => (s, "m4s"),
        _ => return false,
    };
    let prefix = match stem.strip_prefix("seg_") {
        Some(s) => s,
        None => match stem.strip_prefix("init_") {
            Some(s) if ext == "m4s" => s,
            _ => return false,
        },
    };
    prefix.len() == 6 && prefix.bytes().all(|c| c.is_ascii_digit())
}

/// `tts_<id>.wav` — озвучка дубляжа (шаг 4): только цифры после префикса.
pub fn is_tts_file_name(f: &str) -> bool {
    let Some(stem) = f.strip_suffix(".wav") else {
        return false;
    };
    match stem.strip_prefix("tts_") {
        Some(num) => !num.is_empty() && num.bytes().all(|c| c.is_ascii_digit()),
        None => false,
    }
}

/// WAV-файл озвучки: `http://…/tts/tts_<id>.wav` для <audio> дубляжа.
async fn tts_handler(State(sh): State<Arc<ServerShared>>, Path(file): Path<String>) -> Response {
    if !is_tts_file_name(&file) {
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .body(axum::body::Body::from("bad tts name"))
            .unwrap_or_else(|_| empty_500());
    }
    match tokio::fs::read(sh.dir.join(&file)).await {
        Ok(bytes) => Response::builder()
            .status(StatusCode::OK)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .header(header::CONTENT_TYPE, "audio/wav")
            .header(header::CACHE_CONTROL, "no-store")
            .body(axum::body::Body::from(bytes))
            .unwrap_or_else(|_| empty_500()),
        Err(_) => Response::builder()
            .status(StatusCode::NOT_FOUND)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .body(axum::body::Body::from("tts gone"))
            .unwrap_or_else(|_| empty_500()),
    }
}

/// `p_NNNNNNNN.wav` — имя файла dub-слоя кэша (Э3). Только цифры в основе:
/// никакого path traversal из URL. Длина 8..=12: `{:08}` — это МИНИМУМ, и у
/// ролика длиннее 27 часов миллисекунд становится больше восьми.
pub fn is_dub_file_name(f: &str) -> bool {
    let Some(stem) = f.strip_suffix(".wav") else {
        return false;
    };
    match stem.strip_prefix("p_") {
        Some(num) => {
            (8..=12).contains(&num.len()) && num.bytes().all(|c| c.is_ascii_digit())
        }
        None => false,
    }
}

/// WAV из dub-слоя кэша: `http://…/dub/p_<ms>.wav`. Повторное открытие
/// ролика не запускает TTS — фронт ставит URL из манифеста прямо в очередь.
async fn dub_handler(State(sh): State<Arc<ServerShared>>, Path(file): Path<String>) -> Response {
    if !is_dub_file_name(&file) {
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .body(axum::body::Body::from("bad dub name"))
            .unwrap_or_else(|_| empty_500());
    }
    let dir = match crate::live::cache::current_dub_dir() {
        Some(d) => d,
        None => {
            return Response::builder()
                .status(StatusCode::NOT_FOUND)
                .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
                .body(axum::body::Body::from("dub cache off"))
                .unwrap_or_else(|_| empty_500())
        }
    };
    let _ = &sh; // state нужен для единой сигнатуры роутера
    match tokio::fs::read(dir.join(&file)).await {
        Ok(bytes) => Response::builder()
            .status(StatusCode::OK)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .header(header::CONTENT_TYPE, "audio/wav")
            .header(header::CACHE_CONTROL, "no-store")
            .body(axum::body::Body::from(bytes))
            .unwrap_or_else(|_| empty_500()),
        Err(_) => Response::builder()
            .status(StatusCode::NOT_FOUND)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .body(axum::body::Body::from("dub gone"))
            .unwrap_or_else(|_| empty_500()),
    }
}

/// Размер чанка /media: плеер просит «bytes=N-» (до конца файла), в память
/// целиком не годится (многочасовые подкасты) — отдаём частями
/// (RFC 7233: сервер вправе закрыть диапазон раньше с корректным
/// Content-Range, браузер запросит продолжение).
///
/// 512 КиБ, а не 2 МиБ: прокси буферизует чанк целиком перед ответом, и на
/// медленном googlevideo 2-МБ окно не успевало скачаться до таймаута —
/// плеер стоял, `<audio>` повторял один фрагмент (инцидент 04.12.26). При
/// 512 КиБ достаточно ~4 КБ/с, чтобы уложиться в дедлайн медиа-клиента.
const MEDIA_CHUNK: u64 = 512 * 1024;

/// Полная цепочка причин ошибки (reqwest: to_string() даёт только верх
/// «error sending request», причина DNS/TLS/connect — в source()-цепочке;
/// без неё NET-FAIL в логе не диагностируется — баг 12.11.26).
fn err_chain(e: &reqwest::Error) -> String {
    let mut msg = e.to_string();
    let mut src = std::error::Error::source(e);
    while let Some(s) = src {
        msg.push_str(&format!(" | причина: {s}"));
        src = s.source();
    }
    msg
}

/// Локальный файл источника «file»: <video src=…/media> с поддержкой Range
/// (браузер гуляет по файлу при старте/сике — без 206 плеер не живёт).
async fn media_handler(
    State(sh): State<Arc<ServerShared>>,
    headers: axum::http::HeaderMap,
) -> Response {
    use tokio::io::{AsyncReadExt, AsyncSeekExt};

    // YouTube-VOD (12.11.26): проксируем удалённое видео с Range до проверки
    // локального файла (взаимоисключающие источники).
    if let Some(rm) = sh.remote.read().await.clone() {
        let ctype = if rm.video_url.contains("mime=audio") { "audio/mp4" } else { "video/mp4" };
        log::info!(
            "Live: /media запрос (range={:?}) → ctype={ctype}",
            headers.get(header::RANGE).and_then(|v| v.to_str().ok())
        );
        return proxy_range(&sh, rm.video_url, rm.headers, &headers, ctype).await;
    }
    let Some(path) = sh.local_file.read().await.clone() else {
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .body(axum::body::Body::from("media not available"))
            .unwrap_or_else(|_| empty_500());
    };
    let Ok(meta) = tokio::fs::metadata(&path).await else {
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .body(axum::body::Body::from("media gone"))
            .unwrap_or_else(|_| empty_500());
    };
    let len = meta.len();

    // Range: только bytes=N-[M]; суффиксный «-N» и прочее — с начала.
    let mut start: u64 = 0;
    let mut ranged = false;
    if let Some(rv) = headers.get(header::RANGE).and_then(|v| v.to_str().ok()) {
        if let Some(spec) = rv.strip_prefix("bytes=") {
            let first = spec.split('-').next().unwrap_or("").trim().to_string();
            if let Ok(a) = first.parse::<u64>() {
                if a < len {
                    start = a;
                    ranged = true;
                }
            }
        }
    }
    if start >= len {
        return Response::builder()
            .status(StatusCode::RANGE_NOT_SATISFIABLE)
            .header(header::CONTENT_RANGE, format!("bytes */{len}"))
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .body(axum::body::Body::empty())
            .unwrap_or_else(|_| empty_500());
    }
    let end = len.saturating_sub(1).min(start + MEDIA_CHUNK - 1);

    let mut f = match tokio::fs::File::open(&path).await {
        Ok(f) => f,
        Err(e) => {
            log::warn!("Live: /media не открыть {}: {e}", path.display());
            return Response::builder()
                .status(StatusCode::INTERNAL_SERVER_ERROR)
                .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
                .body(axum::body::Body::from("media read error"))
                .unwrap_or_else(|_| empty_500());
        }
    };
    if f.seek(std::io::SeekFrom::Start(start)).await.is_err() {
        return Response::builder()
            .status(StatusCode::INTERNAL_SERVER_ERROR)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .body(axum::body::Body::from("media seek error"))
            .unwrap_or_else(|_| empty_500());
    }
    let mut buf = vec![0u8; (end - start + 1) as usize];
    if let Err(e) = f.read_exact(&mut buf).await {
        log::warn!("Live: /media недочитал чанк {}: {e}", path.display());
        return Response::builder()
            .status(StatusCode::INTERNAL_SERVER_ERROR)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .body(axum::body::Body::from("media read error"))
            .unwrap_or_else(|_| empty_500());
    }

    let ctype = video_content_type(&path);
    let mut rb = Response::builder()
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
        .header(header::CONTENT_TYPE, ctype)
        .header(header::CACHE_CONTROL, "no-store");
    rb = if ranged {
        rb.status(StatusCode::PARTIAL_CONTENT).header(
            header::CONTENT_RANGE,
            format!("bytes {start}-{end}/{len}"),
        )
    } else {
        rb.status(StatusCode::OK)
    };
    rb.body(axum::body::Body::from(buf)).unwrap_or_else(|_| empty_500())
}

/// Оригинальный звук YouTube-VOD: прокси на отдельный аудио-поток
/// (видео-мукс без звука не нужен — тогда /audio не запрашивается).
async fn audio_proxy_handler(
    State(sh): State<Arc<ServerShared>>,
    headers: axum::http::HeaderMap,
) -> Response {
    log::info!(
        "Live: /audio запрос (range={:?})",
        headers.get(header::RANGE).and_then(|v| v.to_str().ok())
    );
    let Some(rm) = sh.remote.read().await.clone() else {
        log::warn!("Live: /audio — remote-медиа не настроен (404)");
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .body(axum::body::Body::from("audio not available"))
            .unwrap_or_else(|_| empty_500());
    };
    let Some(url) = rm.audio_url else {
        log::warn!("Live: /audio — separate audio_url нет (мукс-видео без /audio)");
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .body(axum::body::Body::from("audio not available"))
            .unwrap_or_else(|_| empty_500());
    };
    // Content-Type по реальному контейнеру потока: YouTube-VOD отдаёт аудио
    // как WebM/opus (fmt 251), а не mp4. Chromium/WebView2 играет и под
    // неверным MIME, но декодер выбирается по type в <source>/error-логах,
    // и диагностика «тишины» без верного заголовка слепая (12.11.26).
    let ctype = if url.contains("mime=audio%2Fwebm") || url.contains("mime=audio/webm") {
        "audio/webm"
    } else {
        "audio/mp4"
    };
    log::info!("Live: /audio → upstream ctype={ctype}");
    proxy_range(&sh, url, rm.headers, &headers, ctype).await
}

/// Range-прокси на удалённый медиа-поток: плеер просит bytes=N-, мы запрашиваем
/// у источника тот же диапазон чанком MEDIA_CHUNK и отдаём 206 насквозь
/// (googlevideo Range поддерживает — проверено curl 206 на свежем URL).
async fn proxy_range(
    sh: &Arc<ServerShared>,
    url: String,
    hdrs: Vec<(String, String)>,
    in_headers: &axum::http::HeaderMap,
    ctype: &'static str,
) -> Response {
    // Диапазон плеера: только bytes=N- (суффиксный/парный — с начала).
    let mut start: u64 = 0;
    if let Some(rv) = in_headers
        .get(header::RANGE)
        .and_then(|v| v.to_str().ok())
    {
        if let Some(spec) = rv.strip_prefix("bytes=") {
            if let Ok(a) = spec.split('-').next().unwrap_or("").trim().parse::<u64>() {
                start = a;
            }
        }
    }

    let end = start.saturating_add(MEDIA_CHUNK - 1);
    // До 3 попыток: googlevideo рвёт соединение на середине тела (04.12.26 —
    // `/audio` умирал с `FFmpegDemuxer: data source error` и не восстанавливался:
    // ровно один обрыв чтения убивал звук до конца сессии).
    let mut got: Option<(Option<String>, Vec<u8>)> = None;
    let mut last_err = String::new();
    for attempt in 0..3u32 {
        if attempt > 0 {
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        }
        let mut req = sh
            .http
            .get(&url)
            .header(header::RANGE, format!("bytes={start}-{end}"));
        for (k, v) in &hdrs {
            req = req.header(k.as_str(), v.as_str());
        }
        let up = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                last_err = format!("send: {}", err_chain(&e));
                crate::live::net_log::log_net_fail("media-proxy", &url, &err_chain(&e));
                continue;
            }
        };
        // Э0.7: upstream ОБЯЗАН ответить 206 на Range. 200 = сервер проигнорировал
        // Range и отдаёт ВЕСЬ файл: `up.bytes()` тогда тянул гигабайты в RAM
        // (OOM) и отдавал плееру мусор с неверным Content-Range. Явно режем.
        let up_status = up.status();
        if up_status != StatusCode::PARTIAL_CONTENT {
            log::warn!(
                "Live: /audio|/media апстрим вернул HTTP {up_status} вместо 206 на range {start}-{end} — \
                 прокси не поддерживает Range, отдаю 502"
            );
            return Response::builder()
                .status(StatusCode::BAD_GATEWAY)
                .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
                .body(axum::body::Body::from(format!(
                    "upstream HTTP {up_status} (Range не поддержан)"
                )))
                .unwrap_or_else(|_| empty_500());
        }
        let cr = up
            .headers()
            .get(header::CONTENT_RANGE)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        match up.bytes().await {
            Ok(b) => {
                got = Some((cr, b.to_vec()));
                break;
            }
            Err(e) => {
                last_err = format!("body: {}", err_chain(&e));
                crate::live::net_log::log_net_fail("media-proxy-body", &url, &err_chain(&e));
                continue;
            }
        }
    }
    let (cr, bytes) = match got {
        Some(v) => v,
        None => {
            return Response::builder()
                .status(StatusCode::BAD_GATEWAY)
                .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
                .body(axum::body::Body::from(format!(
                    "upstream body error: {last_err}"
                )))
                .unwrap_or_else(|_| empty_500());
        }
    };

    let mut rb = Response::builder()
        .status(StatusCode::PARTIAL_CONTENT)
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
        .header(header::CONTENT_TYPE, ctype)
        .header(header::CACHE_CONTROL, "no-store");
    rb = match cr {
        Some(v) => rb.header(header::CONTENT_RANGE, v),
        None if bytes.is_empty() => rb.header(
            header::CONTENT_RANGE,
            format!("bytes */0"),
        ),
        // Э0.7: `start + len - 1` при пустом теле уходил в underflow
        // (u64 panic в debug / мусор в release). Пустой диапазон — валидный
        // ответ «bytes */N» (unsatisfied range), без вычитания.
        None => rb.header(
            header::CONTENT_RANGE,
            format!("bytes {start}-{}/*", start + bytes.len() as u64 - 1),
        ),
    };
    rb.body(axum::body::Body::from(bytes))
        .unwrap_or_else(|_| empty_500())
}

/// Content-Type по расширению локального файла (браузерному <video> он
/// нужен; неизвестное расширение — mp4 как наиболее вероятный контейнер).
fn video_content_type(p: &FsPath) -> &'static str {
    match p
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("mp4") | Some("m4v") | Some("mov") | Some("m4a") => "video/mp4",
        Some("webm") => "video/webm",
        Some("mkv") => "video/x-matroska",
        Some("avi") => "video/x-msvideo",
        Some("ts") => "video/mp2t",
        _ => "video/mp4",
    }
}

fn empty_500() -> Response {
    Response::builder()
        .status(StatusCode::INTERNAL_SERVER_ERROR)
        .body(axum::body::Body::empty())
        .expect("пустой ответ 500 всегда собирается")
}
