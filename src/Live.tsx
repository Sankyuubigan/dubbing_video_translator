import { useState, useEffect, useRef, useCallback } from "react";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { listen } from "@tauri-apps/api/event";
import { logFrontendEvent } from "@my-tauri-plugins/plugin-logs";
import Hls from "hls.js";

/**
 * Live-вкладка (PRP «11.11.26 Live-режим Twitch.md» v2, шаги 1-5).
 *
 * Буферный time-shift: бэкенд качает поток в момент выхода сегментов, плеер
 * показывает через D секунд — за это время пайплайн готовит сабы и озвучку.
 * Шкала времени: эпоха (PDT) для twitch/url, секунды файла для file — фронт
 * берёт hls.playingDate, если есть, иначе video.currentTime.
 *
 * Очередь дубляжа — на ФРОНТЕ (правило №7 PRP): playhead дошёл до t0−LEAD →
 * live_synth; готовый WAV (live-dub) играет одиночный <audio> с даком видео
 * 0.15↔0.8; просрочка старта > SKIP_AFTER → скип со счётчиком.
 */

interface LiveStatus {
  running: boolean;
  state: string;
  port: number;
  channel: string;
  variant: string;
  delay_s: number;
  segments_downloaded: number;
  segments_failed: number;
  served_window_secs: number;
  target_duration: number;
  live_edge_pdt: string;
  stt_state: string;
  source_kind: string;
  // Режим сессии (13.11.26): "watch" — только плеер, "dub" — полный комбайн.
  mode?: string;
  mt_state: string;
  tts_state: string;
  dub_enabled: boolean;
  // Причина, по которой дубляж НЕ запущен (пусто, если работает или watch).
  dub_reason?: string;
  // YouTube-VOD (12.11.26): тип плеера и наличие отдельного аудио-прокси.
  player_kind?: string;
  // Э2.1: стратегия воспроизведения — live | vod | file. Для vod/file таймлайн
  // НЕ вытесняется (работают пауза и перемотка), плеер стартует по пребуферу.
  play_mode?: string;
  // Э2.2: готов ли пребуфер (перевод/озвучка головных фраз) — до этого
  // <video> не играет, чтобы старт был сразу с сабами и дубляжом.
  prebuffer_ready?: boolean;
  remote_audio?: boolean;
  // Headless-диагностика (env DEEDUB_LIVE_MUTE=1): громкость принудительно 0.
  muted?: boolean;
  // Э3: слоёный кэш ролика (пустой ключ — стрим, кэша нет).
  cache_key?: string;
  cache_source?: boolean;
  cache_phrases?: number;
  cache_complete?: boolean;
  cache_size_bytes?: number;
  cache_max_gb?: number;
  cache_dub_count?: number;
  // До какого момента ролика есть перевод (t1 последней MT-фразы) — честный
  // прогресс «переведено N% из длины ролика».
  cache_translated_until?: number;
  // То же значение под именем, которое отдаёт `live_status` (cache::progress):
  // шкала «переведено N%» берёт его первым, старое поле — фолбэк.
  translated_until?: number;
  // Р2.4: длительность ролика с бэкенда (yt-dlp/ffprobe) — база для процентов;
  // 0 → фолбэк на video.duration.
  video_duration?: number;
  // До какой секунды ролика есть озвучка (горизонт dub-слоя).
  voiced_until?: number;
  // Режим фонового прогрева: off | catchup | bulk | done.
  warm_state?: string;
  last_error: string;
}

interface LivePhrase {
  t0: number;
  t1: number;
  en: string;
}

type DubState = "wait" | "requested" | "ready" | "played" | "failed" | "skipped";

interface DubItem {
  id: number;
  t0: number;
  t1: number;
  ru: string;
  state: DubState;
  url?: string;
  dur?: number;
}

interface LiveCfg {
  source: "twitch" | "url" | "file";
  channel: string;
  url: string;
  filePath: string;
  voice: string;
  delay: number;
  quality: string;
  proxy: string;
  oauth: string;
  dub: boolean;
}

const CFG_KEY = "deedub_live_cfg";
const EN_SUBS_KEY = "deedub_live_en_subs";
const RU_SUBS_KEY = "deedub_live_ru_subs";
const VOL_KEY = "deedub_live_vol";
const DUB_VOL_KEY = "deedub_live_dub_vol";
const PLAYER_SIZE_KEY = "deedub_live_player_size";

// Размер плеера — как у YouTube: обычный / театр (на всю ширину окна, но без
// fullscreen) / компактный. Настройка переживает перезапуск.
type PlayerSize = "small" | "medium" | "theater";

function loadPlayerSize(): PlayerSize {
  const v = localStorage.getItem(PLAYER_SIZE_KEY);
  return v === "small" || v === "theater" ? v : "medium";
}
const QUALITIES = ["source", "1080p60", "1080p", "720p60", "720p", "480p", "360p", "160p"];
const DUB_LEAD_SECS = 3.0;
const DUB_SKIP_AFTER = 2.5;
// Саб держится на экране до t1 + GRACE: события STT/MT приходят ПОСЛЕ конца
// фразы (латентность конвейера), и строгое окно [t0..t1] к моменту прибытия
// уже прошло — саб никогда не показывался (баг вечернего прогона 12.11.26).
const SUBS_GRACE_SECS = 3.0;

function loadVol(): number {
  const n = Number(localStorage.getItem(VOL_KEY));
  return Number.isFinite(n) && n >= 0 && n <= 100 ? n : 80;
}

function loadDubVol(): number {
  const n = Number(localStorage.getItem(DUB_VOL_KEY));
  return Number.isFinite(n) && n >= 0 && n <= 100 ? n : 100;
}

function loadCfg(): LiveCfg {  try {
    const raw = localStorage.getItem(CFG_KEY);
    if (raw) {
      const p = JSON.parse(raw) as Partial<LiveCfg>;
      const source: LiveCfg["source"] =
        p.source === "url" || p.source === "file" ? p.source : "twitch";
      return {
        source,
        channel: p.channel ?? "bogur",
        url: p.url ?? "",
        filePath: p.filePath ?? "",
        voice: p.voice ?? "",
        delay: typeof p.delay === "number" ? p.delay : 20,
        quality: p.quality ?? "source",
        proxy: p.proxy ?? "",
        oauth: p.oauth ?? "",
        dub: p.dub ?? true,
      };
    }
  } catch {
    // битый JSON — стартуем с дефолта, не падаем
  }
  return {
    source: "twitch",
    channel: "bogur",
    url: "",
    filePath: "",
    voice: "",
    delay: 20,
    quality: "source",
    proxy: "",
    oauth: "",
    dub: true,
  };
}

export default function Live() {
  const [cfg, setCfg] = useState<LiveCfg>(loadCfg);
  const [status, setStatus] = useState<LiveStatus | null>(null);
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const [showEn, setShowEn] = useState(() => localStorage.getItem(EN_SUBS_KEY) !== "0");
  const [showRu, setShowRu] = useState(() => localStorage.getItem(RU_SUBS_KEY) !== "0");
  const [playerSize, setPlayerSize] = useState<PlayerSize>(loadPlayerSize);
  const [currentEn, setCurrentEn] = useState("");
  const [currentRu, setCurrentRu] = useState("");
  const [attachedPort, setAttachedPort] = useState(0);
  const [skipN, setSkipN] = useState(0);
  // Э2.2: пока пребуфер не готов, плеер стоит на 0:00 (не играем вхолостую —
  // раньше первые 20 с шли без сабов, а фразы умирали до прихода перевода).
  // Кнопка «Смотреть сразу» снимает ожидание вручную.
  const [forceStart, setForceStart] = useState(false);
  const forceStartRef = useRef(false);
  // Э3: «Сохранить на диск» — папка назначения ("" = спросим диалогом) и
  // флаг работы (мукс идёт секунды, но UI не должен позволить двойной клик).
  const [saveBusy, setSaveBusy] = useState(false);
  const [saveMsg, setSaveMsg] = useState("");
  const [saveDir, setSaveDir] = useState("");
  // Э2.2: зеркало статуса бэкенда для UI (оверлей «Подготовка…»).
  const [prebufferReady, setPrebufferReady] = useState(true);
  // Громкость оригинала (0..100): у YouTube-VOD видеопоток БЕЗ звука (itag
  // video-only), оригинал играет отдельный <audio> без нативных контролов —
  // без слайдера громкость не настроить вообще. Меняет и <video> (мукс/
  // файл/twitch), и origAudio; дак дубляжа временно прижимает оба к 0.15.
  const [vol, setVol] = useState(loadVol);
  const volRef = useRef(0.8);
  // Громкость ДУБЛЯЖА (0..100) — второй, независимый слайдер: раньше `new
  // Audio()` для дубляжа всегда играл на 1.0, и убавить/поднять саму озвучку
  // было нечем (регулировался только оригинал).
  const [dubVol, setDubVol] = useState(loadDubVol);
  const dubVolRef = useRef(1.0);
  // Длительность ролика из самого <video> — для честного «переведено N%».
  // На бэкенде длины нет (yt-dlp/ffmpeg метаданные не храним), а <video>
  // знает её сразу после загрузки метаданных. 0 = ещё неизвестна.
  const [videoDur, setVideoDur] = useState(0);

  const videoRef = useRef<HTMLVideoElement>(null);
  // Контейнер плеера: в него переносим fullscreen, иначе оверлеи сабов
  // (соседи <video> в DOM) в полноэкранном режиме не видны вовсе.
  const playerRef = useRef<HTMLDivElement>(null);
  // Пользователь НАЖАЛ паузу: poll не должен возобновлять воспроизведение.
  // Раньше раз в секунду стоял `video.paused → play()`, и пауза отменялась
  // сама через ≤1 с (жалоба 03.12.26).
  const userPausedRef = useRef(false);
  const hlsRef = useRef<Hls | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  // Оригинальный звук VOD (YouTube): отдельный <audio> на /audio, синк с видео.
  const origAudioRef = useRef<HTMLAudioElement | null>(null);
  const subsRef = useRef<LivePhrase[]>([]);
  const ruRef = useRef<DubItem[]>([]);
  const nextDubId = useRef(1);
  const playingDubRef = useRef<DubItem | null>(null);
  const prevVolumeRef = useRef(0.8);
  const dubOnRef = useRef(false);
  const showEnRef = useRef(true);
  const showRuRef = useRef(true);
  const attachedPortRef = useRef(0);
  const statusRef = useRef<LiveStatus | null>(null);
  // Э2.1/2.2: режим плеера и готовность пребуфера — дублируется в ref, чтобы
  // tick (setInterval) видел актуальное значение без пересоздания интервала.
  const playModeRef = useRef<"live" | "vod" | "file">("live");
  const prebufferReadyRef = useRef(true);
  // Э2.2: последняя позиция playhead — детект перемотки назад для сброса
  // состояний озвучки (иначе после seek назад фразы остались бы «played»).
  const prevNowRef = useRef(0);
  // Текущая позиция плеера для обработчиков событий (listen-колбэки живут вне
  // замыкания tick и без этого не знают, где юзер смотрит).
  const nowRef = useRef(0);

  const updateCfg = (patch: Partial<LiveCfg>) => setCfg((c) => ({ ...c, ...patch }));

  // Громкость: слайдер → оба медиа-элемента + база для возврата дака дубляжа.
  useEffect(() => {
    const v = Math.min(100, Math.max(0, vol)) / 100;
    volRef.current = v;
    prevVolumeRef.current = v;
    if (videoRef.current) videoRef.current.volume = v;
    if (origAudioRef.current) origAudioRef.current.volume = v;
    localStorage.setItem(VOL_KEY, String(vol));
  }, [vol]);

  // Громкость дубляжа: независимый уровень самого <audio> озвучки. Микс в
  // плеере — это orig * vol + dub * dubVol, ровно как два ползунка в экспорте.
  useEffect(() => {
    const v = Math.min(100, Math.max(0, dubVol)) / 100;
    dubVolRef.current = v;
    if (audioRef.current) audioRef.current.volume = v;
    localStorage.setItem(DUB_VOL_KEY, String(dubVol));
  }, [dubVol]);

  // Э1.3: «включён ли дубляж ФАКТИЧЕСКИ» — берём из статуса бэкенда (SSOT),
  // а не вычисляем на фронте. Раньше здесь было `cfg.dub && cfg.voice !== ""`:
  // переключатель оставался checked, голос мог протухнуть (файл удалён), и
  // фронт молча считал дубляж выключенным, не сообщая причину.
  useEffect(() => {
    dubOnRef.current = statusRef.current?.dub_enabled ?? false;
  }, [status?.dub_enabled]);

  useEffect(() => {
    showEnRef.current = showEn;
    localStorage.setItem(EN_SUBS_KEY, showEn ? "1" : "0");
  }, [showEn]);

  useEffect(() => {
    showRuRef.current = showRu;
    localStorage.setItem(RU_SUBS_KEY, showRu ? "1" : "0");
  }, [showRu]);

  useEffect(() => {
    localStorage.setItem(CFG_KEY, JSON.stringify(cfg));
  }, [cfg]);

  useEffect(() => {
    localStorage.setItem(PLAYER_SIZE_KEY, playerSize);
  }, [playerSize]);

  // Fullscreen только на контейнер .live-player: нативная кнопка <video>
  // разворачивает сам элемент, а оверлеи EN/RU-сабов — его СОСЕДИ в DOM, и в
  // полноэкранном режиме они не рендерятся (баг 03.12.26). Поэтому нативную
  // кнопку убираем (`controlsList="nofullscreen"`), а свою зовём ПРЯМО из
  // клика: `requestFullscreen` требует user activation, и перехват
  // `fullscreenchange` через exit + повторный request не срабатывал — кнопка
  // выглядела мёртвой (регрессия 0858811, жалоба 04.12.26). Слушатель ниже —
  // только для подписи кнопки.
  const [isFullscreen, setIsFullscreen] = useState(false);
  useEffect(() => {
    const onFsChange = () => setIsFullscreen(!!document.fullscreenElement);
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, []);

  const toggleFullscreen = () => {
    const el = playerRef.current;
    if (!el) return;
    if (document.fullscreenElement) void document.exitFullscreen();
    else void el.requestFullscreen?.();
  };

  // Перетаскивание локального файла в окно (режим «file»): путь берём у
  // webview (нативный drop перехватывается Tauri), не браузерное событие.
  useEffect(() => {
    let un: (() => void) | undefined;
    let dead = false;
    getCurrentWebview()
      .onDragDropEvent((event) => {
        const p = event.payload;
        if (p.type !== "drop" || !p.paths.length) return;
        const path = p.paths[0];
        setCfg((c) => (c.source === "file" ? { ...c, filePath: path } : c));
      })
      .then((f) => {
        if (dead) f();
        else un = f;
      });
    return () => {
      dead = true;
      un?.();
    };
  }, []);

  const destroyPlayer = useCallback(() => {
    if (hlsRef.current) {
      hlsRef.current.destroy();
      hlsRef.current = null;
    }
    const v = videoRef.current;
    if (v && v.src) {
      v.removeAttribute("src");
      v.load();
    }
    const oa = origAudioRef.current;
    if (oa) {
      oa.pause();
      oa.removeAttribute("src");
    }
    attachedPortRef.current = 0;
    setAttachedPort(0);
    subsRef.current = [];
    ruRef.current = [];
    playingDubRef.current = null;
    prevNowRef.current = 0;
    nowRef.current = 0;
    // Новая сессия/новый плеер: «юзер поставил паузу» — состояние ПРОШЛОГО
    // ролика. Без сброса автозапуск после пребуфера не срабатывал вовсе.
    userPausedRef.current = false;
    setCurrentEn("");
    setCurrentRu("");
  }, []);

  const attachPlayer = useCallback(
    (port: number, kind: "hls" | "file") => {
      if (attachedPortRef.current === port) return;
      const video = videoRef.current;
      if (!video) return;
      destroyPlayer();
      // Э2.2: прогрессивный режим (VOD/файл) стартует только по пребуферу:
      // играть вхолостую первые 20 с — ровно тот баг, который чиним. Стрим
      // (live) играет сразу — у него нет «головы ролика».
      const waitPrebuffer = playModeRef.current !== "live" && !prebufferReadyRef.current;
      const tryPlay = () => {
        if (waitPrebuffer && !prebufferReadyRef.current && !forceStartRef.current) return;
        video.play().catch(() => {});
      };
      if (kind === "file") {
        // Локальный файл: бэкенд раздаёт его через /media с Range/206.
        video.src = `http://127.0.0.1:${port}/media`;
        tryPlay();
      } else {
        const url = `http://127.0.0.1:${port}/live.m3u8`;
        const hls = new Hls({
          liveDurationInfinity: true,
          backBufferLength: 90,
          // Небольшой форвард-буфер: переживаем медленные сегменты, а
          // отставание от edge гасится лёгким ускорением ниже.
          maxBufferLength: 15,
          maxBufferSize: 60 * 1000 * 1000,
        });
        hlsRef.current = hls;
        hls.loadSource(url);
        hls.attachMedia(video);
        hls.on(Hls.Events.MANIFEST_PARSED, () => tryPlay());
        hls.on(Hls.Events.ERROR, (_evt, data) => {
          if (!data.fatal) return;
          if (data.type === Hls.ErrorTypes.NETWORK_ERROR) {
            // Сегмент мог уйти из скользящего окна — перезапрос с края.
            hls.startLoad(-2);
          } else if (data.type === Hls.ErrorTypes.MEDIA_ERROR) {
            hls.recoverMediaError();
          }
        });
      }
      attachedPortRef.current = port;
      setAttachedPort(port);
    },
    [destroyPlayer],
  );

  useEffect(() => {
    let alive = true;

    const audio = new Audio();
    audio.volume = dubVolRef.current;
    audioRef.current = audio;
    audio.onended = () => {
      const v = videoRef.current;
      if (v) v.volume = prevVolumeRef.current;
      const oa = origAudioRef.current;
      // Э0.7: в mute-режиме (DEEDUB_LIVE_MUTE) громкость обязана остаться 0,
      // иначе селфтест «тихо» внезапно орёт на машине после первой реплики.
      if (oa) oa.volume = statusRef.current?.muted ? 0 : volRef.current;
      playingDubRef.current = null;
    };
    const orig = new Audio();
    orig.volume = volRef.current;
    // Диагностика «тишины» VOD: без этих строк причина не видна вовсе —
    // <audio> молчит и при 404, и при ошибке декодера, и при отказе play().
    let origRetries = 0;
    orig.addEventListener("error", () => {
      const e = orig.error;
      void logFrontendEvent(
        "WARN",
        `Live-FE: /audio error code=${e ? e.code : -1} ${e?.message ?? ""}`,
      );
      // Разовый обрыв upstream (googlevideo) убивал <audio> до конца сессии:
      // элемент оставался с мёртвым pipeline, и оригинал молчал навсегда.
      // Переподключаем тот же /audio (прокси уже ретраит тело).
      //
      // Попытки НЕ ограничены тройкой: три ошибки подряд во время минутного
      // сбоя сети (или медленного googlevideo) оставляли оригинал мёртвым до
      // конца ролика — ползунок громкости «ничего не делал» (инцидент
      // 04.12.26). Держим живым всю сессию, интервал растёт до 15 с, чтобы
      // мёртвый URL не спамил сеть.
      const st = statusRef.current;
      if (!alive || !st || !st.running || st.port <= 0) return;
      origRetries += 1;
      const at = videoRef.current?.currentTime ?? 0;
      const delay = Math.min(15000, 500 + 500 * Math.min(origRetries, 29));
      window.setTimeout(() => {
        if (!alive) return;
        orig.src = `http://127.0.0.1:${st.port}/audio`;
        orig.load();
        orig.currentTime = at;
        orig.volume = statusRef.current?.muted ? 0 : volRef.current;
        void orig.play().catch(() => {});
        void logFrontendEvent(
          "FE",
          `Live-FE: /audio переподключён (попытка ${origRetries}, t=${at.toFixed(2)})`,
        );
      }, delay);
    });
    orig.addEventListener("playing", () => {
      origRetries = 0;
      void logFrontendEvent("FE", `Live-FE: /audio playing (t=${orig.currentTime.toFixed(2)})`);
    });
    origAudioRef.current = orig;

    const unSubs = listen<{ t0: number; t1: number; en: string }>("live-subs", (ev) => {
      if (!alive) return;
      subsRef.current.push(ev.payload);
    });

    const unRu = listen<{ t0: number; t1: number; ru: string }>("live-ru", (ev) => {
      if (!alive) return;
      ruRef.current.push({
        id: nextDubId.current++,
        t0: ev.payload.t0,
        t1: ev.payload.t1,
        ru: ev.payload.ru,
        state: "wait",
      });
    });

    const unDub = listen<{
      id?: number;
      t0: number;
      t1: number;
      t0_ms?: number;
      dur: number;
      url: string;
    }>("live-dub", (ev) => {
      if (!alive) return;
      // Матчинг по t0_ms, а НЕ по id: фоновый прогрев (vod|file) синтезирует
      // фразы из кэша и никакого id фронта не знает. Раньше `x.id ===
      // payload.id` не находил ничего, и озвучка прогретого ролика молчала.
      const ms = ev.payload.t0_ms ?? Math.round(ev.payload.t0 * 1000);
      const it = ruRef.current.find((x) => Math.round(x.t0 * 1000) === ms);
      if (!it) return;
      if (ev.payload.url) {
        it.url = ev.payload.url;
        it.dur = ev.payload.dur;
        // Поздний WAV не должен ПЕРЕигрывать уже прозвучавшую фразу: в
        // прогрессивном режиме бэкенд может прислать его через секунду после
        // t0. Возврат в очередь — только для ещё не игранных и не устаревших;
        // перемотка назад сбрасывает played→ready в tick.
        if (it.state !== "played") {
          it.state = nowRef.current > it.t0 + DUB_SKIP_AFTER ? "skipped" : "ready";
        }
      } else {
        // Дренаж бэкенда: фраза устарела до синтеза — RU-сабы остаются,
        // озвучки не будет.
        it.state = "failed";
      }
    });

    const poll = setInterval(async () => {
      try {
        const st = await invoke<LiveStatus>("live_status");
        if (!alive) return;
        statusRef.current = st;
        setStatus(st);
        // Диагностика без звука (DEEDUB_LIVE_MUTE=1): молчим, но играем —
        // проверяем факт воспроизведения, не выводя звук в колонки.
        if (st.muted) {
          const v = videoRef.current;
          if (v) v.volume = 0;
          const oa = origAudioRef.current;
          if (oa) oa.volume = 0;
          const da = audioRef.current;
          if (da) da.volume = 0;
        }
        // Э2.1/2.2: режим и пребуфер — в ref для tick/attachPlayer.
        playModeRef.current =
          st.play_mode === "vod" || st.play_mode === "file" ? st.play_mode : "live";
        prebufferReadyRef.current = st.prebuffer_ready ?? true;
        setPrebufferReady(st.prebuffer_ready ?? true);
        if (st.running && st.port > 0 && attachedPortRef.current !== st.port) {
          attachPlayer(st.port, st.player_kind === "file" ? "file" : "hls");
          // Э3: при подключении плеера заливаем фразы из кэша (если ролик
          // открывали раньше). Сабы/озвучка доступны сразу, без STT/MT.
          // Уже пришедшие живые события не дублируем (дедуп по t0).
          void (async () => {
            try {
              const cached = await invoke<{
                phrases: { t0: number; t1: number; en: string; ru: string | null }[];
                dub: {
                  entries: { t0: number; t1: number; dur: number; file: string }[];
                } | null;
              }>("live_cache_phrases");
              if (!alive || !cached.phrases?.length) return;
              const portNow = st.port;
              for (const p of cached.phrases) {
                if (!subsRef.current.some((x) => Math.abs(x.t0 - p.t0) < 1e-3)) {
                  subsRef.current.push({ t0: p.t0, t1: p.t1, en: p.en });
                }
                if (p.ru && !ruRef.current.some((x) => Math.abs(x.t0 - p.t0) < 1e-3)) {
                  // Готовый WAV ищем в манифесте dub-слоя — тогда озвучка
                  // повторного просмотра не синтезируется заново.
                  const d = cached.dub?.entries.find((e) => Math.abs(e.t0 - p.t0) < 1e-3);
                  ruRef.current.push({
                    id: nextDubId.current++,
                    t0: p.t0,
                    t1: p.t1,
                    ru: p.ru,
                    state: d ? "ready" : "wait",
                    url: d ? `http://127.0.0.1:${portNow}/dub/${d.file}` : undefined,
                    dur: d?.dur,
                  });
                }
              }
              subsRef.current.sort((a, b) => a.t0 - b.t0);
              ruRef.current.sort((a, b) => a.t0 - b.t0);
              void logFrontendEvent(
                "FE",
                `Live-FE: из кэша залито ${cached.phrases.length} фраз (dub ${cached.dub?.entries.length ?? 0})`,
              );
            } catch {
              // кэш не активен (стрим) — живые события покроют таймлайн
            }
          })();
          // Оригинальный звук VOD: запускается вместе с видео, синк в tick.
          const oa = origAudioRef.current;
          if (st.remote_audio && oa) {
            void logFrontendEvent(
              "FE",
              `Live-FE: подключаю /audio (port=${st.port}, vol=${oa.volume.toFixed(2)})`,
            );
            oa.src = `http://127.0.0.1:${st.port}/audio`;
            // Э2.2: на пребуфере звук тоже не играем — видео стоит на 0:00,
            // а оригинал без видео был бы «голосом из пустоты».
            if (prebufferReadyRef.current || forceStartRef.current || playModeRef.current === "live") {
              oa.play().catch((e) => {
                void logFrontendEvent(
                  "WARN",
                  `Live-FE: /audio play() отклонён: ${e?.name ?? ""} ${e?.message ?? e}`,
                );
              });
            }
          }
        }
        // Пребуфер доехал (или юзер нажал «Смотреть сразу») — запускаем видео
        // и оригинальный звук. Проверка по ref: play() зовём один раз.
        if (
          st.running &&
          attachedPortRef.current !== 0 &&
          (st.prebuffer_ready || forceStartRef.current) &&
          videoRef.current?.paused &&
          !userPausedRef.current
        ) {
          const v = videoRef.current;
          if (v && !v.ended) {
            v.play().catch(() => {});
            const oa = origAudioRef.current;
            if (oa && oa.src && oa.paused) oa.play().catch(() => {});
          }
        }
        if (!st.running && attachedPortRef.current !== 0) {
          destroyPlayer();
        }
      } catch {
        // live_status может кинуть, пока бэкенд не готов — вкладка ждёт
      }
    }, 1000);

    const tick = setInterval(() => {
      if (!alive) return;
      const video = videoRef.current;
      const st = statusRef.current;
      if (!video || !st || !st.running || attachedPortRef.current === 0) return;
      const pd = hlsRef.current?.playingDate;
      const now = pd ? pd.getTime() / 1000 : video.currentTime;
      // Э2.2: для VOD/файла now=0 — валидная позиция (плеер на пребуфере),
      // и именно на ней надо запросить озвучку головной фразы, иначе пребуфер
      // дубляжа никогда не наступит (раньше `now <= 0` выходил из tick).
      if (!Number.isFinite(now)) return;
      if (now <= 0 && playModeRef.current === "live") return;
      // Позиция для listen-колбэков (live-dub/live-ru приходят вне tick).
      nowRef.current = now;

      // Э2.3: позиция playhead → бэкенду (нужна политике прогрева: окно
      // приоритета идёт первым). Пейсинга больше нет — конвейер догоняет
      // ролик целиком, пока юзер смотрит.
      if (playModeRef.current !== "live") {
        nowRef.current = video.currentTime;
        invoke("live_player_time", { secs: video.currentTime }).catch(() => {});
        // Э2.2: перемотка назад — возвращаем фразы в «ждут» и глушим текущую
        // озвучку. Без этого всё, что уже прозвучало, при повторном просмотре
        // молчало бы: state=played и повторно не ставится.
        if (video.currentTime + 1.5 < prevNowRef.current) {
          for (const it of ruRef.current) {
            if (it.state === "played" || it.state === "skipped") {
              // WAV уже есть → фразу можно играть сразу; нет — ждём бэкенд.
              it.state = it.url ? "ready" : "wait";
            }
          }
          playingDubRef.current = null;
          audioRef.current?.pause();
        }
        prevNowRef.current = video.currentTime;
      }

      // Оригинальный звук VOD: держим на текущей позиции видео (сик по клику
      // пользователя тоже догоняется; порог 0.4 с — заметный рассинхрон).
      const oa0 = origAudioRef.current;
      if (oa0 && oa0.src) {
        if (Math.abs(oa0.currentTime - video.currentTime) > 0.4) {
          oa0.currentTime = video.currentTime;
        }
        if (video.paused && !oa0.paused) oa0.pause();
        else if (!video.paused && oa0.paused) oa0.play().catch(() => {});
      }

      // Э2.1: у VOD/файла шкала — сам ролик, и таймлайн хранится ЦЕЛИКОМ:
      // вытеснение прошлого ломало перемотку назад (сабы и озвучка исчезали).
      // Для live-стрима окно по-прежнему скользит.
      const progressive = playModeRef.current !== "live";

      // EN-сабы (шаг 2): последняя НАЧАВШАЯСЯ фраза (после late-прихода
      // find по строгому окну промахивается — фраза не показывалась вовсе),
      // держим до t1 + GRACE; новая начавшаяся фраза вытесняет старую.
      const subs = subsRef.current;
      if (!progressive) {
        while (subs.length > 0 && subs[0].t1 < now - 10) subs.shift();
      }
      let cur: LivePhrase | undefined;
      for (let i = subs.length - 1; i >= 0; i--) {
        if (subs[i].t0 <= now) {
          cur = subs[i];
          break;
        }
      }
      if (cur && now > cur.t1 + SUBS_GRACE_SECS) cur = undefined;
      setCurrentEn(showEnRef.current && cur ? cur.en : "");

      // RU-сабы (шаг 3) + очередь дубляжа (шаг 4).
      const ru = ruRef.current;
      if (!progressive) {
        while (ru.length > 0 && ru[0].t1 < now - 30 && ru[0] !== playingDubRef.current) {
          ru.shift();
        }
      }
      // RU-сабы показываются независимо от состояния озвучки: перевод уже
      // сделан, дак/скип касается только <audio>. Логика как у EN: последняя
      // начавшаяся фраза + держ до t1 + GRACE (перевод приходит позже речи).
      let curRu: DubItem | undefined;
      for (let i = ru.length - 1; i >= 0; i--) {
        if (ru[i].t0 <= now) {
          curRu = ru[i];
          break;
        }
      }
      if (curRu && now > curRu.t1 + SUBS_GRACE_SECS) curRu = undefined;
      setCurrentRu(showRuRef.current && curRu ? curRu.ru : "");

      if (dubOnRef.current) {
        // Прогрессивные режимы (vod|file): синтез идёт НА БЭКЕНДЕ фоновым
        // прогревом из кэша (ТЗ 2.4). Фронт ничего не триггерит — он только
        // читает live-dub и играет готовые WAV. Раньше здесь стоял live_synth,
        // и фронт дублировал работу воркера: две очереди на один TTS-движок.
        const progressiveDub = progressive;
        // Э2.2: на пребуфере плеер стоит на 0:00, конвейер уже ушёл вперёд —
        // правило «фраза устарела» (skip после t0+DUB_SKIP_AFTER) здесь
        // неприменимо: фраза не устарела, её ещё никто не слышал.
        for (const it of ru) {
          if (it.state !== "wait") continue;
          if (!progressive) {
            if (now > it.t0 + DUB_SKIP_AFTER) {
              it.state = "skipped";
              setSkipN((n) => n + 1);
              continue;
            }
            if (now < it.t0 - DUB_LEAD_SECS) continue;
          }
          if (progressiveDub) {
            // Ждём бэкенд. Если фраза уже позади и WAV так и не пришёл —
            // честно помечаем пропуск, а не держим вечный «ждёт».
            if (now > it.t0 + DUB_SKIP_AFTER) {
              it.state = "skipped";
              setSkipN((n) => n + 1);
            }
            continue;
          }
          it.state = "requested";
          invoke("live_synth", { id: it.id, t0: it.t0, t1: it.t1, ru: it.ru }).catch(() => {
            if (it.state === "requested") {
              it.state = "failed";
              setSkipN((n) => n + 1);
            }
          });
        }
        // Проигрывание: последовательное, один <audio>, дак громкости видео.
        // На пребуфере плеер ещё стоит (paused) — дубляж не играем, ждём
        // старта: иначе первые фразы «прозвучали» бы раньше самого видео.
        const a = audioRef.current;
        if (a && !playingDubRef.current && !video.paused) {
          const nxt = ru.find(
            (x) =>
              x.state === "ready" &&
              x.url &&
              now >= x.t0 - 0.15 &&
              now <= x.t0 + DUB_SKIP_AFTER,
          );
          if (nxt && nxt.url) {
            const url = nxt.url;
            playingDubRef.current = nxt;
            nxt.state = "played";
            prevVolumeRef.current = video.volume;
            video.volume = 0.15;
            const oaDuck = origAudioRef.current;
            if (oaDuck) oaDuck.volume = 0.15;
            a.src = url;
            a.play().catch(() => {
              // автоплей заблокирован / файл исчез — вернуть громкость
              video.volume = prevVolumeRef.current;
              // Э0.7: оригинальный звук тоже возвращаем — раньше он оставался
              // придушенным на 0.15 после каждой неудачной попытки play().
              const oaRestore = origAudioRef.current;
              if (oaRestore) oaRestore.volume = statusRef.current?.muted ? 0 : volRef.current;
              if (nxt.state === "played") nxt.state = "failed";
              playingDubRef.current = null;
            });
          }
        }
      }
    }, 250);

    return () => {
      alive = false;
      clearInterval(poll);
      clearInterval(tick);
      audioRef.current = null;
      origAudioRef.current?.pause();
      origAudioRef.current = null;
      unSubs.then((f) => f());
      unRu.then((f) => f());
      unDub.then((f) => f());
      if (hlsRef.current) {
        hlsRef.current.destroy();
        hlsRef.current = null;
      }
    };
  }, [attachPlayer, destroyPlayer]);

  const running = !!status?.running;

  const handleStart = async (mode: "watch" | "dub") => {
    setBusy(true);
    setErr("");
    // Э2.2: новая сессия — снова ждём пребуфер (forceStart от прошлой сессии
    // не должен «прыгать» через подготовку).
    forceStartRef.current = false;
    setForceStart(false);
    setPrebufferReady(true);
    prevNowRef.current = 0;
    nowRef.current = 0;
    // Пауза прошлого ролика не должна запрещать старт нового.
    userPausedRef.current = false;
    try {
      await invoke("live_start", {
        channel: cfg.channel,
        delayS: cfg.delay,
        quality: cfg.quality,
        proxy: cfg.proxy,
        oauthToken: cfg.oauth,
        sourceKind: cfg.source,
        url: cfg.url,
        filePath: cfg.filePath,
        voiceWav: cfg.voice,
        // Э1.1: переключатель и голос уходят РАЗДЕЛЬНО. Раньше здесь стояло
        // `cfg.dub && cfg.voice !== ""` — два разных факта склеивались в один
        // bool, и бэкенд не мог отличить «выключено переключателем» от
        // «голос не выбран»: в лог и статус уходила ложная причина.
        // Причину отказа строит бэкенд (SSOT) — см. live/mod.rs dub_reason.
        dubEnabled: cfg.dub,
        mode,
      });
    } catch (e) {
      setErr(String(e));
    }
    setBusy(false);
  };

  const handleStop = async () => {
    setBusy(true);
    try {
      await invoke("live_stop");
      destroyPlayer();
    } catch (e) {
      setErr(String(e));
    }
    setBusy(false);
  };

  // Э3: «Сохранить на диск» — готовый ролик с сабами и дубляжом в выбранную
  // папку. Мукс идёт секунды (`-c:v copy`), кэш при этом не удаляется.
  const handleSaveToDisk = async () => {
    if (saveBusy) return;
    setSaveMsg("");
    let dir = saveDir;
    if (!dir) {
      const res = await open({ directory: true, multiple: false });
      if (typeof res !== "string") return;
      dir = res;
      setSaveDir(res);
    }
    setSaveBusy(true);
    try {
      const dur = videoRef.current?.duration;
      const rep = await invoke<{ output: string; with_dub: boolean }>(
        "live_save_to_disk",
        {
          destDir: dir,
          durationS: Number.isFinite(dur) && (dur ?? 0) > 0 ? dur : null,
          // Тот же прокси, что у сессии: без него сборка не сможет докачать
          // source на сети, где YouTube API доступен только через прокси.
          proxy: cfg.proxy,
        },
      );
      setSaveMsg(`Сохранено: ${rep.output}${rep.with_dub ? " (с дубляжом)" : " (только сабы)"}`);
    } catch (e) {
      setSaveMsg(`Ошибка сохранения: ${e}`);
    }
    setSaveBusy(false);
  };

  const pickFile = async () => {
    const res = await open({
      multiple: false,
      filters: [{ name: "Видео", extensions: ["mp4", "mkv", "webm", "mov", "avi", "ts", "m4v"] }],
    });
    if (typeof res === "string") updateCfg({ filePath: res });
  };

  const pickVoice = async () => {
    const res = await open({
      multiple: false,
      filters: [{ name: "WAV", extensions: ["wav"] }],
    });
    if (typeof res === "string") updateCfg({ voice: res });
  };

  const startDisabled =
    busy ||
    (cfg.source === "twitch" && !cfg.channel.trim()) ||
    (cfg.source === "url" && !cfg.url.trim()) ||
    (cfg.source === "file" && !cfg.filePath);

  const isTwitch = cfg.source === "twitch";
  const isLiveLike = cfg.source === "twitch" || cfg.source === "url";

  return (
    <div className="live-tab">
      <div className="live-setup">
        <div className="live-source-row">
          <label>
            Источник:{" "}
            <select
              value={cfg.source}
              onChange={(e) => updateCfg({ source: e.target.value as LiveCfg["source"] })}
              disabled={running}
            >
              <option value="twitch">Twitch (канал)</option>
              <option value="url">Ссылка (YouTube и пр.)</option>
              <option value="file">Локальный файл</option>
            </select>
          </label>

          {isTwitch && (
            <label>
              Канал:{" "}
              <input
                value={cfg.channel}
                onChange={(e) => updateCfg({ channel: e.target.value })}
                placeholder="bogur"
                disabled={running}
              />
            </label>
          )}

          {cfg.source === "url" && (
            <label>
              Ссылка:{" "}
              <input
                value={cfg.url}
                onChange={(e) => updateCfg({ url: e.target.value })}
                placeholder="https://www.youtube.com/watch?v=…"
                disabled={running}
              />
            </label>
          )}

          {cfg.source === "file" && (
            <label className="live-file-row">
              Файл: <span className="live-file-path">{cfg.filePath || "не выбран"}</span>
              <button onClick={pickFile} disabled={running}>
                Выбрать…
              </button>
            </label>
          )}
        </div>

        <div className="live-source-row">
          {isLiveLike && (
            <label>
              Задержка: {cfg.delay}с{" "}
              <input
                type="range"
                min={10}
                max={60}
                step={1}
                value={cfg.delay}
                onChange={(e) => updateCfg({ delay: Number(e.target.value) })}
                disabled={running}
              />
            </label>
          )}

          {isTwitch && (
            <label>
              Качество:{" "}
              <select
                value={cfg.quality}
                onChange={(e) => updateCfg({ quality: e.target.value })}
                disabled={running}
              >
                {QUALITIES.map((q) => (
                  <option key={q} value={q}>
                    {q}
                  </option>
                ))}
              </select>
            </label>
          )}

          {isLiveLike && (
            <label>
              Прокси:{" "}
              <input
                value={cfg.proxy}
                onChange={(e) => updateCfg({ proxy: e.target.value })}
                placeholder="http://… (опционально)"
                disabled={running}
              />
            </label>
          )}

          {isTwitch && (
            <label>
              OAuth:{" "}
              <input
                type="password"
                value={cfg.oauth}
                onChange={(e) => updateCfg({ oauth: e.target.value })}
                placeholder="необязательно"
                disabled={running}
              />
            </label>
          )}
        </div>

        <div className="live-source-row">
          <label className="live-file-row">
            Голос (WAV-референс):{" "}
            <span className="live-file-path">
              {cfg.voice || "авто — голос из ролика"}
            </span>
            <button onClick={pickVoice} disabled={running}>
              Выбрать…
            </button>
          </label>
          <label>
            <input
              type="checkbox"
              checked={cfg.dub}
              onChange={(e) => updateCfg({ dub: e.target.checked })}
              disabled={running}
            />{" "}
            Озвучка дубляжа
          </label>
          <label>
            Громкость оригинала: {vol}%{" "}
            <input
              type="range"
              min={0}
              max={100}
              step={5}
              value={vol}
              onChange={(e) => setVol(Number(e.target.value))}
            />
          </label>
          <label>
            Громкость дубляжа: {dubVol}%{" "}
            <input
              type="range"
              min={0}
              max={100}
              step={5}
              value={dubVol}
              onChange={(e) => setDubVol(Number(e.target.value))}
            />
          </label>
        </div>

        <div className="live-buttons">
          {!running ? (
            <>
              <button
                onClick={() => handleStart("watch")}
                disabled={startDisabled}
                title="Только плеер: оригинальный звук и слайдер громкости. Ноль движков — ни llama-server, ни CrispASR; сабов/перевода/озвучки не будет."
              >
                Смотреть
              </button>
              <button
                onClick={() => handleStart("dub")}
                disabled={startDisabled}
                title="Полный комбайн: EN/RU-сабы + перевод + озвучка дубляжа."
              >
                Дубляж
              </button>
            </>
          ) : (
            <button onClick={handleStop} disabled={busy}>
              Остановить
            </button>
          )}
          <button onClick={() => setShowEn((v) => !v)}>
            {showEn ? "Скрыть EN-сабы" : "Показать EN-сабы"}
          </button>
          <button onClick={() => setShowRu((v) => !v)}>
            {showRu ? "Скрыть RU-сабы" : "Показать RU-сабы"}
          </button>
          {/* Э3: кнопка активна, когда ролик целиком в кэше (source + полный
              перевод). Сборка — секунды: видео копируется без перекодирования. */}
          <button
            onClick={handleSaveToDisk}
            disabled={!status?.cache_complete || saveBusy}
            title={
              status?.cache_complete
                ? "Собрать готовое видео с сабами и дубляжом в выбранную папку"
                : status && !status.cache_source
                  ? "Исходное видео ещё не скачано в кэш — без него нечего собирать"
                  : "Доступно, когда ролик переведён целиком (кэш COMPLETE)"
            }
          >
            {saveBusy ? "Сохранение…" : "Сохранить на диск"}
          </button>
        </div>

        {saveMsg && <div className="live-error">{saveMsg}</div>}

        {err && <div className="live-error">{err}</div>}
      </div>

      {/* Размер плеера (как YouTube: обычный / театр / компактный). «Театр»
          расширяет колонку под окно, не уходя в fullscreen: страница ниже
          остаётся доступной. Выбор запоминается в localStorage. */}
      <div className="live-player-bar">
        <label>
          Размер плеера:{" "}
          <select
            value={playerSize}
            onChange={(e) => setPlayerSize(e.target.value as PlayerSize)}
          >
            <option value="small">Маленький</option>
            <option value="medium">Средний</option>
            <option value="theater">Театр (во всю ширину)</option>
          </select>
        </label>
      </div>

      <div className={`live-player live-player--${playerSize}`} ref={playerRef}>
        {/* Э2.2: autoPlay убран — иначе <video> стартовал на 0:00 до готовности
            движков, и первые ~20 с шли без сабов, а ранние фразы умирали. */}
        <video
          ref={videoRef}
          controls
          // Нативную fullscreen-кнопку прячем: она разворачивает сам <video>,
          // и оверлеи сабов (соседи в DOM) исчезают. Своя кнопка ниже.
          controlsList="nofullscreen"
          playsInline
          onPause={() => {
            // Пауза, поставленная ПОЛЬЗОВАТЕЛЕМ (не нашим play()/пребуфером):
            // снимаем автовозобновление в poll.
            userPausedRef.current = true;
            // Дубляжная фраза не должна продолжать звучать поверх паузы.
            audioRef.current?.pause();
            origAudioRef.current?.pause();
          }}
          onPlay={(e) => {
            userPausedRef.current = false;
            // Пауза ставит текущую дубль-фразу на паузу (onPause выше), но
            // `onended` для неё уже не придёт, а старт следующей фразы требует
            // `!playingDubRef.current` — без этой реконсиляции после любой
            // паузы дубляж пропадал до конца ролика (инцидент 04.12.26:
            // «нажал паузу, потом продолжил — озвучки больше нет»).
            const a = audioRef.current;
            const cur = playingDubRef.current;
            if (!a || !cur || !a.paused) return;
            const off = e.currentTarget.currentTime - cur.t0;
            const dur = cur.dur && cur.dur > 0 ? cur.dur : cur.t1 - cur.t0;
            if (off >= 0 && off < dur - 0.05) {
              // Фраза ещё не кончилась — доигрываем с того же места.
              try {
                a.currentTime = off;
              } catch {
                // WAV ещё не загрузился — сыграем с начала
              }
              a.play().catch(() => {});
            } else {
              // Пауза/перемотка ушли за конец фразы: освобождаем очередь и
              // возвращаем громкость, иначе дубляж стоит навсегда.
              cur.state = "skipped";
              setSkipN((n) => n + 1);
              playingDubRef.current = null;
              const v = videoRef.current;
              if (v) v.volume = prevVolumeRef.current;
              const oa = origAudioRef.current;
              if (oa) oa.volume = statusRef.current?.muted ? 0 : volRef.current;
            }
          }}
          // Перемотка: бэкенд обязан узнать новую позицию СРАЗУ, иначе окно
          // приоритета прогрева ещё секунду живёт на старой (TTS грел бы не
          // то место, куда юзер прыгнул).
          onSeeking={(e) => {
            const t = e.currentTarget.currentTime;
            if (Number.isFinite(t) && playModeRef.current !== "live") {
              nowRef.current = t;
              invoke("live_player_time", { secs: t }).catch(() => {});
            }
          }}
          // Длительность для «переведено N%»: приходит с метаданными и при
          // смене источника (HLS отдаёт Infinity — игнорируем).
          onDurationChange={(e) => {
            const d = e.currentTarget.duration;
            if (Number.isFinite(d) && d > 0) setVideoDur(d);
          }}
          // Fullscreen НЕ на самом <video>: браузерный fullscreen показывает
          // только сам элемент, а оверлеи сабов — его соседи в DOM, и в
          // полноэкранном режиме они бы исчезли (баг 03.12.26). Играем в
          // fullscreen контейнер .live-player — сабы остаются его детьми.
          // preventDefault: не даём UA обработать двойной клик как
          // собственный fullscreen <video>.
          onDoubleClick={(e) => {
            e.preventDefault();
            toggleFullscreen();
          }}
        />
        <button
          type="button"
          className="live-fs-btn"
          onClick={toggleFullscreen}
          title={isFullscreen ? "Выйти из полноэкранного режима" : "Развернуть на весь экран"}
        >
          {isFullscreen ? "⤡ Свернуть" : "⛶ Во весь экран"}
        </button>
        {attachedPort === 0 && (
          <div className="live-placeholder">
            <div className="live-placeholder-card">
              <div className="live-placeholder-title">Плеер появится здесь</div>
              <div className="live-placeholder-detail">
                Выбери источник и запусти — задержка = время буферизации и подготовки
                сабов/озвучки
              </div>
            </div>
          </div>
        )}
        {attachedPort !== 0 && !prebufferReady && !forceStart && (
          <div className="live-placeholder">
            <div className="live-placeholder-card">
              {/* Крутилка: подготовка может идти десятки секунд (STT+MT+авто-клон),
                  и статичный текст выглядел как «застряло» (жалоба 04.12.26). */}
              <div className="live-spinner" aria-label="Идёт подготовка" />
              <div className="live-placeholder-title">Подготовка перевода/озвучки…</div>
              <div className="live-placeholder-detail">
                STT: {status?.stt_state ?? "…"} · MT: {status?.mt_state ?? "…"} · TTS:{" "}
                {status?.tts_state ?? "…"}
              </div>
              <button
                onClick={() => {
                  forceStartRef.current = true;
                  setForceStart(true);
                  const v = videoRef.current;
                  if (v) v.play().catch(() => {});
                  const oa = origAudioRef.current;
                  if (oa && oa.src) oa.play().catch(() => {});
                }}
              >
                Смотреть сразу
              </button>
            </div>
          </div>
        )}
        {currentEn && <div className="live-subs-overlay">{currentEn}</div>}
        {currentRu && <div className="live-subs-ru">{currentRu}</div>}
      </div>

      {status && (
        <div className="live-status">
          <div>
            {status.source_kind.toUpperCase()}: {status.channel || "—"} · состояние:{" "}
            {status.state}
            {status.state === "degraded" && ` (${status.last_error})`}
            {status.mode === "watch" && " · плеер (без дубляжа)"}
            {status.mode !== "watch" &&
              !status.dub_enabled &&
              ` · дубляж ВЫКЛ: ${status.dub_reason || "причина неизвестна"}`}
          </div>
          <div>
            STT: {status.stt_state} · MT: {status.mt_state} · TTS: {status.tts_state}
            {skipN > 0 && ` · озвучек пропущено: ${skipN}`}
          </div>
          <div>
            сегментов: {status.segments_downloaded} ok / {status.segments_failed} err ·
            задержка: {Math.round(status.delay_s)}с · окно:{" "}
            {Math.round(status.served_window_secs)}с
          </div>
          {/* Э3: слой кэша ролика — размер, фразы, озвучка, готовность. */}
          {!!status.cache_key && (
            <div>
              кэш: {(status.cache_size_bytes ?? 0) / 1073741824 < 0.1
                ? `${Math.round((status.cache_size_bytes ?? 0) / 1048576)} МБ`
                : `${((status.cache_size_bytes ?? 0) / 1073741824).toFixed(2)} ГБ`}
              {status.cache_max_gb ? ` / ${status.cache_max_gb} ГБ` : ""} · фраз:{" "}
              {status.cache_phrases ?? 0} · озвучено: {status.cache_dub_count ?? 0} ·{" "}
              {status.cache_complete
                ? "COMPLETE (можно сохранять)"
                : !status.cache_source
                  ? "исходник ещё не скачан в кэш (сборка видео недоступна)"
                  : "наполняется…"}
              {status.cache_source ? " · source в кэше" : ""}
            </div>
          )}
          {/* Прогресс прогрева. Две шкалы (ТЗ 2.4): «переведено» и «озвучено»
              считаются от ДЛИНЫ ролика, которую знает бэкенд (yt-dlp/ffprobe);
              фолбэк — video.duration. Раньше база была только у фронта, и
              проценты врали при первом открытии (метаданные ещё не пришли). */}
          {!!status.cache_key &&
            (() => {
              const total = (status.video_duration ?? 0) > 1
                ? (status.video_duration as number)
                : videoDur;
              if (!(total > 1)) return null;
              const mt = status.translated_until ?? status.cache_translated_until ?? 0;
              const dub = status.voiced_until ?? 0;
              const pct = (v: number) => Math.min(100, Math.round((v * 100) / total));
              return (
                <div>
                  переведено: {pct(mt)}% ({Math.round(mt)}с из {Math.round(total)}с)
                  {status.dub_enabled && <> · озвучено: {pct(dub)}% ({Math.round(dub)}с)</>}
                  {status.warm_state && status.warm_state !== "off" && (
                    <> · прогрев: {status.warm_state === "done" ? "завершён (движки погашены)" : status.warm_state === "catchup" ? "догоняет просмотр" : "фоновый"}</>
                  )}
                </div>
              );
            })()}
        </div>
      )}
    </div>
  );
}
