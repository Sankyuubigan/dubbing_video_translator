import "@my-tauri-plugins/plugin-speech";
import "@my-tauri-plugins/plugin-llama-engine";
import { open } from "@tauri-apps/plugin-dialog";

interface SettingsProps {
  ffmpegPath: string;
  setFfmpegPath: (v: string) => void;
  // Э3: кэш Live-роликов (source/STT/MT/dub-слои).
  cacheDir: string;
  setCacheDir: (v: string) => void;
  cacheMaxGb: number;
  setCacheMaxGb: (v: number) => void;
}

export default function Settings({
  ffmpegPath,
  setFfmpegPath,
  cacheDir,
  setCacheDir,
  cacheMaxGb,
  setCacheMaxGb,
}: SettingsProps) {
  const pickFfmpeg = async () => {
    const file = await open({
      multiple: false,
      filters: [{ name: "FFmpeg", extensions: ["exe"] }],
    });
    if (file && typeof file === "string") {
      setFfmpegPath(file);
    }
  };

  const pickCacheDir = async () => {
    const dir = await open({ directory: true, multiple: false });
    if (dir && typeof dir === "string") {
      setCacheDir(dir);
    }
  };

  return (
    <div className="settings">
      <h1>Настройки</h1>

      <div className="card">
        <label>Движок перевода (LLM)</label>
        <llama-engine-panel />
      </div>

      <div className="card">
        <label>Локальные модели перевода</label>
        <llama-models-panel />
      </div>

      <div className="card">
        <label>Скачать модель перевода из каталога</label>
        <llama-download-panel />
      </div>

      <div className="card">
        <label>Движок CrispASR</label>
        <speech-engine-panel />
      </div>

      <div className="card">
        <label>Модели (TTS / STT)</label>
        <speech-models-panel />
      </div>

      <div className="card">
        <label>Хранилище голосов</label>
        <speech-voice-storage />
      </div>

      <div className="card">
        <label>Кэш Live-роликов (по умолчанию ~/.deedub/cache/live)</label>
        <div className="file-row">
          <span className="file-name dim">
            {cacheDir ? cacheDir.split("\\").pop()?.split("/").pop() : "По умолчанию"}
          </span>
          <button className="btn-secondary" onClick={pickCacheDir}>
            Выбрать
          </button>
          {cacheDir && (
            <button className="btn-secondary" onClick={() => setCacheDir("")}>
              Сбросить
            </button>
          )}
        </div>
        <div className="file-row">
          <span className="dim">Лимит кэша, ГБ (0 — без лимита)</span>
          <input
            type="number"
            min={0}
            step={1}
            value={cacheMaxGb}
            onChange={(e) => {
              const n = Number(e.target.value);
              if (Number.isFinite(n) && n >= 0) setCacheMaxGb(n);
            }}
            style={{ width: 90 }}
          />
        </div>
      </div>

      <div className="card">
        <label>FFmpeg (оставьте пустым для auto-поиска)</label>
        <div className="file-row">
          <span className="file-name dim">
            {ffmpegPath ? ffmpegPath.split("\\").pop()?.split("/").pop() : "Auto (PATH / рядом с exe)"}
          </span>
          <button className="btn-secondary" onClick={pickFfmpeg}>
            Выбрать
          </button>
          {ffmpegPath && (
            <button className="btn-secondary" onClick={() => setFfmpegPath("")}>
              Сбросить
            </button>
          )}
        </div>
      </div>
    </div>
  );
}