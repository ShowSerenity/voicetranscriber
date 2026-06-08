import sys
import os
from pathlib import Path

# Раскомментируй если хочешь запустить на CPU (без CUDA):
#os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# ── Читаем .env вручную (надёжнее чем python-dotenv при импорте тяжёлых модулей) ──
_env_file = Path(__file__).parent / ".env"
if _env_file.exists():
    for _line in _env_file.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _key, _, _val = _line.partition("=")
            os.environ.setdefault(_key.strip(), _val.strip())

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if not HF_TOKEN:
    print("⚠️  HF_TOKEN не найден. Укажи его в pipeline/.env")
    print("   Содержимое .env должно быть:\n   HF_TOKEN=hf_xxxxxxxxxxxx\n")
else:
    print(f"✅ HF_TOKEN загружен: {HF_TOKEN[:8]}...{HF_TOKEN[-4:]}")

# Прокидываем токен во все возможные переменные ДО импорта tulpar8
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGINGFACE_HUB_TOKEN"] = HF_TOKEN
    os.environ["HF_HUB_TOKEN"] = HF_TOKEN

from tulpar8 import run_full_pipeline, PipelineSettings, set_hf_token

if HF_TOKEN:
    set_hf_token(HF_TOKEN)

# ── Настройки ──────────────────────────────────────────────
settings = PipelineSettings(
    diar_backend="pyannote",      # "pyannote" или "speechbrain"
    hf_token=HF_TOKEN,
    whisper_model_size="large-v3",
    language="auto",              # "auto", "ru", "kk", "en"
    num_speakers=0,               # 0 = автоопределение
    tulpar_mode="off",            # "word_alignment" для казахского, "off" для ru/en
    clean_fillers=True,
)

# ── Путь к аудио ───────────────────────────────────────────
# Измени имя файла если нужно (поддерживаются .mp3 .m4a .wav .flac .ogg)
audio_path = Path(__file__).parent / "test.m4a"

if not audio_path.exists():
    # Попробуем .mp3
    audio_path = Path(__file__).parent / "test.mp3"
if not audio_path.exists():
    print(f"❌ Аудиофайл не найден. Положи файл в pipeline/test.m4a или pipeline/test.mp3")
    sys.exit(1)

print(f"\n▶ Запуск pipeline для: {audio_path}\n{'='*60}")

result = run_full_pipeline(audio_path, settings)

# ── Вывод транскрипта ──────────────────────────────────────
print(f"\n{'='*60}")
print("📝 ТРАНСКРИПТ:")
print(f"{'='*60}")
for row in result["rows"]:
    spk = result["speaker_display_map"].get(row["speaker"], row["speaker"])
    start = row["start"]
    end = row["end"]
    text = row["text"]
    m_s, s_s = int(start // 60), int(start % 60)
    m_e, s_e = int(end // 60), int(end % 60)
    print(f"[{m_s:02d}:{s_s:02d}-{m_e:02d}:{s_e:02d}] {spk}: {text}")

print(f"\n{'='*60}")
print("📁 Файлы сохранены:")
for key, path in (result.get("outputs") or {}).items():
    if path and Path(str(path)).exists():
        print(f"  {key}: {path}")