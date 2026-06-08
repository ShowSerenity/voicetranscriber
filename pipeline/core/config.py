"""
config.py — настройки pipeline и инициализация окружения.
Читает .env из папки pipeline/, устанавливает HF_TOKEN.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ── Загружаем .env ─────────────────────────────────────────────────────────────
_ENV_FILE = Path(__file__).parent.parent / ".env"
if _ENV_FILE.exists():
    for _line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _key, _, _val = _line.partition("=")
            os.environ.setdefault(_key.strip(), _val.strip())

# ── Рабочие папки ──────────────────────────────────────────────────────────────
_DEFAULT_WORK_DIR = Path(__file__).parent.parent / "work"
WORK_DIR   = Path(os.environ.get("PIPELINE_WORK_DIR", _DEFAULT_WORK_DIR))
TMP_DIR    = WORK_DIR / "tmp"
BANK_DIR   = WORK_DIR / "speaker_bank"
OUTPUT_DIR = WORK_DIR / "outputs"
FEEDBACK_DIR = WORK_DIR / "kazakh_feedback_memory"

for _d in (TMP_DIR, BANK_DIR, OUTPUT_DIR, FEEDBACK_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ── HuggingFace токен ──────────────────────────────────────────────────────────
def set_hf_token(token: str) -> None:
    """Установить HF токен глобально (в env + huggingface_hub login)."""
    token = str(token or "").strip()
    if not token:
        return
    os.environ["HF_TOKEN"] = token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = token
    os.environ["HF_HUB_TOKEN"] = token
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    try:
        from huggingface_hub import login
        login(token=token, add_to_git_credential=False)
    except Exception as e:
        print("HF login warning:", repr(e))


def get_hf_token() -> str:
    return os.environ.get("HF_TOKEN", "").strip()


# ── Настройки pipeline ─────────────────────────────────────────────────────────
@dataclass
class PipelineSettings:
    # Диаризация
    diar_backend: str = "pyannote"          # "pyannote" | "speechbrain"
    hf_token: str = field(default_factory=get_hf_token)
    num_speakers: int = 0                   # 0 = автоопределение
    min_speakers: int = 1
    max_speakers: int = 4
    min_segment_duration: float = 0.70      # секунд
    merge_same_speaker_gap: float = 1.0     # объединять паузы до N сек

    # ASR
    whisper_model_size: str = "large-v3"
    language: str = "auto"                  # "auto" | "ru" | "kk" | "en"
    clean_fillers: bool = True              # убирать эээ/ммм/ыыы
    tulpar_mode: str = "off"               # "off" | "word_alignment"

    # Идентификация спикеров
    speaker_names_text: str = ""            # "SPEAKER_00=Амир\nSPEAKER_01=Бот"
    use_reference_identification: bool = True
    update_speaker_bank: bool = True
    speaker_match_threshold: float = 0.55

    # Казахский датасет
    kazakh_dataset_path: str = ""
