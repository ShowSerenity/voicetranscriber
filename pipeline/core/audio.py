"""
audio.py — конвертация аудио через ffmpeg.
"""
from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

from .config import TMP_DIR


# ── Утилиты ───────────────────────────────────────────────────────────────────

def run_cmd(cmd: list[str]) -> None:
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "Command failed:\n" + " ".join(cmd) +
            "\nSTDOUT:\n" + result.stdout +
            "\nSTDERR:\n" + result.stderr
        )


def safe_stem(path: Path) -> str:
    return re.sub(r"[^A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі0-9_.-]+", "_", path.stem)


def safe_name(text: str) -> str:
    text = str(text).strip() or "speaker"
    text = re.sub(r"[^A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі0-9_. -]+", "_", text)
    text = re.sub(r"\s+", "_", text).strip("_")
    return text or "speaker"


def format_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
    return f"{m:02d}:{s:02d}.{ms:03d}"


# ── Конвертация ────────────────────────────────────────────────────────────────

def convert_to_16k_mono(input_path: Path) -> Path:
    """Конвертировать любой аудиофайл в 16kHz моно WAV."""
    out = TMP_DIR / f"{safe_stem(input_path)}_{int(time.time())}_16k.wav"
    run_cmd([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(input_path),
        "-ac", "1", "-ar", "16000",
        str(out),
    ])
    return out


def convert_reference_to_16k(input_path: Path) -> Path:
    """Конвертировать эталонный файл голоса в 16kHz моно WAV."""
    out = TMP_DIR / f"ref_{safe_stem(input_path)}_16k.wav"
    run_cmd([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(input_path),
        "-ac", "1", "-ar", "16000",
        str(out),
    ])
    return out


def cut_chunk(wav_path: Path, start: float, end: float, out_path: Path) -> Path:
    """Вырезать отрезок из WAV файла."""
    run_cmd([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", str(start), "-to", str(end),
        "-i", str(wav_path),
        "-ac", "1", "-ar", "16000",
        str(out_path),
    ])
    return out_path
