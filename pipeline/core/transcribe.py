"""
transcribe.py — транскрипция через Whisper large-v3 и Tulpar v5.
"""
from __future__ import annotations

import csv
import json
import re
import time
import zipfile
from pathlib import Path
from typing import Any

import torch

from .audio import safe_stem, safe_name, format_time, cut_chunk
from .config import TMP_DIR, OUTPUT_DIR, PipelineSettings

# ── Константы ──────────────────────────────────────────────────────────────────
ASR_PAD_START = 0.15   # секунд до начала сегмента
ASR_PAD_END   = 0.15   # секунд после конца сегмента

BAD_ASR_PHRASES = [
    "субтитры", "субтитры сделаны", "subtitle", "amara.org",
    "thanks for watching", "подписывайтесь", "transcribed by",
    "translated by", "добавил", "добавила",
]

FILLER_RE = re.compile(
    r"\b(э+|а+|м+|ну+|вот|типа|короче|как\s+бы|э-э+|м-м+|ы+|э+м+|угу|ага)\b",
    flags=re.IGNORECASE | re.UNICODE,
)

ASR_INITIAL_PROMPT = (
    "Транскрипция разговора на русском или казахском языке. "
    "Чёткая речь, точная транскрипция без исправлений."
)


# ── Утилиты текста ─────────────────────────────────────────────────────────────

def is_bad_asr_text(text: str) -> bool:
    low = str(text or "").lower()
    return any(p in low for p in BAD_ASR_PHRASES)


def clean_text(text: str, clean_fillers: bool = True) -> str:
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    if clean_fillers:
        text = FILLER_RE.sub(" ", text)
        text = re.sub(r"\s+", " ", text).strip()
    return text


# ── Stage 1: RAW транскрипт всего файла ───────────────────────────────────────

def transcribe_raw_full(wav_path: Path, settings: PipelineSettings) -> dict[str, Any]:
    """Первый проход — транскрипт без диаризации (быстро отдаём черновик)."""
    from faster_whisper import WhisperModel
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    lang = None if settings.language == "auto" else settings.language

    model = WhisperModel(settings.whisper_model_size, device=device, compute_type=compute_type)
    segments_iter, info = model.transcribe(
        str(wav_path),
        language=lang,
        task="transcribe",
        vad_filter=True,
        beam_size=3,
        best_of=1,
        temperature=0.0,
        condition_on_previous_text=True,
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
        initial_prompt=ASR_INITIAL_PROMPT,
    )
    segments = []
    for seg in segments_iter:
        txt = clean_text(str(seg.text).strip(), clean_fillers=False)
        if txt:
            segments.append({
                "start": float(getattr(seg, "start", 0.0)),
                "end":   float(getattr(seg, "end", 0.0)),
                "text":  txt,
            })
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    raw_text = clean_text(" ".join(s["text"] for s in segments), clean_fillers=False)
    if is_bad_asr_text(raw_text):
        raw_text = ""

    return {
        "text":                 raw_text,
        "segments":             segments,
        "language":             getattr(info, "language", None),
        "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
        "duration":             float(getattr(info, "duration", 0.0) or 0.0),
    }


def save_raw_stage_outputs(
    audio_path: Path,
    raw_info: dict[str, Any],
    run_id: str | None = None,
) -> dict[str, Path | None]:
    """Сохранить RAW транскрипт в TXT/TSV/JSON/ZIP."""
    from .audio import safe_stem, safe_name
    run_id = safe_name(run_id or f"{safe_stem(audio_path)}_{int(time.time())}")
    out_dir = OUTPUT_DIR / run_id / "stage_01_raw_asr"
    out_dir.mkdir(parents=True, exist_ok=True)

    txt_path  = out_dir / "raw_full_transcript_no_speakers.txt"
    tsv_path  = out_dir / "raw_whisper_segments.tsv"
    json_path = out_dir / "raw_asr.json"
    zip_path  = out_dir / "stage_01_raw_asr.zip"

    txt_path.write_text(str(raw_info.get("text") or "").strip() + "\n", encoding="utf-8")

    with open(tsv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["start", "end", "text"])
        for seg in raw_info.get("segments") or []:
            writer.writerow([
                format_time(float(seg.get("start", 0.0))),
                format_time(float(seg.get("end", 0.0))),
                str(seg.get("text", "")).strip(),
            ])

    json_path.write_text(json.dumps(raw_info, ensure_ascii=False, indent=2), encoding="utf-8")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in [txt_path, tsv_path, json_path]:
            z.write(p, arcname=p.name)

    return {
        "raw_txt":       txt_path,
        "raw_tsv":       tsv_path,
        "raw_json":      json_path,
        "raw_zip":       zip_path,
        "raw_stage_dir": out_dir,
    }


# ── Stage 2: ASR по сегментам диаризации ─────────────────────────────────────

def _transcribe_chunk(model, chunk_path: Path, settings: PipelineSettings) -> str:
    lang = None if settings.language == "auto" else settings.language
    segments_iter, _ = model.transcribe(
        str(chunk_path),
        language=lang,
        task="transcribe",
        vad_filter=False,
        beam_size=3,
        best_of=1,
        temperature=0.0,
        condition_on_previous_text=False,
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
        initial_prompt=ASR_INITIAL_PROMPT,
    )
    text = clean_text(" ".join(str(seg.text).strip() for seg in segments_iter), clean_fillers=False)
    return "" if is_bad_asr_text(text) else text


def transcribe_segments(
    wav_path: Path,
    diar_segments: list[dict[str, Any]],
    settings: PipelineSettings,
) -> list[dict[str, Any]]:
    """Транскрибировать каждый диаризованный сегмент через Whisper large-v3."""
    from faster_whisper import WhisperModel
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    chunk_dir = TMP_DIR / "asr_segment_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    # Нарезаем чанки
    items = []
    for i, seg in enumerate(diar_segments):
        start = float(seg["start"])
        end   = float(seg["end"])
        if end - start < settings.min_segment_duration:
            continue
        cut_start = max(0.0, start - ASR_PAD_START)
        cut_end   = end + ASR_PAD_END
        chunk_path = chunk_dir / f"seg_{i:04d}_{safe_name(seg['speaker'])}_{start:.2f}_{end:.2f}.wav"
        cut_chunk(wav_path, cut_start, cut_end, chunk_path)
        items.append({
            "start":     start,
            "end":       end,
            "speaker":   seg["speaker"],
            "chunk_path": chunk_path,
        })

    if not items:
        return []

    model = WhisperModel(settings.whisper_model_size, device=device, compute_type=compute_type)
    for idx, item in enumerate(items, start=1):
        print(f"large-v3 segment {idx}/{len(items)}", flush=True)
        text = _transcribe_chunk(model, item["chunk_path"], settings)
        item["text"]          = text
        item["large_v3_text"] = text
        item["tulpar_text"]   = ""
        item["asr_source"]    = "large-v3"
        item["replacements"]  = ""
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Tulpar word alignment (только если включён)
    if getattr(settings, "tulpar_mode", "off") not in ("off", "", None):
        items = _apply_tulpar(items, settings)

    return [
        {
            "start":          item["start"],
            "end":            item["end"],
            "speaker":        item["speaker"],
            "text":           item["text"],
            "large_v3_text":  item["large_v3_text"],
            "tulpar_text":    item["tulpar_text"],
            "asr_source":     item["asr_source"],
            "replacements":   item.get("replacements", ""),
        }
        for item in items
    ]


# ── Tulpar v5 (word alignment для казахского) ──────────────────────────────────

def _load_tulpar():
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.float16 if device == "cuda" else torch.float32
    model_id = "IS2/tulpar-v5-large"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    return {"model": model, "processor": processor, "device": device, "dtype": dtype}


def _transcribe_tulpar(bundle: dict, chunk_path: Path) -> str:
    import soundfile as sf
    audio, sr = sf.read(str(chunk_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    proc    = bundle["processor"]
    model   = bundle["model"]
    device  = bundle["device"]
    dtype   = bundle["dtype"]
    inputs  = proc(audio, sampling_rate=sr, return_tensors="pt")
    feats   = inputs.input_features.to(device=device, dtype=dtype)
    attn    = inputs.get("attention_mask")
    if attn is not None:
        attn = attn.to(device)
    with torch.no_grad():
        gen_kwargs = {"input_features": feats, "language": "kk", "task": "transcribe", "num_beams": 2}
        if attn is not None:
            gen_kwargs["attention_mask"] = attn
        ids = model.generate(**gen_kwargs)
    return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


def _apply_tulpar(items: list[dict], settings: PipelineSettings) -> list[dict]:
    """Запустить Tulpar word alignment поверх large-v3 транскрипта."""
    from .kazakh import merge_large_tulpar_by_word_alignment  # ленивый импорт
    print(f"Tulpar v5 word-alignment: {len(items)} segments", flush=True)
    bundle = _load_tulpar()
    for n, item in enumerate(items, start=1):
        print(f"  Tulpar {n}/{len(items)}", flush=True)
        tulpar_text = _transcribe_tulpar(bundle, item["chunk_path"])
        item["tulpar_text"] = tulpar_text
        merged, replacements = merge_large_tulpar_by_word_alignment(item["large_v3_text"], tulpar_text)
        if replacements:
            item["text"]        = merged
            item["asr_source"]  = "large-v3+tulpar-wordalign"
            item["replacements"] = "; ".join(replacements)
    del bundle
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return items


# ── Слияние строк транскрипта ──────────────────────────────────────────────────

def merge_transcript_rows(
    rows: list[dict[str, Any]],
    settings: PipelineSettings,
) -> list[dict[str, Any]]:
    """Объединить соседние реплики одного спикера с паузой ≤ merge_same_speaker_gap."""
    merged: list[dict] = []
    for row in rows:
        text = clean_text(row["text"], settings.clean_fillers)
        if not text:
            continue
        if (merged
                and merged[-1]["speaker"] == row["speaker"]
                and row["start"] - merged[-1]["end"] <= settings.merge_same_speaker_gap):
            m = merged[-1]
            m["end"]  = row["end"]
            m["text"] = (m["text"].rstrip() + " " + text).strip()
            for key in ("large_v3_text", "tulpar_text"):
                if key in row:
                    m[key] = (m.get(key, "").rstrip() + " " + row.get(key, "")).strip()
            if "asr_source" in row:
                parts = set(str(m.get("asr_source", "")).split("+")) | {str(row.get("asr_source", ""))}
                m["asr_source"] = "+".join(sorted(p for p in parts if p))
            if "replacements" in row:
                parts = [p for p in [m.get("replacements", ""), row.get("replacements", "")] if p]
                m["replacements"] = "; ".join(parts)
        else:
            new       = dict(row)
            new["text"] = text
            merged.append(new)
    return merged
