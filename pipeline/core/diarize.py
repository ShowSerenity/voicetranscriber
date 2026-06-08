"""
diarize.py — диаризация (кто говорил когда) через pyannote или SpeechBrain.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import PipelineSettings, TMP_DIR
from .audio import cut_chunk, safe_name, run_cmd


# ── pyannote ───────────────────────────────────────────────────────────────────

def diarize_pyannote(wav_path: Path, settings: PipelineSettings) -> list[dict[str, Any]]:
    if not settings.hf_token.strip():
        raise ValueError("Для pyannote нужен HuggingFace token. Укажи HF_TOKEN в pipeline/.env")

    from pyannote.audio import Pipeline
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1",
        token=settings.hf_token.strip(),
    )
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))

    kwargs: dict[str, Any] = {}
    if settings.num_speakers and settings.num_speakers > 0:
        kwargs["num_speakers"] = settings.num_speakers
    else:
        kwargs["min_speakers"] = settings.min_speakers
        kwargs["max_speakers"] = settings.max_speakers

    # Передаём аудио как тензор чтобы обойти torchcodec (не работает на Windows)
    import soundfile as sf
    audio_np, sr = sf.read(str(wav_path), dtype="float32")
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1)
    audio_tensor = torch.tensor(audio_np).unsqueeze(0)  # (1, samples)
    audio_input  = {"waveform": audio_tensor, "sample_rate": sr}

    out = pipeline(audio_input, **kwargs)
    diarization = out.speaker_diarization if hasattr(out, "speaker_diarization") else out

    segments = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        start, end = float(turn.start), float(turn.end)
        if end - start >= settings.min_segment_duration:
            segments.append({"start": start, "end": end, "speaker": str(speaker)})

    return sorted(segments, key=lambda x: (x["start"], x["end"]))


# ── SpeechBrain (экспериментально) ────────────────────────────────────────────

def _energy_vad(wav_path: Path, frame_ms: int = 30, hop_ms: int = 10,
                min_duration: float = 0.6, merge_gap: float = 0.35):
    import soundfile as sf
    audio, sr = sf.read(str(wav_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    frame = int(sr * frame_ms / 1000)
    hop   = int(sr * hop_ms  / 1000)
    rms, times = [], []
    for start in range(0, max(1, len(audio) - frame + 1), hop):
        chunk = audio[start:start + frame]
        if len(chunk) < frame:
            break
        rms.append(float(np.sqrt(np.mean(chunk ** 2) + 1e-10)))
        times.append((start / sr, (start + frame) / sr))
    if not rms:
        return []
    threshold = np.mean(rms) * 0.5
    active    = [t for t, r in zip(times, rms) if r >= threshold]
    if not active:
        return []
    merged: list[tuple[float, float]] = []
    cur_s, cur_e = active[0]
    for s, e in active[1:]:
        if s - cur_e <= merge_gap:
            cur_e = e
        else:
            if cur_e - cur_s >= min_duration:
                merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    if cur_e - cur_s >= min_duration:
        merged.append((cur_s, cur_e))
    return merged


def diarize_speechbrain(wav_path: Path, settings: PipelineSettings) -> list[dict[str, Any]]:
    from speechbrain.inference.speaker import EncoderClassifier
    from sklearn.cluster import AgglomerativeClustering
    from .speakers import extract_embedding

    vad_segs = _energy_vad(wav_path)
    if not vad_segs:
        return []

    chunk_dir = TMP_DIR / "sb_diar_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    embs, valid_segs = [], []
    for i, (s, e) in enumerate(vad_segs):
        chunk_path = chunk_dir / f"chunk_{i:04d}_{s:.2f}_{e:.2f}.wav"
        cut_chunk(wav_path, s, e, chunk_path)
        try:
            emb = extract_embedding(chunk_path)
            embs.append(emb)
            valid_segs.append({"start": s, "end": e})
        except Exception:
            pass

    if not embs:
        return []

    n_speakers = settings.num_speakers if settings.num_speakers > 0 else min(
        settings.max_speakers, max(settings.min_speakers, max(2, len(embs) // 5))
    )
    n_speakers = max(1, min(n_speakers, len(embs)))

    X = np.vstack(embs)
    labels = AgglomerativeClustering(n_clusters=n_speakers, metric="cosine", linkage="average").fit_predict(X)

    segments = []
    for seg, label in zip(valid_segs, labels):
        segments.append({"start": seg["start"], "end": seg["end"], "speaker": f"SPEAKER_{int(label):02d}"})
    return sorted(segments, key=lambda x: x["start"])


# ── Постобработка ──────────────────────────────────────────────────────────────

def merge_diarization_segments(
    segments: list[dict[str, Any]],
    max_gap: float = 0.5,
) -> list[dict[str, Any]]:
    """Объединить сегменты одного спикера с паузой ≤ max_gap."""
    if not segments:
        return []
    merged = [dict(segments[0])]
    for seg in segments[1:]:
        last = merged[-1]
        if (seg["speaker"] == last["speaker"]
                and seg["start"] - last["end"] <= max_gap):
            last["end"] = max(last["end"], seg["end"])
        else:
            merged.append(dict(seg))
    return merged
