"""
VoiceTranscriber — Python pipeline service (FastAPI)
Exposes: POST /process, GET /health

Requires: faster-whisper, speechbrain, scikit-learn, soundfile, pydub, torchaudio
Optional: pyannote.audio (needs HF token)

Run:
  pip install fastapi uvicorn faster-whisper speechbrain scikit-learn soundfile pydub torchaudio
  uvicorn main:app --host 127.0.0.1 --port 8765

IMPORTANT: Always bind to 127.0.0.1 (not 0.0.0.0) so the pipeline is only
reachable from the local Express server, never from the public internet.
"""

from __future__ import annotations

import os
from pathlib import Path as _Path

# Load .env file from the same directory as main.py (if it exists)
try:
    from dotenv import load_dotenv
    load_dotenv(_Path(__file__).parent / ".env")
except ImportError:
    pass  # python-dotenv not installed — fall back to system env vars

# Force SpeechBrain to copy files instead of symlinks (required on Windows without admin rights)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HUGGINGFACE_HUB_VERBOSITY", "error")

# Read HuggingFace token from environment (set in .env or system env)
_hf_token = os.environ.get("HF_TOKEN", "").strip()
if _hf_token:
    os.environ["HUGGINGFACE_HUB_TOKEN"] = _hf_token  # huggingface_hub ≥0.14
    os.environ["HF_TOKEN"] = _hf_token                # huggingface_hub ≥0.20 alias

import base64
import io
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="VoiceTranscriber Pipeline")

# CORS: allow localhost (dev) and pplx.app (published site)
# ngrok tunnel exposes the pipeline publicly, but only the listed origins can call it.
import os as _os
_ALLOWED_ORIGINS = [
    "http://localhost:5000",
    "http://127.0.0.1:5000",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "https://whisperv3diarizationv1.pplx.app",
]
# Allow additional origins via env var (comma-separated) for flexibility
_extra = _os.environ.get("CORS_ORIGINS", "")
if _extra:
    _ALLOWED_ORIGINS.extend([o.strip() for o in _extra.split(",") if o.strip()])

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type", "ngrok-skip-browser-warning"],
)

_ecapa_classifier = None
_whisper_model = None

FILLER_RE = re.compile(r"\b(?:э+|ээ+|эм+|ээм+|мм+|м+|ы+|эээ+|ааа+|а-а-а+|ну-у+)\b", flags=re.IGNORECASE)


# ─── Models ──────────────────────────────────────────────────────────────────

class ProcessRequest(BaseModel):
    audio_base64: str
    filename: str = "audio"
    language: str = "auto"
    diar_backend: str = "speechbrain"
    num_speakers: int = 0
    bank_embeddings: Dict[str, List[float]] = {}
    speaker_match_threshold: float = 0.55


class ProcessResponse(BaseModel):
    rows: List[Dict[str, Any]]
    display_map: Dict[str, str]
    speaker_embeddings: Dict[str, Any]
    match_scores: Dict[str, float]
    duration: float
    metrics: List[Dict[str, Any]]


# ─── Helpers ─────────────────────────────────────────────────────────────────

def run_cmd(cmd: List[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{result.stderr}")


def normalize_embedding(emb: np.ndarray) -> np.ndarray:
    emb = np.asarray(emb, dtype=np.float32).reshape(-1)
    n = np.linalg.norm(emb)
    return emb / n if n > 1e-9 else emb


def convert_to_16k_mono(input_path: Path, out_path: Path) -> None:
    run_cmd([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(input_path),
        "-ac", "1", "-ar", "16000",
        str(out_path)
    ])


def format_time(seconds: float) -> str:
    t = int(round(seconds))
    h, m, s = t // 3600, (t % 3600) // 60, t % 60
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def clean_text(text: str, clean_fillers: bool = True) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    if clean_fillers:
        text = FILLER_RE.sub(" ", text)
        text = re.sub(r"\s+", " ", text).strip()
    return text


def overlap(a_s: float, a_e: float, b_s: float, b_e: float) -> float:
    return max(0.0, min(a_e, b_e) - max(a_s, b_s))


def get_ecapa():
    global _ecapa_classifier
    if _ecapa_classifier is None:
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import FetchConfig, LocalStrategy
        _ecapa_classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(Path(__file__).parent / "models" / "ecapa"),
            run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"},
            fetch_config=FetchConfig(local_strategy=LocalStrategy.COPY),
        )
    return _ecapa_classifier


def get_whisper():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        _whisper_model = WhisperModel("large-v3", device=device, compute_type=compute_type)
    return _whisper_model


def extract_embedding(wav_path: Path) -> np.ndarray:
    import soundfile as sf
    clf = get_ecapa()
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        import scipy.signal
        num = int(len(audio) * 16000 / sr)
        audio = scipy.signal.resample(audio, num)
    sig = torch.tensor(audio).unsqueeze(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sig = sig.to(device)
    with torch.no_grad():
        emb = clf.encode_batch(sig).squeeze().detach().cpu().numpy()
    return normalize_embedding(emb)


def cut_chunk(wav: Path, start: float, end: float, out: Path) -> None:
    run_cmd([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", str(start), "-t", str(max(0.01, end - start)),
        "-i", str(wav),
        "-ac", "1", "-ar", "16000",
        str(out)
    ])


# ─── VAD ──────────────────────────────────────────────────────────────────────

def energy_vad(wav_path: Path, min_dur: float = 0.6, merge_gap: float = 0.35) -> List[Tuple[float, float]]:
    import soundfile as sf
    audio, sr = sf.read(str(wav_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    frame = int(sr * 0.03)
    hop = int(sr * 0.01)
    rms, times = [], []
    for s in range(0, max(1, len(audio) - frame + 1), hop):
        chunk = audio[s:s + frame]
        if len(chunk) < frame:
            break
        rms.append(float(np.sqrt(np.mean(chunk ** 2) + 1e-10)))
        times.append((s / sr, (s + frame) / sr))
    if not rms:
        return []
    rms = np.array(rms)
    thr = max(np.quantile(rms, 0.60) * 0.85, np.max(rms) * 0.035, 1e-4)
    speech = rms > thr
    raw, active, seg_start, last_end = [], False, 0.0, 0.0
    for is_sp, (st, en) in zip(speech, times):
        if is_sp and not active:
            active, seg_start = True, st
        if is_sp:
            last_end = en
        if not is_sp and active:
            active = False
            raw.append((seg_start, last_end))
    if active:
        raw.append((seg_start, last_end))
    merged = []
    for st, en in raw:
        if en - st < min_dur:
            continue
        if merged and st - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], en)
        else:
            merged.append((st, en))
    return merged


# ─── Diarization ─────────────────────────────────────────────────────────────

def diarize_speechbrain(wav: Path, num_spk: int = 2, tmp: Path = Path("/tmp")) -> List[Dict]:
    from sklearn.cluster import AgglomerativeClustering
    regions = energy_vad(wav)
    if not regions:
        return []
    chunk_dir = tmp / "chunks"
    chunk_dir.mkdir(exist_ok=True)
    embs, valid = [], []
    for i, (s, e) in enumerate(regions):
        if e - s < 0.8:
            continue
        cp = chunk_dir / f"vad_{i:04d}.wav"
        cut_chunk(wav, s, e, cp)
        embs.append(extract_embedding(cp))
        valid.append((s, e))
    if not embs:
        return []
    X = np.vstack(embs)
    n = min(num_spk, len(X))
    if n < 2:
        labels = np.zeros(len(X), dtype=int)
    else:
        labels = AgglomerativeClustering(n_clusters=n, metric="cosine", linkage="average").fit_predict(X)
    order, nid = {}, 0
    stable = []
    for lab in labels:
        lab = int(lab)
        if lab not in order:
            order[lab] = nid
            nid += 1
        stable.append(order[lab])
    return sorted(
        [{"start": float(s), "end": float(e), "speaker": f"SPEAKER_{l:02d}"}
         for (s, e), l in zip(valid, stable)],
        key=lambda x: x["start"]
    )


def diarize_pyannote(wav: Path, hf_token: str, num_spk: int = 0,
                     min_spk: int = 1, max_spk: int = 4) -> List[Dict]:
    from pyannote.audio import Pipeline
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=hf_token)
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
    kw = {"num_speakers": num_spk} if num_spk > 0 else {"min_speakers": min_spk, "max_speakers": max_spk}
    out = pipeline(str(wav), **kw)
    diar = out.speaker_diarization if hasattr(out, "speaker_diarization") else out
    segs = []
    for turn, _, spk in diar.itertracks(yield_label=True):
        s, e = float(turn.start), float(turn.end)
        if e - s >= 0.4:
            segs.append({"start": s, "end": e, "speaker": str(spk)})
    return sorted(segs, key=lambda x: x["start"])


def merge_diar(segs: List[Dict], gap: float = 0.5) -> List[Dict]:
    merged = []
    for seg in sorted(segs, key=lambda x: x["start"]):
        if merged and merged[-1]["speaker"] == seg["speaker"] and seg["start"] - merged[-1]["end"] <= gap:
            merged[-1]["end"] = max(merged[-1]["end"], seg["end"])
        else:
            merged.append(dict(seg))
    return merged


# ─── ASR ─────────────────────────────────────────────────────────────────────

def transcribe(wav: Path, language: str = "auto") -> List[Dict]:
    model = get_whisper()
    lang = None if language == "auto" else language
    segs, _ = model.transcribe(str(wav), language=lang, task="transcribe", vad_filter=False, beam_size=5)
    return [{"start": float(s.start), "end": float(s.end), "text": str(s.text).strip()} for s in segs]


# ─── Speaker identification ───────────────────────────────────────────────────

def speaker_embeddings_from_diar(wav: Path, diar_segs: List[Dict], tmp: Path) -> Dict[str, np.ndarray]:
    grouped: Dict[str, list] = {}
    for seg in diar_segs:
        grouped.setdefault(seg["speaker"], []).append(seg)
    result = {}
    chunk_dir = tmp / "id_chunks"
    chunk_dir.mkdir(exist_ok=True)
    for spk, segs in grouped.items():
        embs, total = [], 0.0
        for i, seg in enumerate(segs):
            dur = seg["end"] - seg["start"]
            if dur < 0.8:
                continue
            cp = chunk_dir / f"{spk}_{i:04d}.wav"
            cut_chunk(wav, seg["start"], seg["end"], cp)
            embs.append(extract_embedding(cp))
            total += dur
            if len(embs) >= 8 or total >= 35:
                break
        if embs:
            result[spk] = normalize_embedding(np.mean(np.vstack(embs), axis=0))
    return result


def identify_speakers(
    wav: Path,
    diar_segs: List[Dict],
    bank_embeddings: Dict[str, List[float]],
    threshold: float,
    tmp: Path,
) -> Tuple[Dict[str, str], Dict[str, float], Dict[str, np.ndarray]]:
    spk_embs = speaker_embeddings_from_diar(wav, diar_segs, tmp)
    mapping: Dict[str, str] = {}
    scores: Dict[str, float] = {}

    bank = {k: normalize_embedding(np.array(v, dtype=np.float32)) for k, v in bank_embeddings.items()}

    if bank:
        for spk, emb in spk_embs.items():
            best_name, best_score = None, -1.0
            for name_key, ref in bank.items():
                s = float(np.dot(emb, ref))
                if s > best_score:
                    best_score = s
                    best_name = name_key
            if best_name and best_score >= threshold:
                # bank key format: "id:name"
                display_name = best_name.split(":", 1)[1] if ":" in best_name else best_name
                mapping[spk] = display_name
                scores[spk] = best_score

    # Assign SPEAKER_XX for unknowns
    unk_idx = max(1, len({v for v in mapping.values()}) + 1)
    for spk in sorted({s["speaker"] for s in diar_segs}):
        if spk not in mapping:
            mapping[spk] = f"SPEAKER_{unk_idx:02d}"
            unk_idx += 1

    return mapping, scores, spk_embs


# ─── Assign & merge transcript ───────────────────────────────────────────────

def assign_speakers(asr: List[Dict], diar: List[Dict]) -> List[Dict]:
    rows = []
    for a in asr:
        sc: Dict[str, float] = {}
        for d in diar:
            ov = overlap(a["start"], a["end"], d["start"], d["end"])
            if ov > 0:
                sc[d["speaker"]] = sc.get(d["speaker"], 0.0) + ov
        spk = max(sc, key=lambda k: sc[k]) if sc else "UNKNOWN"
        rows.append({"start": a["start"], "end": a["end"], "speaker": spk, "text": a["text"]})
    return rows


def merge_rows(rows: List[Dict], gap: float = 1.0) -> List[Dict]:
    merged = []
    for row in rows:
        text = clean_text(row["text"])
        if not text:
            continue
        if merged and merged[-1]["speaker"] == row["speaker"] and row["start"] - merged[-1]["end"] <= gap:
            merged[-1]["end"] = row["end"]
            merged[-1]["text"] = (merged[-1]["text"].rstrip() + " " + text).strip()
        else:
            merged.append({**row, "text": text})
    return merged


# ─── API ─────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    # Return minimal info — do not expose GPU model or loaded-model flags publicly
    return {"status": "ok"}


@app.post("/process-form")
async def process_form(
    audio: UploadFile = File(...),
    language: str = Form("auto"),
    diar_backend: str = Form("speechbrain"),
    num_speakers: int = Form(0),
) -> ProcessResponse:
    """Multipart/form-data version of /process. Used by the browser frontend."""
    audio_bytes = await audio.read()
    audio_b64 = base64.b64encode(audio_bytes).decode()
    safe_name = Path(audio.filename or "upload").name or "upload"
    req = ProcessRequest(
        audio_base64=audio_b64,
        filename=safe_name,
        language=language,
        diar_backend=diar_backend,
        num_speakers=num_speakers,
        bank_embeddings={},
    )
    return await process(req)


@app.post("/process")
async def process(req: ProcessRequest) -> ProcessResponse:
    metrics = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)

        # Save audio — strip all directory components to prevent path traversal
        t0 = time.perf_counter()
        audio_bytes = base64.b64decode(req.audio_base64)
        safe_filename = Path(req.filename).name  # strips ../ and subdirectories
        if not safe_filename or safe_filename.startswith("."):
            safe_filename = "audio_upload"
        raw_path = tmp / safe_filename
        # Verify the resolved path stays within tmp (belt-and-suspenders)
        if not str(raw_path.resolve()).startswith(str(Path(tmp_dir).resolve())):
            raise HTTPException(status_code=400, detail="Invalid filename")
        raw_path.write_bytes(audio_bytes)
        wav_path = tmp / "audio_16k.wav"
        convert_to_16k_mono(raw_path, wav_path)
        metrics.append({"label": "convert", "seconds": round(time.perf_counter() - t0, 3)})

        # Diarization
        t0 = time.perf_counter()
        num_spk = req.num_speakers if req.num_speakers > 0 else 2
        if req.diar_backend == "pyannote":
            hf_token = req.bank_embeddings.pop("__hf_token__", "") if "__hf_token__" in req.bank_embeddings else ""
            diar_segs = diarize_pyannote(wav_path, hf_token, req.num_speakers)
        else:
            diar_segs = diarize_speechbrain(wav_path, num_spk, tmp)
        diar_segs = merge_diar(diar_segs)
        if not diar_segs:
            raise HTTPException(status_code=422, detail="No speech segments found")
        metrics.append({"label": "diarization", "seconds": round(time.perf_counter() - t0, 3)})

        # Speaker identification
        t0 = time.perf_counter()
        display_map, match_scores, spk_embs = identify_speakers(
            wav_path, diar_segs, req.bank_embeddings, req.speaker_match_threshold, tmp
        )
        metrics.append({"label": "identification", "seconds": round(time.perf_counter() - t0, 3)})

        # ASR
        t0 = time.perf_counter()
        asr_segs = transcribe(wav_path, req.language)
        metrics.append({"label": "transcription", "seconds": round(time.perf_counter() - t0, 3)})

        # Combine
        rows = assign_speakers(asr_segs, diar_segs)
        rows = merge_rows(rows)

        # Apply display names in rows
        for row in rows:
            row["speaker_name"] = display_map.get(row["speaker"], row["speaker"])

        duration = diar_segs[-1]["end"] if diar_segs else 0.0

        # Serialize embeddings
        spk_embs_serial = {k: {"embedding": v.tolist()} for k, v in spk_embs.items()}

    return ProcessResponse(
        rows=rows,
        display_map=display_map,
        speaker_embeddings=spk_embs_serial,
        match_scores=match_scores,
        duration=duration,
        metrics=metrics,
    )
