"""
speakers.py — voice bank: embeddings, идентификация, сохранение/загрузка базы.
"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import BANK_DIR, TMP_DIR, PipelineSettings
from .audio import safe_name, cut_chunk, convert_reference_to_16k

# ── ECAPA embeddings ───────────────────────────────────────────────────────────

_ecapa_classifier = None


def _get_ecapa():
    global _ecapa_classifier
    if _ecapa_classifier is None:
        from speechbrain.inference.speaker import EncoderClassifier
        _ecapa_classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(BANK_DIR / "pretrained_ecapa"),
            run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"},
        )
    return _ecapa_classifier


def normalize_embedding(emb: np.ndarray) -> np.ndarray:
    emb  = np.asarray(emb, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(emb)
    return emb if norm <= 1e-9 else emb / norm


def extract_embedding(audio_path: Path) -> np.ndarray:
    """Извлечь L2-нормализованный embedding голоса через ECAPA-TDNN."""
    import soundfile as sf
    clf = _get_ecapa()
    audio, sr = sf.read(str(audio_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        import scipy.signal
        num   = int(len(audio) * 16000 / sr)
        audio = scipy.signal.resample(audio, num)
    sig    = torch.tensor(audio).unsqueeze(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sig    = sig.to(device)
    with torch.no_grad():
        emb = clf.encode_batch(sig).squeeze().detach().cpu().numpy()
    return normalize_embedding(emb)


# ── Speaker bank ───────────────────────────────────────────────────────────────

def load_speaker_bank(bank_path: Path | None = None) -> dict[str, Any]:
    """Загрузить базу голосов из JSON или ZIP файла."""
    bank: dict[str, Any] = {"version": 1, "speakers": {}}
    candidates = []
    if bank_path and bank_path.exists():
        candidates.append(bank_path)
    candidates.append(BANK_DIR / "speaker_bank.json")

    for path in candidates:
        if not path.exists():
            continue
        try:
            if path.suffix.lower() == ".zip":
                extract_dir = BANK_DIR / "uploaded_bank"
                if extract_dir.exists():
                    shutil.rmtree(extract_dir)
                extract_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(path, "r") as z:
                    z.extractall(extract_dir)
                json_files = list(extract_dir.rglob("speaker_bank.json"))
                if json_files:
                    data = json.loads(json_files[0].read_text(encoding="utf-8"))
                    if isinstance(data, dict) and "speakers" in data:
                        bank = data
            elif path.suffix.lower() == ".json":
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "speakers" in data:
                    bank = data
            break
        except Exception as e:
            print("Ошибка загрузки speaker bank:", path, repr(e))
    return bank


def save_speaker_bank(bank: dict[str, Any]) -> Path:
    path = BANK_DIR / "speaker_bank.json"
    path.write_text(json.dumps(bank, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def zip_speaker_bank(bank: dict[str, Any]) -> Path:
    json_path = save_speaker_bank(bank)
    zip_path  = BANK_DIR / "speaker_bank.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(json_path, arcname="speaker_bank.json")
    return zip_path


def add_reference_to_bank(bank: dict[str, Any], reference_files: list[Path]) -> dict[str, Any]:
    """Добавить эталонные голосовые файлы в базу (усредняем embedding)."""
    speakers = bank.setdefault("speakers", {})
    for ref_path in reference_files:
        try:
            name    = ref_path.stem.replace("_", " ").strip() or ref_path.stem
            wav     = convert_reference_to_16k(ref_path)
            emb     = extract_embedding(wav)
            item    = speakers.get(name, {"embedding": None, "count": 0, "files": []})
            old_cnt = int(item.get("count", 0))
            if item.get("embedding") is None or old_cnt == 0:
                new_emb, new_cnt = emb, 1
            else:
                old_emb = np.asarray(item["embedding"], dtype=np.float32)
                new_cnt = old_cnt + 1
                new_emb = normalize_embedding((old_emb * old_cnt + emb) / new_cnt)
            item["embedding"] = new_emb.tolist()
            item["count"]     = new_cnt
            item.setdefault("files", []).append(ref_path.name)
            speakers[name]    = item
            print(f"Эталон добавлен в базу: {name}")
        except Exception as e:
            print("Ошибка добавления эталона:", ref_path, repr(e))
    return bank


# ── Идентификация спикеров ────────────────────────────────────────────────────

def _parse_speaker_names(text: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line in str(text).splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        left, right = line.split("=", 1)
        if left.strip() and right.strip():
            mapping[left.strip()] = right.strip()
    return mapping


def _embeddings_from_diarization(
    wav_path: Path,
    diar_segments: list[dict[str, Any]],
) -> dict[str, np.ndarray]:
    grouped: dict[str, list[dict]] = {}
    for seg in diar_segments:
        grouped.setdefault(seg["speaker"], []).append(seg)

    chunk_dir = TMP_DIR / "identify_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, np.ndarray] = {}

    for speaker, segs in grouped.items():
        embs: list[np.ndarray] = []
        total = 0.0
        for i, seg in enumerate(segs):
            dur = float(seg["end"] - seg["start"])
            if dur < 0.8:
                continue
            chunk_path = chunk_dir / f"{safe_name(speaker)}_{i:04d}_{seg['start']:.2f}.wav"
            cut_chunk(wav_path, seg["start"], seg["end"], chunk_path)
            embs.append(extract_embedding(chunk_path))
            total += dur
            if len(embs) >= 8 or total >= 35:
                break
        if embs:
            result[speaker] = normalize_embedding(np.mean(np.vstack(embs), axis=0))
    return result


def identify_speakers(
    wav_path: Path,
    diar_segments: list[dict[str, Any]],
    settings: PipelineSettings,
    bank: dict[str, Any],
) -> dict[str, str]:
    """Вернуть mapping SPEAKER_XX → имя (из банка или ручной карты)."""
    manual_map = _parse_speaker_names(settings.speaker_names_text)

    if not settings.use_reference_identification or not bank.get("speakers"):
        return manual_map

    bank_embs: dict[str, np.ndarray] = {
        name: normalize_embedding(np.asarray(item["embedding"], dtype=np.float32))
        for name, item in bank.get("speakers", {}).items()
        if item.get("embedding") is not None
    }
    if not bank_embs:
        return manual_map

    spk_embs = _embeddings_from_diarization(wav_path, diar_segments)
    mapping  = dict(manual_map)

    for speaker, emb in spk_embs.items():
        scores = [(name, float(np.dot(emb, ref))) for name, ref in bank_embs.items()]
        if not scores:
            continue
        best_name, best_score = max(scores, key=lambda x: x[1])
        if best_score >= settings.speaker_match_threshold:
            mapping[speaker] = best_name
            print(f"{speaker} → {best_name} (similarity={best_score:.3f})")

    # Все неопознанные спикеры получают порядковые имена
    known_count   = len(set(mapping.values()))
    unknown_index = max(1, known_count + 1)
    for speaker in sorted({seg["speaker"] for seg in diar_segments}):
        if speaker not in mapping:
            mapping[speaker] = f"SPEAKER_{unknown_index:02d}"
            unknown_index   += 1

    return mapping
