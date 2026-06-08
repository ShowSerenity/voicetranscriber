"""
main.py — FastAPI сервер для pipeline транскрипции + диаризации.

Эндпоинты:
  GET  /health            — проверка живости
  POST /process           — JSON + base64 аудио (от Node.js proxy)
  POST /process-form      — multipart/form-data (прямо из браузера)

Запуск:
  uvicorn main:app --host 127.0.0.1 --port 8765

Конфигурация через pipeline/.env:
  HF_TOKEN=hf_...
  PIPELINE_WORK_DIR=C:/Users/YourName/speaker_pipeline_work
"""
from __future__ import annotations

import base64
import json
import tempfile
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

# Загружаем .env ДО любых других imports из core/
from core.config import (  # noqa: E402
    PipelineSettings,
    set_hf_token,
    get_hf_token,
    WORK_DIR,
    TMP_DIR,
)

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from core.pipeline import run_full_pipeline


# ── Приложение ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Tulpar Pipeline API",
    version="2.0.0",
    description="Транскрипция + диаризация с идентификацией спикеров",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── /health ───────────────────────────────────────────────────────────────────

@app.get("/health")
def health() -> dict[str, Any]:
    import torch
    return {
        "status":    "ok",
        "version":   "2.0.0",
        "cuda":      torch.cuda.is_available(),
        "work_dir":  str(WORK_DIR),
        "hf_token":  bool(get_hf_token()),
    }


# ── Модели запросов ───────────────────────────────────────────────────────────

class ProcessRequest(BaseModel):
    """JSON-тело для /process (от Node.js proxy)."""
    audio_b64:          str = ""       # base64-кодированный аудиофайл (новое имя)
    audio_base64:       str = ""       # алиас для совместимости с Node.js
    filename:           str = "audio.wav"
    hf_token:           str = ""
    diar_backend:       str = "pyannote"
    num_speakers:       int = 0
    min_speakers:       int = 1
    max_speakers:       int = 4
    language:           str = "auto"
    clean_fillers:      bool = True
    tulpar_mode:        str = "off"
    speaker_names_text: str = ""
    use_reference_identification: bool = True
    update_speaker_bank: bool = True
    speaker_match_threshold: float = 0.55
    min_segment_duration:   float = 0.70
    merge_same_speaker_gap: float = 1.0


# ── Общая логика обработки ────────────────────────────────────────────────────

def _settings_from_request(req_dict: dict[str, Any]) -> PipelineSettings:
    hf_token = str(req_dict.get("hf_token") or "").strip() or get_hf_token()
    return PipelineSettings(
        hf_token                    = hf_token,
        diar_backend                = str(req_dict.get("diar_backend") or "pyannote"),
        num_speakers                = int(req_dict.get("num_speakers") or 0),
        min_speakers                = int(req_dict.get("min_speakers") or 1),
        max_speakers                = int(req_dict.get("max_speakers") or 4),
        language                    = str(req_dict.get("language") or "auto"),
        clean_fillers               = bool(req_dict.get("clean_fillers", True)),
        tulpar_mode                 = str(req_dict.get("tulpar_mode") or "off"),
        speaker_names_text          = str(req_dict.get("speaker_names_text") or ""),
        use_reference_identification= bool(req_dict.get("use_reference_identification", True)),
        update_speaker_bank         = bool(req_dict.get("update_speaker_bank", True)),
        speaker_match_threshold     = float(req_dict.get("speaker_match_threshold") or 0.55),
        min_segment_duration        = float(req_dict.get("min_segment_duration") or 0.70),
        merge_same_speaker_gap      = float(req_dict.get("merge_same_speaker_gap") or 1.0),
    )


def _save_upload(data: bytes, filename: str) -> Path:
    """Сохранить загруженные байты во временный файл."""
    suffix = Path(filename).suffix or ".wav"
    tmp_path = TMP_DIR / f"upload_{uuid.uuid4().hex[:8]}{suffix}"
    tmp_path.write_bytes(data)
    return tmp_path


def _run_and_serialize(
    audio_path: Path,
    settings: PipelineSettings,
) -> dict[str, Any]:
    """Запустить pipeline и вернуть JSON-сериализуемый результат."""
    result = run_full_pipeline(audio_path=audio_path, settings=settings)

    outputs = result["outputs"]
    # Читаем текстовые файлы для включения в ответ
    txt_content = ""
    try:
        txt_path = outputs.get("txt")
        if txt_path and Path(txt_path).exists():
            txt_content = Path(txt_path).read_text(encoding="utf-8")
    except Exception:
        pass

    # ZIP файл → base64
    zip_b64 = ""
    try:
        zip_path = outputs.get("zip")
        if zip_path and Path(zip_path).exists():
            zip_b64 = base64.b64encode(Path(zip_path).read_bytes()).decode("ascii")
    except Exception:
        pass

    # Строки транскрипта
    rows = [
        {
            "start":        r["start"],
            "end":          r["end"],
            "speaker":      r["speaker"],
            "speaker_name": r.get("speaker_name", result["speaker_display_map"].get(r["speaker"], r["speaker"])),
            "text":         r["text"],
        }
        for r in result["rows"]
    ]

    # Собираем speaker_embeddings из voice bank для передачи в Node.js
    speaker_embeddings: dict[str, Any] = {}
    try:
        from core.speakers import load_speaker_bank
        bank = load_speaker_bank()
        for spk_id, display_name in result["speaker_display_map"].items():
            item = bank.get("speakers", {}).get(display_name)
            if item and item.get("embedding"):
                speaker_embeddings[spk_id] = {"embedding": item["embedding"]}
    except Exception:
        pass

    # match_scores: cosine similarity при идентификации (приблизительно)
    match_scores: dict[str, float] = {}
    for m in result.get("metrics") or []:
        if str(m.get("key", "")).startswith("speaker_duration_"):
            spk = str(m["key"]).replace("speaker_duration_", "")
            match_scores[spk] = 1.0  # у нас нет отдельного score, ставим 1.0 для известных

    detected_language = _read_language(result["raw_stage"].get("raw_json"))

    return {
        "status":              "ok",
        "run_id":              result["run_id"],
        "rows":                rows,
        "transcript_text":     txt_content,
        "zip_b64":             zip_b64,
        # Поля которые ожидает Node.js:
        "display_map":         result["speaker_display_map"],   # Node читает display_map
        "speaker_display_map": result["speaker_display_map"],   # дублируем для совместимости
        "speaker_embeddings":  speaker_embeddings,              # Node сохраняет в SQLite
        "match_scores":        match_scores,
        "metrics":             result["metrics"],
        "diar_segments_count": len(result["diar_segments"]),
        "language":            detected_language,
    }


def _read_language(json_path: Any) -> str | None:
    try:
        if json_path and Path(json_path).exists():
            data = json.loads(Path(json_path).read_text(encoding="utf-8"))
            return data.get("language")
    except Exception:
        pass
    return None


# ── /process (JSON + base64) ──────────────────────────────────────────────────

@app.post("/process")
def process_json(req: ProcessRequest) -> dict[str, Any]:
    """Принять аудио в base64, вернуть результат транскрипции."""
    # Декодируем аудио
    try:
        raw = req.audio_b64 or req.audio_base64
        if not raw:
            raise ValueError("Поле audio_b64 или audio_base64 обязательно")
        audio_bytes = base64.b64decode(raw)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Невалидный base64: {e}")

    audio_path = _save_upload(audio_bytes, req.filename)
    settings   = _settings_from_request(req.model_dump())

    try:
        return _run_and_serialize(audio_path, settings)
    except Exception:
        tb = traceback.format_exc()
        print(tb, flush=True)
        raise HTTPException(status_code=500, detail=tb)
    finally:
        try:
            audio_path.unlink(missing_ok=True)
        except Exception:
            pass


# ── /process-form (multipart/form-data) ──────────────────────────────────────

@app.post("/process-form")
async def process_form(
    file:                       UploadFile = File(...),
    hf_token:                   str = Form(""),
    diar_backend:               str = Form("pyannote"),
    num_speakers:               int = Form(0),
    min_speakers:               int = Form(1),
    max_speakers:               int = Form(4),
    language:                   str = Form("auto"),
    clean_fillers:              bool = Form(True),
    tulpar_mode:                str = Form("off"),
    speaker_names_text:         str = Form(""),
    use_reference_identification: bool = Form(True),
    update_speaker_bank:        bool = Form(True),
    speaker_match_threshold:    float = Form(0.55),
    min_segment_duration:       float = Form(0.70),
    merge_same_speaker_gap:     float = Form(1.0),
) -> dict[str, Any]:
    """Принять аудио через multipart/form-data (прямой вызов из браузера)."""
    audio_bytes = await file.read()
    audio_path  = _save_upload(audio_bytes, file.filename or "audio.wav")

    req_dict = dict(
        hf_token=hf_token,
        diar_backend=diar_backend,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        language=language,
        clean_fillers=clean_fillers,
        tulpar_mode=tulpar_mode,
        speaker_names_text=speaker_names_text,
        use_reference_identification=use_reference_identification,
        update_speaker_bank=update_speaker_bank,
        speaker_match_threshold=speaker_match_threshold,
        min_segment_duration=min_segment_duration,
        merge_same_speaker_gap=merge_same_speaker_gap,
    )
    settings = _settings_from_request(req_dict)

    try:
        return _run_and_serialize(audio_path, settings)
    except Exception:
        tb = traceback.format_exc()
        print(tb, flush=True)
        raise HTTPException(status_code=500, detail=tb)
    finally:
        try:
            audio_path.unlink(missing_ok=True)
        except Exception:
            pass


# ── Запуск напрямую ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    print("Запуск FastAPI сервера на http://127.0.0.1:8765", flush=True)
    uvicorn.run("main:app", host="127.0.0.1", port=8765, reload=False)
