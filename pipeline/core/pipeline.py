"""
pipeline.py — главный оркестратор: run_full_pipeline() объединяет все модули.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from .audio import safe_stem, safe_name, convert_to_16k_mono
from .config import PipelineSettings, set_hf_token, get_hf_token, BANK_DIR, TMP_DIR
from .diarize import diarize_pyannote, diarize_speechbrain, merge_diarization_segments
from .outputs import save_outputs
from .speakers import (
    load_speaker_bank,
    save_speaker_bank,
    zip_speaker_bank,
    add_reference_to_bank,
    identify_speakers,
)
from .transcribe import (
    transcribe_raw_full,
    save_raw_stage_outputs,
    transcribe_segments,
    merge_transcript_rows,
)


# ── Тип коллбэка прогресса ────────────────────────────────────────────────────
# stage_callback(stage: str, message: str) — вызывается на каждом этапе
StageCallback = Callable[[str, str], None]


def _noop_callback(stage: str, message: str) -> None:
    print(f"[{stage}] {message}", flush=True)


# ── Основная функция ──────────────────────────────────────────────────────────

def run_full_pipeline(
    audio_path: Path,
    settings: PipelineSettings,
    reference_files: list[Path] | None = None,
    bank_path: Path | None = None,
    stage_callback: StageCallback | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """
    Запустить полный pipeline транскрипции + диаризации.

    Args:
        audio_path:       Путь к аудиофайлу (любой формат, ffmpeg конвертирует).
        settings:         PipelineSettings с параметрами.
        reference_files:  Список эталонных аудиофайлов голосов для voice bank.
        bank_path:        Путь к существующему speaker_bank.json/.zip (опционально).
        stage_callback:   Функция (stage, message) для отслеживания прогресса.
        run_id:           Идентификатор запуска (для именования выходных файлов).

    Returns:
        dict с ключами:
          rows                — итоговые строки транскрипта
          diar_segments       — сегменты диаризации
          outputs             — пути к выходным файлам (txt, tsv, json, zip, ...)
          metrics             — список метрик
          speaker_display_map — маппинг SPEAKER_XX → имя
          wav_path            — путь к сконвертированному WAV
          audio_path          — исходный путь аудио
          raw_stage           — пути к файлам Stage 1 RAW
    """
    cb = stage_callback or _noop_callback
    audio_path = Path(audio_path)
    run_id = run_id or safe_name(f"{safe_stem(audio_path)}_{int(time.time())}")
    reference_files = reference_files or []

    # ── 1. Установить HF токен ────────────────────────────────────────────────
    token = settings.hf_token or get_hf_token()
    if token:
        set_hf_token(token)
        settings.hf_token = token
    cb("init", f"Запуск pipeline: {audio_path.name}  run_id={run_id}")

    # ── 2. Конвертация в 16kHz WAV ────────────────────────────────────────────
    cb("audio", "Конвертация аудио в 16kHz WAV...")
    wav_path = convert_to_16k_mono(audio_path)
    cb("audio", f"Готово: {wav_path.name}")

    # ── 3. Stage 1: RAW транскрипт всего файла ────────────────────────────────
    cb("asr_raw", "Stage 1: RAW транскрипция (Whisper large-v3)...")
    raw_info = transcribe_raw_full(wav_path, settings)
    raw_stage = save_raw_stage_outputs(audio_path, raw_info, run_id=run_id)
    cb("asr_raw", (
        f"RAW транскрипт готов. Язык: {raw_info.get('language')} "
        f"({raw_info.get('language_probability', 0):.2%}), "
        f"длительность: {raw_info.get('duration', 0):.1f}с"
    ))

    # ── 4. Загрузка voice bank ────────────────────────────────────────────────
    cb("bank", "Загрузка voice bank...")
    bank = load_speaker_bank(bank_path)
    cb("bank", f"Спикеров в банке: {len(bank.get('speakers', {}))}")

    # ── 5. Добавить эталонные файлы в банк ───────────────────────────────────
    if reference_files:
        cb("bank", f"Добавление {len(reference_files)} эталонных файлов в банк...")
        bank = add_reference_to_bank(bank, reference_files)
        if settings.update_speaker_bank:
            save_speaker_bank(bank)
        cb("bank", "Эталоны добавлены.")

    # ── 6. Диаризация ────────────────────────────────────────────────────────
    cb("diarize", f"Диаризация ({settings.diar_backend})...")
    try:
        if settings.diar_backend == "pyannote":
            diar_segments = diarize_pyannote(wav_path, settings)
        else:
            diar_segments = diarize_speechbrain(wav_path, settings)
    except Exception as e:
        cb("diarize", f"Ошибка диаризации: {e}. Откат к SpeechBrain...")
        try:
            diar_segments = diarize_speechbrain(wav_path, settings)
        except Exception as e2:
            cb("diarize", f"SpeechBrain тоже упал: {e2}. Создаём один сегмент для всего файла.")
            diar_segments = [{"start": 0.0, "end": raw_info.get("duration", 0.0), "speaker": "SPEAKER_00"}]

    cb("diarize", f"Сырых сегментов: {len(diar_segments)}")

    # ── 7. Объединение соседних сегментов ────────────────────────────────────
    diar_segments = merge_diarization_segments(diar_segments)
    cb("diarize", f"После merge: {len(diar_segments)} сегментов")

    # ── 8. Идентификация спикеров ─────────────────────────────────────────────
    cb("identify", "Идентификация спикеров...")
    speaker_display_map = identify_speakers(wav_path, diar_segments, settings, bank)
    cb("identify", f"Маппинг: {speaker_display_map}")

    # Обновить bank новыми сегментами (только если выбрано)
    if settings.update_speaker_bank and diar_segments:
        _update_bank_from_diarization(wav_path, diar_segments, speaker_display_map, bank)
        save_speaker_bank(bank)

    # ── 9. Формируем display_map с правильными именами ────────────────────────
    all_speakers = sorted({seg["speaker"] for seg in diar_segments})
    for spk in all_speakers:
        if spk not in speaker_display_map:
            speaker_display_map[spk] = spk

    # ── 10. ASR по сегментам диаризации ──────────────────────────────────────
    cb("asr_seg", f"Stage 2: ASR по {len(diar_segments)} сегментам...")
    rows = transcribe_segments(wav_path, diar_segments, settings)
    cb("asr_seg", f"Получено {len(rows)} строк транскрипта")

    # Подставляем имена спикеров в rows
    for row in rows:
        row["speaker_name"] = speaker_display_map.get(row["speaker"], row["speaker"])

    # ── 11. Merge соседних реплик ─────────────────────────────────────────────
    rows = merge_transcript_rows(rows, settings)
    cb("merge", f"После объединения: {len(rows)} строк")

    # ── 12. Метрики ───────────────────────────────────────────────────────────
    metrics = _compute_metrics(rows, diar_segments, raw_info)

    # ── 13. Сохранение ZIP speaker bank ──────────────────────────────────────
    speaker_bank_zip: Path | None = None
    if bank.get("speakers") and settings.update_speaker_bank:
        try:
            speaker_bank_zip = zip_speaker_bank(bank)
        except Exception as e:
            cb("bank", f"Не удалось создать ZIP speaker bank: {e}")

    # ── 14. Сохранение выходных файлов ───────────────────────────────────────
    cb("outputs", "Сохранение результатов...")
    outputs = save_outputs(
        audio_path=audio_path,
        rows=rows,
        diar_segments=diar_segments,
        settings=settings,
        metrics=metrics,
        display_map=speaker_display_map,
        speaker_bank_zip=speaker_bank_zip,
        wav_path=wav_path,
        run_id=run_id,
        raw_stage_paths=raw_stage,
    )
    cb("done", f"Pipeline завершён. ZIP: {outputs.get('zip')}")

    return {
        "rows":               rows,
        "diar_segments":      diar_segments,
        "outputs":            outputs,
        "metrics":            metrics,
        "speaker_display_map": speaker_display_map,
        "wav_path":           wav_path,
        "audio_path":         audio_path,
        "raw_stage":          raw_stage,
        "run_id":             run_id,
    }


# ── Вспомогательные функции ───────────────────────────────────────────────────

def _update_bank_from_diarization(
    wav_path: Path,
    diar_segments: list[dict[str, Any]],
    display_map: dict[str, str],
    bank: dict[str, Any],
) -> None:
    """Добавить embeddings из новых сегментов диаризации в voice bank."""
    from .audio import cut_chunk
    from .speakers import extract_embedding, normalize_embedding
    import numpy as np

    speakers_dict = bank.setdefault("speakers", {})
    grouped: dict[str, list[dict]] = {}
    for seg in diar_segments:
        grouped.setdefault(seg["speaker"], []).append(seg)

    chunk_dir = TMP_DIR / "bank_update_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    for spk_id, segs in grouped.items():
        display_name = display_map.get(spk_id, spk_id)
        embs: list = []
        for i, seg in enumerate(segs[:5]):  # берём первые 5 для скорости
            dur = float(seg["end"] - seg["start"])
            if dur < 1.0:
                continue
            chunk_path = chunk_dir / f"{safe_name(spk_id)}_{i:04d}.wav"
            try:
                cut_chunk(wav_path, seg["start"], seg["end"], chunk_path)
                emb = extract_embedding(chunk_path)
                embs.append(emb)
            except Exception:
                pass
        if not embs:
            continue
        new_emb = normalize_embedding(np.mean(np.vstack(embs), axis=0))
        item = speakers_dict.get(display_name, {"embedding": None, "count": 0, "files": []})
        old_cnt = int(item.get("count", 0))
        if item.get("embedding") is None or old_cnt == 0:
            item["embedding"] = new_emb.tolist()
            item["count"] = len(embs)
        else:
            old_emb = np.asarray(item["embedding"], dtype="float32")
            total = old_cnt + len(embs)
            merged = normalize_embedding((old_emb * old_cnt + new_emb * len(embs)) / total)
            item["embedding"] = merged.tolist()
            item["count"] = total
        item.setdefault("files", [])
        speakers_dict[display_name] = item


def _compute_metrics(
    rows: list[dict[str, Any]],
    diar_segments: list[dict[str, Any]],
    raw_info: dict[str, Any],
) -> list[dict[str, Any]]:
    """Собрать базовые метрики по результатам pipeline."""
    total_words = sum(len(r["text"].split()) for r in rows)
    total_dur = float(raw_info.get("duration") or 0.0)
    speakers = sorted({seg["speaker"] for seg in diar_segments})
    speaker_durations: dict[str, float] = {}
    for seg in diar_segments:
        speaker_durations[seg["speaker"]] = (
            speaker_durations.get(seg["speaker"], 0.0) + float(seg["end"] - seg["start"])
        )
    return [
        {"key": "duration_seconds",       "value": round(total_dur, 2)},
        {"key": "num_speakers",           "value": len(speakers)},
        {"key": "num_diarization_segs",   "value": len(diar_segments)},
        {"key": "num_transcript_rows",    "value": len(rows)},
        {"key": "total_words",            "value": total_words},
        {"key": "detected_language",      "value": raw_info.get("language", "unknown")},
        {"key": "language_probability",   "value": round(float(raw_info.get("language_probability") or 0), 4)},
        *[
            {"key": f"speaker_duration_{spk}", "value": round(speaker_durations.get(spk, 0.0), 2)}
            for spk in speakers
        ],
    ]
