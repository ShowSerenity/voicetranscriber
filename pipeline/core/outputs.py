"""
outputs.py — сохранение результатов: TXT, TSV, JSON, ZIP, split speakers.
"""
from __future__ import annotations

import csv
import json
import time
import zipfile
from pathlib import Path
from typing import Any

from .audio import safe_stem, safe_name, format_time, cut_chunk, run_cmd
from .config import OUTPUT_DIR, PipelineSettings


def save_outputs(
    audio_path: Path,
    rows: list[dict[str, Any]],
    diar_segments: list[dict[str, Any]],
    settings: PipelineSettings,
    metrics: list[dict[str, Any]],
    display_map: dict[str, str],
    speaker_bank_zip: Path | None,
    wav_path: Path,
    run_id: str | None = None,
    raw_stage_paths: dict[str, Path | None] | None = None,
) -> dict[str, Path | None]:
    run_id          = safe_name(run_id or f"{safe_stem(audio_path)}_{int(time.time())}")
    raw_stage_paths = raw_stage_paths or {}
    out_dir         = OUTPUT_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    txt_path      = out_dir / "speaker_transcript.txt"
    tsv_path      = out_dir / "speaker_transcript.tsv"
    diar_tsv_path = out_dir / "diarization_segments.tsv"
    metrics_path  = out_dir / "metrics.json"
    zip_path      = OUTPUT_DIR / f"{run_id}.zip"

    # ── TXT ────────────────────────────────────────────────────────────────────
    with open(txt_path, "w", encoding="utf-8") as f:
        for row in rows:
            spk = display_map.get(row["speaker"], row["speaker"])
            f.write(f"[{format_time(row['start'])} - {format_time(row['end'])}] {spk}:\n")
            f.write(row["text"].strip() + "\n\n")

    # ── TSV транскрипт ─────────────────────────────────────────────────────────
    with open(tsv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["start", "end", "speaker", "speaker_name", "text",
                         "large_v3_text", "tulpar_text", "asr_source", "replacements"])
        for row in rows:
            writer.writerow([
                format_time(row["start"]),
                format_time(row["end"]),
                row["speaker"],
                display_map.get(row["speaker"], row["speaker"]),
                row["text"].strip(),
                row.get("large_v3_text", "").strip(),
                row.get("tulpar_text", "").strip(),
                row.get("asr_source", ""),
                row.get("replacements", ""),
            ])

    # ── TSV диаризации ─────────────────────────────────────────────────────────
    with open(diar_tsv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["start_seconds", "end_seconds", "start", "end", "speaker", "speaker_name"])
        for seg in diar_segments:
            writer.writerow([
                round(seg["start"], 3),
                round(seg["end"], 3),
                format_time(seg["start"]),
                format_time(seg["end"]),
                seg["speaker"],
                display_map.get(seg["speaker"], seg["speaker"]),
            ])

    # ── Metrics JSON ───────────────────────────────────────────────────────────
    from dataclasses import asdict
    info = {
        "audio":                   str(audio_path),
        "settings":                asdict(settings),
        "speaker_display_map":     display_map,
        "metrics":                 metrics,
        "num_transcript_segments": len(rows),
        "num_diarization_segments": len(diar_segments),
    }
    metrics_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── Split speakers ZIP ─────────────────────────────────────────────────────
    split_zip = _create_split_speakers_zip(wav_path, diar_segments, display_map, out_dir)

    # ── Финальный ZIP ──────────────────────────────────────────────────────────
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in [txt_path, tsv_path, diar_tsv_path, metrics_path]:
            z.write(p, arcname=p.name)
        for key in ["raw_txt", "raw_tsv", "raw_json", "raw_zip"]:
            p = raw_stage_paths.get(key)
            if p and Path(p).exists():
                z.write(p, arcname=f"stage_01_raw_asr/{Path(p).name}")
        if split_zip and Path(split_zip).exists():
            z.write(split_zip, arcname=Path(split_zip).name)
        if speaker_bank_zip and Path(speaker_bank_zip).exists():
            z.write(speaker_bank_zip, arcname="speaker_bank.zip")

    result: dict[str, Path | None] = {
        "txt":              txt_path,
        "tsv":              tsv_path,
        "diarization_tsv":  diar_tsv_path,
        "metrics":          metrics_path,
        "zip":              zip_path,
        "split_speakers_zip": split_zip,
        "speaker_bank_zip": speaker_bank_zip,
        "out_dir":          out_dir,
    }
    result.update({
        k: v for k, v in raw_stage_paths.items()
        if k in {"raw_txt", "raw_tsv", "raw_json", "raw_zip", "raw_stage_dir"}
    })
    return result


def _create_split_speakers_zip(
    wav_path: Path,
    diar_segments: list[dict[str, Any]],
    display_map: dict[str, str],
    out_dir: Path,
) -> Path | None:
    if not diar_segments:
        return None
    root = out_dir / "split_speakers_by_name"
    if root.exists():
        import shutil
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    concat_files: dict[str, list[Path]] = {}
    manifest_path = root / "manifest.tsv"

    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["speaker", "start", "end", "file"])
        for i, seg in enumerate(diar_segments):
            spk_name  = display_map.get(seg["speaker"], seg["speaker"])
            spk_dir   = root / safe_name(spk_name)
            spk_dir.mkdir(parents=True, exist_ok=True)
            ts_s = format_time(seg["start"]).replace(":", "-")
            ts_e = format_time(seg["end"]).replace(":", "-")
            chunk_path = spk_dir / f"{i:04d}_{ts_s}_{ts_e}.wav"
            cut_chunk(wav_path, seg["start"], seg["end"], chunk_path)
            concat_files.setdefault(spk_name, []).append(chunk_path)
            writer.writerow([spk_name, format_time(seg["start"]), format_time(seg["end"]),
                             str(chunk_path.relative_to(root))])

    # Объединённые треки по спикерам
    merged_dir = root / "merged_by_speaker"
    merged_dir.mkdir(parents=True, exist_ok=True)
    for spk_name, files in concat_files.items():
        list_file   = merged_dir / f"{safe_name(spk_name)}_concat.txt"
        merged_path = merged_dir / f"{safe_name(spk_name)}.wav"
        with open(list_file, "w", encoding="utf-8") as f:
            for p in files:
                f.write(f"file '{str(p.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'\n")
        try:
            run_cmd(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                     "-f", "concat", "-safe", "0", "-i", str(list_file),
                     "-c", "copy", str(merged_path)])
        except Exception:
            pass

    zip_path = out_dir / "split_speakers_by_name.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in root.rglob("*"):
            if p.is_file():
                z.write(p, arcname=str(p.relative_to(root)))
    return zip_path
