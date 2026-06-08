"""
test_local.py — CLI-скрипт для локального тестирования pipeline без фронтенда.

Использование:
  python test_local.py <audio_file> [--backend pyannote|speechbrain] [--lang ru|kk|auto]

Примеры:
  python test_local.py my_recording.mp3
  python test_local.py interview.wav --backend speechbrain --lang ru
  python test_local.py meeting.m4a --speakers 2 --tulpar word_alignment
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Гарантируем что рабочий каталог = папка pipeline/
sys.path.insert(0, str(Path(__file__).parent))

from core.config import PipelineSettings, get_hf_token, set_hf_token
from core.pipeline import run_full_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Локальный тест pipeline транскрипции + диаризации"
    )
    parser.add_argument(
        "audio",
        help="Путь к аудиофайлу (mp3, wav, m4a, ogg, flac, ...)",
    )
    parser.add_argument(
        "--backend", "-b",
        choices=["pyannote", "speechbrain"],
        default="pyannote",
        help="Движок диаризации (по умолчанию: pyannote)",
    )
    parser.add_argument(
        "--lang", "-l",
        default="auto",
        help="Язык ASR: auto, ru, kk, en (по умолчанию: auto)",
    )
    parser.add_argument(
        "--speakers", "-s",
        type=int, default=0,
        help="Количество спикеров (0 = автоопределение)",
    )
    parser.add_argument(
        "--min-speakers",
        type=int, default=1,
        help="Минимальное кол-во спикеров (при автоопределении)",
    )
    parser.add_argument(
        "--max-speakers",
        type=int, default=4,
        help="Максимальное кол-во спикеров (при автоопределении)",
    )
    parser.add_argument(
        "--tulpar",
        choices=["off", "word_alignment"],
        default="off",
        help="Режим Tulpar v5 (по умолчанию: off)",
    )
    parser.add_argument(
        "--names",
        default="",
        help="Имена спикеров: SPEAKER_00=Аmir,SPEAKER_01=Бот",
    )
    parser.add_argument(
        "--reference", "-r",
        nargs="*",
        default=[],
        help="Эталонные аудиофайлы голосов (например: amir.wav bot.wav)",
    )
    parser.add_argument(
        "--no-fillers",
        action="store_true",
        help="Не удалять слова-паразиты",
    )
    parser.add_argument(
        "--no-bank-update",
        action="store_true",
        help="Не обновлять voice bank после обработки",
    )
    parser.add_argument(
        "--threshold",
        type=float, default=0.55,
        help="Порог схожести для идентификации спикера (0..1, по умолчанию 0.55)",
    )
    return parser.parse_args()


def _stage_callback(stage: str, message: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [{stage.upper():10s}] {message}", flush=True)


def main() -> None:
    args = parse_args()

    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"Ошибка: файл не найден: {audio_path}", file=sys.stderr)
        sys.exit(1)

    # Нормализуем --names: запятые → переносы строк
    speaker_names_text = args.names.replace(",", "\n").strip()

    settings = PipelineSettings(
        hf_token                    = get_hf_token(),
        diar_backend                = args.backend,
        num_speakers                = args.speakers,
        min_speakers                = args.min_speakers,
        max_speakers                = args.max_speakers,
        language                    = args.lang,
        clean_fillers               = not args.no_fillers,
        tulpar_mode                 = args.tulpar,
        speaker_names_text          = speaker_names_text,
        use_reference_identification= True,
        update_speaker_bank         = not args.no_bank_update,
        speaker_match_threshold     = args.threshold,
    )

    reference_files = [Path(r) for r in (args.reference or []) if Path(r).exists()]
    if args.reference and len(reference_files) != len(args.reference):
        missing = [r for r in args.reference if not Path(r).exists()]
        print(f"Предупреждение: не найдены reference файлы: {missing}", file=sys.stderr)

    print("=" * 60)
    print(f"  Аудио:   {audio_path}")
    print(f"  Backend: {settings.diar_backend}")
    print(f"  Язык:    {settings.language}")
    print(f"  Tulpar:  {settings.tulpar_mode}")
    if reference_files:
        print(f"  Эталоны: {[str(r) for r in reference_files]}")
    print("=" * 60)

    t0 = time.time()
    try:
        result = run_full_pipeline(
            audio_path=audio_path,
            settings=settings,
            reference_files=reference_files,
            stage_callback=_stage_callback,
        )
    except KeyboardInterrupt:
        print("\nПрервано пользователем.", file=sys.stderr)
        sys.exit(0)
    except Exception as e:
        import traceback
        print("\n" + "=" * 60, file=sys.stderr)
        print("ОШИБКА PIPELINE:", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)

    elapsed = time.time() - t0

    # ── Вывод результата ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ТРАНСКРИПТ")
    print("=" * 60)
    display_map = result["speaker_display_map"]
    for row in result["rows"]:
        from core.audio import format_time
        spk = display_map.get(row["speaker"], row["speaker"])
        t_s = format_time(row["start"])
        t_e = format_time(row["end"])
        print(f"[{t_s} → {t_e}] {spk}:")
        print(f"  {row['text']}\n")

    print("=" * 60)
    print("  МЕТРИКИ")
    print("=" * 60)
    for m in result["metrics"]:
        print(f"  {m['key']:35s} {m['value']}")

    print("\n" + "=" * 60)
    print("  ВЫХОДНЫЕ ФАЙЛЫ")
    print("=" * 60)
    outputs = result["outputs"]
    for key in ["txt", "tsv", "diarization_tsv", "metrics", "zip", "split_speakers_zip"]:
        p = outputs.get(key)
        if p:
            print(f"  {key:25s} {p}")

    print(f"\nGotovo za {elapsed:.1f} сек.")


if __name__ == "__main__":
    main()
