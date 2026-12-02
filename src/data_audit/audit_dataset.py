from __future__ import annotations

import argparse
import csv
import json
import wave
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset" / "ravdess"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "dataset_audit" / "ravdess"
)

AUDIO_EXTENSIONS = {".wav"}

# Kode emosi pada nama file standar RAVDESS.
RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

RAVDESS_MODALITIES = {
    "01": "full_av",
    "02": "video_only",
    "03": "audio_only",
}

RAVDESS_VOCAL_CHANNELS = {
    "01": "speech",
    "02": "song",
}

RAVDESS_INTENSITIES = {
    "01": "normal",
    "02": "strong",
}


def parse_ravdess_filename(path: Path) -> dict:
    """
    Parse nama file RAVDESS standar:
    modality-vocal_channel-emotion-intensity-
    statement-repetition-actor.wav

    Jika format tidak sesuai, nilai hasil parsing
    dikosongkan dan file tetap dicatat dalam audit.
    """
    parts = path.stem.split("-")

    result = {
        "filename_format_valid": False,
        "modality_code": None,
        "modality": None,
        "vocal_channel_code": None,
        "vocal_channel": None,
        "emotion_code": None,
        "emotion": None,
        "intensity_code": None,
        "intensity": None,
        "statement_code": None,
        "repetition_code": None,
        "actor_id": None,
    }

    if len(parts) != 7:
        return result

    modality, vocal_channel, emotion, intensity, statement, repetition, actor = (
        parts
    )

    result["filename_format_valid"] = True
    result.update({
        "modality_code": modality,
        "modality": RAVDESS_MODALITIES.get(modality, "unknown"),
        "vocal_channel_code": vocal_channel,
        "vocal_channel": RAVDESS_VOCAL_CHANNELS.get(
            vocal_channel, "unknown"
        ),
        "emotion_code": emotion,
        "emotion": RAVDESS_EMOTIONS.get(emotion, "unknown"),
        "intensity_code": intensity,
        "intensity": RAVDESS_INTENSITIES.get(intensity, "unknown"),
        "statement_code": statement,
        "repetition_code": repetition,
        "actor_id": actor if actor.isdigit() else None,
    })

    return result


def inspect_wav(path: Path) -> dict:
    """Baca metadata WAV tanpa mengubah file audio."""
    result = {
        "readable": False,
        "duration_seconds": None,
        "sample_rate_hz": None,
        "channels": None,
        "sample_width_bytes": None,
        "frames": None,
        "error": None,
    }

    try:
        with wave.open(str(path), "rb") as audio:
            frames = audio.getnframes()
            sample_rate = audio.getframerate()

            result.update({
                "readable": True,
                "duration_seconds": (
                    frames / sample_rate if sample_rate > 0 else None
                ),
                "sample_rate_hz": sample_rate,
                "channels": audio.getnchannels(),
                "sample_width_bytes": audio.getsampwidth(),
                "frames": frames,
            })

            if sample_rate <= 0:
                result["readable"] = False
                result["error"] = "Invalid sample rate"

    except (wave.Error, EOFError, OSError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"

    return result


def summarize(records: list[dict], dataset_dir: Path) -> dict:
    readable = [r for r in records if r["readable"]]
    valid_names = [r for r in records if r["filename_format_valid"]]

    def count_by(field: str) -> dict:
        counts = Counter(
            str(r[field]) if r[field] is not None else "unknown"
            for r in records
        )
        return dict(sorted(counts.items()))

    durations = [
        r["duration_seconds"]
        for r in readable
        if r["duration_seconds"] is not None
    ]

    sample_rates = Counter(
        str(r["sample_rate_hz"]) for r in readable
    )

    actors = {
        r["actor_id"]
        for r in valid_names
        if r["actor_id"] is not None
    }

    return {
        "dataset": "RAVDESS",
        "dataset_directory": str(dataset_dir),
        "total_audio_files": len(records),
        "readable_audio_files": len(readable),
        "unreadable_audio_files": len(records) - len(readable),
        "standard_filename_count": len(valid_names),
        "nonstandard_filename_count": len(records) - len(valid_names),
        "unique_actor_ids_from_filenames": len(actors),
        "actor_ids_from_filenames": sorted(actors),
        "duration_seconds": {
            "min": min(durations) if durations else None,
            "max": max(durations) if durations else None,
            "mean": (
                sum(durations) / len(durations) if durations else None
            ),
        },
        "sample_rate_counts_hz": dict(sorted(sample_rates.items())),
        "emotion_counts": count_by("emotion"),
        "vocal_channel_counts": count_by("vocal_channel"),
        "modality_counts": count_by("modality"),
        "files_with_read_errors": [
            {
                "path": r["relative_path"],
                "error": r["error"],
            }
            for r in records
            if not r["readable"]
        ],
        "notes": [
            "Emotion and actor information are parsed from filenames.",
            "No audio preprocessing or feature extraction was performed.",
            "Filename counts do not prove that every expected file is present.",
            "Dataset completeness requires comparison with the official inventory.",
        ],
    }


def run_audit(dataset_dir: Path, output_dir: Path) -> int:
    dataset_dir = dataset_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()

    if not dataset_dir.exists():
        print(f"ERROR: Dataset directory does not exist: {dataset_dir}")
        return 1

    if not dataset_dir.is_dir():
        print(f"ERROR: Dataset path is not a directory: {dataset_dir}")
        return 1

    audio_paths = sorted(
        p for p in dataset_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )

    if not audio_paths:
        print(f"WARNING: No WAV files found in: {dataset_dir}")

    records = []

    for path in audio_paths:
        metadata = inspect_wav(path)
        filename_data = parse_ravdess_filename(path)

        record = {
            "relative_path": path.relative_to(dataset_dir).as_posix(),
            "filename": path.name,
            "extension": path.suffix.lower(),
            **filename_data,
            **metadata,
        }

        records.append(record)

    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "file_inventory.csv"
    json_path = output_dir / "summary.json"

    fieldnames = [
        "relative_path",
        "filename",
        "extension",
        "filename_format_valid",
        "modality_code",
        "modality",
        "vocal_channel_code",
        "vocal_channel",
        "emotion_code",
        "emotion",
        "intensity_code",
        "intensity",
        "statement_code",
        "repetition_code",
        "actor_id",
        "readable",
        "duration_seconds",
        "sample_rate_hz",
        "channels",
        "sample_width_bytes",
        "frames",
        "error",
    ]

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    summary = summarize(records, dataset_dir)

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== RAVDESS DATASET AUDIT ===")
    print(f"Dataset directory       : {dataset_dir}")
    print(f"Total WAV files         : {summary['total_audio_files']}")
    print(f"Readable WAV files      : {summary['readable_audio_files']}")
    print(f"Unreadable WAV files    : {summary['unreadable_audio_files']}")
    print(f"Standard filename count : {summary['standard_filename_count']}")
    print(f"Nonstandard names       : {summary['nonstandard_filename_count']}")
    print(f"Actor IDs found         : {summary['unique_actor_ids_from_filenames']}")
    print(f"Sample rates (Hz)       : {summary['sample_rate_counts_hz']}")
    print(f"Inventory CSV           : {csv_path}")
    print(f"Summary JSON            : {json_path}")

    if records and not any(r["readable"] for r in records):
        print(
            "\nWARNING: No WAV files could be read by Python's wave module. "
            "Inspect the errors before proceeding."
        )

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit RAVDESS WAV files without modifying audio."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Directory containing the downloaded RAVDESS files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for CSV and JSON audit reports.",
    )

    args = parser.parse_args()
    return run_audit(args.dataset_dir, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())