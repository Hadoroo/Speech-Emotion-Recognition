
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf

# ============================================================
# CONFIGURATION
# ============================================================

DATASET_ROOTS = {
    "CREMAD": Path(r"C:\Personal\coding\S2\tesis\dataset\raw\CREMAD"),
    "RAVDESS": Path(r"C:\Personal\coding\S2\tesis\dataset\raw\RAVDESS"),
}

AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}

OUTPUT_CSV = Path("audio_duration_statistics.csv")


# ============================================================
# DURATION ANALYSIS
# ============================================================

def get_audio_duration(audio_path):
    """Return audio duration in seconds."""
    try:
        info = sf.info(str(audio_path))
        if info.samplerate <= 0:
            raise ValueError("Invalid sample rate")
        return info.frames / info.samplerate
    except Exception as exc:
        print(f"[ERROR] {audio_path}: {exc}")
        return None


def analyze_dataset(dataset_name, dataset_root):
    if not dataset_root.exists():
        print(f"[WARNING] Dataset path not found: {dataset_root}")
        return None, []

    durations = []
    failed_files = []

    audio_files = sorted(
        p for p in dataset_root.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )

    print(f"\nAnalyzing {dataset_name}...")
    print(f"Audio files found: {len(audio_files)}")

    for audio_path in audio_files:
        duration = get_audio_duration(audio_path)

        if duration is None:
            failed_files.append(str(audio_path))
        else:
            durations.append(duration)

    if not durations:
        print(f"[WARNING] No readable audio files in {dataset_name}")
        return None, failed_files

    durations = np.asarray(durations, dtype=float)

    result = {
        "dataset": dataset_name,
        "num_files": len(audio_files),
        "num_valid": len(durations),
        "num_failed": len(failed_files),
        "min_seconds": np.min(durations),
        "max_seconds": np.max(durations),
        "median_seconds": np.median(durations),
        "mean_seconds": np.mean(durations),
        "std_seconds": np.std(durations),
    }

    return result, failed_files


# ============================================================
# MAIN
# ============================================================

def main():
    results = []
    all_failed_files = []

    for dataset_name, dataset_root in DATASET_ROOTS.items():
        result, failed = analyze_dataset(
            dataset_name,
            dataset_root
        )

        if result is not None:
            results.append(result)

        all_failed_files.extend(failed)

    if not results:
        print("No dataset statistics could be generated.")
        return

    df = pd.DataFrame(results)

    print("\n" + "=" * 75)
    print("AUDIO DURATION STATISTICS")
    print("=" * 75)

    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    df.to_csv(OUTPUT_CSV, index=False)

    print(f"\nStatistics saved to: {OUTPUT_CSV.resolve()}")

    if all_failed_files:
        failed_path = Path("failed_audio_files.txt")
        failed_path.write_text(
            "\n".join(all_failed_files),
            encoding="utf-8"
        )
        print(f"Failed file list saved to: {failed_path.resolve()}")


if __name__ == "__main__":
    main()
