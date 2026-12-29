from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_ROOT = PROJECT_ROOT / "dataset" / "processed"
FEATURE_ROOT = PROJECT_ROOT / "dataset" / "features" / "mfcc_segmented"

DATASETS = ("CREMAD", "RAVDESS")

TARGET_SAMPLE_RATE = 16_000

SEGMENT_DURATION_SECONDS = 1.8
STRIDE_SECONDS = 0.2

SEGMENT_LENGTH_SAMPLES = int(
    round(SEGMENT_DURATION_SECONDS * TARGET_SAMPLE_RATE)
)
STRIDE_SAMPLES = int(round(STRIDE_SECONDS * TARGET_SAMPLE_RATE))

# librosa.feature.mfcc defaults (explicit here for reproducibility)
N_MFCC = 20
N_FFT = 2048
HOP_LENGTH = 512
WIN_LENGTH = None
WINDOW = "hann"
CENTER = True
PAD_MODE = "constant"
N_MELS = 128
FMIN = 0.0
FMAX = None  # Nyquist

# Paper describes pre-emphasis but does not state its coefficient.
# librosa.effects.preemphasis default coefficient is 0.97.
PREEMPHASIS_COEFFICIENT = 0.97

AUDIO_EXTENSIONS = {".wav"}


# ============================================================
# SEGMENTATION
# ============================================================

def create_segments(
    audio: np.ndarray,
    segment_length: int = SEGMENT_LENGTH_SAMPLES,
    stride: int = STRIDE_SAMPLES,
) -> tuple[list[np.ndarray], list[int], list[int]]:
    """
    Split one waveform into fixed-length overlapping segments.

    Full segments are generated at the configured stride.
    If the final portion is not covered by the last full segment,
    one final partial segment is appended and zero-padded.

    Returns:
        segments: list of fixed-length waveforms
        start_samples: start index of each segment in original waveform
        valid_samples: number of non-padding samples in each segment
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)

    if audio.size == 0:
        raise ValueError("Audio is empty.")

    if segment_length <= 0 or stride <= 0:
        raise ValueError("segment_length and stride must be positive.")

    segments = []
    start_samples = []
    valid_samples = []

    start = 0
    last_covered_sample = 0

    # Full-length segments
    while start + segment_length <= len(audio):
        segment = audio[start:start + segment_length]

        segments.append(segment.astype(np.float32, copy=False))
        start_samples.append(start)
        valid_samples.append(segment_length)

        last_covered_sample = start + segment_length
        start += stride

    # Add only one padded tail segment if some audio remains uncovered.
    if last_covered_sample < len(audio):
        tail = audio[start:]
        valid = len(tail)

        if valid > 0:
            padded = np.zeros(segment_length, dtype=np.float32)
            padded[:valid] = tail

            segments.append(padded)
            start_samples.append(start)
            valid_samples.append(valid)

    # Audio shorter than one complete segment
    if not segments:
        valid = len(audio)
        padded = np.zeros(segment_length, dtype=np.float32)
        padded[:valid] = audio

        segments.append(padded)
        start_samples.append(0)
        valid_samples.append(valid)

    return segments, start_samples, valid_samples


# ============================================================
# MFCC EXTRACTION
# ============================================================

def extract_segment_mfcc(segment: np.ndarray) -> np.ndarray:
    """
    Apply librosa pre-emphasis, then librosa MFCC using explicitly
    specified default parameters.

    Output shape: (n_mfcc, n_frames)
    """
    emphasized = librosa.effects.preemphasis(
        segment,
        coef=PREEMPHASIS_COEFFICIENT,
    )

    mfcc = librosa.feature.mfcc(
        y=emphasized,
        sr=TARGET_SAMPLE_RATE,
        n_mfcc=N_MFCC,
        dct_type=2,
        norm="ortho",
        lifter=0,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=WINDOW,
        center=CENTER,
        pad_mode=PAD_MODE,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
    )

    return np.asarray(mfcc, dtype=np.float32)


def process_one_file(
    source_path: Path,
    destination_path: Path,
) -> dict:
    audio, sample_rate = sf.read(
        str(source_path),
        dtype="float32",
        always_2d=True,
    )

    if sample_rate != TARGET_SAMPLE_RATE:
        raise ValueError(
            f"Expected {TARGET_SAMPLE_RATE} Hz, got {sample_rate} Hz. "
            "Run audio preprocessing first."
        )

    if audio.shape[1] == 1:
        audio = audio[:, 0]
    else:
        # Defensive conversion; processed audio is expected to be mono.
        audio = np.mean(audio, axis=1, dtype=np.float32)

    audio = np.asarray(audio, dtype=np.float32)

    segments, starts, valid_lengths = create_segments(audio)

    mfcc_segments = [
        extract_segment_mfcc(segment)
        for segment in segments
    ]

    # All segments have fixed waveform length, so MFCC shapes should match.
    mfcc_array = np.stack(mfcc_segments, axis=0)

    destination_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        destination_path,
        mfcc=mfcc_array,
        num_segments=np.asarray(len(segments), dtype=np.int32),
        sample_rate=np.asarray(TARGET_SAMPLE_RATE, dtype=np.int32),
        original_audio_samples=np.asarray(len(audio), dtype=np.int64),
        original_duration_seconds=np.asarray(
            len(audio) / TARGET_SAMPLE_RATE, dtype=np.float32
        ),
        segment_duration_seconds=np.asarray(
            SEGMENT_DURATION_SECONDS, dtype=np.float32
        ),
        stride_seconds=np.asarray(STRIDE_SECONDS, dtype=np.float32),
        segment_length_samples=np.asarray(
            SEGMENT_LENGTH_SAMPLES, dtype=np.int32
        ),
        stride_samples=np.asarray(STRIDE_SAMPLES, dtype=np.int32),
        segment_start_samples=np.asarray(starts, dtype=np.int64),
        valid_samples=np.asarray(valid_lengths, dtype=np.int32),
        n_mfcc=np.asarray(N_MFCC, dtype=np.int32),
        n_fft=np.asarray(N_FFT, dtype=np.int32),
        hop_length=np.asarray(HOP_LENGTH, dtype=np.int32),
        n_mels=np.asarray(N_MELS, dtype=np.int32),
        preemphasis_coefficient=np.asarray(
            PREEMPHASIS_COEFFICIENT, dtype=np.float32
        ),
        librosa_version=np.asarray(librosa.__version__),
    )

    return {
        "num_segments": len(segments),
        "mfcc_shape": str(tuple(mfcc_array.shape)),
        "duration_seconds": len(audio) / TARGET_SAMPLE_RATE,
        "status": "success",
        "error": "",
    }


# ============================================================
# DATASET PROCESSING
# ============================================================

def process_dataset(dataset_name: str) -> tuple[int, int]:
    source_dir = PROCESSED_ROOT / dataset_name
    output_dir = FEATURE_ROOT / dataset_name

    if not source_dir.exists():
        raise FileNotFoundError(
            f"Processed dataset directory not found: {source_dir}"
        )

    audio_files = sorted(
        path for path in source_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )

    rows = []
    success_count = 0
    failed_count = 0

    for source_path in tqdm(
        audio_files,
        desc=f"MFCC {dataset_name}",
        unit="audio",
    ):
        relative = source_path.relative_to(source_dir)
        destination_path = (output_dir / relative).with_suffix(".npz")

        try:
            details = process_one_file(
                source_path,
                destination_path,
            )

            details.update({
                "source": str(source_path.relative_to(PROJECT_ROOT)),
                "output": str(destination_path.relative_to(PROJECT_ROOT)),
            })

            success_count += 1

        except Exception as exc:
            details = {
                "source": str(source_path.relative_to(PROJECT_ROOT)),
                "output": str(destination_path.relative_to(PROJECT_ROOT)),
                "num_segments": "",
                "mfcc_shape": "",
                "duration_seconds": "",
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
            failed_count += 1

        rows.append(details)

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "mfcc_extraction_report.csv"

    columns = [
        "source",
        "output",
        "num_segments",
        "mfcc_shape",
        "duration_seconds",
        "status",
        "error",
    ]

    with report_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDataset       : {dataset_name}")
    print(f"Total audio   : {len(audio_files)}")
    print(f"Berhasil      : {success_count}")
    print(f"Gagal         : {failed_count}")
    print(f"Feature output: {output_dir}")
    print(f"Report        : {report_path}")

    return success_count, failed_count


# ============================================================
# MAIN
# ============================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Segment processed 16 kHz audio into 1.8-second windows "
            "with 0.2-second stride and extract MFCC per segment."
        )
    )

    parser.add_argument(
        "--dataset",
        choices=(*[name.lower() for name in DATASETS], "all"),
        default="all",
    )

    args = parser.parse_args()

    datasets = (
        DATASETS
        if args.dataset == "all"
        else (args.dataset.upper(),)
    )

    total_success = 0
    total_failed = 0

    for dataset_name in datasets:
        success, failed = process_dataset(dataset_name)
        total_success += success
        total_failed += failed

    print("\n=== Overall Summary ===")
    print(f"Berhasil: {total_success}")
    print(f"Gagal   : {total_failed}")

    return 0 if total_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
