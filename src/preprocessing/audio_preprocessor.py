# from __future__ import annotations

# import argparse
# import csv
# from math import gcd
# from pathlib import Path

# import numpy as np
# import soundfile as sf
# from scipy.signal import resample_poly
# from tqdm import tqdm

# PROJECT_ROOT = Path(__file__).resolve().parents[2]
# RAW_ROOT = PROJECT_ROOT / "dataset" / "raw"
# PROCESSED_ROOT = PROJECT_ROOT / "dataset" / "processed"

# DATASETS = ("cremad", "ravdess")
# TARGET_SAMPLE_RATE = 16_000
# TARGET_PEAK = 0.99
# AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}


# def to_mono(audio: np.ndarray) -> np.ndarray:
#     audio = np.asarray(audio, dtype=np.float32)
#     if audio.ndim == 1:
#         return audio
#     if audio.shape[1] == 1:
#         return audio[:, 0]
#     return np.mean(audio, axis=1, dtype=np.float32)


# def peak_normalize(audio: np.ndarray, target_peak: float = TARGET_PEAK) -> np.ndarray:
#     audio = np.asarray(audio, dtype=np.float32)
#     peak = float(np.max(np.abs(audio)))
#     if peak == 0.0:
#         return audio
#     return (audio * (target_peak / peak)).astype(np.float32, copy=False)


# def resample_audio(
#     audio: np.ndarray,
#     original_sr: int,
#     target_sr: int = TARGET_SAMPLE_RATE,
# ) -> np.ndarray:
#     if original_sr == target_sr:
#         return np.asarray(audio, dtype=np.float32)

#     divisor = gcd(original_sr, target_sr)
#     result = resample_poly(
#         audio,
#         up=target_sr // divisor,
#         down=original_sr // divisor,
#     )
#     return np.asarray(result, dtype=np.float32)


# def process_one_file(
#     source_path: Path,
#     destination_path: Path,
#     target_sr: int = TARGET_SAMPLE_RATE,
#     target_peak: float = TARGET_PEAK,
# ) -> dict:
#     audio, original_sr = sf.read(
#         str(source_path), dtype="float32", always_2d=True
#     )

#     original_channels = int(audio.shape[1])
#     original_frames = int(audio.shape[0])

#     audio = resample_audio(audio, original_sr, target_sr)
#     audio = to_mono(audio)
#     audio = peak_normalize(audio, target_peak)

#     destination_path.parent.mkdir(parents=True, exist_ok=True)
#     sf.write(
#         str(destination_path),
#         audio,
#         target_sr,
#         format="WAV",
#         subtype="PCM_16",
#     )

#     return {
#         "original_sample_rate": int(original_sr),
#         "processed_sample_rate": int(target_sr),
#         "original_frames": original_frames,
#         "processed_frames": int(audio.shape[0]),
#         "original_channels": original_channels,
#         "processed_channels": 1,
#         "duration_seconds": float(audio.shape[0] / target_sr),
#         "status": "success",
#         "error": "",
#     }


# def process_dataset(
#     dataset_name: str,
#     raw_root: Path = RAW_ROOT,
#     processed_root: Path = PROCESSED_ROOT,
#     target_sr: int = TARGET_SAMPLE_RATE,
#     target_peak: float = TARGET_PEAK,
# ) -> tuple[int, int]:
#     source_dataset_name = dataset_name.lower()
#     target_dataset_name = source_dataset_name.upper()

#     source_dir = raw_root / source_dataset_name
#     output_dir = processed_root / target_dataset_name

#     audio_files = sorted(
#         p for p in source_dir.rglob("*")
#         if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
#     )

#     rows = []
#     success_count = 0
#     failed_count = 0

#     for source_path in tqdm(
#         audio_files, desc=f"Preprocessing {target_dataset_name}", unit="audio"
#     ):
#         relative = source_path.relative_to(source_dir)
#         destination_path = (output_dir / relative).with_suffix(".wav")

#         try:
#             details = process_one_file(
#                 source_path, destination_path, target_sr, target_peak
#             )
#             details.update({
#                 "source": str(source_path.relative_to(PROJECT_ROOT)),
#                 "output": str(destination_path.relative_to(PROJECT_ROOT)),
#             })
#             success_count += 1
#         except Exception as exc:
#             details = {
#                 "source": str(source_path.relative_to(PROJECT_ROOT)),
#                 "output": str(destination_path.relative_to(PROJECT_ROOT)),
#                 "original_sample_rate": "",
#                 "processed_sample_rate": "",
#                 "original_frames": "",
#                 "processed_frames": "",
#                 "original_channels": "",
#                 "processed_channels": "",
#                 "duration_seconds": "",
#                 "status": "failed",
#                 "error": f"{type(exc).__name__}: {exc}",
#             }
#             failed_count += 1
#         rows.append(details)

#     report_path = output_dir / "preprocessing_report.csv"
#     report_path.parent.mkdir(parents=True, exist_ok=True)
#     columns = [
#         "source", "output", "original_sample_rate", "processed_sample_rate",
#         "original_frames", "processed_frames", "original_channels",
#         "processed_channels", "duration_seconds", "status", "error",
#     ]
#     with report_path.open("w", newline="", encoding="utf-8") as file:
#         writer = csv.DictWriter(file, fieldnames=columns)
#         writer.writeheader()
#         writer.writerows(rows)

#     print(f"\nDataset     : {target_dataset_name}")
#     print(f"Total audio : {len(audio_files)}")
#     print(f"Berhasil    : {success_count}")
#     print(f"Gagal       : {failed_count}")
#     print(f"Output      : {output_dir}")
#     print(f"Laporan     : {report_path}")
#     return success_count, failed_count


# def main() -> int:
#     parser = argparse.ArgumentParser(
#         description=(
#             "Preprocessing CREMA-D/RAVDESS: resampling, mono conversion, "
#             "dan peak normalization."
#         )
#     )
#     parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
#     args = parser.parse_args()

#     datasets = DATASETS if args.dataset == "all" else (args.dataset,)
#     total_success = 0
#     total_failed = 0
#     for name in datasets:
#         success, failed = process_dataset(
#             name,
#         )
#         total_success += success
#         total_failed += failed

#     print("\n=== Ringkasan keseluruhan ===")
#     print(f"Berhasil: {total_success}")
#     print(f"Gagal   : {total_failed}")
#     return 0 if total_failed == 0 else 1


# if __name__ == "__main__":
#     raise SystemExit(main())


from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "dataset" / "raw"
PROCESSED_ROOT = PROJECT_ROOT / "dataset" / "processed"

DATASETS = ("cremad", "ravdess")
AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}


def process_one_file(
    source_path: Path,
    destination_path: Path,
) -> dict:
    """
    Memuat audio dan menyimpannya sebagai WAV PCM_16 tanpa mengubah
    sample rate, jumlah channel, atau amplitudo sinyal.

    Konversi ke WAV hanya dilakukan agar seluruh berkas memiliki format
    penyimpanan yang seragam. Tidak ada resampling, downmixing, atau
    peak normalization pada tahap ini.
    """
    audio, sample_rate = sf.read(
        str(source_path),
        dtype="float32",
        always_2d=True,
    )

    if audio.size == 0:
        raise ValueError("Berkas audio kosong.")

    if not np.isfinite(audio).all():
        raise ValueError("Audio mengandung nilai NaN atau infinity.")

    original_frames = int(audio.shape[0])
    original_channels = int(audio.shape[1])

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        str(destination_path),
        audio,
        int(sample_rate),
        format="WAV",
        subtype="PCM_16",
    )

    return {
        "sample_rate": int(sample_rate),
        "frames": original_frames,
        "channels": original_channels,
        "duration_seconds": float(original_frames / sample_rate),
        "status": "success",
        "error": "",
    }


def process_dataset(
    dataset_name: str,
    raw_root: Path = RAW_ROOT,
    processed_root: Path = PROCESSED_ROOT,
) -> tuple[int, int]:
    source_dataset_name = dataset_name.lower()
    target_dataset_name = source_dataset_name.upper()

    source_dir = raw_root / source_dataset_name
    output_dir = processed_root / target_dataset_name

    if not source_dir.exists():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {source_dir}")

    audio_files = sorted(
        p for p in source_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )

    rows = []
    success_count = 0
    failed_count = 0

    for source_path in tqdm(
        audio_files,
        desc=f"Preprocessing {target_dataset_name}",
        unit="audio",
    ):
        relative = source_path.relative_to(source_dir)
        destination_path = (output_dir / relative).with_suffix(".wav")

        try:
            details = process_one_file(source_path, destination_path)
            details.update({
                "source": str(source_path.relative_to(PROJECT_ROOT)),
                "output": str(destination_path.relative_to(PROJECT_ROOT)),
            })
            success_count += 1

        except Exception as exc:
            details = {
                "source": str(source_path.relative_to(PROJECT_ROOT)),
                "output": str(destination_path.relative_to(PROJECT_ROOT)),
                "sample_rate": "",
                "frames": "",
                "channels": "",
                "duration_seconds": "",
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
            failed_count += 1

        rows.append(details)

    report_path = output_dir / "preprocessing_report.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "source",
        "output",
        "sample_rate",
        "frames",
        "channels",
        "duration_seconds",
        "status",
        "error",
    ]

    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDataset     : {target_dataset_name}")
    print(f"Total audio : {len(audio_files)}")
    print(f"Berhasil    : {success_count}")
    print(f"Gagal       : {failed_count}")
    print(f"Output      : {output_dir}")
    print(f"Laporan     : {report_path}")

    return success_count, failed_count


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocessing CREMA-D/RAVDESS dengan mempertahankan "
            "sample rate, jumlah channel, dan amplitudo audio asli. "
            "Berkas keluaran disimpan sebagai WAV PCM_16."
        )
    )
    parser.add_argument(
        "--dataset",
        choices=(*DATASETS, "all"),
        default="all",
        help="Dataset yang diproses (default: all).",
    )
    args = parser.parse_args()

    datasets = DATASETS if args.dataset == "all" else (args.dataset,)

    total_success = 0
    total_failed = 0

    for name in datasets:
        success, failed = process_dataset(name)
        total_success += success
        total_failed += failed

    print("\n=== Ringkasan keseluruhan ===")
    print(f"Berhasil: {total_success}")
    print(f"Gagal   : {total_failed}")

    return 0 if total_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
