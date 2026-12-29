# from __future__ import annotations

# import argparse
# import csv
# from pathlib import Path
# from typing import Any

# import numpy as np
# from tqdm import tqdm

# PROJECT_ROOT = Path(__file__).resolve().parents[2]
# FEATURE_ROOT = PROJECT_ROOT / "dataset" / "features"
# ACOUSTIC_ROOT = FEATURE_ROOT / "acoustic"
# STATISTIC_ROOT = FEATURE_ROOT / "statistic"

# DATASETS = ("CREMAD", "RAVDESS")
# FEATURE_TYPES = ("MFCC", "MFMC")

# SEGMENT_SIZE = 5
# SEGMENT_STRIDE = 5
# EPSILON = 1e-12

# # Metadata from the acoustic feature extractor that should be retained
# # in the statistical feature files when available.
# ACOUSTIC_METADATA_KEYS = (
#     "sample_rate",
#     "frame_length_ms",
#     "frame_hop_ms",
#     "frame_length_samples",
#     "hop_length_samples",
#     "n_fft",
#     "n_mels",
#     "n_mfcc",
#     "preemphasis",
# )


# def _safe_skewness(values: np.ndarray) -> float:
#     """Adjusted Fisher-Pearson sample skewness; 0 if undefined."""
#     n = values.size
#     if n < 3:
#         return 0.0

#     mean = float(np.mean(values))
#     centered = values - mean
#     m2 = float(np.mean(centered ** 2))
#     if m2 <= EPSILON:
#         return 0.0

#     m3 = float(np.mean(centered ** 3))
#     biased_skew = m3 / (m2 ** 1.5)
#     return float(np.sqrt(n * (n - 1)) / (n - 2) * biased_skew)


# def _safe_excess_kurtosis(values: np.ndarray) -> float:
#     """Bias-corrected Fisher excess kurtosis; 0 if undefined."""
#     n = values.size
#     if n < 4:
#         return 0.0

#     mean = float(np.mean(values))
#     centered = values - mean
#     m2 = float(np.mean(centered ** 2))
#     if m2 <= EPSILON:
#         return 0.0

#     m4 = float(np.mean(centered ** 4))
#     biased_excess = (m4 / (m2 ** 2)) - 3.0
#     return float(
#         ((n - 1) / ((n - 2) * (n - 3)))
#         * ((n + 1) * biased_excess + 6.0)
#     )


# def calculate_12_statistics(values: np.ndarray) -> np.ndarray:
#     """
#     Calculate 12 statistics independently for each feature coefficient.

#     Input shape: (n_frames, n_coefficients)
#     Output shape: (n_coefficients * 12,)

#     Statistic order per coefficient:
#     mean, median, min, max, range, variance, std, IQR,
#     skewness, excess_kurtosis, peak_to_peak, RSSQ.
#     """
#     values = np.asarray(values, dtype=np.float64)

#     if values.ndim != 2:
#         raise ValueError(
#             "Input harus berbentuk (n_frames, n_coefficients), "
#             f"ditemukan {values.shape}."
#         )
#     if values.shape[0] < 1 or values.shape[1] < 1:
#         raise ValueError("Matriks fitur tidak boleh kosong.")
#     if not np.isfinite(values).all():
#         raise ValueError("Matriks fitur mengandung NaN atau infinity.")

#     output = []
#     for coefficient_index in range(values.shape[1]):
#         x = values[:, coefficient_index]
#         x_min = float(np.min(x))
#         x_max = float(np.max(x))
#         q25, q75 = np.percentile(x, [25, 75])

#         stats = [
#             float(np.mean(x)),                    # 1. mean
#             float(np.median(x)),                  # 2. median
#             x_min,                                # 3. minimum
#             x_max,                                # 4. maximum
#             x_max - x_min,                        # 5. range
#             float(np.var(x, ddof=0)),             # 6. population variance
#             float(np.std(x, ddof=0)),             # 7. population std
#             float(q75 - q25),                     # 8. IQR
#             _safe_skewness(x),                    # 9. skewness
#             _safe_excess_kurtosis(x),             # 10. excess kurtosis
#             float(np.ptp(x)),                     # 11. peak-to-peak
#             float(np.sqrt(np.sum(np.square(x)))), # 12. RSSQ
#         ]
#         output.extend(stats)

#     result = np.asarray(output, dtype=np.float32)
#     if not np.isfinite(result).all():
#         raise FloatingPointError(
#             "Hasil statistik mengandung NaN atau infinity."
#         )
#     return result


# def make_segments(
#     features: np.ndarray,
#     segment_size: int = SEGMENT_SIZE,
#     stride: int = SEGMENT_STRIDE,
# ) -> list[np.ndarray]:
#     """
#     Split frame-level features into segments.

#     The final incomplete segment is retained; no padding or dropping.
#     With 10 ms frame hop, the default 5-frame segment uses frame starts
#     at 0, 10, 20, 30, and 40 ms.
#     """
#     features = np.asarray(features)

#     if features.ndim != 2:
#         raise ValueError(
#             "Fitur harus berbentuk (n_frames, n_coefficients)."
#         )
#     if segment_size < 1 or stride < 1:
#         raise ValueError("segment_size dan stride harus >= 1.")
#     if features.shape[0] == 0:
#         raise ValueError("Tidak dapat membuat segmen dari fitur kosong.")

#     return [
#         features[start:min(start + segment_size, len(features))]
#         for start in range(0, len(features), stride)
#     ]


# def extract_full_statistics(features: np.ndarray) -> np.ndarray:
#     """One 288-D statistical vector over all frames in an utterance."""
#     return calculate_12_statistics(features)


# def extract_segmented_statistics(
#     features: np.ndarray,
#     segment_size: int = SEGMENT_SIZE,
#     stride: int = SEGMENT_STRIDE,
# ) -> np.ndarray:
#     """One 288-D vector per segment; output shape (n_segments, 288)."""
#     segments = make_segments(features, segment_size, stride)
#     return np.stack(
#         [calculate_12_statistics(segment) for segment in segments],
#         axis=0,
#     )


# def load_acoustic_features(
#     path: Path,
# ) -> tuple[np.ndarray, dict[str, Any]]:
#     """
#     Load frame-level acoustic features and retain available metadata.

#     Sample rate does not need to be fixed here: the statistical extractor
#     operates on the frame-level feature matrix, not on raw audio samples.
#     """
#     with np.load(path, allow_pickle=False) as data:
#         if "features" not in data:
#             raise KeyError(f"Tidak ditemukan array 'features' di {path}")

#         features = np.asarray(data["features"], dtype=np.float32)
#         metadata: dict[str, Any] = {}

#         for key in ACOUSTIC_METADATA_KEYS:
#             if key in data.files:
#                 value = np.asarray(data[key])
#                 # Keep scalar metadata as scalar numpy values.
#                 metadata[key] = value.item() if value.ndim == 0 else value.copy()

#     if features.ndim != 2:
#         raise ValueError(
#             f"Fitur harus 2D, ditemukan bentuk {features.shape} di {path}"
#         )
#     if not np.isfinite(features).all():
#         raise ValueError(f"Fitur mengandung NaN/infinity di {path}")

#     return features, metadata


# def _metadata_for_npz(
#     acoustic_metadata: dict[str, Any],
#     source_frames: int,
#     n_coefficients: int,
#     segment_size: int,
#     segment_stride: int,
# ) -> dict[str, Any]:
#     metadata: dict[str, Any] = {
#         "source_frames": np.int32(source_frames),
#         "n_coefficients": np.int32(n_coefficients),
#         "n_statistics": np.int32(12),
#         "segment_size": np.int32(segment_size),
#         "segment_stride": np.int32(segment_stride),
#     }

#     # Copy through sample-rate/frame configuration from the acoustic file.
#     # Older acoustic files may not contain all of these fields.
#     for key, value in acoustic_metadata.items():
#         metadata[key] = np.asarray(value)

#     return metadata


# def process_feature_type(
#     dataset_name: str,
#     feature_type: str,
#     acoustic_root: Path = ACOUSTIC_ROOT,
#     statistic_root: Path = STATISTIC_ROOT,
#     segment_size: int = SEGMENT_SIZE,
#     stride: int = SEGMENT_STRIDE,
# ) -> tuple[int, int]:
#     dataset_name = dataset_name.upper()
#     feature_type = feature_type.upper()

#     if dataset_name not in DATASETS:
#         raise ValueError(f"Dataset tidak didukung: {dataset_name}")
#     if feature_type not in FEATURE_TYPES:
#         raise ValueError(f"Feature type tidak didukung: {feature_type}")
#     if segment_size < 1 or stride < 1:
#         raise ValueError("segment_size dan stride harus >= 1.")

#     source_dir = acoustic_root / feature_type / dataset_name
#     if not source_dir.is_dir():
#         raise FileNotFoundError(
#             f"Folder fitur akustik tidak ditemukan: {source_dir}"
#         )

#     source_files = sorted(source_dir.rglob("*.npz"))
#     if not source_files:
#         raise FileNotFoundError(f"Tidak ada file .npz di: {source_dir}")

#     full_dir = statistic_root / "full" / feature_type / dataset_name
#     segmented_dir = statistic_root / "segmented" / feature_type / dataset_name

#     rows = []
#     success_count = 0
#     failed_count = 0

#     for source_path in tqdm(
#         source_files,
#         desc=f"Statistik {dataset_name}/{feature_type}",
#         unit="utterance",
#     ):
#         relative = source_path.relative_to(source_dir)
#         full_path = (full_dir / relative).with_suffix(".npz")
#         segmented_path = (segmented_dir / relative).with_suffix(".npz")

#         try:
#             features, acoustic_metadata = load_acoustic_features(source_path)

#             full_stats = extract_full_statistics(features)
#             segmented_stats = extract_segmented_statistics(
#                 features,
#                 segment_size,
#                 stride,
#             )

#             full_path.parent.mkdir(parents=True, exist_ok=True)
#             segmented_path.parent.mkdir(parents=True, exist_ok=True)

#             metadata = _metadata_for_npz(
#                 acoustic_metadata=acoustic_metadata,
#                 source_frames=features.shape[0],
#                 n_coefficients=features.shape[1],
#                 segment_size=segment_size,
#                 segment_stride=stride,
#             )

#             np.savez_compressed(
#                 full_path,
#                 features=full_stats,
#                 **metadata,
#             )
#             np.savez_compressed(
#                 segmented_path,
#                 features=segmented_stats,
#                 **metadata,
#                 n_segments=np.int32(segmented_stats.shape[0]),
#             )

#             sample_rate = acoustic_metadata.get("sample_rate", "")
#             frame_length_ms = acoustic_metadata.get("frame_length_ms", "")
#             frame_hop_ms = acoustic_metadata.get("frame_hop_ms", "")

#             rows.append({
#                 "source": str(source_path.relative_to(PROJECT_ROOT)),
#                 "sample_rate": sample_rate,
#                 "frame_length_ms": frame_length_ms,
#                 "frame_hop_ms": frame_hop_ms,
#                 "full_output": str(full_path.relative_to(PROJECT_ROOT)),
#                 "segmented_output": str(
#                     segmented_path.relative_to(PROJECT_ROOT)
#                 ),
#                 "source_frames": int(features.shape[0]),
#                 "full_shape": str(tuple(full_stats.shape)),
#                 "segmented_shape": str(tuple(segmented_stats.shape)),
#                 "status": "success",
#                 "error": "",
#             })
#             success_count += 1

#         except Exception as exc:
#             rows.append({
#                 "source": str(source_path.relative_to(PROJECT_ROOT)),
#                 "sample_rate": "",
#                 "frame_length_ms": "",
#                 "frame_hop_ms": "",
#                 "full_output": str(full_path.relative_to(PROJECT_ROOT)),
#                 "segmented_output": str(
#                     segmented_path.relative_to(PROJECT_ROOT)
#                 ),
#                 "source_frames": "",
#                 "full_shape": "",
#                 "segmented_shape": "",
#                 "status": "failed",
#                 "error": f"{type(exc).__name__}: {exc}",
#             })
#             failed_count += 1

#     report_path = (
#         statistic_root
#         / f"statistical_features_report_{dataset_name}_{feature_type}.csv"
#     )
#     report_path.parent.mkdir(parents=True, exist_ok=True)

#     columns = [
#         "source",
#         "sample_rate",
#         "frame_length_ms",
#         "frame_hop_ms",
#         "full_output",
#         "segmented_output",
#         "source_frames",
#         "full_shape",
#         "segmented_shape",
#         "status",
#         "error",
#     ]

#     with report_path.open("w", newline="", encoding="utf-8") as file:
#         writer = csv.DictWriter(file, fieldnames=columns)
#         writer.writeheader()
#         writer.writerows(rows)

#     print(f"\nDataset       : {dataset_name}")
#     print(f"Feature type  : {feature_type}")
#     print(f"Total         : {len(source_files)}")
#     print(f"Berhasil      : {success_count}")
#     print(f"Gagal         : {failed_count}")
#     print(f"Full output   : {full_dir}")
#     print(f"Segmented     : {segmented_dir}")
#     print(f"Report        : {report_path}")

#     return success_count, failed_count


# def main() -> int:
#     parser = argparse.ArgumentParser(
#         description=(
#             "Ekstraksi 12 statistical features dari MFCC/MFMC "
#             "untuk representasi full dan segmented."
#         )
#     )
#     parser.add_argument(
#         "--dataset",
#         choices=("cremad", "ravdess", "all"),
#         default="all",
#     )
#     parser.add_argument(
#         "--feature",
#         choices=("mfcc", "mfmc", "all"),
#         default="all",
#     )
#     parser.add_argument("--segment-size", type=int, default=SEGMENT_SIZE)
#     parser.add_argument("--stride", type=int, default=SEGMENT_STRIDE)
#     parser.add_argument("--acoustic-root", type=Path, default=ACOUSTIC_ROOT)
#     parser.add_argument("--statistic-root", type=Path, default=STATISTIC_ROOT)
#     args = parser.parse_args()

#     if args.segment_size < 1 or args.stride < 1:
#         parser.error("--segment-size dan --stride harus >= 1.")

#     datasets = (
#         DATASETS if args.dataset == "all" else (args.dataset.upper(),)
#     )
#     feature_types = (
#         FEATURE_TYPES if args.feature == "all" else (args.feature.upper(),)
#     )

#     total_success = 0
#     total_failed = 0

#     for dataset_name in datasets:
#         for feature_type in feature_types:
#             success, failed = process_feature_type(
#                 dataset_name,
#                 feature_type,
#                 args.acoustic_root,
#                 args.statistic_root,
#                 args.segment_size,
#                 args.stride,
#             )
#             total_success += success
#             total_failed += failed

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
from typing import Any

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURE_ROOT = PROJECT_ROOT / "dataset" / "features"
ACOUSTIC_ROOT = FEATURE_ROOT / "acoustic"
STATISTIC_ROOT = FEATURE_ROOT / "statistic"

DATASETS = ("CREMAD", "RAVDESS")
FEATURE_TYPES = ("MFCC", "MFMC")

SEGMENT_SIZE = 5
SEGMENT_STRIDE = 5
EPSILON = 1e-12

# Metadata from the acoustic feature extractor that should be retained
# in the statistical feature files when available.
ACOUSTIC_METADATA_KEYS = (
    "sample_rate",
    "frame_length_ms",
    "frame_hop_ms",
    "frame_length_samples",
    "hop_length_samples",
    "n_fft",
    "n_mels",
    "n_mfcc",
    "preemphasis",
)


def _safe_skewness(values: np.ndarray) -> float:
    """Adjusted Fisher-Pearson sample skewness; 0 if undefined."""
    n = values.size
    if n < 3:
        return 0.0

    mean = float(np.mean(values))
    centered = values - mean
    m2 = float(np.mean(centered ** 2))
    if m2 <= EPSILON:
        return 0.0

    m3 = float(np.mean(centered ** 3))
    biased_skew = m3 / (m2 ** 1.5)
    return float(np.sqrt(n * (n - 1)) / (n - 2) * biased_skew)


def _safe_excess_kurtosis(values: np.ndarray) -> float:
    """Bias-corrected Fisher excess kurtosis; 0 if undefined."""
    n = values.size
    if n < 4:
        return 0.0

    mean = float(np.mean(values))
    centered = values - mean
    m2 = float(np.mean(centered ** 2))
    if m2 <= EPSILON:
        return 0.0

    m4 = float(np.mean(centered ** 4))
    biased_excess = (m4 / (m2 ** 2)) - 3.0
    return float(
        ((n - 1) / ((n - 2) * (n - 3)))
        * ((n + 1) * biased_excess + 6.0)
    )


def calculate_12_statistics(values: np.ndarray) -> np.ndarray:
    """
    Calculate 12 statistics independently for each feature coefficient.

    Input shape: (n_frames, n_coefficients)
    Output shape: (n_coefficients * 12,)

    Statistic-major output order:
    all coefficient means, all coefficient medians, all coefficient minima,
    all coefficient maxima, all coefficient ranges, all coefficient variances,
    all coefficient standard deviations, all coefficient IQRs,
    all coefficient skewness values, all coefficient excess kurtosis values,
    all coefficient peak-to-peak values, then all coefficient RSSQ values.

    For 24 coefficients, the output layout is:
    [mean_1 ... mean_24,
     median_1 ... median_24,
     min_1 ... min_24, ..., RSSQ_1 ... RSSQ_24].
    """
    values = np.asarray(values, dtype=np.float64)

    if values.ndim != 2:
        raise ValueError(
            "Input harus berbentuk (n_frames, n_coefficients), "
            f"ditemukan {values.shape}."
        )
    if values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError("Matriks fitur tidak boleh kosong.")
    if not np.isfinite(values).all():
        raise ValueError("Matriks fitur mengandung NaN atau infinity.")

    # Calculate each statistic across all coefficients before moving
    # to the next statistic (statistic-major / column-grouped ordering).
    statistic_groups = [[] for _ in range(12)]

    for coefficient_index in range(values.shape[1]):
        x = values[:, coefficient_index]
        x_min = float(np.min(x))
        x_max = float(np.max(x))
        q25, q75 = np.percentile(x, [25, 75])

        stats = [
            float(np.mean(x)),                    # 1. mean
            float(np.median(x)),                  # 2. median
            x_min,                                # 3. minimum
            x_max,                                # 4. maximum
            x_max - x_min,                        # 5. range
            float(np.var(x, ddof=0)),             # 6. population variance
            float(np.std(x, ddof=0)),             # 7. population std
            float(q75 - q25),                     # 8. IQR
            _safe_skewness(x),                    # 9. skewness
            _safe_excess_kurtosis(x),             # 10. excess kurtosis
            float(np.ptp(x)),                     # 11. peak-to-peak
            float(np.sqrt(np.sum(np.square(x)))), # 12. RSSQ
        ]

        for statistic_index, statistic_value in enumerate(stats):
            statistic_groups[statistic_index].append(statistic_value)

    output = [
        value
        for statistic_group in statistic_groups
        for value in statistic_group
    ]

    result = np.asarray(output, dtype=np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError(
            "Hasil statistik mengandung NaN atau infinity."
        )
    return result


def make_segments(
    features: np.ndarray,
    segment_size: int = SEGMENT_SIZE,
    stride: int = SEGMENT_STRIDE,
) -> list[np.ndarray]:
    """
    Split frame-level features into segments.

    The final incomplete segment is retained; no padding or dropping.
    With 10 ms frame hop, the default 5-frame segment uses frame starts
    at 0, 10, 20, 30, and 40 ms.
    """
    features = np.asarray(features)

    if features.ndim != 2:
        raise ValueError(
            "Fitur harus berbentuk (n_frames, n_coefficients)."
        )
    if segment_size < 1 or stride < 1:
        raise ValueError("segment_size dan stride harus >= 1.")
    if features.shape[0] == 0:
        raise ValueError("Tidak dapat membuat segmen dari fitur kosong.")

    return [
        features[start:min(start + segment_size, len(features))]
        for start in range(0, len(features), stride)
    ]


def extract_full_statistics(features: np.ndarray) -> np.ndarray:
    """One 288-D statistical vector over all frames in an utterance."""
    return calculate_12_statistics(features)


def extract_segmented_statistics(
    features: np.ndarray,
    segment_size: int = SEGMENT_SIZE,
    stride: int = SEGMENT_STRIDE,
) -> np.ndarray:
    """One 288-D vector per segment; output shape (n_segments, 288)."""
    segments = make_segments(features, segment_size, stride)
    return np.stack(
        [calculate_12_statistics(segment) for segment in segments],
        axis=0,
    )


def load_acoustic_features(
    path: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Load frame-level acoustic features and retain available metadata.

    Sample rate does not need to be fixed here: the statistical extractor
    operates on the frame-level feature matrix, not on raw audio samples.
    """
    with np.load(path, allow_pickle=False) as data:
        if "features" not in data:
            raise KeyError(f"Tidak ditemukan array 'features' di {path}")

        features = np.asarray(data["features"], dtype=np.float32)
        metadata: dict[str, Any] = {}

        for key in ACOUSTIC_METADATA_KEYS:
            if key in data.files:
                value = np.asarray(data[key])
                # Keep scalar metadata as scalar numpy values.
                metadata[key] = value.item() if value.ndim == 0 else value.copy()

    if features.ndim != 2:
        raise ValueError(
            f"Fitur harus 2D, ditemukan bentuk {features.shape} di {path}"
        )
    if not np.isfinite(features).all():
        raise ValueError(f"Fitur mengandung NaN/infinity di {path}")

    return features, metadata


def _metadata_for_npz(
    acoustic_metadata: dict[str, Any],
    source_frames: int,
    n_coefficients: int,
    segment_size: int,
    segment_stride: int,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "source_frames": np.int32(source_frames),
        "n_coefficients": np.int32(n_coefficients),
        "n_statistics": np.int32(12),
        "statistic_order": np.asarray("statistic_major"),
        "segment_size": np.int32(segment_size),
        "segment_stride": np.int32(segment_stride),
    }

    # Copy through sample-rate/frame configuration from the acoustic file.
    # Older acoustic files may not contain all of these fields.
    for key, value in acoustic_metadata.items():
        metadata[key] = np.asarray(value)

    return metadata


def process_feature_type(
    dataset_name: str,
    feature_type: str,
    acoustic_root: Path = ACOUSTIC_ROOT,
    statistic_root: Path = STATISTIC_ROOT,
    segment_size: int = SEGMENT_SIZE,
    stride: int = SEGMENT_STRIDE,
) -> tuple[int, int]:
    dataset_name = dataset_name.upper()
    feature_type = feature_type.upper()

    if dataset_name not in DATASETS:
        raise ValueError(f"Dataset tidak didukung: {dataset_name}")
    if feature_type not in FEATURE_TYPES:
        raise ValueError(f"Feature type tidak didukung: {feature_type}")
    if segment_size < 1 or stride < 1:
        raise ValueError("segment_size dan stride harus >= 1.")

    source_dir = acoustic_root / feature_type / dataset_name
    if not source_dir.is_dir():
        raise FileNotFoundError(
            f"Folder fitur akustik tidak ditemukan: {source_dir}"
        )

    source_files = sorted(source_dir.rglob("*.npz"))
    if not source_files:
        raise FileNotFoundError(f"Tidak ada file .npz di: {source_dir}")

    full_dir = statistic_root / "full" / feature_type / dataset_name
    segmented_dir = statistic_root / "segmented" / feature_type / dataset_name

    rows = []
    success_count = 0
    failed_count = 0

    for source_path in tqdm(
        source_files,
        desc=f"Statistik {dataset_name}/{feature_type}",
        unit="utterance",
    ):
        relative = source_path.relative_to(source_dir)
        full_path = (full_dir / relative).with_suffix(".npz")
        segmented_path = (segmented_dir / relative).with_suffix(".npz")

        try:
            features, acoustic_metadata = load_acoustic_features(source_path)

            full_stats = extract_full_statistics(features)
            segmented_stats = extract_segmented_statistics(
                features,
                segment_size,
                stride,
            )

            full_path.parent.mkdir(parents=True, exist_ok=True)
            segmented_path.parent.mkdir(parents=True, exist_ok=True)

            metadata = _metadata_for_npz(
                acoustic_metadata=acoustic_metadata,
                source_frames=features.shape[0],
                n_coefficients=features.shape[1],
                segment_size=segment_size,
                segment_stride=stride,
            )

            np.savez_compressed(
                full_path,
                features=full_stats,
                **metadata,
            )
            np.savez_compressed(
                segmented_path,
                features=segmented_stats,
                **metadata,
                n_segments=np.int32(segmented_stats.shape[0]),
            )

            sample_rate = acoustic_metadata.get("sample_rate", "")
            frame_length_ms = acoustic_metadata.get("frame_length_ms", "")
            frame_hop_ms = acoustic_metadata.get("frame_hop_ms", "")

            rows.append({
                "source": str(source_path.relative_to(PROJECT_ROOT)),
                "sample_rate": sample_rate,
                "frame_length_ms": frame_length_ms,
                "frame_hop_ms": frame_hop_ms,
                "full_output": str(full_path.relative_to(PROJECT_ROOT)),
                "segmented_output": str(
                    segmented_path.relative_to(PROJECT_ROOT)
                ),
                "source_frames": int(features.shape[0]),
                "full_shape": str(tuple(full_stats.shape)),
                "segmented_shape": str(tuple(segmented_stats.shape)),
                "status": "success",
                "error": "",
            })
            success_count += 1

        except Exception as exc:
            rows.append({
                "source": str(source_path.relative_to(PROJECT_ROOT)),
                "sample_rate": "",
                "frame_length_ms": "",
                "frame_hop_ms": "",
                "full_output": str(full_path.relative_to(PROJECT_ROOT)),
                "segmented_output": str(
                    segmented_path.relative_to(PROJECT_ROOT)
                ),
                "source_frames": "",
                "full_shape": "",
                "segmented_shape": "",
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })
            failed_count += 1

    report_path = (
        statistic_root
        / f"statistical_features_report_{dataset_name}_{feature_type}.csv"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "source",
        "sample_rate",
        "frame_length_ms",
        "frame_hop_ms",
        "full_output",
        "segmented_output",
        "source_frames",
        "full_shape",
        "segmented_shape",
        "status",
        "error",
    ]

    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDataset       : {dataset_name}")
    print(f"Feature type  : {feature_type}")
    print(f"Total         : {len(source_files)}")
    print(f"Berhasil      : {success_count}")
    print(f"Gagal         : {failed_count}")
    print(f"Full output   : {full_dir}")
    print(f"Segmented     : {segmented_dir}")
    print(f"Report        : {report_path}")

    return success_count, failed_count


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Ekstraksi 12 statistical features dari MFCC/MFMC "
            "untuk representasi full dan segmented."
        )
    )
    parser.add_argument(
        "--dataset",
        choices=("cremad", "ravdess", "all"),
        default="all",
    )
    parser.add_argument(
        "--feature",
        choices=("mfcc", "mfmc", "all"),
        default="all",
    )
    parser.add_argument("--segment-size", type=int, default=SEGMENT_SIZE)
    parser.add_argument("--stride", type=int, default=SEGMENT_STRIDE)
    parser.add_argument("--acoustic-root", type=Path, default=ACOUSTIC_ROOT)
    parser.add_argument("--statistic-root", type=Path, default=STATISTIC_ROOT)
    args = parser.parse_args()

    if args.segment_size < 1 or args.stride < 1:
        parser.error("--segment-size dan --stride harus >= 1.")

    datasets = (
        DATASETS if args.dataset == "all" else (args.dataset.upper(),)
    )
    feature_types = (
        FEATURE_TYPES if args.feature == "all" else (args.feature.upper(),)
    )

    total_success = 0
    total_failed = 0

    for dataset_name in datasets:
        for feature_type in feature_types:
            success, failed = process_feature_type(
                dataset_name,
                feature_type,
                args.acoustic_root,
                args.statistic_root,
                args.segment_size,
                args.stride,
            )
            total_success += success
            total_failed += failed

    print("\n=== Ringkasan keseluruhan ===")
    print(f"Berhasil: {total_success}")
    print(f"Gagal   : {total_failed}")

    return 0 if total_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
