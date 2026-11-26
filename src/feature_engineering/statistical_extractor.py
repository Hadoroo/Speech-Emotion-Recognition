from __future__ import annotations

import argparse
import csv
from pathlib import Path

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
    # Bias-corrected sample skewness (same convention as scipy.stats.skew, bias=False).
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
    # Bias-corrected Fisher excess kurtosis (scipy.stats.kurtosis, fisher=True, bias=False).
    return float(
        ((n - 1) / ((n - 2) * (n - 3)))
        * ((n + 1) * biased_excess + 6.0)
    )


def calculate_12_statistics(values: np.ndarray) -> np.ndarray:
    """
    Calculate 12 statistics independently for each feature coefficient.

    Input shape: (n_frames, n_coefficients)
    Output shape: (n_coefficients * 12,)

    Statistic order per coefficient:
    mean, median, min, max, range, variance, std, IQR,
    skewness, excess_kurtosis, peak_to_peak, RSSQ.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(
            f"Input harus berbentuk (n_frames, n_coefficients), ditemukan {values.shape}."
        )
    if values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError("Matriks fitur tidak boleh kosong.")
    if not np.isfinite(values).all():
        raise ValueError("Matriks fitur mengandung NaN atau infinity.")

    # Work coefficient-by-coefficient. Output is grouped as 12 stats per coefficient.
    output = []
    for coefficient_index in range(values.shape[1]):
        x = values[:, coefficient_index]
        x_min = float(np.min(x))
        x_max = float(np.max(x))
        q25, q75 = np.percentile(x, [25, 75])

        stats = [
            float(np.mean(x)),                         # 1. mean
            float(np.median(x)),                       # 2. median
            x_min,                                     # 3. minimum
            x_max,                                     # 4. maximum
            x_max - x_min,                             # 5. range
            float(np.var(x, ddof=0)),                  # 6. population variance
            float(np.std(x, ddof=0)),                  # 7. population standard deviation
            float(q75 - q25),                          # 8. interquartile range
            _safe_skewness(x),                         # 9. skewness
            _safe_excess_kurtosis(x),                  # 10. Fisher excess kurtosis
            float(np.ptp(x)),                          # 11. peak-to-peak
            float(np.sqrt(np.sum(np.square(x)))),      # 12. root sum of squares
        ]
        output.extend(stats)

    result = np.asarray(output, dtype=np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError("Hasil statistik mengandung NaN atau infinity.")
    return result


def make_segments(
    features: np.ndarray,
    segment_size: int = SEGMENT_SIZE,
    stride: int = SEGMENT_STRIDE,
) -> list[np.ndarray]:
    """
    Split frame-level features into non-overlapping segments.
    The final incomplete segment is retained; no padding or dropping.
    """
    features = np.asarray(features)
    if features.ndim != 2:
        raise ValueError("Fitur harus berbentuk (n_frames, n_coefficients).")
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
    """One 288-D statistical vector per segment; output shape (n_segments, 288)."""
    segments = make_segments(features, segment_size, stride)
    return np.stack(
        [calculate_12_statistics(segment) for segment in segments],
        axis=0,
    )


def load_acoustic_features(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        if "features" not in data:
            raise KeyError(f"Tidak ditemukan array 'features' di {path}")
        features = np.asarray(data["features"], dtype=np.float32)

    if features.ndim != 2:
        raise ValueError(f"Fitur harus 2D, ditemukan bentuk {features.shape} di {path}")
    if not np.isfinite(features).all():
        raise ValueError(f"Fitur mengandung NaN/infinity di {path}")
    return features


def process_feature_type(
    dataset_name: str,
    feature_type: str,
    acoustic_root: Path = ACOUSTIC_ROOT,
    statistic_root: Path = STATISTIC_ROOT,
    segment_size: int = SEGMENT_SIZE,
    stride: int = SEGMENT_STRIDE,
) -> tuple[int, int]:
    source_dir = acoustic_root / feature_type / dataset_name
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Folder fitur akustik tidak ditemukan: {source_dir}")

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
            features = load_acoustic_features(source_path)
            full_stats = extract_full_statistics(features)
            segmented_stats = extract_segmented_statistics(
                features, segment_size, stride
            )

            full_path.parent.mkdir(parents=True, exist_ok=True)
            segmented_path.parent.mkdir(parents=True, exist_ok=True)

            metadata = {
                "source_frames": np.int32(features.shape[0]),
                "n_coefficients": np.int32(features.shape[1]),
                "n_statistics": np.int32(12),
                "segment_size": np.int32(segment_size),
                "segment_stride": np.int32(stride),
            }
            np.savez_compressed(full_path, features=full_stats, **metadata)
            np.savez_compressed(
                segmented_path,
                features=segmented_stats,
                **metadata,
                n_segments=np.int32(segmented_stats.shape[0]),
            )

            rows.append({
                "source": str(source_path.relative_to(PROJECT_ROOT)),
                "full_output": str(full_path.relative_to(PROJECT_ROOT)),
                "segmented_output": str(segmented_path.relative_to(PROJECT_ROOT)),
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
                "full_output": str(full_path.relative_to(PROJECT_ROOT)),
                "segmented_output": str(segmented_path.relative_to(PROJECT_ROOT)),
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
        "source", "full_output", "segmented_output", "source_frames",
        "full_shape", "segmented_shape", "status", "error",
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
            "Ekstraksi 12 statistical features dari MFCC/MFMC, "
            "untuk representasi full dan segmented."
        )
    )
    parser.add_argument(
        "--dataset", choices=("cremad", "ravdess", "all"), default="all"
    )
    parser.add_argument(
        "--feature", choices=("mfcc", "mfmc", "all"), default="all"
    )
    parser.add_argument("--segment-size", type=int, default=SEGMENT_SIZE)
    parser.add_argument("--stride", type=int, default=SEGMENT_STRIDE)
    parser.add_argument("--acoustic-root", type=Path, default=ACOUSTIC_ROOT)
    parser.add_argument("--statistic-root", type=Path, default=STATISTIC_ROOT)
    args = parser.parse_args()

    if args.segment_size < 1 or args.stride < 1:
        parser.error("--segment-size dan --stride harus >= 1.")

    datasets = DATASETS if args.dataset == "all" else (args.dataset.upper(),)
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
