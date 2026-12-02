from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np


EXPECTED_DIM = 288
DATASET = "CREMAD"
FEATURE_TYPES = ("MFCC", "MFMC")
METADATA_KEYS = (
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


def scalar_value(value: Any) -> Any:
    """Convert an NPZ metadata value to a CSV-friendly scalar."""
    arr = np.asarray(value)
    if arr.size == 1:
        item = arr.reshape(-1)[0]
        return item.item() if hasattr(item, "item") else item
    return str(arr.tolist())


def load_one(path: Path) -> tuple[np.ndarray | None, dict[str, Any], str | None]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            if "features" not in archive:
                return None, {}, "missing_key_features"

            features = np.asarray(archive["features"], dtype=np.float64)
            metadata = {
                key: scalar_value(archive[key])
                for key in METADATA_KEYS
                if key in archive.files
            }

        if features.ndim != 1:
            return features, metadata, f"wrong_ndim_{features.ndim}"
        if features.shape[0] != EXPECTED_DIM:
            return features, metadata, f"wrong_dimension_{features.shape[0]}"
        return features, metadata, None

    except Exception as exc:
        return None, {}, f"read_error_{type(exc).__name__}: {exc}"


def scan_feature_dir(directory: Path) -> tuple[dict[str, dict], list[dict]]:
    files = sorted(p for p in directory.rglob("*.npz") if p.is_file())
    records: dict[str, dict] = {}
    utterance_rows: list[dict] = []

    for path in files:
        utterance_id = path.relative_to(directory).with_suffix("").as_posix()
        features, metadata, error = load_one(path)

        row: dict[str, Any] = {
            "utterance_id": utterance_id,
            "file": str(path),
            "status": "ok" if error is None else error,
            "shape": "" if features is None else str(tuple(features.shape)),
            "nan_count": 0,
            "inf_count": 0,
            "finite_count": 0,
            "min": "",
            "max": "",
            "mean": "",
            "std": "",
        }

        if features is not None:
            row["nan_count"] = int(np.isnan(features).sum())
            row["inf_count"] = int(np.isinf(features).sum())
            finite = features[np.isfinite(features)]
            row["finite_count"] = int(finite.size)
            if finite.size:
                row["min"] = float(finite.min())
                row["max"] = float(finite.max())
                row["mean"] = float(finite.mean())
                row["std"] = float(finite.std())

        row.update({f"meta_{k}": v for k, v in metadata.items()})
        utterance_rows.append(row)
        records[utterance_id] = {
            "path": path,
            "features": features,
            "metadata": metadata,
            "error": error,
        }

    return records, utterance_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("no_rows\n", encoding="utf-8")
        return

    # Keep all columns, including metadata columns that may only occur in
    # some rows.
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def dimension_report(records: dict[str, dict], feature_type: str) -> list[dict]:
    valid = []
    for record in records.values():
        x = record["features"]
        if (
            record["error"] is None
            and x is not None
            and x.shape == (EXPECTED_DIM,)
            and np.isfinite(x).all()
        ):
            valid.append(x)

    if not valid:
        return []

    matrix = np.stack(valid, axis=0)
    rows = []
    for dim in range(matrix.shape[1]):
        col = matrix[:, dim]
        mean = float(col.mean())
        std = float(col.std())
        rows.append({
            "feature_type": feature_type,
            "dimension_index_0_based": dim,
            "utterances_used": int(matrix.shape[0]),
            "mean_across_utterances": mean,
            "std_across_utterances": std,
            "min": float(col.min()),
            "p01": float(np.percentile(col, 1)),
            "median": float(np.median(col)),
            "p99": float(np.percentile(col, 99)),
            "max": float(col.max()),
            "near_constant_std_lt_1e-8": bool(std < 1e-8),
            "outside_mean_plusminus_5std": int(
                np.sum(np.abs(col - mean) > 5.0 * std)
            ) if std > 0 else 0,
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit CREMA-D full statistical MFCC and MFMC NPZ files."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Project root (default: current working directory).",
    )
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=None,
        help="Feature root (default: PROJECT_ROOT/dataset/features/statistic).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: PROJECT_ROOT/reports/feature_audit).",
    )
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    feature_root = (
        args.feature_root.resolve()
        if args.feature_root is not None
        else project_root / "dataset" / "features" / "statistic"
    )
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else project_root / "reports" / "feature_audit"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    all_records: dict[str, dict[str, dict]] = {}
    all_utterance_rows: list[dict] = []
    summary_rows: list[dict] = []
    all_dimension_rows: list[dict] = []

    for feature_type in FEATURE_TYPES:
        directory = feature_root / "full" / feature_type / DATASET
        if not directory.is_dir():
            print(f"[ERROR] Folder tidak ditemukan: {directory}")
            return 2

        records, utterance_rows = scan_feature_dir(directory)
        all_records[feature_type] = records

        for row in utterance_rows:
            row["feature_type"] = feature_type
            all_utterance_rows.append(row)

        total = len(records)
        errors = sum(r["error"] is not None for r in records.values())
        wrong_shape = sum(
            r["features"] is not None
            and r["features"].shape != (EXPECTED_DIM,)
            for r in records.values()
        )
        nan_files = sum(
            r["features"] is not None and np.isnan(r["features"]).any()
            for r in records.values()
        )
        inf_files = sum(
            r["features"] is not None and np.isinf(r["features"]).any()
            for r in records.values()
        )
        finite_valid = sum(
            r["error"] is None
            and r["features"] is not None
            and r["features"].shape == (EXPECTED_DIM,)
            and np.isfinite(r["features"]).all()
            for r in records.values()
        )

        dims = dimension_report(records, feature_type)
        all_dimension_rows.extend(dims)
        near_constant_dims = sum(
            bool(row["near_constant_std_lt_1e-8"]) for row in dims
        )

        summary_rows.append({
            "dataset": DATASET,
            "feature_type": feature_type,
            "folder": str(directory),
            "npz_files_found": total,
            "expected_utterances": 7442,
            "count_difference_vs_expected": total - 7442,
            "load_or_shape_errors": errors,
            "wrong_shape_files": wrong_shape,
            "files_with_nan": nan_files,
            "files_with_inf": inf_files,
            "valid_finite_288d_files": finite_valid,
            "dimensions_audited": len(dims),
            "near_constant_dimensions_std_lt_1e-8": near_constant_dims,
        })

    mfcc_ids = set(all_records["MFCC"])
    mfmc_ids = set(all_records["MFMC"])
    common_ids = mfcc_ids & mfmc_ids
    only_mfcc = sorted(mfcc_ids - mfmc_ids)
    only_mfmc = sorted(mfmc_ids - mfcc_ids)

    pair_metadata_mismatches = []
    pair_value_rows = []
    for utterance_id in sorted(common_ids):
        a = all_records["MFCC"][utterance_id]
        b = all_records["MFMC"][utterance_id]

        metadata_mismatch_keys = []
        for key in METADATA_KEYS:
            va = a["metadata"].get(key)
            vb = b["metadata"].get(key)
            if va is not None and vb is not None and str(va) != str(vb):
                metadata_mismatch_keys.append(key)

        if metadata_mismatch_keys:
            pair_metadata_mismatches.append({
                "utterance_id": utterance_id,
                "mismatched_metadata_keys": ";".join(metadata_mismatch_keys),
            })

        xa, xb = a["features"], b["features"]
        pair_value_rows.append({
            "utterance_id": utterance_id,
            "mfcc_valid_288d_finite": bool(
                a["error"] is None and xa is not None
                and xa.shape == (EXPECTED_DIM,) and np.isfinite(xa).all()
            ),
            "mfmc_valid_288d_finite": bool(
                b["error"] is None and xb is not None
                and xb.shape == (EXPECTED_DIM,) and np.isfinite(xb).all()
            ),
            "metadata_mismatch_keys": ";".join(metadata_mismatch_keys),
        })

    pairing_rows = [{
        "dataset": DATASET,
        "mfcc_utterance_count": len(mfcc_ids),
        "mfmc_utterance_count": len(mfmc_ids),
        "paired_utterances": len(common_ids),
        "only_in_mfcc_count": len(only_mfcc),
        "only_in_mfmc_count": len(only_mfmc),
        "metadata_mismatch_pairs": len(pair_metadata_mismatches),
    }]

    write_csv(output_dir / "audit_summary.csv", summary_rows)
    write_csv(output_dir / "audit_dimensions.csv", all_dimension_rows)
    write_csv(output_dir / "audit_utterances.csv", all_utterance_rows)
    write_csv(output_dir / "audit_pairing.csv", pairing_rows)
    write_csv(output_dir / "audit_pair_metadata_mismatches.csv", pair_metadata_mismatches)
    write_csv(output_dir / "audit_pair_validity.csv", pair_value_rows)

    print("\n=== AUDIT SELESAI ===")
    print(f"Project root : {project_root}")
    print(f"Feature root : {feature_root}")
    print(f"Output       : {output_dir}")
    for row in summary_rows:
        print(
            f"{row['feature_type']}: files={row['npz_files_found']}, "
            f"valid_288d_finite={row['valid_finite_288d_files']}, "
            f"errors={row['load_or_shape_errors']}, "
            f"NaN-files={row['files_with_nan']}, "
            f"Inf-files={row['files_with_inf']}, "
            f"near-constant-dims={row['near_constant_dimensions_std_lt_1e-8']}"
        )
    print(
        f"Pairing: MFCC={len(mfcc_ids)}, MFMC={len(mfmc_ids)}, "
        f"paired={len(common_ids)}, only_MFCC={len(only_mfcc)}, "
        f"only_MFMC={len(only_mfmc)}, "
        f"metadata_mismatches={len(pair_metadata_mismatches)}"
    )
    print("\nFile laporan:")
    for name in (
        "audit_summary.csv",
        "audit_dimensions.csv",
        "audit_utterances.csv",
        "audit_pairing.csv",
        "audit_pair_metadata_mismatches.csv",
        "audit_pair_validity.csv",
    ):
        print(f" - {output_dir / name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
