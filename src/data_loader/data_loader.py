
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT_ROOT = PROJECT_ROOT / "dataset" / "splits"
DEFAULT_FEATURE_ROOT = PROJECT_ROOT / "dataset" / "features" / "statistic"

SUPPORTED_DATASETS = ("CREMAD", "RAVDESS")
SUPPORTED_STRATEGIES = ("random", "speaker_independent")
SUPPORTED_FEATURE_MODES = ("full", "segmented")


# ---------------------------------------------------------------------
# Manifest dan label
# ---------------------------------------------------------------------

def read_manifest(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Manifest tidak ditemukan: {csv_path}")

    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV tidak memiliki header: {csv_path}")

        required = {"utterance_id", "emotion"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"Kolom {sorted(missing)} tidak ditemukan di {csv_path}; "
                f"kolom tersedia: {reader.fieldnames}"
            )

        rows = [
            {
                "utterance_id": row["utterance_id"].strip(),
                "emotion": row["emotion"].strip(),
            }
            for row in reader
        ]

    if not rows:
        raise ValueError(f"Manifest kosong: {csv_path}")
    if any(not row["utterance_id"] or not row["emotion"] for row in rows):
        raise ValueError(f"Ada utterance_id atau emotion kosong: {csv_path}")

    ids = [row["utterance_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Ada utterance_id duplikat: {csv_path}")
    return rows


def validate_splits(train_rows, eval_rows, test_rows) -> None:
    """Pastikan tidak ada utterance yang muncul pada lebih dari satu subset."""
    split_rows = {
        "train": train_rows,
        "eval": eval_rows,
        "test": test_rows,
    }
    split_ids = {
        name: {row["utterance_id"] for row in rows}
        for name, rows in split_rows.items()
    }

    names = list(split_ids)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            overlap = split_ids[first] & split_ids[second]
            if overlap:
                raise ValueError(
                    f"Data leakage: {len(overlap)} utterance ada di "
                    f"{first} dan {second}. Contoh: {sorted(overlap)[:5]}"
                )


def make_label_mapping(train_rows, eval_rows, test_rows):
    """Buat pemetaan label konsisten berdasarkan seluruh subset."""
    class_names = sorted(
        {row["emotion"] for rows in (train_rows, eval_rows, test_rows)
         for row in rows}
    )
    if len(class_names) < 2:
        raise ValueError(f"Jumlah kelas kurang dari dua: {class_names}")
    return class_names, {name: i for i, name in enumerate(class_names)}


# ---------------------------------------------------------------------
# Pembacaan fitur
# ---------------------------------------------------------------------

def feature_file_path(
    feature_root: Path,
    feature_mode: str,
    feature_type: str,
    dataset: str,
    utterance_id: str,
) -> Path:
    relative_id = Path(utterance_id).with_suffix(".npz")
    return (
        feature_root
        / feature_mode
        / feature_type.upper()
        / dataset.upper()
        / relative_id
    )


def load_feature(path: Path, feature_mode: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"File fitur tidak ditemukan: {path}")

    with np.load(path, allow_pickle=False) as archive:
        if "features" not in archive:
            raise KeyError(f"Key 'features' tidak ditemukan: {path}")
        values = np.asarray(archive["features"], dtype=np.float32)

    if feature_mode == "full":
        if values.ndim != 1 or values.shape[0] < 1:
            raise ValueError(
                f"Fitur full harus berbentuk (D,), ditemukan {values.shape}: {path}"
            )
    else:
        if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
            raise ValueError(
                "Fitur segmented harus berbentuk (N_segments, D), "
                f"ditemukan {values.shape}: {path}"
            )

    if not np.isfinite(values).all():
        raise ValueError(f"Fitur mengandung NaN/Inf: {path}")
    return values


def load_feature_collection(
    rows,
    feature_type: str,
    dataset: str,
    feature_mode: str,
    feature_root: Path,
    label_to_id: dict[str, int],
):
    features = []
    labels = []

    for row in rows:
        path = feature_file_path(
            feature_root,
            feature_mode,
            feature_type,
            dataset,
            row["utterance_id"],
        )
        features.append(load_feature(path, feature_mode))
        labels.append(label_to_id[row["emotion"]])

    return features, np.asarray(labels, dtype=np.int64)


# ---------------------------------------------------------------------
# Standardisasi
# ---------------------------------------------------------------------

def fit_full_standardizer(features: Sequence[np.ndarray]):
    """Fit mean/std dari seluruh utterance training, per dimensi fitur."""
    matrix = np.stack(features).astype(np.float32)
    mean = matrix.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = matrix.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-8] = 1.0
    return mean, std


def fit_segmented_standardizer(segment_list: Sequence[np.ndarray]):
    """
    Fit mean/std dengan kontribusi setara per utterance.

    Setiap utterance berkontribusi sama terhadap momen pertama dan kedua,
    terlepas dari jumlah segmennya.
    """
    utterance_means = np.stack([x.mean(axis=0) for x in segment_list])
    utterance_second_moments = np.stack([(x ** 2).mean(axis=0) for x in segment_list])

    mean64 = utterance_means.mean(axis=0, dtype=np.float64)
    second64 = utterance_second_moments.mean(axis=0, dtype=np.float64)
    variance = np.maximum(second64 - mean64 ** 2, 0.0)

    mean = mean64.astype(np.float32)
    std = np.sqrt(variance).astype(np.float32)
    std[std < 1e-8] = 1.0
    return mean, std


def apply_standardizer(values: np.ndarray, mean: np.ndarray, std: np.ndarray):
    result = ((values - mean) / std).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Hasil standardisasi mengandung NaN/Inf.")
    return result


# ---------------------------------------------------------------------
# Dataset dan collate untuk full / segmented
# ---------------------------------------------------------------------

class SegmentedFeatureDataset(Dataset):
    """Satu item dataset mewakili satu utterance dengan N segmen."""

    def __init__(self, feature_lists, labels):
        self.feature_lists = feature_lists
        self.labels = labels

        n_items = len(labels)
        if any(len(items) != n_items for items in feature_lists):
            raise ValueError("Jumlah utterance antar jenis fitur tidak sama.")

        for item_idx in range(n_items):
            shapes = [items[item_idx].shape for items in feature_lists]
            segment_counts = [shape[0] for shape in shapes]
            if len(set(segment_counts)) != 1:
                raise ValueError(
                    f"Jumlah segmen antar fitur tidak sama pada item {item_idx}: "
                    f"{segment_counts}"
                )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        tensors = tuple(
            torch.from_numpy(items[index]) for items in self.feature_lists
        )
        return (*tensors, int(self.labels[index]))


def segmented_collate(batch):
    """
    Meratakan sumbu segmen dari utterance dalam batch.
    group_ids mempertahankan identitas utterance asal setiap segmen.
    """
    num_features = len(batch[0]) - 1
    feature_parts = [[] for _ in range(num_features)]
    segment_labels = []
    group_ids = []

    for group_id, item in enumerate(batch):
        feature_tensors = item[:num_features]
        label = item[-1]

        segment_count = feature_tensors[0].shape[0]
        for feature_index, tensor in enumerate(feature_tensors):
            if tensor.shape[0] != segment_count:
                raise ValueError("Jumlah segmen antar fitur tidak sama.")
            feature_parts[feature_index].append(tensor)

        segment_labels.extend([label] * segment_count)
        group_ids.extend([group_id] * segment_count)

    flattened_features = tuple(
        torch.cat(parts, dim=0) for parts in feature_parts
    )
    return (
        *flattened_features,
        torch.tensor(segment_labels, dtype=torch.long),
        torch.tensor(group_ids, dtype=torch.long),
        len(batch),
    )


# ---------------------------------------------------------------------
# API utama
# ---------------------------------------------------------------------

def _build_loader(
    feature_lists,
    labels,
    feature_mode: str,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
):
    """Bangun DataLoader untuk full atau segmented features."""
    if feature_mode == "full":
        arrays = tuple(
            np.stack(items).astype(np.float32) for items in feature_lists
        ) + (labels,)
        dataset = TensorDataset(*(torch.from_numpy(x) for x in arrays))
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )

    dataset = SegmentedFeatureDataset(feature_lists, labels)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=segmented_collate,
        drop_last=False,
    )


def create_dataloaders(
    feature_types: Sequence[str],
    feature_mode: str,
    dataset: str,
    strategy: str,
    batch_size: int = 64,
    split_root: Path = DEFAULT_SPLIT_ROOT,
    feature_root: Path = DEFAULT_FEATURE_ROOT,
    num_workers: int = 0,
):
    """
    Membuat train, eval, dan test DataLoader.

    Manifest yang dibaca:
      splits/{DATASET}/{STRATEGY}/train.csv
      splits/{DATASET}/{STRATEGY}/eval.csv
      splits/{DATASET}/{STRATEGY}/test.csv

    Standardizer di-fit hanya dari train.csv, kemudian diterapkan ke eval
    dan test. Return:
      train_loader, eval_loader, test_loader, metadata

    Format batch:
      full:      (*feature_tensors, labels)
      segmented: (*flattened_feature_tensors, segment_labels, group_ids,
                  num_utterances)
    """
    if isinstance(feature_types, str):
        feature_types = [feature_types]
    feature_types = [name.upper() for name in feature_types]

    if not feature_types:
        raise ValueError("feature_types tidak boleh kosong.")
    if len(set(feature_types)) != len(feature_types):
        raise ValueError("feature_types tidak boleh berisi nama duplikat.")

    feature_mode = feature_mode.lower()
    dataset = dataset.upper()
    strategy = strategy.lower()

    if feature_mode not in SUPPORTED_FEATURE_MODES:
        raise ValueError(
            f"feature_mode harus salah satu dari {SUPPORTED_FEATURE_MODES}"
        )
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"dataset harus salah satu dari {SUPPORTED_DATASETS}")
    if strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(f"strategy harus salah satu dari {SUPPORTED_STRATEGIES}")
    if batch_size < 1:
        raise ValueError("batch_size harus minimal 1.")
    if num_workers < 0:
        raise ValueError("num_workers tidak boleh negatif.")

    split_dir = Path(split_root) / dataset / strategy
    train_rows = read_manifest(split_dir / "train.csv")
    eval_rows = read_manifest(split_dir / "eval.csv")
    test_rows = read_manifest(split_dir / "test.csv")
    validate_splits(train_rows, eval_rows, test_rows)

    class_names, label_to_id = make_label_mapping(
        train_rows, eval_rows, test_rows
    )
    feature_root = Path(feature_root)

    rows_by_split = {
        "train": train_rows,
        "eval": eval_rows,
        "test": test_rows,
    }
    feature_lists_by_split = {
        split_name: [] for split_name in rows_by_split
    }
    labels_by_split = {}
    scaler_metadata = {}

    for feature_type in feature_types:
        loaded_features = {}
        loaded_labels = {}

        for split_name, rows in rows_by_split.items():
            features, labels = load_feature_collection(
                rows,
                feature_type,
                dataset,
                feature_mode,
                feature_root,
                label_to_id,
            )
            loaded_features[split_name] = features
            loaded_labels[split_name] = labels

        # Urutan label harus identik untuk semua jenis fitur.
        if labels_by_split:
            for split_name in rows_by_split:
                if not np.array_equal(
                    labels_by_split[split_name], loaded_labels[split_name]
                ):
                    raise RuntimeError(
                        f"Urutan label antar jenis fitur tidak konsisten "
                        f"pada subset {split_name}."
                    )
        else:
            labels_by_split = loaded_labels

        # Validasi dimensi dilakukan lintas train/eval/test.
        all_features = [
            item
            for split_name in rows_by_split
            for item in loaded_features[split_name]
        ]

        if feature_mode == "full":
            all_shapes = {x.shape for x in all_features}
            if len(all_shapes) != 1:
                raise ValueError(
                    f"Dimensi {feature_type} tidak konsisten: "
                    f"{sorted(all_shapes)}"
                )
            mean, std = fit_full_standardizer(loaded_features["train"])
        else:
            all_dims = {x.shape[1] for x in all_features}
            if len(all_dims) != 1:
                raise ValueError(
                    f"Dimensi fitur segmented {feature_type} tidak konsisten: "
                    f"{all_dims}"
                )
            mean, std = fit_segmented_standardizer(
                loaded_features["train"]
            )

        # Gunakan scaler train untuk ketiga subset.
        for split_name in rows_by_split:
            normalized = [
                apply_standardizer(x, mean, std)
                for x in loaded_features[split_name]
            ]
            feature_lists_by_split[split_name].append(normalized)

        scaler_metadata[feature_type] = {
            "mean": mean,
            "std": std,
        }

    train_loader = _build_loader(
        feature_lists_by_split["train"],
        labels_by_split["train"],
        feature_mode,
        batch_size,
        num_workers,
        shuffle=True,
    )
    eval_loader = _build_loader(
        feature_lists_by_split["eval"],
        labels_by_split["eval"],
        feature_mode,
        batch_size,
        num_workers,
        shuffle=False,
    )
    test_loader = _build_loader(
        feature_lists_by_split["test"],
        labels_by_split["test"],
        feature_mode,
        batch_size,
        num_workers,
        shuffle=False,
    )

    metadata = {
        "feature_types": feature_types,
        "feature_mode": feature_mode,
        "dataset": dataset,
        "strategy": strategy,
        "class_names": class_names,
        "label_to_id": label_to_id,
        "train_size": len(train_rows),
        "eval_size": len(eval_rows),
        "test_size": len(test_rows),
        "train_full_size": len(train_rows) + len(eval_rows),
        "scaler": scaler_metadata,
    }
    return train_loader, eval_loader, test_loader, metadata


# ---------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Smoke test universal SER DataLoader (train/eval/test)."
    )
    parser.add_argument(
        "--features", nargs="+", required=True,
        help="Contoh: MFCC atau MFCC MFMC"
    )
    parser.add_argument("--mode", choices=SUPPORTED_FEATURE_MODES, default="full")
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS, default="CREMAD")
    parser.add_argument(
        "--strategy", choices=SUPPORTED_STRATEGIES, default="random"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--split-root", type=Path, default=DEFAULT_SPLIT_ROOT)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_FEATURE_ROOT)
    args = parser.parse_args()

    train_loader, eval_loader, test_loader, metadata = create_dataloaders(
        feature_types=args.features,
        feature_mode=args.mode,
        dataset=args.dataset,
        strategy=args.strategy,
        batch_size=args.batch_size,
        split_root=args.split_root,
        feature_root=args.feature_root,
    )

    print("DataLoader berhasil dibuat.")
    print(f"Features : {metadata['feature_types']}")
    print(f"Mode     : {metadata['feature_mode']}")
    print(f"Dataset  : {metadata['dataset']}")
    print(f"Strategy : {metadata['strategy']}")
    print(f"Classes  : {metadata['class_names']}")
    print(f"Train    : {metadata['train_size']} utterances")
    print(f"Eval     : {metadata['eval_size']} utterances")
    print(f"Test     : {metadata['test_size']} utterances")
    print(
        f"Batches  : train={len(train_loader)}, "
        f"eval={len(eval_loader)}, test={len(test_loader)}"
    )

    batch = next(iter(train_loader))
    print("Train batch tensor shapes:")
    for index, tensor in enumerate(batch):
        if torch.is_tensor(tensor):
            print(f"  item_{index}: {tuple(tensor.shape)}")
        else:
            print(f"  item_{index}: {tensor}")


if __name__ == "__main__":
    main()
