from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT_ROOT = PROJECT_ROOT / "dataset" / "splits"
DEFAULT_FEATURE_ROOT = PROJECT_ROOT / "dataset" / "features"

SUPPORTED_DATASETS = ("CREMAD", "RAVDESS")
SUPPORTED_STRATEGIES = ("random", "speaker_independent")


# ---------------------------------------------------------------------
# Manifest, labels, and split validation
# ---------------------------------------------------------------------

def read_manifest(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Manifest tidak ditemukan: {csv_path}")

    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"utterance_id", "emotion"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"Manifest harus memiliki kolom {sorted(required)}: {csv_path}"
            )

        rows = []
        for row in reader:
            utterance_id = row["utterance_id"].strip()
            emotion = row["emotion"].strip()
            if not utterance_id or not emotion:
                raise ValueError(f"utterance_id/emotion kosong: {csv_path}")
            rows.append({
                "utterance_id": utterance_id,
                "emotion": emotion,
                "speaker_id": row.get("speaker_id", "").strip(),
            })

    if not rows:
        raise ValueError(f"Manifest kosong: {csv_path}")
    ids = [row["utterance_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"utterance_id duplikat: {csv_path}")
    return rows


def validate_splits(train_rows, eval_rows, test_rows) -> None:
    split_ids = {
        "train": {r["utterance_id"] for r in train_rows},
        "eval": {r["utterance_id"] for r in eval_rows},
        "test": {r["utterance_id"] for r in test_rows},
    }
    names = list(split_ids)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            overlap = split_ids[first] & split_ids[second]
            if overlap:
                raise ValueError(
                    f"Data leakage: {len(overlap)} utterance overlap "
                    f"antara {first} dan {second}."
                )


def make_label_mapping(train_rows, eval_rows, test_rows):
    class_names = sorted({
        row["emotion"]
        for rows in (train_rows, eval_rows, test_rows)
        for row in rows
    })
    if len(class_names) < 2:
        raise ValueError(f"Jumlah kelas kurang dari dua: {class_names}")
    return class_names, {name: i for i, name in enumerate(class_names)}


# ---------------------------------------------------------------------
# Feature loading and train-only normalization
# ---------------------------------------------------------------------

def feature_file_path(
    feature_root: Path,
    dataset: str,
    utterance_id: str,
) -> Path:
    return (
        feature_root
        / "mfcc_segmented"
        / dataset.upper()
        / Path(utterance_id).with_suffix(".npz")
    )



def load_segmented_mfcc(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"File MFCC tidak ditemukan: {path}")

    with np.load(path, allow_pickle=False) as archive:
        if "mfcc" not in archive:
            raise KeyError(f"Key 'mfcc' tidak ditemukan: {path}")

        values = np.asarray(archive["mfcc"], dtype=np.float32)

    # (jumlah_segmen, n_mfcc, n_frames)
    if values.ndim != 3 or any(dim < 1 for dim in values.shape):
        raise ValueError(
            "MFCC segmented harus berbentuk "
            "(N_segments, n_mfcc, n_frames), "
            f"ditemukan {values.shape}: {path}"
        )

    if not np.isfinite(values).all():
        raise ValueError(f"MFCC mengandung NaN/Inf: {path}")

    return values


def load_split(rows, dataset, feature_root, label_to_id):
    features, labels, utterance_ids, speaker_ids = [], [], [], []
    for row in rows:
        path = feature_file_path(feature_root, dataset, row["utterance_id"])
        features.append(load_segmented_mfcc(path))
        labels.append(label_to_id[row["emotion"]])
        utterance_ids.append(row["utterance_id"])
        speaker_ids.append(row["speaker_id"])
    return (
        features,
        np.asarray(labels, dtype=np.int64),
        utterance_ids,
        speaker_ids,
    )


def fit_mfcc_standardizer(train_features):
    """
    Fit mean/std per koefisien MFCC dan frame.
    Setiap utterance diberi kontribusi sama, terlepas dari jumlah segmennya.
    Statistik hanya dihitung dari subset train.
    """
    utterance_means = np.stack([x.mean(axis=0) for x in train_features])
    utterance_second = np.stack([(x ** 2).mean(axis=0) for x in train_features])

    mean64 = utterance_means.mean(axis=0, dtype=np.float64)
    second64 = utterance_second.mean(axis=0, dtype=np.float64)
    variance = np.maximum(second64 - mean64 ** 2, 0.0)

    mean = mean64.astype(np.float32)
    std = np.sqrt(variance).astype(np.float32)
    std[std < 1e-8] = 1.0
    return mean, std


def normalize_split(features, mean, std):
    normalized = []
    for values in features:
        x = ((values - mean[None, :, :]) / std[None, :, :]).astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError("Hasil standardisasi mengandung NaN/Inf.")
        normalized.append(x)
    return normalized


# ---------------------------------------------------------------------
# Segment-level dataset: Paper CNN and CNN embedding extraction
# ---------------------------------------------------------------------

class SegmentDataset(Dataset):
    """
    Satu item = satu segmen audio.
    Cocok untuk training Paper CNN dan ekstraksi embedding per segmen.
    """

    def __init__(self, features, labels, utterance_ids, speaker_ids):
        self.x = []
        self.y = []
        self.utterance_index = []
        self.segment_index = []
        self.utterance_ids = utterance_ids
        self.speaker_ids = speaker_ids

        for utt_index, (segments, label) in enumerate(zip(features, labels)):
            for seg_index, segment in enumerate(segments):
                # CNN input: (1, n_mfcc, n_frames)
                self.x.append(segment[None, :, :])
                self.y.append(int(label))
                self.utterance_index.append(utt_index)
                self.segment_index.append(seg_index)

        if not self.x:
            raise ValueError("Tidak ada segmen untuk membentuk SegmentDataset.")

        self.x = np.stack(self.x).astype(np.float32)
        self.y = np.asarray(self.y, dtype=np.int64)
        self.utterance_index = np.asarray(self.utterance_index, dtype=np.int64)
        self.segment_index = np.asarray(self.segment_index, dtype=np.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        utt_index = int(self.utterance_index[index])
        return {
            "mfcc": torch.from_numpy(self.x[index]),
            "label": torch.tensor(self.y[index], dtype=torch.long),
            "utterance_index": torch.tensor(utt_index, dtype=torch.long),
            "segment_index": torch.tensor(
                self.segment_index[index], dtype=torch.long
            ),
            "utterance_id": self.utterance_ids[utt_index],
            "speaker_id": self.speaker_ids[utt_index],
        }


# ---------------------------------------------------------------------
# Utterance-level dataset: graph construction
# ---------------------------------------------------------------------

class UtteranceGraphDataset(Dataset):
    """Satu item = satu utterance; setiap segmen nantinya menjadi satu node."""

    def __init__(self, features, labels, utterance_ids, speaker_ids):
        self.features = features
        self.labels = labels
        self.utterance_ids = utterance_ids
        self.speaker_ids = speaker_ids

        n = len(labels)
        if not (len(features) == len(utterance_ids) == len(speaker_ids) == n):
            raise ValueError("Jumlah fitur, label, dan metadata tidak sama.")

        shapes = {tuple(x.shape[1:]) for x in features}
        if len(shapes) != 1:
            raise ValueError(
                f"Ukuran MFCC per segmen tidak seragam: {sorted(shapes)}"
            )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        # (N_segments, 1, n_mfcc, n_frames)
        mfcc = torch.from_numpy(self.features[index]).unsqueeze(1)
        return {
            "mfcc": mfcc,
            "label": int(self.labels[index]),
            "utterance_id": self.utterance_ids[index],
            "speaker_id": self.speaker_ids[index],
        }


def graph_collate(batch):
    """Flatten segmen dalam batch, sambil menyimpan pemetaan graph asal."""
    mfcc_parts = []
    segment_labels, group_ids, segment_indices = [], [], []
    utterance_labels, utterance_ids, speaker_ids, node_counts = [], [], [], []

    for graph_id, item in enumerate(batch):
        x = item["mfcc"]
        n_segments = x.shape[0]
        mfcc_parts.append(x)
        segment_labels.extend([item["label"]] * n_segments)
        group_ids.extend([graph_id] * n_segments)
        segment_indices.extend(range(n_segments))
        utterance_labels.append(item["label"])
        utterance_ids.append(item["utterance_id"])
        speaker_ids.append(item["speaker_id"])
        node_counts.append(n_segments)

    return {
        "mfcc": torch.cat(mfcc_parts, dim=0),
        "segment_labels": torch.tensor(segment_labels, dtype=torch.long),
        "group_ids": torch.tensor(group_ids, dtype=torch.long),
        "segment_indices": torch.tensor(segment_indices, dtype=torch.long),
        "utterance_labels": torch.tensor(utterance_labels, dtype=torch.long),
        "utterance_ids": utterance_ids,
        "speaker_ids": speaker_ids,
        "node_counts": torch.tensor(node_counts, dtype=torch.long),
        "num_graphs": len(batch),
    }


# ---------------------------------------------------------------------
# Main factory: both loader types share identical data and scaler
# ---------------------------------------------------------------------

def create_ser_dataloaders(
    dataset: str,
    strategy: str,
    segment_batch_size: int = 64,
    graph_batch_size: int = 16,
    split_root: Path = DEFAULT_SPLIT_ROOT,
    feature_root: Path = DEFAULT_FEATURE_ROOT,
    num_workers: int = 0,
):
    """
    Return:
      loaders["segment"]["train"|"eval"|"test"]
          Batch of segments for Paper CNN / CNN embedding.
      loaders["graph"]["train"|"eval"|"test"]
          Batch of utterances, with segment-to-graph mapping.

    Kedua mode memakai manifest, label mapping, MFCC normalization,
    dan split yang sama.
    """
    dataset = dataset.upper()
    strategy = strategy.lower()

    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"dataset harus salah satu dari {SUPPORTED_DATASETS}")
    if strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(f"strategy harus salah satu dari {SUPPORTED_STRATEGIES}")
    if segment_batch_size < 1 or graph_batch_size < 1:
        raise ValueError("Ukuran batch harus minimal 1.")
    if num_workers < 0:
        raise ValueError("num_workers tidak boleh negatif.")

    split_dir = Path(split_root) / dataset / strategy
    rows = {
        "train": read_manifest(split_dir / "train.csv"),
        "eval": read_manifest(split_dir / "eval.csv"),
        "test": read_manifest(split_dir / "test.csv"),
    }
    validate_splits(rows["train"], rows["eval"], rows["test"])

    class_names, label_to_id = make_label_mapping(
        rows["train"], rows["eval"], rows["test"]
    )

    raw = {
        name: load_split(
            split_rows, dataset, Path(feature_root), label_to_id
        )
        for name, split_rows in rows.items()
    }

    all_shapes = {
        tuple(x.shape[1:])
        for split_data in raw.values()
        for x in split_data[0]
    }
    if len(all_shapes) != 1:
        raise ValueError(
            f"Dimensi MFCC per segmen tidak konsisten: {sorted(all_shapes)}"
        )

    mean, std = fit_mfcc_standardizer(raw["train"][0])

    segment_loaders, graph_loaders = {}, {}
    segment_counts = {}

    for split_name, (features, labels, utterance_ids, speaker_ids) in raw.items():
        features = normalize_split(features, mean, std)
        segment_counts[split_name] = sum(len(x) for x in features)

        segment_dataset = SegmentDataset(
            features, labels, utterance_ids, speaker_ids
        )
        graph_dataset = UtteranceGraphDataset(
            features, labels, utterance_ids, speaker_ids
        )

        shuffle = split_name == "train"
        segment_loaders[split_name] = DataLoader(
            segment_dataset,
            batch_size=segment_batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )
        graph_loaders[split_name] = DataLoader(
            graph_dataset,
            batch_size=graph_batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=graph_collate,
            drop_last=False,
        )

    loaders = {
        "segment": segment_loaders,
        "graph": graph_loaders,
    }
    metadata = {
        "dataset": dataset,
        "strategy": strategy,
        "class_names": class_names,
        "label_to_id": label_to_id,
        "utterance_counts": {name: len(value) for name, value in rows.items()},
        "segment_counts": segment_counts,
        "mfcc_shape_per_segment": next(iter(all_shapes)),
        "scaler": {"mean": mean, "std": std},
    }
    return loaders, metadata


def main():
    parser = argparse.ArgumentParser(
        description="Smoke test unified SER DataLoader (segment and graph)."
    )
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS, default="CREMAD")
    parser.add_argument(
        "--strategy", choices=SUPPORTED_STRATEGIES, default="random"
    )
    parser.add_argument("--segment-batch-size", type=int, default=64)
    parser.add_argument("--graph-batch-size", type=int, default=16)
    parser.add_argument("--split-root", type=Path, default=DEFAULT_SPLIT_ROOT)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_FEATURE_ROOT)
    args = parser.parse_args()

    loaders, metadata = create_ser_dataloaders(
        dataset=args.dataset,
        strategy=args.strategy,
        segment_batch_size=args.segment_batch_size,
        graph_batch_size=args.graph_batch_size,
        split_root=args.split_root,
        feature_root=args.feature_root,
    )

    print("SER DataLoader berhasil dibuat.")
    print(f"Dataset : {metadata['dataset']}")
    print(f"Strategy: {metadata['strategy']}")
    print(f"Classes : {metadata['class_names']}")
    print(f"MFCC/segment: {metadata['mfcc_shape_per_segment']}")
    print(f"Utterances: {metadata['utterance_counts']}")
    print(f"Segments  : {metadata['segment_counts']}")

    segment_batch = next(iter(loaders["segment"]["train"]))
    print("\nSegment batch:")
    for key, value in segment_batch.items():
        if torch.is_tensor(value):
            print(f"  {key}: {tuple(value.shape)}")
        elif key in ("utterance_id", "speaker_id"):
            print(f"  {key}: {len(value)} values")

    graph_batch = next(iter(loaders["graph"]["train"]))
    print("\nGraph batch:")
    for key, value in graph_batch.items():
        if torch.is_tensor(value):
            print(f"  {key}: {tuple(value.shape)}")
        elif key in ("utterance_ids", "speaker_ids"):
            print(f"  {key}: {len(value)} values")
        else:
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
