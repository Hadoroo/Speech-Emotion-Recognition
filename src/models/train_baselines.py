"""
Train CNN baselines for SER using full-utterance and segmented statistics.

Experiments:
  1) mfcc_only       : SingleBranchCNN trained on full MFCC (288D)
  2) mfmc_only       : SingleBranchCNN trained on full MFMC (288D)
  3) dual_branch     : DualBranchCNN trained on full MFCC + MFMC (288D each)
  4) dual_segmented  : DualBranchCNN trained on aligned MFCC + MFMC segments

Segmented training:
  - One Dataset item represents one utterance and contains N segments.
  - The utterance emotion label is inherited by its segments.
  - Segment losses are averaged within each utterance first.
  - The batch loss is then averaged across utterances. Thus, an utterance
    with more segments does not automatically receive greater total weight.
  - Test predictions for segmented data are aggregated per utterance by
    averaging segment logits before computing utterance-level metrics.

Expected split files:
  dataset/splits/{DATASET}/{STRATEGY}/train.csv
  dataset/splits/{DATASET}/{STRATEGY}/test.csv

Required CSV columns:
  utterance_id, emotion

Expected feature files:
  Full:
    dataset/features/statistic/full/{MFCC|MFMC}/{DATASET}/{utterance_id}.npz
    NPZ key `features`, shape (288,)
  Segmented:
    dataset/features/statistic/segmented/{MFCC|MFMC}/{DATASET}/{utterance_id}.npz
    NPZ key `features`, shape (N, 288)

Checkpoint names:
  mfcc_only.pth, mfmc_only.pth, dual_branch.pth, dual_segmented.pth
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm

from single_branch_cnn import SingleBranchCNN
from dual_branch_cnn import DualBranchCNN


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATISTIC_ROOT = PROJECT_ROOT / "dataset" / "features" / "statistic"
SPLIT_ROOT = PROJECT_ROOT / "dataset" / "splits"
CHECKPOINT_ROOT = PROJECT_ROOT / "src" / "models" / "checkpoints"
RESULT_ROOT = PROJECT_ROOT / "results" / "baseline_training"

DATASETS = ("CREMAD", "RAVDESS")
STRATEGIES = ("random", "speaker_independent")
MODEL_NAMES = ("mfcc_only", "mfmc_only", "dual_branch", "dual_segmented")
INPUT_DIM = 288


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_manifest(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Split CSV tidak ditemukan: {csv_path}")
    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV tidak memiliki header: {csv_path}")
        required = {"utterance_id", "emotion"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"Kolom {sorted(missing)} tidak ditemukan di {csv_path}. "
                f"Kolom tersedia: {reader.fieldnames}"
            )
        rows = list(reader)

    if not rows:
        raise ValueError(f"Split CSV kosong: {csv_path}")
    ids = [row["utterance_id"] for row in rows]
    if any(not value for value in ids):
        raise ValueError(f"Ada utterance_id kosong di {csv_path}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Ada utterance_id duplikat di {csv_path}")
    return rows


def validate_manifests(train_rows, test_rows, dataset: str) -> None:
    train_ids = {row["utterance_id"] for row in train_rows}
    test_ids = {row["utterance_id"] for row in test_rows}
    overlap = train_ids & test_ids
    if overlap:
        raise ValueError(
            f"Data leakage: {len(overlap)} utterance muncul di train dan test. "
            f"Contoh: {sorted(overlap)[:5]}"
        )
    for row in train_rows + test_rows:
        row_dataset = row.get("dataset", "").strip()
        if row_dataset and row_dataset.upper() != dataset:
            raise ValueError(f"Dataset pada CSV tidak cocok: {row}")


def feature_path(root: Path, mode: str, feature_type: str,
                 dataset: str, utterance_id: str) -> Path:
    relative = Path(utterance_id).with_suffix(".npz")
    return root / mode / feature_type / dataset / relative


def load_feature(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"File fitur tidak ditemukan: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if "features" not in archive:
            raise KeyError(f"Array 'features' tidak ditemukan di {path}")
        values = np.asarray(archive["features"], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"Fitur mengandung NaN/Inf: {path}")
    return values


def load_full_feature(path: Path) -> np.ndarray:
    values = load_feature(path)
    if values.shape != (INPUT_DIM,):
        raise ValueError(
            f"Fitur full harus ({INPUT_DIM},), ditemukan {values.shape}: {path}"
        )
    return values


def load_segment_feature(path: Path) -> np.ndarray:
    values = load_feature(path)
    if values.ndim != 2 or values.shape[1] != INPUT_DIM or values.shape[0] < 1:
        raise ValueError(
            f"Fitur segmented harus (N, {INPUT_DIM}) dengan N>=1, "
            f"ditemukan {values.shape}: {path}"
        )
    return values


def make_label_mapping(train_rows, test_rows):
    class_names = sorted({row["emotion"] for row in train_rows + test_rows})
    if len(class_names) < 2:
        raise ValueError(f"Jumlah kelas kurang dari dua: {class_names}")
    return class_names, {name: idx for idx, name in enumerate(class_names)}


def load_single_xy(rows, dataset, feature_type, statistic_root, label_to_id):
    features, labels = [], []
    for row in rows:
        path = feature_path(
            statistic_root, "full", feature_type, dataset, row["utterance_id"]
        )
        features.append(load_full_feature(path))
        labels.append(label_to_id[row["emotion"]])
    return np.stack(features).astype(np.float32), np.asarray(labels, dtype=np.int64)


def load_dual_full_xy(rows, dataset, statistic_root, label_to_id):
    mfcc, mfmc, labels = [], [], []
    for row in rows:
        uid = row["utterance_id"]
        mfcc.append(load_full_feature(
            feature_path(statistic_root, "full", "MFCC", dataset, uid)
        ))
        mfmc.append(load_full_feature(
            feature_path(statistic_root, "full", "MFMC", dataset, uid)
        ))
        labels.append(label_to_id[row["emotion"]])
    return (
        np.stack(mfcc).astype(np.float32),
        np.stack(mfmc).astype(np.float32),
        np.asarray(labels, dtype=np.int64),
    )


def load_dual_segmented(rows, dataset, statistic_root, label_to_id):
    mfcc_list, mfmc_list, labels = [], [], []
    for row in rows:
        uid = row["utterance_id"]
        mfcc = load_segment_feature(
            feature_path(statistic_root, "segmented", "MFCC", dataset, uid)
        )
        mfmc = load_segment_feature(
            feature_path(statistic_root, "segmented", "MFMC", dataset, uid)
        )
        if mfcc.shape[0] != mfmc.shape[0]:
            raise ValueError(
                f"Jumlah segmen MFCC/MFMC tidak sama untuk {uid}: "
                f"{mfcc.shape[0]} vs {mfmc.shape[0]}"
            )
        mfcc_list.append(mfcc)
        mfmc_list.append(mfmc)
        labels.append(label_to_id[row["emotion"]])
    return mfcc_list, mfmc_list, np.asarray(labels, dtype=np.int64)


def fit_standardizer(features: np.ndarray):
    mean = features.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = features.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-8] = 1.0
    return mean, std


def fit_segment_standardizer(segment_list):
    # Equal utterance contribution to scaler statistics, irrespective of
    # the number of segments in each utterance.
    utterance_means = np.stack([x.mean(axis=0) for x in segment_list])
    utterance_second_moments = np.stack([(x ** 2).mean(axis=0) for x in segment_list])
    mean = utterance_means.mean(axis=0).astype(np.float32)
    second = utterance_second_moments.mean(axis=0)
    variance = np.maximum(second - mean.astype(np.float64) ** 2, 0.0)
    std = np.sqrt(variance).astype(np.float32)
    std[std < 1e-8] = 1.0
    return mean, std


def standardize(features, mean, std):
    result = ((features - mean) / std).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Hasil standardisasi mengandung NaN/Inf.")
    return result


def standardize_segment_list(segment_list, mean, std):
    return [standardize(x, mean, std) for x in segment_list]


class ArrayDataset(Dataset):
    def __init__(self, *arrays):
        self.arrays = arrays
        self.length = len(arrays[0])
        if any(len(array) != self.length for array in arrays):
            raise ValueError("Panjang array dataset tidak sama.")

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        return tuple(torch.as_tensor(array[index]) for array in self.arrays)


class SegmentedUtteranceDataset(Dataset):
    """One item = one utterance with variable-length segment sequences."""
    def __init__(self, mfcc_list, mfmc_list, labels):
        self.mfcc_list = mfcc_list
        self.mfmc_list = mfmc_list
        self.labels = labels
        if not (len(mfcc_list) == len(mfmc_list) == len(labels)):
            raise ValueError("Jumlah utterance segmented tidak konsisten.")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (
            torch.from_numpy(self.mfcc_list[index]),
            torch.from_numpy(self.mfmc_list[index]),
            int(self.labels[index]),
        )


def segmented_collate(batch):
    # Flatten segment axes but retain a group index to recover utterances.
    mfcc_parts, mfmc_parts, labels, group_ids = [], [], [], []
    for group_id, (mfcc, mfmc, label) in enumerate(batch):
        if mfcc.shape != mfmc.shape:
            raise ValueError("Bentuk MFCC dan MFMC segmented tidak sama.")
        mfcc_parts.append(mfcc)
        mfmc_parts.append(mfmc)
        labels.extend([label] * len(mfcc))
        group_ids.extend([group_id] * len(mfcc))
    return (
        torch.cat(mfcc_parts, dim=0),
        torch.cat(mfmc_parts, dim=0),
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(group_ids, dtype=torch.long),
        len(batch),
    )


def make_loader(dataset, batch_size, shuffle, segmented=False):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=segmented_collate if segmented else None,
    )


def dual_segment_logits(model, mfcc, mfmc):
    """Classify each segment using the shared dual-branch model head."""
    mfcc_emb, mfmc_emb = model.extract_embeddings(mfcc, mfmc)
    fused = torch.cat((mfcc_emb, mfmc_emb), dim=1)
    x = model.dropout3(model.relu3(model.fc3(fused)))
    x = model.dropout4(model.relu4(model.fc4(x)))
    return model.fc5(x)


def aggregate_segment_logits(logits, group_ids, num_utterances):
    sums = logits.new_zeros((num_utterances, logits.shape[1]))
    counts = logits.new_zeros((num_utterances, 1))
    sums.index_add_(0, group_ids, logits)
    counts.index_add_(
        0, group_ids, torch.ones((len(group_ids), 1), device=logits.device)
    )
    return sums / counts.clamp_min(1.0)


def train_epoch_full(model, loader, optimizer, criterion, device, dual):
    model.train()
    total_loss, total_count, correct = 0.0, 0, 0

    progress = tqdm(loader, desc="batch", leave=False, dynamic_ncols=True)
    for batch in progress:
        batch = [tensor.to(device, non_blocking=True) for tensor in batch]
        optimizer.zero_grad(set_to_none=True)

        if dual:
            mfcc, mfmc, labels = batch
            logits = model(mfcc, mfmc)
        else:
            features, labels = batch
            logits = model(features)

        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        count = labels.size(0)
        total_loss += loss.item() * count
        total_count += count
        correct += (logits.argmax(dim=1) == labels).sum().item()
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / total_count, correct / total_count


def train_epoch_segmented(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, total_utterances, correct, total_segments = 0.0, 0, 0, 0

    progress = tqdm(loader, desc="batch", leave=False, dynamic_ncols=True)
    for mfcc, mfmc, segment_labels, group_ids, num_utterances in progress:
        mfcc = mfcc.to(device, non_blocking=True)
        mfmc = mfmc.to(device, non_blocking=True)
        segment_labels = segment_labels.to(device, non_blocking=True)
        group_ids = group_ids.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        segment_logits = dual_segment_logits(model, mfcc, mfmc)
        segment_losses = criterion(segment_logits, segment_labels)

        # Average segment losses within each utterance, then average utterances.
        utterance_loss_sum = segment_losses.new_zeros(num_utterances)
        segment_counts = segment_losses.new_zeros(num_utterances)
        utterance_loss_sum.index_add_(0, group_ids, segment_losses)
        segment_counts.index_add_(
            0, group_ids, torch.ones_like(segment_losses)
        )
        utterance_losses = utterance_loss_sum / segment_counts.clamp_min(1.0)
        loss = utterance_losses.mean()

        loss.backward()
        optimizer.step()

        with torch.no_grad():
            utterance_logits = aggregate_segment_logits(
                segment_logits.detach(), group_ids, num_utterances
            )
            utterance_targets = torch.stack([
                segment_labels[group_ids == idx][0]
                for idx in range(num_utterances)
            ])
            correct += (
                utterance_logits.argmax(dim=1) == utterance_targets
            ).sum().item()

        total_loss += loss.item() * num_utterances
        total_utterances += num_utterances
        total_segments += len(segment_labels)
        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            seg=total_segments,
        )

    return total_loss / total_utterances, correct / total_utterances


@torch.inference_mode()
def evaluate_full(model, loader, device, dual):
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        batch = [tensor.to(device, non_blocking=True) for tensor in batch]
        if dual:
            mfcc, mfmc, labels = batch
            logits = model(mfcc, mfmc)
        else:
            features, labels = batch
            logits = model(features)
        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().numpy().tolist())
    return np.asarray(y_true), np.asarray(y_pred)


@torch.inference_mode()
def evaluate_segmented(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    progress = tqdm(loader, desc="test", leave=False, dynamic_ncols=True)
    for mfcc, mfmc, segment_labels, group_ids, num_utterances in progress:
        mfcc = mfcc.to(device, non_blocking=True)
        mfmc = mfmc.to(device, non_blocking=True)
        group_ids = group_ids.to(device, non_blocking=True)

        segment_logits = dual_segment_logits(model, mfcc, mfmc)
        utterance_logits = aggregate_segment_logits(
            segment_logits, group_ids, num_utterances
        )
        utterance_targets = torch.stack([
            segment_labels[group_ids.cpu() == idx][0]
            for idx in range(num_utterances)
        ])
        y_true.extend(utterance_targets.numpy().tolist())
        y_pred.extend(utterance_logits.argmax(dim=1).cpu().numpy().tolist())
    return np.asarray(y_true), np.asarray(y_pred)


def save_evaluation(result_dir, model_name, y_true, y_pred, class_names, history):
    result_dir.mkdir(parents=True, exist_ok=True)
    label_ids = list(range(len(class_names)))
    report = classification_report(
        y_true, y_pred, labels=label_ids, target_names=class_names,
        output_dict=True, zero_division=0,
    )

    report_path = result_dir / f"{model_name}_classification_report.csv"
    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["class", "precision", "recall", "f1-score", "support"]
        )
        writer.writeheader()
        for class_name in class_names:
            row = report[class_name]
            writer.writerow({
                "class": class_name, "precision": row["precision"],
                "recall": row["recall"], "f1-score": row["f1-score"],
                "support": row["support"],
            })
        for name in ("accuracy", "macro avg", "weighted avg"):
            row = report[name]
            if isinstance(row, dict):
                writer.writerow({
                    "class": name, "precision": row["precision"],
                    "recall": row["recall"], "f1-score": row["f1-score"],
                    "support": row["support"],
                })
            else:
                writer.writerow({
                    "class": name, "precision": "", "recall": "",
                    "f1-score": row, "support": len(y_true),
                })

    matrix = confusion_matrix(y_true, y_pred, labels=label_ids)
    np.savetxt(
        result_dir / f"{model_name}_confusion_matrix.csv",
        matrix, delimiter=",", fmt="%d",
    )
    with (result_dir / f"{model_name}_training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=["epoch", "train_loss", "train_accuracy"]
        )
        writer.writeheader()
        writer.writerows(history)

    return accuracy_score(y_true, y_pred), report["macro avg"]["f1-score"]


def train_one(
    model_name, dataset, strategy, train_rows, test_rows,
    statistic_root, checkpoint_root, result_root, device,
    epochs, batch_size, learning_rate, weight_decay, seed,
):
    set_seed(seed)
    class_names, label_to_id = make_label_mapping(train_rows, test_rows)
    num_classes = len(class_names)

    is_segmented = model_name == "dual_segmented"
    is_dual = model_name in ("dual_branch", "dual_segmented")

    if model_name == "mfcc_only":
        feature_type = "MFCC"
        x_train, y_train = load_single_xy(
            train_rows, dataset, feature_type, statistic_root, label_to_id
        )
        x_test, y_test = load_single_xy(
            test_rows, dataset, feature_type, statistic_root, label_to_id
        )
        mean, std = fit_standardizer(x_train)
        x_train, x_test = standardize(x_train, mean, std), standardize(x_test, mean, std)
        train_loader = make_loader(
            ArrayDataset(x_train, y_train), batch_size, shuffle=True
        )
        test_loader = make_loader(
            ArrayDataset(x_test, y_test), batch_size, shuffle=False
        )
        model = SingleBranchCNN(num_classes=num_classes, input_dim=INPUT_DIM)
        scaler_payload = {"mean": mean.tolist(), "std": std.tolist(),
                          "feature_type": feature_type}

    elif model_name == "mfmc_only":
        feature_type = "MFMC"
        x_train, y_train = load_single_xy(
            train_rows, dataset, feature_type, statistic_root, label_to_id
        )
        x_test, y_test = load_single_xy(
            test_rows, dataset, feature_type, statistic_root, label_to_id
        )
        mean, std = fit_standardizer(x_train)
        x_train, x_test = standardize(x_train, mean, std), standardize(x_test, mean, std)
        train_loader = make_loader(
            ArrayDataset(x_train, y_train), batch_size, shuffle=True
        )
        test_loader = make_loader(
            ArrayDataset(x_test, y_test), batch_size, shuffle=False
        )
        model = SingleBranchCNN(num_classes=num_classes, input_dim=INPUT_DIM)
        scaler_payload = {"mean": mean.tolist(), "std": std.tolist(),
                          "feature_type": feature_type}

    elif model_name == "dual_branch":
        x1_train, x2_train, y_train = load_dual_full_xy(
            train_rows, dataset, statistic_root, label_to_id
        )
        x1_test, x2_test, y_test = load_dual_full_xy(
            test_rows, dataset, statistic_root, label_to_id
        )
        mean1, std1 = fit_standardizer(x1_train)
        mean2, std2 = fit_standardizer(x2_train)
        x1_train, x1_test = standardize(x1_train, mean1, std1), standardize(x1_test, mean1, std1)
        x2_train, x2_test = standardize(x2_train, mean2, std2), standardize(x2_test, mean2, std2)
        train_loader = make_loader(
            ArrayDataset(x1_train, x2_train, y_train), batch_size, shuffle=True
        )
        test_loader = make_loader(
            ArrayDataset(x1_test, x2_test, y_test), batch_size, shuffle=False
        )
        model = DualBranchCNN(num_classes=num_classes, input_dim=INPUT_DIM)
        scaler_payload = {
            "mfcc_mean": mean1.tolist(), "mfcc_std": std1.tolist(),
            "mfmc_mean": mean2.tolist(), "mfmc_std": std2.tolist(),
        }

    elif is_segmented:
        mfcc_train, mfmc_train, y_train = load_dual_segmented(
            train_rows, dataset, statistic_root, label_to_id
        )
        mfcc_test, mfmc_test, y_test = load_dual_segmented(
            test_rows, dataset, statistic_root, label_to_id
        )
        mean1, std1 = fit_segment_standardizer(mfcc_train)
        mean2, std2 = fit_segment_standardizer(mfmc_train)
        mfcc_train = standardize_segment_list(mfcc_train, mean1, std1)
        mfmc_train = standardize_segment_list(mfmc_train, mean2, std2)
        mfcc_test = standardize_segment_list(mfcc_test, mean1, std1)
        mfmc_test = standardize_segment_list(mfmc_test, mean2, std2)

        train_loader = make_loader(
            SegmentedUtteranceDataset(mfcc_train, mfmc_train, y_train),
            batch_size, shuffle=True, segmented=True,
        )
        test_loader = make_loader(
            SegmentedUtteranceDataset(mfcc_test, mfmc_test, y_test),
            batch_size, shuffle=False, segmented=True,
        )
        model = DualBranchCNN(num_classes=num_classes, input_dim=INPUT_DIM)
        scaler_payload = {
            "mfcc_mean": mean1.tolist(), "mfcc_std": std1.tolist(),
            "mfmc_mean": mean2.tolist(), "mfmc_std": std2.tolist(),
            "normalization_unit": "utterance_balanced_segments",
        }
    else:
        raise ValueError(f"Model tidak dikenal: {model_name}")

    model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    criterion = nn.CrossEntropyLoss(reduction="none" if is_segmented else "mean")
    history = []

    tqdm.write(
        f"\n{dataset} | {strategy} | {model_name} | "
        f"train={len(train_rows)} utterances | test={len(test_rows)} utterances"
    )

    epoch_bar = tqdm(
        range(1, epochs + 1),
        desc=f"{dataset}/{strategy}/{model_name}",
        unit="epoch",
        dynamic_ncols=True,
    )
    for epoch in epoch_bar:
        if is_segmented:
            train_loss, train_accuracy = train_epoch_segmented(
                model, train_loader, optimizer, criterion, device
            )
        else:
            train_loss, train_accuracy = train_epoch_full(
                model, train_loader, optimizer, criterion, device, is_dual
            )

        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "train_accuracy": train_accuracy,
        })
        epoch_bar.set_postfix(
            loss=f"{train_loss:.4f}", acc=f"{train_accuracy:.4f}"
        )

    if is_segmented:
        y_true, y_pred = evaluate_segmented(model, test_loader, device)
    else:
        y_true, y_pred = evaluate_full(model, test_loader, device, is_dual)

    checkpoint_dir = checkpoint_root / dataset / strategy
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{model_name}.pth"

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "scaler": scaler_payload,
        "class_names": class_names,
        "dataset": dataset,
        "strategy": strategy,
        "model_name": model_name,
        "input_dim": INPUT_DIM,
        "num_classes": num_classes,
        "epochs": epochs,
        "seed": seed,
        "optimizer": "Adam",
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "training_mode": "segmented" if is_segmented else "full",
        "segmented_label_policy": (
            "inherit_utterance_label; average_segment_loss_per_utterance"
            if is_segmented else None
        ),
        "test_prediction_policy": (
            "mean_segment_logits_per_utterance" if is_segmented else "utterance_logits"
        ),
    }
    torch.save(checkpoint, checkpoint_path)

    result_dir = result_root / dataset / strategy
    test_accuracy, macro_f1 = save_evaluation(
        result_dir, model_name, y_true, y_pred, class_names, history
    )
    tqdm.write(
        f"[SELESAI] {model_name}: test_acc={test_accuracy:.4f}, "
        f"macro_f1={macro_f1:.4f} | checkpoint={checkpoint_path}"
    )
    return checkpoint_path


def main():
    parser = argparse.ArgumentParser(
        description="Training baseline CNN SER untuk fitur full dan segmented."
    )
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--statistic-root", type=Path, default=STATISTIC_ROOT)
    parser.add_argument("--split-root", type=Path, default=SPLIT_ROOT)
    parser.add_argument("--checkpoint-root", type=Path, default=CHECKPOINT_ROOT)
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Jumlah utterance per batch; segmented batch dapat berisi lebih banyak segmen.")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs dan --batch-size harus >= 1.")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("--learning-rate harus > 0 dan --weight-decay harus >= 0.")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA diminta tetapi tidak tersedia.")

    tqdm.write(f"Device: {device}")
    tqdm.write(f"Statistic root: {args.statistic_root}")
    tqdm.write(f"Split root: {args.split_root}")

    for dataset in args.datasets:
        for strategy in args.strategies:
            split_dir = args.split_root / dataset / strategy
            train_rows = read_manifest(split_dir / "train.csv")
            test_rows = read_manifest(split_dir / "test.csv")
            validate_manifests(train_rows, test_rows, dataset)

            for model_name in args.models:
                train_one(
                    model_name, dataset, strategy, train_rows, test_rows,
                    args.statistic_root, args.checkpoint_root, args.result_root,
                    device, args.epochs, args.batch_size, args.learning_rate,
                    args.weight_decay, args.seed,
                )


if __name__ == "__main__":
    main()
