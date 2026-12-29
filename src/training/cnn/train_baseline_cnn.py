from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from tqdm import tqdm


# Skrip diasumsikan disimpan di:
# src/pipeline/a0/a0c/train_paper_cnn.py
SRC_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = SRC_ROOT.parent

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from data_loader.data_loader import create_ser_dataloaders
from src.models.cnn.mdfe_mscff_gmlp_model import PaperCNN


SUPPORTED_DATASETS = ("CREMAD", "RAVDESS")
SUPPORTED_STRATEGIES = ("random", "speaker_independent")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def unpack_batch(batch: Any, device: torch.device):
    """
    Mendukung batch dictionary dari ser_dataloader.py.
    Format utama:
      batch["mfcc"]: (B, 1, n_mfcc, n_frames)
      batch["label"]: (B,)
    """
    if isinstance(batch, dict):
        x = batch["mfcc"]
        y = batch["label"]
    elif isinstance(batch, (tuple, list)) and len(batch) >= 2:
        # Fallback bila Dataset mengembalikan (mfcc, label).
        x, y = batch[0], batch[1]
    else:
        raise TypeError(
            "Format batch tidak dikenali. Harus berupa dict dengan "
            "'mfcc' dan 'label', atau tuple (mfcc, label)."
        )

    return (
        x.to(device, dtype=torch.float32, non_blocking=True),
        y.to(device, dtype=torch.long, non_blocking=True),
    )


def make_different_label_permutation(labels: torch.Tensor) -> torch.Tensor | None:
    """
    Membuat pasangan antar-sampel dengan label berbeda untuk data mixing.
    Jika batch tidak memungkinkan pasangan berbeda-label, mixing dilewati.
    """
    batch_size = labels.size(0)
    if batch_size < 2 or torch.unique(labels).numel() < 2:
        return None

    # Beberapa percobaan untuk memperoleh permutasi tanpa pasangan
    # yang memiliki label sama pada posisi yang sama.
    for _ in range(32):
        permutation = torch.randperm(batch_size, device=labels.device)
        if torch.all(labels != labels[permutation]):
            return permutation

    # Fallback deterministik berbasis pengelompokan label.
    # Untuk setiap sampel, pilih sampel pertama yang labelnya berbeda.
    permutation = torch.empty(
        batch_size, dtype=torch.long, device=labels.device
    )
    for i in range(batch_size):
        candidates = torch.nonzero(labels != labels[i], as_tuple=False).flatten()
        if candidates.numel() == 0:
            return None
        permutation[i] = candidates[torch.randint(
            candidates.numel(), (1,), device=labels.device
        )]
    return permutation


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    mixup_alpha: float,
) -> None:
    model.train()
    progress = tqdm(
        loader, desc="train batches", leave=False, dynamic_ncols=True
    )

    for batch in progress:
        features, labels = unpack_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)

        if mixup_alpha > 0:
            permutation = make_different_label_permutation(labels)
        else:
            permutation = None

        if permutation is not None:
            mixed_features = (
                mixup_alpha * features
                + (1.0 - mixup_alpha) * features[permutation]
            )
            logits = model(mixed_features)

            # Soft-target loss ekuivalen dengan target campuran untuk
            # CrossEntropy pada dua label.
            loss = (
                mixup_alpha * criterion(logits, labels)
                + (1.0 - mixup_alpha)
                * criterion(logits, labels[permutation])
            )
        else:
            logits = model(features)
            loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()
        progress.set_postfix(loss=f"{loss.item():.4f}")


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    description: str = "eval",
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    total_correct = 0

    progress = tqdm(
        loader, desc=f"{description} batches", leave=False,
        dynamic_ncols=True
    )
    for batch in progress:
        features, labels = unpack_batch(batch, device)
        logits = model(features)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()

    if total_samples == 0:
        raise ValueError(f"DataLoader {description} kosong.")

    return total_loss / total_samples, total_correct / total_samples


@torch.inference_mode()
def predict(model: nn.Module, loader, device: torch.device):
    model.eval()
    all_labels: list[int] = []
    all_predictions: list[int] = []

    progress = tqdm(
        loader, desc="test batches", leave=False, dynamic_ncols=True
    )
    for batch in progress:
        features, labels = unpack_batch(batch, device)
        logits = model(features)
        all_labels.extend(labels.cpu().numpy().tolist())
        all_predictions.extend(logits.argmax(dim=1).cpu().numpy().tolist())

    return (
        np.asarray(all_labels, dtype=np.int64),
        np.asarray(all_predictions, dtype=np.int64),
    )


def save_history(path: Path, history: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "epoch", "learning_rate",
        "train_loss", "train_accuracy",
        "eval_loss", "eval_accuracy",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def save_classification_report(
    path: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> None:
    label_ids = list(range(len(class_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["class", "precision", "recall", "f1-score", "support"]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for class_name in class_names:
            row = report[class_name]
            writer.writerow({
                "class": class_name,
                "precision": row["precision"],
                "recall": row["recall"],
                "f1-score": row["f1-score"],
                "support": row["support"],
            })

        for average_name in ("macro avg", "weighted avg"):
            row = report[average_name]
            writer.writerow({
                "class": average_name,
                "precision": row["precision"],
                "recall": row["recall"],
                "f1-score": row["f1-score"],
                "support": row["support"],
            })

        writer.writerow({
            "class": "accuracy",
            "precision": "",
            "recall": "",
            "f1-score": accuracy_score(y_true, y_pred),
            "support": len(y_true),
        })


def save_confusion_matrix(
    path: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, matrix, delimiter=",", fmt="%d")


def train_experiment(args) -> None:
    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA diminta tetapi tidak tersedia.")

    print(f"Device: {device}")
    print("Eksperimen: Paper CNN (MFCC segment-level)")
    print(f"Dataset: {args.dataset}")
    print(f"Split strategy: {args.strategy}")
    print(f"Mixing alpha: {args.mixup_alpha}")

    loaders, metadata = create_ser_dataloaders(
        dataset=args.dataset,
        strategy=args.strategy,
        segment_batch_size=args.batch_size,
        graph_batch_size=args.graph_batch_size,
        split_root=args.split_root,
        feature_root=args.feature_root,
        num_workers=args.num_workers,
    )

    train_loader = loaders["segment"]["train"]
    eval_loader = loaders["segment"]["eval"]
    test_loader = loaders["segment"]["test"]

    class_names = metadata["class_names"]
    num_classes = len(class_names)

    # PaperCNN menerima MFCC dengan bentuk (B, 1, n_mfcc, n_frames).
    # Jika constructor model Anda memiliki argumen berbeda, sesuaikan
    # hanya bagian inisialisasi ini.
    model = PaperCNN(num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    history: list[dict] = []
    current_lr = args.learning_rate

    epoch_progress = tqdm(
        range(1, args.epochs + 1),
        desc="Paper CNN epochs",
        unit="epoch",
        dynamic_ncols=True,
    )

    for epoch in epoch_progress:
        train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            mixup_alpha=args.mixup_alpha,
        )

        # Evaluasi train dan validation tanpa data mixing.
        train_loss, train_accuracy = evaluate(
            model, train_loader, criterion, device,
            description="train-eval",
        )
        eval_loss, eval_accuracy = evaluate(
            model, eval_loader, criterion, device,
            description="validation",
        )

        history.append({
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "eval_loss": eval_loss,
            "eval_accuracy": eval_accuracy,
        })

        epoch_progress.set_postfix(
            lr=f"{current_lr:.2e}",
            train_loss=f"{train_loss:.4f}",
            train_acc=f"{train_accuracy:.4f}",
            eval_loss=f"{eval_loss:.4f}",
            eval_acc=f"{eval_accuracy:.4f}",
        )

        # Exponential decay 0.95 per epoch, dengan batas minimum 1e-6.
        next_lr = max(args.min_learning_rate, current_lr * args.lr_decay)
        for param_group in optimizer.param_groups:
            param_group["lr"] = next_lr
        current_lr = next_lr

    # Mengikuti pola eksperimen yang diberikan: tidak memilih best epoch.
    # Test hanya dijalankan sekali menggunakan bobot epoch terakhir.
    y_true, y_pred = predict(model, test_loader, device)
    test_accuracy = accuracy_score(y_true, y_pred)
    test_macro_f1 = f1_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    args.result_dir.mkdir(parents=True, exist_ok=True)
    save_history(args.result_dir / "paper_cnn_training_history.csv", history)
    save_classification_report(
        args.result_dir / "paper_cnn_classification_report.csv",
        y_true, y_pred, class_names,
    )
    save_confusion_matrix(
        args.result_dir / "paper_cnn_confusion_matrix.csv",
        y_true, y_pred, num_classes,
    )

    metrics = {
        "experiment": "paper_cnn",
        "model_name": "PaperCNN",
        "input_feature": "MFCC",
        "input_level": "segment",
        "dataset": metadata["dataset"],
        "strategy": metadata["strategy"],
        "class_names": class_names,
        "train_utterances": metadata.get("train_utterances"),
        "eval_utterances": metadata.get("eval_utterances"),
        "test_utterances": metadata.get("test_utterances"),
        "train_segments": metadata.get("train_segments"),
        "eval_segments": metadata.get("eval_segments"),
        "test_segments": metadata.get("test_segments"),
        "epochs_completed": len(history),
        "final_epoch": len(history),
        "test_accuracy": float(test_accuracy),
        "test_macro_f1": float(test_macro_f1),
        "batch_size": args.batch_size,
        "optimizer": "Adam",
        "initial_learning_rate": args.learning_rate,
        "minimum_learning_rate": args.min_learning_rate,
        "lr_decay": args.lr_decay,
        "weight_decay": args.weight_decay,
        "mixup_alpha": args.mixup_alpha,
        "seed": args.seed,
        "device": str(device),
    }
    with (args.result_dir / "paper_cnn_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    checkpoint = {
        "experiment": "paper_cnn",
        "model_name": "PaperCNN",
        "model_state_dict": model.state_dict(),
        "num_classes": num_classes,
        "class_names": class_names,
        "dataset": metadata["dataset"],
        "strategy": metadata["strategy"],
        "epochs_completed": len(history),
        "final_epoch": len(history),
        "batch_size": args.batch_size,
        "optimizer": "Adam",
        "initial_learning_rate": args.learning_rate,
        "minimum_learning_rate": args.min_learning_rate,
        "lr_decay": args.lr_decay,
        "weight_decay": args.weight_decay,
        "mixup_alpha": args.mixup_alpha,
        "seed": args.seed,
        "feature_shape": metadata.get("feature_shape"),
        "scaler": metadata.get("scaler"),
    }

    args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.checkpoint_path)

    print("\nPaper CNN selesai.")
    print(f"Epochs completed: {len(history)}")
    print(f"Test accuracy  : {test_accuracy:.4f}")
    print(f"Test macro-F1  : {test_macro_f1:.4f}")
    print(f"Checkpoint     : {args.checkpoint_path}")
    print(f"Results        : {args.result_dir}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Training Paper CNN menggunakan MFCC per segmen."
    )
    parser.add_argument(
        "--dataset", choices=SUPPORTED_DATASETS, default="CREMAD"
    )
    parser.add_argument(
        "--strategy", choices=SUPPORTED_STRATEGIES, default="random"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--graph-batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--lr-decay", type=float, default=0.95)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument(
        "--mixup-alpha",
        type=float,
        default=0.5,
        help="Bobot mixing tetap; gunakan 0 untuk menonaktifkan mixing.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--split-root",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "splits",
    )
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "features",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=(
            SRC_ROOT / "models" / "checkpoints" / "paper_cnn"
            / "CREMAD" / "random" / "paper_cnn.pth"
        ),
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=(
            PROJECT_ROOT / "results" / "paper_cnn_training"
            / "CREMAD" / "random"
        ),
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.graph_batch_size < 1:
        parser.error("--epochs, --batch-size, dan --graph-batch-size harus >= 1.")
    if args.learning_rate <= 0 or args.min_learning_rate <= 0:
        parser.error("Learning rate harus > 0.")
    if args.min_learning_rate > args.learning_rate:
        parser.error("--min-learning-rate tidak boleh melebihi --learning-rate.")
    if not 0 < args.lr_decay <= 1:
        parser.error("--lr-decay harus berada pada rentang (0, 1].")
    if args.weight_decay < 0:
        parser.error("--weight-decay tidak boleh negatif.")
    if not 0 <= args.mixup_alpha <= 1:
        parser.error("--mixup-alpha harus berada pada rentang [0, 1].")

    default_checkpoint = (
        SRC_ROOT / "models" / "checkpoints" / "paper_cnn"
        / "CREMAD" / "random" / "paper_cnn.pth"
    )
    if args.checkpoint_path == default_checkpoint:
        args.checkpoint_path = (
            SRC_ROOT / "models" / "checkpoints" / "paper_cnn"
            / args.dataset / args.strategy / "paper_cnn.pth"
        )

    default_result = (
        PROJECT_ROOT / "results" / "paper_cnn_training"
        / "CREMAD" / "random"
    )
    if args.result_dir == default_result:
        args.result_dir = (
            PROJECT_ROOT / "results" / "paper_cnn_training"
            / args.dataset / args.strategy
        )

    return args


if __name__ == "__main__":
    train_experiment(parse_args())
