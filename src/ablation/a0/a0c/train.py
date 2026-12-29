from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
from pathlib import Path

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


# train.py berada di src/pipeline/a0/a0c/train.py.
SRC_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = SRC_ROOT.parent

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from data_loader.data_loader import create_dataloaders
from src.models.dual_branch_cnn_paper import DualBranchCNN


SUPPORTED_DATASETS = ("CREMAD", "RAVDESS")
SUPPORTED_STRATEGIES = ("random", "speaker_independent")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Satu epoch optimisasi; validation/test tidak digunakan di fungsi ini."""
    model.train()
    progress = tqdm(loader, desc="train batches", leave=False, dynamic_ncols=True)

    for batch in progress:
        *features, labels = batch
        features = [item.to(device, non_blocking=True) for item in features]
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(*features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        progress.set_postfix(loss=f"{loss.item():.4f}")


@torch.inference_mode()
def evaluate(model, loader, criterion, device, description="eval"):
    """
    Evaluasi loss dan accuracy dalam eval mode.
    Train metrics juga dihitung dengan fungsi ini setelah epoch agar
    perbandingan train/eval menggunakan mode model yang sama.
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0
    total_correct = 0

    progress = tqdm(loader, desc=f"{description} batches", leave=False,
                    dynamic_ncols=True)
    for batch in progress:
        *features, labels = batch
        features = [item.to(device, non_blocking=True) for item in features]
        labels = labels.to(device, non_blocking=True)

        logits = model(*features)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()

    if total_samples == 0:
        raise ValueError(f"DataLoader {description} kosong.")

    return total_loss / total_samples, total_correct / total_samples


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    all_labels = []
    all_predictions = []

    progress = tqdm(loader, desc="test batches", leave=False, dynamic_ncols=True)
    for batch in progress:
        *features, labels = batch
        features = [item.to(device, non_blocking=True) for item in features]
        logits = model(*features)

        all_labels.extend(labels.cpu().numpy().tolist())
        all_predictions.extend(logits.argmax(dim=1).cpu().numpy().tolist())

    return (
        np.asarray(all_labels, dtype=np.int64),
        np.asarray(all_predictions, dtype=np.int64),
    )


def save_history(path: Path, history: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "epoch",
        "train_loss",
        "train_accuracy",
        "eval_loss",
        "eval_accuracy",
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
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["class", "precision", "recall", "f1-score", "support"],
        )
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
    print("Eksperimen: a0c - Dual-branch (MFCC + MFMC)")
    print(f"Dataset: {args.dataset}")
    print(f"Split strategy: {args.strategy}")

    train_loader, eval_loader, test_loader, metadata = create_dataloaders(
        feature_types=["MFCC", "MFMC"],
        feature_mode="full",
        dataset=args.dataset,
        strategy=args.strategy,
        batch_size=args.batch_size,
        split_root=args.split_root,
        feature_root=args.feature_root,
        num_workers=args.num_workers,
    )

    class_names = metadata["class_names"]
    num_classes = len(class_names)

    model = DualBranchCNN(
        num_classes=num_classes,
        input_dim=metadata["scaler"]["MFCC"]["mean"].shape[0],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    history = []

    epoch_progress = tqdm(
        range(1, args.epochs + 1),
        desc="a0c epochs",
        unit="epoch",
        dynamic_ncols=True,
    )

    for epoch in epoch_progress:
        train_one_epoch(model, train_loader, criterion, optimizer, device)

        # Metrik train dan eval dicatat setiap epoch. Eval tidak digunakan
        # untuk menghentikan training atau memilih checkpoint.
        train_loss, train_accuracy = evaluate(
            model, train_loader, criterion, device, description="train-eval"
        )
        eval_loss, eval_accuracy = evaluate(
            model, eval_loader, criterion, device, description="validation"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "eval_loss": eval_loss,
            "eval_accuracy": eval_accuracy,
        })

        epoch_progress.set_postfix(
            train_loss=f"{train_loss:.4f}",
            train_acc=f"{train_accuracy:.4f}",
            eval_loss=f"{eval_loss:.4f}",
            eval_acc=f"{eval_accuracy:.4f}",
        )

    # Tidak ada pemilihan best epoch: model pada epoch terakhir yang diuji.

    # Test hanya dievaluasi sekali setelah pemilihan checkpoint selesai.
    y_true, y_pred = predict(model, test_loader, device)
    test_accuracy = accuracy_score(y_true, y_pred)
    test_macro_f1 = f1_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    args.result_dir.mkdir(parents=True, exist_ok=True)
    save_history(args.result_dir / "a0c_training_history.csv", history)
    save_classification_report(
        args.result_dir / "a0c_classification_report.csv",
        y_true,
        y_pred,
        class_names,
    )
    save_confusion_matrix(
        args.result_dir / "a0c_confusion_matrix.csv",
        y_true,
        y_pred,
        num_classes,
    )

    metrics = {
        "experiment": "a0c",
        "feature_types": ["MFCC", "MFMC"],
        "feature_mode": "full",
        "dataset": metadata["dataset"],
        "strategy": metadata["strategy"],
        "class_names": class_names,
        "train_size": metadata["train_size"],
        "eval_size": metadata["eval_size"],
        "test_size": metadata["test_size"],
        "epochs_completed": len(history),
        "final_epoch": len(history),
        "test_accuracy": float(test_accuracy),
        "test_macro_f1": float(test_macro_f1),
        "batch_size": args.batch_size,
        "optimizer": "Adam",
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "device": str(device),
    }
    with (args.result_dir / "a0c_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    checkpoint = {
        "experiment": "a0c",
        "model_name": "DualBranchCNN",
        "model_state_dict": model.state_dict(),
        "input_dim": int(metadata["scaler"]["MFCC"]["mean"].shape[0]),
        "num_classes": num_classes,
        "class_names": class_names,
        "feature_types": ["MFCC", "MFMC"],
        "feature_mode": "full",
        "scaler": {
            "MFCC": {
                "mean": metadata["scaler"]["MFCC"]["mean"].tolist(),
                "std": metadata["scaler"]["MFCC"]["std"].tolist(),
            },
            "MFMC": {
                "mean": metadata["scaler"]["MFMC"]["mean"].tolist(),
                "std": metadata["scaler"]["MFMC"]["std"].tolist(),
            },
        },
        "dataset": metadata["dataset"],
        "strategy": metadata["strategy"],
        "epochs_completed": len(history),
        "final_epoch": len(history),
        "batch_size": args.batch_size,
        "optimizer": "Adam",
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
    }

    args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.checkpoint_path)

    print("\\na0c selesai.")
    print(f"Epochs completed: {len(history)}")
    print(f"Test accuracy  : {test_accuracy:.4f}")
    print(f"Test macro-F1  : {test_macro_f1:.4f}")
    print(f"Checkpoint     : {args.checkpoint_path}")
    print(f"Results        : {args.result_dir}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Training A0C dual-branch CNN dengan train/eval/test split."
    )
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS, default="CREMAD")
    parser.add_argument(
        "--strategy", choices=SUPPORTED_STRATEGIES, default="random"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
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
        default=PROJECT_ROOT / "dataset" / "features" / "statistic",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=SRC_ROOT / "models" / "checkpoints" / "a0c" /
                "CREMAD" / "random" / "a0c_dual_branch.pth",
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "baseline_training" /
                "a0c" / "CREMAD" / "random",
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs dan --batch-size harus >= 1.")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("--learning-rate harus > 0 dan --weight-decay harus >= 0.")

    default_checkpoint = (
        SRC_ROOT / "models" / "checkpoints" / "a0c" /
        "CREMAD" / "random" / "a0c_dual_branch.pth"
    )
    if args.checkpoint_path == default_checkpoint:
        args.checkpoint_path = (
            SRC_ROOT / "models" / "checkpoints" / "a0c" /
            args.dataset / args.strategy / "a0c_dual_branch.pth"
        )

    default_result = (
        PROJECT_ROOT / "results" / "baseline_training" /
        "a0c" / "CREMAD" / "random"
    )
    if args.result_dir == default_result:
        args.result_dir = (
            PROJECT_ROOT / "results" / "baseline_training" /
            "a0c" / args.dataset / args.strategy
        )

    return args


if __name__ == "__main__":
    train_experiment(parse_args())
