from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

SRC_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_loader.data_loader import create_dataloaders
from models.cnn_gnn import CNNGNNClassifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")
    return device


def unpack_batch(batch, device):
    if len(batch) != 5:
        raise ValueError(
            "Segmented DataLoader batch must contain MFCC, MFMC, "
            "segment_labels, group_ids, num_utterances."
        )
    mfcc, mfmc, segment_labels, group_ids, num_utterances = batch
    return (
        mfcc.to(device, non_blocking=True),
        mfmc.to(device, non_blocking=True),
        segment_labels.to(device, non_blocking=True),
        group_ids.to(device, non_blocking=True),
        int(num_utterances),
    )


def run_epoch(model, loader, criterion, device, optimizer=None, phase=None):
    training = optimizer is not None
    model.train(training)
    all_targets, all_predictions, all_probabilities = [], [], []
    total_loss = 0.0
    total_utterances = 0

    phase_name = phase or ("Training" if training else "Evaluation")
    progress = tqdm(
        loader,
        total=len(loader),
        desc=phase_name,
        leave=False,
        dynamic_ncols=True,
        unit="batch",
    )

    for batch in progress:
        mfcc, mfmc, segment_labels, group_ids, num_utterances = unpack_batch(
            batch, device
        )
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(
                mfcc=mfcc,
                mfmc=mfmc,
                group_ids=group_ids,
                num_graphs=num_utterances,
                segment_labels=segment_labels,
            )
            graph_targets = model._validate_group_labels(
                segment_labels, group_ids, num_utterances
            )
            loss = criterion(logits, graph_targets)
            if training:
                loss.backward()
                optimizer.step()

        batch_size = graph_targets.numel()
        total_loss += float(loss.detach().item()) * batch_size
        total_utterances += batch_size
        progress.set_postfix(
            loss=f"{total_loss / total_utterances:.4f}",
            utterances=total_utterances,
        )
        probabilities = torch.softmax(logits.detach(), dim=1)
        predictions = probabilities.argmax(dim=1)
        all_targets.extend(graph_targets.detach().cpu().tolist())
        all_predictions.extend(predictions.cpu().tolist())
        all_probabilities.extend(probabilities.cpu().tolist())

    if total_utterances == 0:
        raise RuntimeError("DataLoader produced no utterances.")

    metrics = {
        "loss": total_loss / total_utterances,
        "accuracy": accuracy_score(all_targets, all_predictions),
        "macro_f1": f1_score(all_targets, all_predictions, average="macro", zero_division=0),
        "weighted_f1": f1_score(all_targets, all_predictions, average="weighted", zero_division=0),
        "targets": all_targets,
        "predictions": all_predictions,
        "probabilities": all_probabilities,
    }
    return metrics


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(
        description="Train dynamic combined-graph CNN-GNN for utterance-level SER."
    )
    parser.add_argument("--dataset", choices=["CREMAD", "RAVDESS"], required=True)
    parser.add_argument(
        "--strategy", choices=["random", "speaker_independent"], required=True
    )
    parser.add_argument("--gnn-type", choices=["gcn", "gat", "gcn_gat"], required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--split-root", type=Path, default=PROJECT_ROOT / "dataset" / "splits")
    parser.add_argument(
        "--feature-root", type=Path,
        default=PROJECT_ROOT / "dataset" / "features" / "statistic"
    )
    parser.add_argument(
        "--output-root", type=Path,
        default=PROJECT_ROOT / "results" / "cnn_gnn"
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be >= 1")

    set_seed(args.seed)
    device = resolve_device(args.device)
    train_loader, eval_loader, test_loader, metadata = create_dataloaders(
        feature_types=["MFCC", "MFMC"],
        feature_mode="segmented",
        dataset=args.dataset,
        strategy=args.strategy,
        batch_size=args.batch_size,
        split_root=args.split_root,
        feature_root=args.feature_root,
        num_workers=args.num_workers,
    )

    class_names = metadata["class_names"]
    model = CNNGNNClassifier(
        num_classes=len(class_names),
        gnn_type=args.gnn_type,
        graph_k=args.k,
        graph_sigma=args.sigma,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    run_dir = (
        args.output_root / args.dataset / args.strategy / args.gnn_type
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "dataset": args.dataset,
        "strategy": args.strategy,
        "gnn_type": args.gnn_type,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "graph": {
            "method": "combined",
            "similarity_source": "current_cnn_embedding",
            "similarity_metric": "euclidean",
            "k": args.k,
            "sigma": args.sigma,
            "undirected": True,
            "temporal_edge_weight": 1.0,
            "similarity_edge_weight": 1.0,
        },
        "class_names": class_names,
        "train_size": metadata["train_size"],
        "eval_size": metadata["eval_size"],
        "test_size": metadata["test_size"],
        "device": str(device),
        "checkpoint_selection": "highest eval macro-F1; no early stopping",
    }
    save_json(run_dir / "config.json", config)

    best_macro_f1 = -1.0
    best_epoch = 0
    history_path = run_dir / "training_history.csv"
    history_fields = [
        "epoch", "train_loss", "train_accuracy", "train_macro_f1",
        "eval_loss", "eval_accuracy", "eval_macro_f1", "eval_weighted_f1",
    ]

    with history_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history_fields)
        writer.writeheader()
        epoch_progress = tqdm(
            range(1, args.epochs + 1),
            total=args.epochs,
            desc="Epochs",
            dynamic_ncols=True,
            unit="epoch",
        )
        for epoch in epoch_progress:
            train_metrics = run_epoch(
                model, train_loader, criterion, device, optimizer=optimizer,
                phase="Training"
            )
            eval_metrics = run_epoch(
                model, eval_loader, criterion, device, optimizer=None,
                phase="Evaluation"
            )
            row = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "eval_loss": eval_metrics["loss"],
                "eval_accuracy": eval_metrics["accuracy"],
                "eval_macro_f1": eval_metrics["macro_f1"],
                "eval_weighted_f1": eval_metrics["weighted_f1"],
            }
            writer.writerow(row)
            file.flush()

            improved = eval_metrics["macro_f1"] > best_macro_f1
            if improved:
                best_macro_f1 = eval_metrics["macro_f1"]
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "best_eval_macro_f1": best_macro_f1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "config": config,
                    },
                    run_dir / "best_model.pt",
                )

            epoch_progress.set_postfix(
                train_loss=f"{train_metrics['loss']:.4f}",
                eval_macro_f1=f"{eval_metrics['macro_f1']:.4f}",
                best=f"{best_macro_f1:.4f}",
            )
            tqdm.write(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"train loss={train_metrics['loss']:.4f} "
                f"acc={train_metrics['accuracy']:.4f} "
                f"macro-F1={train_metrics['macro_f1']:.4f} | "
                f"eval loss={eval_metrics['loss']:.4f} "
                f"acc={eval_metrics['accuracy']:.4f} "
                f"macro-F1={eval_metrics['macro_f1']:.4f} "
                f"{'[BEST]' if improved else ''}"
            )

    checkpoint = torch.load(
        run_dir / "best_model.pt", map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = run_epoch(
        model, test_loader, criterion, device, optimizer=None, phase="Final test"
    )

    labels = list(range(len(class_names)))
    report = classification_report(
        test_metrics["targets"],
        test_metrics["predictions"],
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    import pandas as pd
    pd.DataFrame(report).transpose().to_csv(run_dir / "test_classification_report.csv")
    pd.DataFrame(
        confusion_matrix(test_metrics["targets"], test_metrics["predictions"], labels=labels),
        index=class_names,
        columns=class_names,
    ).to_csv(run_dir / "test_confusion_matrix.csv")

    final_result = {
        "selected_epoch": best_epoch,
        "best_eval_macro_f1": best_macro_f1,
        "test_loss": test_metrics["loss"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_weighted_f1": test_metrics["weighted_f1"],
        "test_utterances": len(test_metrics["targets"]),
    }
    save_json(run_dir / "test_metrics.json", final_result)

    print("\nTraining selesai.")
    print(f"Best checkpoint : epoch {best_epoch}")
    print(f"Best eval macro-F1: {best_macro_f1:.4f}")
    print(f"Test accuracy   : {test_metrics['accuracy']:.4f}")
    print(f"Test macro-F1   : {test_metrics['macro_f1']:.4f}")
    print(f"Output          : {run_dir}")


if __name__ == "__main__":
    main()
