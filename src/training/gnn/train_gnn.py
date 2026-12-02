from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm.auto import tqdm
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

SRC_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# User's project layout: src/data_loader/data_loader.py
try:
    from data_loader.data_loader import create_dataloaders
except ImportError:
    # Compatibility with projects that expose src/data_loader.py directly.
    from data_loader import create_dataloaders

from models.gnn import StatisticalGNNClassifier


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return device


def unpack_batch(batch, device, num_features: int):
    # segmented_collate returns (*feature_tensors, segment_labels, group_ids, n_utterances)
    expected = num_features + 3
    if len(batch) != expected:
        raise ValueError(f"Expected {expected} batch elements, got {len(batch)}")
    feature_tensors = [batch[i].to(device, non_blocking=True)
                       for i in range(num_features)]
    segment_labels = batch[num_features].to(device, non_blocking=True)
    group_ids = batch[num_features + 1].to(device, non_blocking=True)
    num_utterances = int(batch[num_features + 2])
    # Direct statistical fusion: concatenate MFCC and MFMC dimensions per node.
    node_features = torch.cat(feature_tensors, dim=1) if len(feature_tensors) > 1 else feature_tensors[0]
    return node_features, segment_labels, group_ids, num_utterances


def run_epoch(model, loader, criterion, device, num_features,
              optimizer=None, phase="Evaluation"):
    training = optimizer is not None
    model.train(training)
    all_targets, all_predictions = [], []
    total_loss, total_graphs = 0.0, 0
    progress = tqdm(loader, total=len(loader), desc=phase, leave=False,
                    dynamic_ncols=True, unit="batch")

    for batch in progress:
        x, segment_labels, group_ids, n_graphs = unpack_batch(
            batch, device, num_features
        )
        graph_targets = model.graph_labels_from_segments(
            segment_labels, group_ids, n_graphs
        )
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(x, group_ids, n_graphs, segment_labels=None)
            loss = criterion(logits, graph_targets)
            if training:
                loss.backward()
                optimizer.step()

        n = graph_targets.numel()
        total_loss += float(loss.detach().item()) * n
        total_graphs += n
        preds = logits.detach().argmax(dim=1)
        all_targets.extend(graph_targets.detach().cpu().tolist())
        all_predictions.extend(preds.cpu().tolist())
        progress.set_postfix(loss=f"{total_loss / total_graphs:.4f}",
                             utterances=total_graphs)

    if not total_graphs:
        raise RuntimeError("DataLoader produced no utterances")
    return {
        "loss": total_loss / total_graphs,
        "accuracy": accuracy_score(all_targets, all_predictions),
        "macro_f1": f1_score(all_targets, all_predictions,
                              average="macro", zero_division=0),
        "weighted_f1": f1_score(all_targets, all_predictions,
                                average="weighted", zero_division=0),
        "targets": all_targets,
        "predictions": all_predictions,
    }


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(
        description="Train graph-only SER model from statistical segment features (no CNN)."
    )
    parser.add_argument("--dataset", choices=["CREMAD", "RAVDESS"], required=True)
    parser.add_argument("--strategy", choices=["random", "speaker_independent"], required=True)
    parser.add_argument("--gnn-type", choices=["gcn", "gat", "gcn_gat"], required=True)
    parser.add_argument("--features", nargs="+", choices=["MFCC", "MFMC"],
                        default=["MFCC", "MFMC"],
                        help="Feature types concatenated per node; default MFCC MFMC")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--graph-method", choices=["combined", "temporal", "similarity"], default="combined")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--split-root", type=Path, default=PROJECT_ROOT / "dataset" / "splits")
    parser.add_argument("--feature-root", type=Path, default=PROJECT_ROOT / "dataset" / "features" / "statistic")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "results" / "gnn_only")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--gnn-layers", type=int, default=2)
    parser.add_argument("--gat-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.3)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be >= 1")
    if len(set(args.features)) != len(args.features):
        parser.error("--features must not contain duplicates")

    set_seed(args.seed)
    device = resolve_device(args.device)
    train_loader, eval_loader, test_loader, metadata = create_dataloaders(
        feature_types=args.features,
        feature_mode="segmented",
        dataset=args.dataset,
        strategy=args.strategy,
        batch_size=args.batch_size,
        split_root=args.split_root,
        feature_root=args.feature_root,
        num_workers=args.num_workers,
    )

    # Each selected statistical feature type contributes 288 dimensions/node.
    input_dim = 288 * len(args.features)
    class_names = metadata["class_names"]
    model = StatisticalGNNClassifier(
        input_dim=input_dim,
        num_classes=len(class_names),
        gnn_type=args.gnn_type,
        hidden_dim=args.hidden_dim,
        num_layers=args.gnn_layers,
        gat_heads=args.gat_heads,
        dropout=args.dropout,
        graph_method=args.graph_method,
        graph_k=args.k,
        graph_sigma=args.sigma,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)

    feature_tag = "_".join(x.lower() for x in args.features)
    run_dir = args.output_root / args.dataset / args.strategy / f"{args.gnn_type}_{feature_tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model": "statistical_features_to_graph_to_gnn",
        "cnn_used": False,
        "dataset": args.dataset,
        "strategy": args.strategy,
        "gnn_type": args.gnn_type,
        "feature_types": args.features,
        "feature_fusion": "concatenation_per_segment_node",
        "feature_mode": "segmented",
        "node_input_dim": input_dim,
        "graph_method": args.graph_method,
        "similarity_source": "standardized_statistical_node_features",
        "similarity_metric": "euclidean",
        "k": args.k,
        "sigma": args.sigma,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "hidden_dim": args.hidden_dim,
        "gnn_layers": args.gnn_layers,
        "gat_heads": args.gat_heads,
        "dropout": args.dropout,
        "class_names": class_names,
        "train_size": metadata["train_size"],
        "eval_size": metadata["eval_size"],
        "test_size": metadata["test_size"],
        "device": str(device),
        "checkpoint_selection": "highest eval macro-F1; no early stopping",
    }
    save_json(run_dir / "config.json", config)

    history_fields = ["epoch", "train_loss", "train_accuracy", "train_macro_f1",
                      "eval_loss", "eval_accuracy", "eval_macro_f1", "eval_weighted_f1"]
    best_f1, best_epoch = -1.0, 0
    history_path = run_dir / "training_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history_fields)
        writer.writeheader()
        epoch_bar = tqdm(range(1, args.epochs + 1), desc="Epochs",
                         dynamic_ncols=True, unit="epoch")
        for epoch in epoch_bar:
            train = run_epoch(model, train_loader, criterion, device,
                              len(args.features), optimizer, "Training")
            ev = run_epoch(model, eval_loader, criterion, device,
                           len(args.features), None, "Evaluation")
            row = {
                "epoch": epoch,
                "train_loss": train["loss"], "train_accuracy": train["accuracy"],
                "train_macro_f1": train["macro_f1"],
                "eval_loss": ev["loss"], "eval_accuracy": ev["accuracy"],
                "eval_macro_f1": ev["macro_f1"], "eval_weighted_f1": ev["weighted_f1"],
            }
            writer.writerow(row)
            f.flush()
            improved = ev["macro_f1"] > best_f1
            if improved:
                best_f1, best_epoch = ev["macro_f1"], epoch
                torch.save({"epoch": epoch, "best_eval_macro_f1": best_f1,
                            "model_state_dict": model.state_dict(), "config": config},
                           run_dir / "best_model.pt")
            epoch_bar.set_postfix(train_loss=f"{train['loss']:.4f}",
                                  eval_f1=f"{ev['macro_f1']:.4f}", best=f"{best_f1:.4f}")
            tqdm.write(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"train loss={train['loss']:.4f} acc={train['accuracy']:.4f} macro-F1={train['macro_f1']:.4f} | "
                f"eval loss={ev['loss']:.4f} acc={ev['accuracy']:.4f} macro-F1={ev['macro_f1']:.4f} "
                f"{'[BEST]' if improved else ''}"
            )

    checkpoint = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test = run_epoch(model, test_loader, criterion, device,
                     len(args.features), None, "Final test")
    report = classification_report(test["targets"], test["predictions"],
                                   labels=list(range(len(class_names))),
                                   target_names=class_names, output_dict=True,
                                   zero_division=0)
    pd.DataFrame(report).transpose().to_csv(run_dir / "test_classification_report.csv")
    cm = confusion_matrix(test["targets"], test["predictions"],
                          labels=list(range(len(class_names))))
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        run_dir / "test_confusion_matrix.csv"
    )
    metrics = {
        "selected_epoch": best_epoch,
        "best_eval_macro_f1": best_f1,
        "test_loss": test["loss"],
        "test_accuracy": test["accuracy"],
        "test_macro_f1": test["macro_f1"],
        "test_weighted_f1": test["weighted_f1"],
        "test_utterances": len(test["targets"]),
    }
    save_json(run_dir / "test_metrics.json", metrics)
    print("\nTraining selesai.")
    print(f"Best checkpoint : epoch {best_epoch}")
    print(f"Best eval macro-F1: {best_f1:.4f}")
    print(f"Test accuracy   : {test['accuracy']:.4f}")
    print(f"Test macro-F1   : {test['macro_f1']:.4f}")
    print(f"Output          : {run_dir}")


if __name__ == "__main__":
    main()
