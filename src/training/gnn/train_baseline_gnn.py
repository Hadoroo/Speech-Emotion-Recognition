"""Unified utterance-level GNN training for MFCC and CNN node features.

Run from the src directory:
    # GNN with MFCC node features
    python -m training.gnn.train_gnn --feature-mode mfcc \
        --dataset CREMAD --strategy random --gnn gcn --pooling mean

    # CNN-GNN: train PaperCNN and GNN together from random initialization
    python -m training.gnn.train_gnn --feature-mode cnn \
        --dataset CREMAD --strategy random --gnn gcn --pooling mean


Feature modes:
    mfcc: MFCC segments are passed in their original tensor shape; the
          GraphConstructor flattens each segment into one node feature vector.
    cnn : MFCC segments pass through PaperCNN feature extraction and a
          trainable projection before becoming node features.

In both modes, one utterance is one graph and one MFCC segment is one node.
The graph is rebuilt for every forward pass. With --topology-source embeddings,
similarity edges are computed from the active node features. With
--topology-source mfcc, similarity topology is always computed from MFCC,
independently of node features. MFCC flattening is handled by GraphConstructor.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch_geometric.data import Batch
from tqdm import tqdm

# Support both module execution and direct script execution.
SRC_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = SRC_ROOT.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from data_loader.data_loader import (
    DEFAULT_FEATURE_ROOT,
    DEFAULT_SPLIT_ROOT,
    create_ser_dataloaders,
)
from models.gnn.constructor.graph_constructor import GraphConstructor
from models.gnn.models import FiveLayerGCN, FiveLayerGAT, FiveLayerGraphSAGE
from models.cnn.mdfe_mscff_gmlp_model import PaperCNN
from models.cnn_gnn.cnn_integration import CNNIntegration


GNN_REGISTRY = {
    "gcn": FiveLayerGCN,
    "gat": FiveLayerGAT,
    "graphsage": FiveLayerGraphSAGE,
}

POOLING_CHOICES = [
    "mean", "max", "sum", "mean_max", "mha", "gpool",
    "sagpool", "sopool", "sortpool", "diffpool",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified MFCC-GNN and PaperCNN-GNN training"
    )
    parser.add_argument("--feature-mode", choices=["mfcc", "cnn"], default="mfcc")
    parser.add_argument("--dataset", choices=["CREMAD", "RAVDESS"], default="CREMAD")
    parser.add_argument(
        "--strategy", choices=["random", "speaker_independent"], default="random"
    )
    parser.add_argument("--split-root", type=Path, default=None)
    parser.add_argument("--feature-root", type=Path, default=None)

    parser.add_argument("--gnn", choices=sorted(GNN_REGISTRY), default="gcn")
    parser.add_argument("--pooling", choices=POOLING_CHOICES, default="mean")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--classifier-hidden-dim", type=int, default=32)
    parser.add_argument("--classifier-dropout", type=float, default=0.0)

    # CNN-specific option. PaperCNN is always initialized randomly and
    # trained jointly with the GNN when feature-mode=cnn.
    parser.add_argument("--embedding-dim", type=int, default=128)

    parser.add_argument(
        "--graph-method", choices=["temporal", "similarity", "combined"],
        default="combined",
    )
    parser.add_argument(
        "--similarity-metric", choices=["cosine", "euclidean"], default="cosine"
    )
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--temporal-window", type=int, default=1)
    parser.add_argument(
        "--topology-source", choices=["embeddings", "mfcc"], default="embeddings",
        help=(
            "'embeddings' uses the active node features (MFCC or CNN embedding); "
            "'mfcc' uses MFCC to select similarity edges. Flattening is handled "
            "inside GraphConstructor."
        ),
    )

    parser.add_argument("--graph-batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--aux-link-weight", type=float, default=0.0)
    parser.add_argument("--aux-entropy-weight", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    # Output layout follows train_paper_cnn.py: checkpoints and result files
    # are stored separately and organized by dataset/strategy/experiment.
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--result-dir", type=Path, default=None)
    # Backward-compatible alias: if supplied, this overrides --result-dir.
    parser.add_argument("--output-dir", type=Path, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument(
        "--device", type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser


def _build_graph_batch(
    node_features: torch.Tensor,
    mfcc_segments: torch.Tensor,
    group_ids: torch.Tensor,
    utterance_labels: torch.Tensor,
    utterance_ids: list[str],
    speaker_ids: list[str],
    graph_constructor: GraphConstructor,
    topology_source: str,
) -> Batch:
    # Keep MFCC in its original segment shape here. GraphConstructor owns
    # flattening, so the training loop does not need to know MFCC dimensions.
    graphs = []

    for graph_id in range(int(utterance_labels.numel())):
        mask = group_ids == graph_id
        node_x = node_features[mask]
        if node_x.size(0) == 0:
            raise RuntimeError(f"Graph {graph_id} does not contain any nodes.")

        # If requested, pass raw MFCC for similarity calculation. The
        # GraphConstructor flattens it internally, just as it does node_features.
        similarity_features = (
            mfcc_segments[mask] if topology_source == "mfcc" else None
        )

        graph = graph_constructor.build(
            node_features=node_x,
            similarity_features=similarity_features,
            label=int(utterance_labels[graph_id].item()),
            utterance_id=utterance_ids[graph_id],
            speaker_id=speaker_ids[graph_id],
        )
        graphs.append(graph)

    return Batch.from_data_list(graphs)


def _forward_batch(
    batch: dict[str, Any],
    feature_mode: str,
    cnn_integration: CNNIntegration | None,
    gnn_model: torch.nn.Module,
    graph_constructor: GraphConstructor,
    device: torch.device,
    topology_source: str,
    return_aux: bool = True,
):
    mfcc = batch["mfcc"].to(device, non_blocking=True)
    group_ids = batch["group_ids"].to(device, non_blocking=True)
    labels = batch["utterance_labels"].to(device, non_blocking=True)

    if feature_mode == "mfcc":
        # Raw [total_segments, 1, n_mfcc, n_frames]; flattening happens
        # inside GraphConstructor when each utterance graph is built.
        node_features = mfcc
    else:
        if cnn_integration is None:
            raise RuntimeError("CNNIntegration belum dibuat untuk feature-mode=cnn.")
        node_features = cnn_integration(mfcc)

    graph_batch = _build_graph_batch(
        node_features=node_features,
        mfcc_segments=mfcc,
        group_ids=group_ids,
        utterance_labels=labels,
        utterance_ids=batch["utterance_ids"],
        speaker_ids=batch["speaker_ids"],
        graph_constructor=graph_constructor,
        topology_source=topology_source,
    ).to(device)

    output = gnn_model(
        graph_batch.x,
        graph_batch.edge_index,
        graph_batch.batch,
        return_aux=return_aux,
    )
    return output, labels


def run_epoch(
    loader,
    feature_mode,
    cnn_integration,
    gnn_model,
    graph_constructor,
    device,
    topology_source,
    optimizer=None,
    aux_link_weight: float = 0.0,
    aux_entropy_weight: float = 0.0,
    description: str = "train",
):
    training = optimizer is not None
    gnn_model.train(training)
    if cnn_integration is not None:
        cnn_integration.train(training)

    total_loss = 0.0
    total_examples = 0
    all_labels: list[int] = []
    all_predictions: list[int] = []

    context = torch.enable_grad() if training else torch.no_grad()
    progress = tqdm(
        loader,
        desc=f"{description} batches",
        leave=False,
        dynamic_ncols=True,
    )
    with context:
        for batch in progress:
            if training:
                optimizer.zero_grad(set_to_none=True)

            output, labels = _forward_batch(
                batch=batch,
                feature_mode=feature_mode,
                cnn_integration=cnn_integration,
                gnn_model=gnn_model,
                graph_constructor=graph_constructor,
                device=device,
                topology_source=topology_source,
                return_aux=True,
            )

            if isinstance(output, tuple):
                logits, auxiliary = output
            else:
                logits, auxiliary = output, {}

            loss = F.cross_entropy(logits, labels)
            if "link_loss" in auxiliary:
                loss = loss + aux_link_weight * auxiliary["link_loss"]
            if "entropy_loss" in auxiliary:
                loss = loss + aux_entropy_weight * auxiliary["entropy_loss"]

            if training:
                loss.backward()
                optimizer.step()

            count = int(labels.size(0))
            total_loss += float(loss.detach().item()) * count
            total_examples += count
            all_labels.extend(labels.detach().cpu().tolist())
            all_predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())

            running_accuracy = (
                sum(
                    int(pred == target)
                    for pred, target in zip(all_predictions, all_labels)
                ) / max(len(all_labels), 1)
            )
            progress.set_postfix(
                loss=f"{total_loss / max(total_examples, 1):.4f}",
                acc=f"{running_accuracy:.4f}",
            )

    return {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": accuracy_score(all_labels, all_predictions),
        "macro_f1": f1_score(
            all_labels, all_predictions, average="macro", zero_division=0
        ),
        "labels": all_labels,
        "predictions": all_predictions,
    }


def main() -> None:
    args = build_parser().parse_args()

    if args.epochs < 1 or args.patience < 1:
        raise ValueError("epochs and patience must be >= 1.")
    if args.top_k < 1 or args.graph_batch_size < 1:
        raise ValueError("top-k and graph-batch-size must be >= 1.")
    if args.embedding_dim < 1 or args.hidden_dim < 1:
        raise ValueError("embedding-dim and hidden-dim must be >= 1.")
    set_seed(args.seed)
    device = torch.device(args.device)

    loaders, metadata = create_ser_dataloaders(
        dataset=args.dataset,
        strategy=args.strategy,
        graph_batch_size=args.graph_batch_size,
        split_root=(
            args.split_root if args.split_root is not None else DEFAULT_SPLIT_ROOT
        ),
        feature_root=(
            args.feature_root if args.feature_root is not None else DEFAULT_FEATURE_ROOT
        ),
        num_workers=args.num_workers,
    )

    n_mfcc, n_frames = metadata["mfcc_shape_per_segment"]
    num_classes = len(metadata["class_names"])
    mfcc_input_dim = int(n_mfcc * n_frames)

    cnn_integration = None
    if args.feature_mode == "mfcc":
        gnn_input_dim = mfcc_input_dim
    else:
        cnn = PaperCNN(
            num_classes=num_classes,
            n_mfcc=n_mfcc,
            n_frames=n_frames,
        )
        # No pretrained weights are loaded. CNN starts from random
        # initialization and is optimized jointly with projection + GNN.
        cnn_integration = CNNIntegration(
            cnn=cnn,
            embedding_dim=args.embedding_dim,
            freeze_cnn=False,
        ).to(device)
        print("PaperCNN: random initialization; training from scratch with GNN.")
        gnn_input_dim = args.embedding_dim

    gnn_class = GNN_REGISTRY[args.gnn]
    gnn_model = gnn_class(
        input_dim=gnn_input_dim,
        num_classes=num_classes,
        hidden_dim=args.hidden_dim,
        pooling=args.pooling,
        classifier_hidden_dim=args.classifier_hidden_dim,
        use_batch_norm=False,
        dropout=0.0,
        classifier_dropout=args.classifier_dropout,
    ).to(device)

    graph_constructor = GraphConstructor(
        method=args.graph_method,
        k=args.top_k,
        similarity_metric=args.similarity_metric,
        temporal_window=args.temporal_window,
        undirected=True,
        # MFCC [N,1,n_mfcc,n_frames] is flattened here; CNN [N,D] is unchanged.
        flatten_node_features=True,
    )

    modules = [gnn_model]
    if cnn_integration is not None:
        modules.append(cnn_integration)
    trainable_parameters = [
        p for module in modules for p in module.parameters() if p.requires_grad
    ]
    optimizer = torch.optim.Adam(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    run_name = (
        f"{args.dataset}_{args.strategy}_{args.feature_mode}_"
        f"{args.gnn}_{args.pooling}"
    )
    if args.feature_mode == "cnn":
        run_name += "_from_scratch"

    # Sama pola dengan train_paper_cnn.py:
    # src/models/checkpoints/gnn/<dataset>/<strategy>/<run_name>/
    # results/gnn_training/<dataset>/<strategy>/<run_name>/
    checkpoint_dir = (
        args.checkpoint_dir
        if args.checkpoint_dir is not None
        else SRC_ROOT / "models" / "checkpoints" / "gnn"
             / args.dataset / args.strategy / run_name
    )
    if args.output_dir is not None:
        result_dir = args.output_dir
    elif args.result_dir is not None:
        result_dir = args.result_dir
    else:
        result_dir = (
            PROJECT_ROOT / "results" / "gnn_training"
            / args.dataset / args.strategy / run_name
        )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "best_model.pt"
    history: list[dict[str, float | int]] = []
    best_eval_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    print(f"Device: {device}")
    print(f"Dataset: {args.dataset} | classes: {metadata['class_names']}")
    print(f"Feature mode: {args.feature_mode}")
    print(f"GNN: 5-layer {args.gnn} | input dim: {gnn_input_dim}")
    print(f"Pooling: {args.pooling}")
    print(
        f"Graph: {args.graph_method} | metric: {args.similarity_metric} | "
        f"topology source: {args.topology_source}"
    )
    if cnn_integration is not None:
        print(
            f"CNN feature map: {cnn_integration.feature_map_shape} "
            f"({cnn_integration.feature_dim} flattened) -> "
            f"projection {args.embedding_dim} | training: from scratch"
        )

    epoch_progress = tqdm(
        range(1, args.epochs + 1),
        desc="GNN epochs",
        unit="epoch",
        dynamic_ncols=True,
    )
    for epoch in epoch_progress:
        train_metrics = run_epoch(
            loaders["graph"]["train"],
            args.feature_mode,
            cnn_integration,
            gnn_model,
            graph_constructor,
            device,
            args.topology_source,
            optimizer=optimizer,
            aux_link_weight=args.aux_link_weight,
            aux_entropy_weight=args.aux_entropy_weight,
            description="train",
        )
        eval_metrics = run_epoch(
            loaders["graph"]["eval"],
            args.feature_mode,
            cnn_integration,
            gnn_model,
            graph_constructor,
            device,
            args.topology_source,
            description="validation",
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "eval_loss": eval_metrics["loss"],
            "eval_accuracy": eval_metrics["accuracy"],
            "eval_macro_f1": eval_metrics["macro_f1"],
        })
        epoch_progress.set_postfix(
            train_loss=f"{train_metrics['loss']:.4f}",
            train_acc=f"{train_metrics['accuracy']:.4f}",
            eval_loss=f"{eval_metrics['loss']:.4f}",
            eval_f1=f"{eval_metrics['macro_f1']:.4f}",
            best_f1=f"{best_eval_f1:.4f}",
        )

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss {train_metrics['loss']:.4f} "
            f"acc {train_metrics['accuracy']:.4f} "
            f"macro-F1 {train_metrics['macro_f1']:.4f} | "
            f"eval loss {eval_metrics['loss']:.4f} "
            f"acc {eval_metrics['accuracy']:.4f} "
            f"macro-F1 {eval_metrics['macro_f1']:.4f}"
        )

        if eval_metrics["macro_f1"] > best_eval_f1:
            best_eval_f1 = eval_metrics["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            payload = {
                "epoch": epoch,
                "eval_macro_f1": best_eval_f1,
                "gnn_state_dict": gnn_model.state_dict(),
                "cnn_integration_state_dict": (
                    cnn_integration.state_dict()
                    if cnn_integration is not None else None
                ),
                "config": vars(args),
                "class_names": metadata["class_names"],
                "mfcc_shape_per_segment": metadata["mfcc_shape_per_segment"],
            }
            torch.save(payload, checkpoint_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    if not checkpoint_path.is_file():
        raise RuntimeError("Training selesai tanpa menghasilkan checkpoint.")

    saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
    gnn_model.load_state_dict(saved["gnn_state_dict"])
    if cnn_integration is not None:
        cnn_integration.load_state_dict(saved["cnn_integration_state_dict"])

    test_metrics = run_epoch(
        loaders["graph"]["test"],
        args.feature_mode,
        cnn_integration,
        gnn_model,
        graph_constructor,
        device,
        args.topology_source,
        description="test",
    )

    class_ids = list(range(num_classes))
    report = classification_report(
        test_metrics["labels"],
        test_metrics["predictions"],
        labels=class_ids,
        target_names=metadata["class_names"],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(
        test_metrics["labels"],
        test_metrics["predictions"],
        labels=class_ids,
    )

    summary = {
        "feature_mode": args.feature_mode,
        "best_epoch": best_epoch,
        "best_eval_macro_f1": best_eval_f1,
        "test_loss": test_metrics["loss"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "class_names": metadata["class_names"],
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    summary_path = result_dir / f"{run_name}_test_metrics.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False, default=str)

    np.savetxt(
        result_dir / f"{run_name}_confusion_matrix.csv",
        cm,
        delimiter=",",
        fmt="%d",
    )

    print("\n=== TEST RESULTS ===")
    print(f"Best epoch: {best_epoch}")
    print(f"Test loss: {test_metrics['loss']:.4f}")
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test macro-F1: {test_metrics['macro_f1']:.4f}")
    print(f"Checkpoint: {checkpoint_path}")
    # Training history, per-class report, and confusion matrix.
    history_path = result_dir / f"{run_name}_training_history.csv"
    import csv
    if history:
        with history_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    report_path = result_dir / f"{run_name}_classification_report.csv"
    with report_path.open("w", newline="", encoding="utf-8") as file:
        fields = ["class", "precision", "recall", "f1-score", "support"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for class_name in metadata["class_names"]:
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
            "f1-score": test_metrics["accuracy"],
            "support": len(test_metrics["labels"]),
        })

    print(f"Metrics: {summary_path}")
    print(f"History: {history_path}")
    print(f"Results directory: {result_dir}")


if __name__ == "__main__":
    main()
