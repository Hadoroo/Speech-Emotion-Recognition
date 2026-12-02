from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

SRC_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_loader import create_dataloaders, read_manifest
from models.cnn_gnn import CNNGNNClassifier


def main():
    parser = argparse.ArgumentParser(
        description="Export final CNN-embedding combined graphs for train/eval/test."
    )
    parser.add_argument("--dataset", choices=["CREMAD", "RAVDESS"], required=True)
    parser.add_argument("--strategy", choices=["random", "speaker_independent"], required=True)
    parser.add_argument("--gnn-type", choices=["gcn", "gat", "gcn_gat"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--split-root", type=Path, default=PROJECT_ROOT / "dataset" / "splits")
    parser.add_argument(
        "--feature-root", type=Path,
        default=PROJECT_ROOT / "dataset" / "features" / "statistic"
    )
    parser.add_argument(
        "--output-root", type=Path,
        default=PROJECT_ROOT / "dataset" / "features" / "graph" / "cnn_gnn"
    )
    args = parser.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    loaders = create_dataloaders(
        feature_types=["MFCC", "MFMC"],
        feature_mode="segmented",
        dataset=args.dataset,
        strategy=args.strategy,
        batch_size=1,
        split_root=args.split_root,
        feature_root=args.feature_root,
        num_workers=0,
    )
    train_loader, eval_loader, test_loader, metadata = loaders
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})

    model = CNNGNNClassifier(
        num_classes=len(metadata["class_names"]),
        gnn_type=args.gnn_type,
        graph_k=args.k,
        graph_sigma=args.sigma,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    split_dir = args.split_root / args.dataset / args.strategy
    out_dir = args.output_root / args.dataset / args.strategy / args.gnn_type
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, loader in [
        ("train", train_loader), ("eval", eval_loader), ("test", test_loader)
    ]:
        rows = read_manifest(split_dir / f"{split_name}.csv")
        dataset_obj = loader.dataset
        if len(rows) != len(dataset_obj):
            raise RuntimeError(f"Manifest and {split_name} dataset sizes do not match.")

        saved_graphs = []
        with torch.no_grad():
            for index, row in enumerate(rows):
                mfcc = torch.from_numpy(dataset_obj.feature_lists[0][index]).to(device)
                mfmc = torch.from_numpy(dataset_obj.feature_lists[1][index]).to(device)
                node_embeddings = model.cnn(mfcc, mfmc, classify=False)
                graph = model.graph_constructor.build(
                    node_features=node_embeddings,
                    similarity_features=node_embeddings,
                    label=int(dataset_obj.labels[index]),
                    utterance_id=row["utterance_id"],
                )
                saved_graphs.append({
                    "x": graph.x.cpu(),
                    "edge_index": graph.edge_index.cpu(),
                    "edge_weight": graph.edge_weight.cpu(),
                    "y": graph.y.cpu(),
                    "utterance_id": row["utterance_id"],
                    "num_nodes": int(graph.num_nodes),
                })

        torch.save(saved_graphs, out_dir / f"{split_name}_graphs.pt")
        print(f"Saved {len(saved_graphs)} {split_name} graphs.")

    graph_config = {
        "method": "combined",
        "topology_similarity_source": "final_trained_cnn_embedding",
        "similarity_metric": "euclidean",
        "k": args.k,
        "sigma": args.sigma,
        "undirected": True,
        "temporal_edge_weight": 1.0,
        "similarity_edge_weight": 1.0,
        "checkpoint": str(args.checkpoint),
        "selected_epoch": checkpoint.get("epoch"),
        "training_config": config,
    }
    with (out_dir / "graph_config.json").open("w", encoding="utf-8") as file:
        json.dump(graph_config, file, indent=2, ensure_ascii=False)
    print(f"Graph export complete: {out_dir}")


if __name__ == "__main__":
    main()
