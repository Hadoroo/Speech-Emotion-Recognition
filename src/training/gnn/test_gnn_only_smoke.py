import sys
from pathlib import Path

import torch

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models.gnn import StatisticalGNNClassifier


def main():
    torch.manual_seed(7)
    # Two utterance graphs: 5 and 7 segment nodes, 576D concatenated stats.
    x = torch.randn(12, 576)
    group_ids = torch.tensor([0] * 5 + [1] * 7)
    labels = torch.tensor([0] * 5 + [1] * 7)
    for kind in ("gcn", "gat", "gcn_gat"):
        model = StatisticalGNNClassifier(
            input_dim=576, num_classes=6, gnn_type=kind,
            graph_method="combined", graph_k=3,
        )
        logits = model(x, group_ids, num_graphs=2, segment_labels=labels)
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1]))
        loss.backward()
        assert logits.shape == (2, 6), (kind, logits.shape)
        print(f"{kind}: forward/backward OK, logits={tuple(logits.shape)}")


if __name__ == "__main__":
    main()
