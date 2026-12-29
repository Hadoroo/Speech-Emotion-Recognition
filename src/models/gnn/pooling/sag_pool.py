"""Self-Attention Graph Pooling (SAGPool)."""

import torch
from torch_geometric.nn import SAGPooling, global_mean_pool, global_max_pool


class SAGPool(torch.nn.Module):
    """SAGPooling followed by fixed-size graph readout.

    Args:
        in_channels: Node embedding dimension.
        ratio: Fraction (0, 1] or integer number of nodes retained per graph.
        GNN: Scoring GNN used internally by PyG SAGPooling (default " gcn ").
        readout: "mean" or "max".
    """

    def __init__(
        self,
        in_channels: int,
        ratio=0.5,
        GNN: str = "gcn",
        readout: str = "mean",
    ):
        super().__init__()
        if readout not in {"mean", "max"}:
            raise ValueError("readout must be 'mean' or 'max'.")
        self.pool = SAGPooling(in_channels, ratio=ratio, GNN=GNN)
        self.readout = readout
        self.output_dim = in_channels

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_attr=None,
    ) -> torch.Tensor:
        x, edge_index, edge_attr, batch, _, _ = self.pool(
            x, edge_index, edge_attr=edge_attr, batch=batch
        )
        if self.readout == "mean":
            return global_mean_pool(x, batch)
        return global_max_pool(x, batch)
