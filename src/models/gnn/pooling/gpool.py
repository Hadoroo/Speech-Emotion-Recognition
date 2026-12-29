"""Learned projection top-k graph pooling (gPool-style)."""

import torch
from torch import nn
from torch_geometric.nn import TopKPooling, global_mean_pool, global_max_pool


class GPool(nn.Module):
    """Select high-scoring nodes using a learned projection, then read them out.

    The selected subgraph is pooled to a fixed-size graph vector with mean or
    max readout. This makes the module convenient for graph classification.

    Args:
        in_channels: Node embedding dimension.
        ratio: Fraction (0, 1] or integer number of nodes retained per graph.
        readout: "mean" or "max".
    """

    def __init__(self, in_channels: int, ratio=0.5, readout: str = "mean"):
        super().__init__()
        if readout not in {"mean", "max"}:
            raise ValueError("readout must be 'mean' or 'max'.")
        self.pool = TopKPooling(in_channels, ratio=ratio)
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
