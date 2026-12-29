"""SortPooling for graph-level classification."""

import torch
from torch import nn
from torch_geometric.nn import SortAggregation


class SortPool(nn.Module):
    """Sort nodes within each graph, keep/pad to k, then project graph vector.

    SortAggregation sorts nodes using the final feature channel. Its output
    dimension before projection is k * in_channels.

    Args:
        in_channels: Node embedding dimension.
        k: Fixed number of nodes retained per graph.
        out_channels: Output graph embedding dimension; defaults to in_channels.
    """

    def __init__(self, in_channels: int, k: int, out_channels: int = None):
        super().__init__()
        if in_channels <= 0 or k <= 0:
            raise ValueError("in_channels and k must be positive.")
        out_channels = out_channels or in_channels
        self.in_channels = in_channels
        self.k = k
        self.output_dim = out_channels
        self.sort = SortAggregation(k=k)
        self.projection = nn.Linear(k * in_channels, out_channels)

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.size(1) != self.in_channels:
            raise ValueError(
                f"x must have shape [num_nodes, {self.in_channels}]."
            )
        sorted_nodes = self.sort(x, batch)
        sorted_nodes = sorted_nodes.reshape(sorted_nodes.size(0), self.k * self.in_channels)
        return self.projection(sorted_nodes)
