"""Multi-head attention graph readout with learnable seed queries.

This is a modular attention-pooling implementation. Check the target paper's
exact equations before describing it as a bit-for-bit reproduction.
"""

import torch
from torch import nn


class MHAPool(nn.Module):
    """Pool variable-size graphs using learnable multi-head attention queries.

    Args:
        in_channels: Node embedding dimension.
        num_heads: Number of attention heads.
        num_seeds: Number of learnable pooling queries.
        dropout: Attention dropout.
        output_mode: "mean" averages seed outputs to [num_graphs, in_channels];
                     "flatten" concatenates them to
                     [num_graphs, num_seeds * in_channels].

    Forward:
        x: [num_nodes, in_channels]
        batch: [num_nodes], graph ID for each node.
    """

    def __init__(
        self,
        in_channels: int,
        num_heads: int = 4,
        num_seeds: int = 1,
        dropout: float = 0.0,
        output_mode: str = "mean",
    ):
        super().__init__()
        if in_channels <= 0 or num_heads <= 0 or num_seeds <= 0:
            raise ValueError("in_channels, num_heads, and num_seeds must be positive.")
        if in_channels % num_heads != 0:
            raise ValueError("in_channels must be divisible by num_heads.")
        if output_mode not in {"mean", "flatten"}:
            raise ValueError("output_mode must be 'mean' or 'flatten'.")

        self.in_channels = in_channels
        self.num_seeds = num_seeds
        self.output_mode = output_mode
        self.seed_vectors = nn.Parameter(torch.empty(1, num_seeds, in_channels))
        nn.init.xavier_uniform_(self.seed_vectors)
        self.attention = nn.MultiheadAttention(
            embed_dim=in_channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(in_channels)

    @property
    def output_dim(self) -> int:
        return self.in_channels if self.output_mode == "mean" else self.num_seeds * self.in_channels

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError("x must have shape [num_nodes, in_channels].")
        if batch.ndim != 1 or batch.numel() != x.size(0):
            raise ValueError("batch must have shape [num_nodes].")
        if x.size(1) != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} node features, got {x.size(1)}.")

        if batch.numel() == 0:
            return x.new_zeros((0, self.output_dim))

        num_graphs = int(batch.max().item()) + 1
        pooled = []
        for graph_id in range(num_graphs):
            nodes = x[batch == graph_id]
            if nodes.size(0) == 0:
                pooled.append(x.new_zeros(self.output_dim))
                continue
            query = self.seed_vectors.expand(1, -1, -1)
            key_value = nodes.unsqueeze(0)
            attended, _ = self.attention(
                query=query,
                key=key_value,
                value=key_value,
                need_weights=False,
            )
            attended = self.norm(attended + query)
            if self.output_mode == "mean":
                graph_embedding = attended.mean(dim=1).squeeze(0)
            else:
                graph_embedding = attended.reshape(-1)
            pooled.append(graph_embedding)

        return torch.stack(pooled, dim=0)
