from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GATEncoder(nn.Module):
    """Stacked multi-head GAT encoder that can consume graph edge weights.

    Edge weights are passed as one-dimensional edge attributes. In GATConv,
    edge attributes contribute to attention scoring; they are not used as a
    direct multiplicative message weight in the same way as GCNConv.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.3,
        negative_slope: float = 0.2,
        add_self_loops: bool = True,
        use_edge_weight: bool = True,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive.")
        if num_layers < 1 or heads < 1:
            raise ValueError("num_layers and heads must be at least 1.")
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.use_edge_weight = use_edge_weight

        layers = []
        in_dim = input_dim
        per_head_dim = hidden_dim // heads
        for layer_idx in range(num_layers):
            is_final = layer_idx == num_layers - 1
            layers.append(
                GATConv(
                    in_channels=in_dim,
                    out_channels=hidden_dim if is_final else per_head_dim,
                    heads=1 if is_final else heads,
                    concat=False if is_final else True,
                    dropout=dropout,
                    negative_slope=negative_slope,
                    add_self_loops=add_self_loops,
                    edge_dim=1 if use_edge_weight else None,
                    fill_value="mean",
                )
            )
            in_dim = hidden_dim

        self.convs = nn.ModuleList(layers)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        edge_attr = None
        if self.use_edge_weight:
            if edge_weight is None:
                raise ValueError("edge_weight is required when use_edge_weight=True.")
            if edge_weight.ndim != 1 or edge_weight.numel() != edge_index.size(1):
                raise ValueError("edge_weight must have shape [num_edges].")
            edge_attr = edge_weight.reshape(-1, 1)

        for conv in self.convs:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = conv(x, edge_index, edge_attr=edge_attr)
            x = F.elu(x)
        return x
