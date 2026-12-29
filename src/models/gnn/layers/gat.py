from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class GATLayer(nn.Module):
    """Single GAT layer; optional scalar edge weights become edge attributes."""
    def __init__(self, in_channels, out_channels, heads=4, concat=True,
                 dropout=0.3, negative_slope=0.2, add_self_loops=True,
                 use_edge_weight=False, activation="elu"):
        super().__init__()
        if min(in_channels, out_channels, heads) < 1:
            raise ValueError("Dimensions and heads must be positive.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        if activation not in (None, "relu", "elu"):
            raise ValueError("Invalid activation.")
        self.use_edge_weight = use_edge_weight
        self.dropout, self.activation = dropout, activation
        self.conv = GATConv(
            in_channels, out_channels, heads=heads, concat=concat,
            dropout=dropout, negative_slope=negative_slope,
            add_self_loops=add_self_loops,
            edge_dim=1 if use_edge_weight else None, fill_value="mean"
        )

    def forward(self, x, edge_index, edge_weight=None):
        edge_attr = None
        if self.use_edge_weight:
            if edge_weight is None:
                raise ValueError("edge_weight is required when use_edge_weight=True.")
            if edge_weight.ndim != 1 or edge_weight.numel() != edge_index.size(1):
                raise ValueError("edge_weight must have shape [num_edges].")
            edge_attr = edge_weight.reshape(-1, 1)
        elif edge_weight is not None:
            raise ValueError("Configure use_edge_weight=True to pass edge weights.")
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv(x, edge_index, edge_attr=edge_attr)
        if self.activation == "relu":
            x = F.relu(x)
        elif self.activation == "elu":
            x = F.elu(x)
        return x

class GATEncoder(nn.Module):
    """Multi-head GAT encoder with hidden_dim output on every layer."""
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, heads=4,
                 dropout=0.3, negative_slope=0.2, add_self_loops=True,
                 use_edge_weight=False):
        super().__init__()
        if num_layers < 1 or heads < 1:
            raise ValueError("num_layers and heads must be >= 1.")
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads.")
        layers, in_dim = [], input_dim
        for idx in range(num_layers):
            final = idx == num_layers - 1
            layers.append(GATLayer(
                in_dim, hidden_dim if final else hidden_dim // heads,
                heads=1 if final else heads, concat=False if final else True,
                dropout=dropout, negative_slope=negative_slope,
                add_self_loops=add_self_loops,
                use_edge_weight=use_edge_weight, activation="elu"
            ))
            in_dim = hidden_dim
        self.layers = nn.ModuleList(layers)

    def forward(self, x, edge_index, edge_weight=None):
        for layer in self.layers:
            x = layer(x, edge_index, edge_weight)
        return x
