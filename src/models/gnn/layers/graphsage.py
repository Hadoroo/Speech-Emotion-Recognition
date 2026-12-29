from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class GraphSAGELayer(nn.Module):
    """Single GraphSAGE layer (mean aggregation by default)."""
    def __init__(self, in_channels, out_channels, aggr="mean",
                 normalize=False, root_weight=True, bias=True,
                 activation=None, dropout=0.0):
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("Channel dimensions must be positive.")
        if activation not in (None, "relu", "elu"):
            raise ValueError("Invalid activation.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        self.conv = SAGEConv(in_channels, out_channels, aggr=aggr,
                             normalize=normalize, root_weight=root_weight, bias=bias)
        self.activation, self.dropout = activation, dropout

    def forward(self, x, edge_index, edge_weight=None):
        if edge_weight is not None:
            raise ValueError("Standard SAGEConv does not support edge_weight.")
        x = self.conv(x, edge_index)
        if self.activation == "relu":
            x = F.relu(x)
        elif self.activation == "elu":
            x = F.elu(x)
        if self.dropout:
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

class GraphSAGEEncoder(nn.Module):
    """Stacked GraphSAGE; compatible in spirit with the previous encoder."""
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.3,
                 aggr="mean", activate_last=True):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1.")
        dims = [input_dim] + [hidden_dim] * num_layers
        self.layers = nn.ModuleList([
            GraphSAGELayer(dims[i], dims[i+1], aggr=aggr,
                           activation="relu" if (activate_last or i < num_layers-1) else None,
                           dropout=dropout if i < num_layers-1 else 0.0)
            for i in range(num_layers)
        ])
    def forward(self, x, edge_index, edge_weight=None):
        for layer in self.layers:
            x = layer(x, edge_index, edge_weight)
        return x
