from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class GCNLayer(nn.Module):
    """Single GCNConv layer."""
    def __init__(self, in_channels, out_channels, normalize=True,
                 add_self_loops=True, cached=False, activation=None, dropout=0.0):
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("Channel dimensions must be positive.")
        if activation not in (None, "relu", "elu"):
            raise ValueError("activation must be None, relu, or elu.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        self.conv = GCNConv(in_channels, out_channels, normalize=normalize,
                            add_self_loops=add_self_loops, cached=cached)
        self.activation, self.dropout = activation, dropout

    def forward(self, x, edge_index, edge_weight=None):
        x = self.conv(x, edge_index, edge_weight=edge_weight)
        if self.activation == "relu":
            x = F.relu(x)
        elif self.activation == "elu":
            x = F.elu(x)
        if self.dropout:
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

class GCNEncoder(nn.Module):
    """Stacked GCN layers; preserves the former GCNEncoder interface."""
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.3,
                 activation="relu", cached=False, add_self_loops=True,
                 normalize=True, activate_last=True):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1.")
        if activation not in ("relu", "none"):
            raise ValueError("activation must be relu or none.")
        dims = [input_dim] + [hidden_dim] * num_layers
        self.layers = nn.ModuleList([
            GCNLayer(dims[i], dims[i+1], normalize, add_self_loops, cached,
                     activation if (activate_last or i < num_layers-1) else None,
                     dropout if i < num_layers-1 else 0.0)
            for i in range(num_layers)
        ])
    def forward(self, x, edge_index, edge_weight=None):
        for layer in self.layers:
            x = layer(x, edge_index, edge_weight)
        return x
