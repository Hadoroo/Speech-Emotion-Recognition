from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GCNEncoder(nn.Module):
    """Stacked Standard GCN layers.

    Args:
        input_dim: Dimension of input node features.
        hidden_dim: Output dimension of each GCN layer.
        num_layers: Number of GCNConv layers.
        dropout: Dropout probability applied between/after layers.
        activation: "relu" or "none". ReLU is the activation described
            after GCN convolution in the 2025 reference paper.
        cached: Whether GCNConv should cache normalized adjacency.
            Keep False for batches containing different graphs.
        add_self_loops: Add self-loops in GCNConv.
        normalize: Apply symmetric GCN normalization in GCNConv.

    Input:
        x: [num_nodes, input_dim]
        edge_index: [2, num_edges]
        edge_weight: optional [num_edges]

    Output:
        node_embeddings: [num_nodes, hidden_dim]
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        activation: str = "relu",
        cached: bool = False,
        add_self_loops: bool = True,
        normalize: bool = True,
    ):
        super().__init__()

        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive.")
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if activation not in {"relu", "none"}:
            raise ValueError("activation must be 'relu' or 'none'.")

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.activation = activation

        dims = [input_dim] + [hidden_dim] * num_layers
        self.convs = nn.ModuleList([
            GCNConv(
                dims[i],
                dims[i + 1],
                cached=cached,
                add_self_loops=add_self_loops,
                normalize=normalize,
            )
            for i in range(num_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_weight=edge_weight)

            if self.activation == "relu":
                x = F.relu(x)

            if i < self.num_layers - 1:
                x = F.dropout(x, p=self.dropout, training=self.training)

        return x
