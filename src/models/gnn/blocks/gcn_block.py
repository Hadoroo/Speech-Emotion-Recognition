"""GCN block: graph convolution -> optional BatchNorm -> activation -> dropout."""

from typing import Optional

import torch
from torch import nn
from torch_geometric.nn import GCNConv


def _make_activation(name: Optional[str]) -> nn.Module:
    if name is None or name.lower() in {"none", "identity"}:
        return nn.Identity()
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.2)
    if name == "elu":
        return nn.ELU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation: {name}")


class GCNBlock(nn.Module):
    """One GCN layer.

    Args:
        in_channels: Input node-feature dimension.
        out_channels: Output node-embedding dimension.
        activation: Activation after graph convolution and optional BatchNorm.
        use_batch_norm: Whether to apply BatchNorm1d over node embeddings.
        dropout: Dropout probability applied after activation.
        add_self_loops: Whether GCNConv adds self-loops.
        normalize: Whether GCNConv applies symmetric normalization.
        bias: Whether GCNConv uses a bias term.

    Input:
        x: Tensor [num_nodes, in_channels].
        edge_index: LongTensor [2, num_edges].

    Output:
        Tensor [num_nodes, out_channels].
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation: Optional[str] = "relu",
        use_batch_norm: bool = False,
        dropout: float = 0,
        add_self_loops: bool = True,
        normalize: bool = True,
        bias: bool = True,
    ):
        super().__init__()

        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("in_channels and out_channels must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        self.conv = GCNConv(
            in_channels,
            out_channels,
            add_self_loops=add_self_loops,
            normalize=normalize,
            bias=bias,
        )
        self.norm = nn.BatchNorm1d(out_channels) if use_batch_norm else nn.Identity()
        self.activation = _make_activation(activation)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv(x, edge_index)
        x = self.norm(x)
        x = self.activation(x)
        x = self.dropout(x)
        return x
