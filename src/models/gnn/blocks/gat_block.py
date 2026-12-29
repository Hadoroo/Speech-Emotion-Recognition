"""GAT block with separate attention and node-output activations."""

from typing import Optional

import torch
from torch import nn
from torch_geometric.nn import GATConv


def _make_output_activation(name: Optional[str]) -> nn.Module:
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
    raise ValueError(f"Unsupported output activation: {name}")


class GATBlock(nn.Module):
    """One multi-head GAT layer.

    LeakyReLU is part of GATConv's internal attention-score calculation.
    `output_activation` is applied to the aggregated node embeddings.

    If concat=True, output dimension is out_channels * heads.
    If concat=False, output dimension is out_channels.

    Args:
        in_channels: Input node-feature dimension.
        out_channels: Output channels per head (when concat=True).
        heads: Number of attention heads.
        concat: Whether to concatenate attention heads.
        attention_negative_slope: Negative slope used internally by GATConv.
        output_activation: Activation after convolution and optional BatchNorm.
        use_batch_norm: Whether to apply BatchNorm1d to output embeddings.
        dropout: Feature/attention dropout passed to GATConv and output dropout.
        add_self_loops: Whether GATConv adds self-loops.
        bias: Whether GATConv uses a bias term.

    Input:
        x: Tensor [num_nodes, in_channels].
        edge_index: LongTensor [2, num_edges].

    Output:
        Tensor [num_nodes, out_channels * heads] if concat=True,
        otherwise [num_nodes, out_channels].
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 4,
        concat: bool = True,
        attention_negative_slope: float = 0.2,
        output_activation: Optional[str] = "elu",
        use_batch_norm: bool = False,
        dropout: float = 0,
        add_self_loops: bool = True,
        bias: bool = True,
    ):
        super().__init__()

        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("in_channels and out_channels must be positive.")
        if heads <= 0:
            raise ValueError("heads must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        self.output_dim = out_channels * heads if concat else out_channels
        self.conv = GATConv(
            in_channels=in_channels,
            out_channels=out_channels,
            heads=heads,
            concat=concat,
            negative_slope=attention_negative_slope,
            dropout=dropout,
            add_self_loops=add_self_loops,
            bias=bias,
        )
        self.norm = nn.BatchNorm1d(self.output_dim) if use_batch_norm else nn.Identity()
        self.activation = _make_output_activation(output_activation)
        self.output_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv(x, edge_index)
        x = self.norm(x)
        x = self.activation(x)
        x = self.output_dropout(x)
        return x
