"""GraphSAGE block using the mean neighborhood aggregator."""

from typing import Optional

import torch
from torch import nn
from torch_geometric.nn import SAGEConv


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


class GraphSAGEBlock(nn.Module):
    """One GraphSAGE layer.

    The initial baseline uses SAGEConv with mean aggregation.
    Standard PyG SAGEConv does not consume scalar edge weights; this block
    therefore accepts only x and edge_index.

    Args:
        in_channels: Input node-feature dimension.
        out_channels: Output node-embedding dimension.
        aggr: Neighborhood aggregation method; defaults to "mean".
        activation: Activation after convolution and optional BatchNorm.
        use_batch_norm: Whether to apply BatchNorm1d.
        dropout: Dropout probability applied after activation.
        normalize: Whether to L2-normalize output embeddings.
        root_weight: Whether to include the root-node transformation.
        bias: Whether to use a bias term.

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
        aggr: str = "mean",
        activation: Optional[str] = "relu",
        use_batch_norm: bool = False,
        dropout: float = 0,
        normalize: bool = False,
        root_weight: bool = True,
        bias: bool = True,
    ):
        super().__init__()

        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("in_channels and out_channels must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        self.conv = SAGEConv(
            in_channels=in_channels,
            out_channels=out_channels,
            aggr=aggr,
            normalize=normalize,
            root_weight=root_weight,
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
