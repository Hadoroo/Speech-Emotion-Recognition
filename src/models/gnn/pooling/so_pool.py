"""Second-order graph readout (SOPOOL-style covariance pooling)."""

import torch
from torch import nn


class SOPool(nn.Module):
    """Compute a per-graph second-order feature statistic.

    For each graph, node embeddings are centered and their covariance-like
    matrix is computed, then projected to a fixed output dimension.

    This is a practical second-order pooling implementation. If reproducing a
    particular SOPOOL paper, align its exact normalization/statistic first.

    Args:
        in_channels: Node embedding dimension.
        out_channels: Output graph embedding dimension. Defaults to in_channels.
        eps: Numerical stability constant.
        include_mean: Concatenate first-order mean with second-order statistic
                      before projection.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = None,
        eps: float = 1e-5,
        include_mean: bool = False,
    ):
        super().__init__()
        if in_channels <= 0:
            raise ValueError("in_channels must be positive.")
        out_channels = out_channels or in_channels
        if out_channels <= 0:
            raise ValueError("out_channels must be positive.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.eps = eps
        self.include_mean = include_mean
        second_order_dim = in_channels * in_channels
        input_dim = second_order_dim + (in_channels if include_mean else 0)
        self.projection = nn.Linear(input_dim, out_channels)
        self.output_dim = out_channels

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.size(1) != self.in_channels:
            raise ValueError(
                f"x must have shape [num_nodes, {self.in_channels}]."
            )
        if batch.ndim != 1 or batch.numel() != x.size(0):
            raise ValueError("batch must have shape [num_nodes].")
        if batch.numel() == 0:
            return x.new_zeros((0, self.output_dim))

        num_graphs = int(batch.max().item()) + 1
        outputs = []
        for graph_id in range(num_graphs):
            nodes = x[batch == graph_id]
            if nodes.size(0) == 0:
                outputs.append(x.new_zeros(self.output_dim))
                continue

            mean = nodes.mean(dim=0, keepdim=True)
            centered = nodes - mean
            denom = max(nodes.size(0) - 1, 1)
            covariance = centered.transpose(0, 1) @ centered / denom
            covariance = covariance + self.eps * torch.eye(
                self.in_channels, device=x.device, dtype=x.dtype
            )
            statistic = covariance.reshape(1, -1)
            if self.include_mean:
                statistic = torch.cat([statistic, mean], dim=-1)
            outputs.append(self.projection(statistic).squeeze(0))

        return torch.stack(outputs, dim=0)
