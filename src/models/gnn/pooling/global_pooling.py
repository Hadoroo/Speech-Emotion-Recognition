"""Simple graph-level readout operations: mean, max, sum, and mean+max."""

import torch
from torch import nn
from torch_geometric.nn import global_mean_pool, global_max_pool, global_add_pool


class GlobalMeanPool(nn.Module):
    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        return global_mean_pool(x, batch)


class GlobalMaxPool(nn.Module):
    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        return global_max_pool(x, batch)


class GlobalSumPool(nn.Module):
    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        return global_add_pool(x, batch)


class GlobalMeanMaxPool(nn.Module):
    """Concatenate mean and max readouts; output dimension is 2 * input_dim."""

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [global_mean_pool(x, batch), global_max_pool(x, batch)],
            dim=-1,
        )
