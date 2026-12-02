"""Multi-Head Attention Pooling (MHAPool) for graph-level representations.

Implements the structure described in Liu et al. (2022), equations (5)-(9):
  1. Learnable seed matrix S: [q, d]
  2. Multi-head attention with Q=S and K=V=H
  3. Residual connection + LayerNorm
  4. Row-wise feed-forward network
  5. Residual connection + LayerNorm

The implementation supports a PyG-style `batch` vector so nodes belonging
to different utterance graphs are pooled independently.
"""
from typing import Optional

import torch
import torch.nn as nn


class MHAPool(nn.Module):
    """Multi-head attention pooling for one or more graphs.

    Args:
        input_dim: Node embedding dimension d.
        num_seeds: Number of learnable pooling queries q. Paper notation:
            S has shape [q, d]. For one vector per utterance, use q=1.
        num_heads: Number of attention heads. Must divide input_dim.
        ff_hidden_dim: Hidden dimension of the row-wise feed-forward network.
        dropout: Dropout used in attention and feed-forward network.

    Inputs:
        x: Node embeddings with shape [total_nodes, input_dim].
        batch: Optional graph assignment vector [total_nodes].
            If None, all nodes are treated as one graph.

    Returns:
        pooled: [num_graphs, num_seeds, input_dim].
        With num_seeds=1, use pooled.squeeze(1) to obtain [num_graphs, input_dim].
    """

    def __init__(
        self,
        input_dim: int,
        num_seeds: int = 1,
        num_heads: int = 4,
        ff_hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
    ):
        super().__init__()

        if input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if num_seeds <= 0:
            raise ValueError("num_seeds must be positive.")
        if num_heads <= 0 or input_dim % num_heads != 0:
            raise ValueError("num_heads must be positive and divide input_dim.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        if ff_hidden_dim is None:
            ff_hidden_dim = 4 * input_dim

        self.input_dim = input_dim
        self.num_seeds = num_seeds

        # Learnable pooling seed matrix S in R^(q x d).
        self.seed = nn.Parameter(torch.empty(1, num_seeds, input_dim))
        nn.init.xavier_uniform_(self.seed)

        # Implements Multihead(S, H, H): Q=S, K=H, V=H.
        self.attention = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(input_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(input_dim, ff_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_hidden_dim, input_dim),
        )
        self.norm2 = nn.LayerNorm(input_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(
                f"x must have shape [total_nodes, input_dim], got {tuple(x.shape)}"
            )
        if x.size(-1) != self.input_dim:
            raise ValueError(
                f"Expected node dimension {self.input_dim}, got {x.size(-1)}"
            )
        if x.size(0) == 0:
            raise ValueError("Cannot pool an empty set of nodes.")

        if batch is None:
            graph_indices = [torch.arange(x.size(0), device=x.device)]
        else:
            if batch.ndim != 1 or batch.numel() != x.size(0):
                raise ValueError("batch must have shape [total_nodes].")
            # Unique graph IDs; supports non-contiguous graph identifiers.
            graph_ids = torch.unique(batch, sorted=True)
            graph_indices = [
                torch.nonzero(batch == graph_id, as_tuple=False).flatten()
                for graph_id in graph_ids
            ]

        pooled_graphs = []
        for node_indices in graph_indices:
            h = x.index_select(0, node_indices).unsqueeze(0)  # [1, nodes, d]
            s = self.seed.expand(1, -1, -1)                  # [1, q, d]

            attn_out, _ = self.attention(
                query=s,
                key=h,
                value=h,
                need_weights=False,
            )

            # Equations (7)-(8): residual + LayerNorm.
            z = self.norm1(s + self.dropout(attn_out))

            # Equation (9): row-wise FFN + residual + LayerNorm.
            ff_out = self.feed_forward(z)
            pooled = self.norm2(z + self.dropout(ff_out))

            pooled_graphs.append(pooled.squeeze(0))

        return torch.stack(pooled_graphs, dim=0)
