"""Five-layer GAT graph classifier for utterance-level SER."""

import torch
from torch import nn

from ..blocks.gat_block import GATBlock
from ._common import FiveLayerGraphClassifierBase


class FiveLayerGAT(FiveLayerGraphClassifierBase):
    """Five multi-head GAT layers -> pooling -> MLP classifier.

    Each layer concatenates attention heads. With hidden_dim=64 and heads=4,
    each head emits 16 channels, preserving a 64-dimensional node embedding.

    LeakyReLU(0.2) is used internally by GAT for attention scoring; ELU is
    applied to each layer's output embeddings.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 64,
        heads: int = 4,
        pooling: str = "mean",
        classifier_hidden_dim: int = 32,
        use_batch_norm: bool = False,
        dropout: float = 0.0,
        classifier_dropout: float = 0.0,
        sort_k: int = 4,
        topk_ratio: float = 0.5,
        mha_heads: int = 4,
        mha_seeds: int = 1,
        diffpool_clusters: int = 4,
        add_self_loops: bool = True,
        attention_negative_slope: float = 0.2,
    ):
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive.")
        if heads <= 0 or hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads.")

        per_head_dim = hidden_dim // heads
        self.layers = nn.ModuleList([
            GATBlock(
                in_channels=input_dim if i == 0 else hidden_dim,
                out_channels=per_head_dim,
                heads=heads,
                concat=True,
                attention_negative_slope=attention_negative_slope,
                output_activation="elu",
                use_batch_norm=use_batch_norm,
                dropout=dropout,
                add_self_loops=add_self_loops,
            )
            for i in range(5)
        ])

        self._init_graph_head(
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            pooling=pooling,
            classifier_hidden_dim=classifier_hidden_dim,
            classifier_dropout=classifier_dropout,
            sort_k=sort_k,
            topk_ratio=topk_ratio,
            mha_heads=mha_heads,
            mha_seeds=mha_seeds,
            diffpool_clusters=diffpool_clusters,
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, edge_index)
        return x

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        return_aux: bool = False,
    ):
        node_embeddings = self.encode(x, edge_index)
        return self._classify(node_embeddings, edge_index, batch, return_aux)
