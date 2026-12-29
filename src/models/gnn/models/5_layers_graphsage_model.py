"""Five-layer GraphSAGE graph classifier for utterance-level SER."""

import torch
from torch import nn

from ..blocks.graphsage_block import GraphSAGEBlock
from ._common import FiveLayerGraphClassifierBase


class FiveLayerGraphSAGE(FiveLayerGraphClassifierBase):
    """Five mean-aggregating GraphSAGE layers -> pooling -> MLP classifier.

    Standard PyG SAGEConv does not consume edge weights. This baseline uses
    edge_index only, consistently with the initial unweighted comparison.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 64,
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
        aggr: str = "mean",
        normalize: bool = False,
        root_weight: bool = True,
    ):
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive.")

        self.layers = nn.ModuleList([
            GraphSAGEBlock(
                in_channels=input_dim if i == 0 else hidden_dim,
                out_channels=hidden_dim,
                aggr=aggr,
                activation="relu",
                use_batch_norm=use_batch_norm,
                dropout=dropout,
                normalize=normalize,
                root_weight=root_weight,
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
