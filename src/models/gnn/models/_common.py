"""Shared helpers for five-layer graph classification models."""

from torch import nn

from ..pooling import (
    GlobalMeanPool,
    GlobalMaxPool,
    GlobalSumPool,
    GlobalMeanMaxPool,
    MHAPool,
    GPool,
    SAGPool,
    SOPool,
    SortPool,
    DiffPool,
)
from ..classifier.mlp import MLPClassifier


def build_pooling(
    pooling: str,
    hidden_dim: int,
    *,
    sort_k: int = 4,
    topk_ratio: float = 0.5,
    mha_heads: int = 4,
    mha_seeds: int = 1,
    diffpool_clusters: int = 4,
):
    """Create a graph-level pooling module and its output dimension."""
    name = pooling.lower()

    if name in {"mean", "global_mean"}:
        module = GlobalMeanPool()
        output_dim = hidden_dim
    elif name in {"max", "global_max"}:
        module = GlobalMaxPool()
        output_dim = hidden_dim
    elif name in {"sum", "global_sum"}:
        module = GlobalSumPool()
        output_dim = hidden_dim
    elif name in {"mean_max", "global_mean_max"}:
        module = GlobalMeanMaxPool()
        output_dim = hidden_dim * 2
    elif name in {"mha", "mhapool"}:
        module = MHAPool(
            in_channels=hidden_dim,
            num_heads=mha_heads,
            num_seeds=mha_seeds,
            dropout=0.0,
            output_mode="mean",
        )
        output_dim = module.output_dim
    elif name in {"gpool", "g_pool"}:
        module = GPool(
            in_channels=hidden_dim,
            ratio=topk_ratio,
            readout="mean",
        )
        output_dim = module.output_dim
    elif name in {"sag", "sagpool", "sag_pool"}:
        module = SAGPool(
            in_channels=hidden_dim,
            ratio=topk_ratio,
            readout="mean",
        )
        output_dim = module.output_dim
    elif name in {"so", "sopool", "so_pool"}:
        module = SOPool(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
        )
        output_dim = module.output_dim
    elif name in {"sort", "sortpool", "sort_pool"}:
        module = SortPool(
            in_channels=hidden_dim,
            k=sort_k,
            out_channels=hidden_dim,
        )
        output_dim = module.output_dim
    elif name in {"diff", "diffpool", "diff_pool"}:
        module = DiffPool(
            in_channels=hidden_dim,
            hidden_channels=hidden_dim,
            num_clusters=diffpool_clusters,
        )
        output_dim = module.output_dim
    else:
        raise ValueError(
            "Unknown pooling. Choose mean, max, sum, mean_max, mha, "
            "gpool, sagpool, sopool, sortpool, or diffpool."
        )

    return module, output_dim, name


class FiveLayerGraphClassifierBase(nn.Module):
    """Pooling + MLP wrapper shared by the five-layer GNN architectures."""

    def _init_graph_head(
        self,
        hidden_dim: int,
        num_classes: int,
        pooling: str,
        classifier_hidden_dim: int,
        classifier_dropout: float,
        sort_k: int,
        topk_ratio: float,
        mha_heads: int,
        mha_seeds: int,
        diffpool_clusters: int,
    ):
        self.pooling, pooled_dim, self.pooling_name = build_pooling(
            pooling,
            hidden_dim,
            sort_k=sort_k,
            topk_ratio=topk_ratio,
            mha_heads=mha_heads,
            mha_seeds=mha_seeds,
            diffpool_clusters=diffpool_clusters,
        )
        self.classifier = MLPClassifier(
            input_dim=pooled_dim,
            hidden_dim=classifier_hidden_dim,
            num_classes=num_classes,
            dropout=classifier_dropout,
            activation="relu",
        )
        self.pooled_dim = pooled_dim
        self.num_classes = num_classes

    def _classify(self, node_embeddings, edge_index, batch, return_aux=False):
        if self.pooling_name in {"gpool", "g_pool", "sag", "sagpool", "sag_pool"}:
            graph_embeddings = self.pooling(
                node_embeddings, edge_index, batch
            )
        elif self.pooling_name in {"diff", "diffpool", "diff_pool"}:
            if return_aux:
                graph_embeddings, link_loss, entropy_loss = self.pooling(
                    node_embeddings, edge_index, batch, return_aux=True
                )
                logits = self.classifier(graph_embeddings)
                return logits, {
                    "link_loss": link_loss,
                    "entropy_loss": entropy_loss,
                }
            graph_embeddings = self.pooling(node_embeddings, edge_index, batch)
        else:
            graph_embeddings = self.pooling(node_embeddings, batch)

        logits = self.classifier(graph_embeddings)
        if return_aux:
            return logits, {}
        return logits
