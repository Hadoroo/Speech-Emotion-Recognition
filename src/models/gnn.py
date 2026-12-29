from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.nn import GCNConv, GATConv

from .graph_constructor import GraphConstructor
from .mha_pool import MHAPool
from .mlp import MLPClassifier


class GCNEncoder(nn.Module):
    """GCN encoder that consumes raw statistical node features."""

    def __init__(self, input_dim: int, hidden_dim: int = 64,
                 num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        dims = [input_dim] + [hidden_dim] * num_layers
        self.convs = nn.ModuleList([
            GCNConv(dims[i], dims[i + 1], cached=False,
                    add_self_loops=True, normalize=True)
            for i in range(num_layers)
        ])
        self.dropout = dropout

    def forward(self, x, edge_index, edge_weight=None):
        import torch.nn.functional as F
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_weight=edge_weight)
            x = F.relu(x)
            if i < len(self.convs) - 1:
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class GATEncoder(nn.Module):
    """GAT encoder; Gaussian edge weights are supplied as scalar edge attributes."""

    def __init__(self, input_dim: int, hidden_dim: int = 64,
                 num_layers: int = 2, heads: int = 4, dropout: float = 0.3):
        super().__init__()
        if num_layers < 1 or heads < 1 or hidden_dim % heads:
            raise ValueError("num_layers/heads invalid; hidden_dim must divide by heads")
        self.convs = nn.ModuleList()
        in_dim = input_dim
        per_head = hidden_dim // heads
        for layer_idx in range(num_layers):
            final = layer_idx == num_layers - 1
            out_per_head = hidden_dim if final else per_head
            num_heads = 1 if final else heads
            self.convs.append(GATConv(
                in_channels=in_dim,
                out_channels=out_per_head,
                heads=num_heads,
                concat=not final,
                dropout=dropout,
                add_self_loops=True,
                edge_dim=1,
                fill_value="mean",
            ))
            in_dim = hidden_dim
        self.dropout = dropout

    def forward(self, x, edge_index, edge_weight=None):
        import torch.nn.functional as F
        edge_attr = None if edge_weight is None else edge_weight.reshape(-1, 1)
        for conv in self.convs:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = conv(x, edge_index, edge_attr=edge_attr)
        return x


class StatisticalGNNClassifier(nn.Module):
    """Utterance graph classifier with statistical segment features as nodes.

    One utterance = one graph; one segment = one node. No CNN or learned
    segment encoder is used. MFCC/MFMC vectors, when both supplied, are
    concatenated to form each node's input feature vector.
    """

    def __init__(self, input_dim: int, num_classes: int,
                 gnn_type: str = "gcn", hidden_dim: int = 64,
                 num_layers: int = 2, gat_heads: int = 4,
                 dropout: float = 0.3, graph_method: str = "combined",
                 graph_k: int = 6, graph_sigma: float | None = None,
                 mha_heads: int = 4, mha_dropout: float = 0.0,
                 mlp_hidden_dim: int = 32, mlp_dropout: float = 0.3):
        super().__init__()
        gnn_type = gnn_type.lower().replace("+", "_").replace("-", "_")
        if gnn_type not in {"gcn", "gat", "gcn_gat"}:
            raise ValueError("gnn_type must be gcn, gat, or gcn_gat")
        if hidden_dim % mha_heads:
            raise ValueError("hidden_dim must be divisible by mha_heads")

        self.gnn_type = gnn_type
        self.graph_constructor = GraphConstructor(
            method=graph_method, k=graph_k, sigma=graph_sigma,
            undirected=True, similarity_metric="euclidean",
            combined_temporal_weight=1.0,
            combined_similarity_weight=1.0,
        )

        self.gcn = None
        self.gat = None
        if gnn_type in {"gcn", "gcn_gat"}:
            self.gcn = GCNEncoder(input_dim, hidden_dim, num_layers, dropout)
        if gnn_type in {"gat", "gcn_gat"}:
            gat_input_dim = hidden_dim if gnn_type == "gcn_gat" else input_dim
            self.gat = GATEncoder(gat_input_dim, hidden_dim, num_layers,
                                  gat_heads, dropout)

        self.pool = MHAPool(
            input_dim=hidden_dim, num_seeds=1,
            num_heads=mha_heads, dropout=mha_dropout,
        )
        self.classifier = MLPClassifier(
            input_dim=hidden_dim, num_classes=num_classes,
            hidden_dim=mlp_hidden_dim, dropout=mlp_dropout,
        )

    @staticmethod
    def graph_labels_from_segments(segment_labels: torch.Tensor,
                                   group_ids: torch.Tensor,
                                   num_graphs: int) -> torch.Tensor:
        labels = []
        for graph_id in range(num_graphs):
            mask = group_ids == graph_id
            if not torch.any(mask):
                raise ValueError(f"No nodes for graph {graph_id}")
            unique_labels = torch.unique(segment_labels[mask])
            if unique_labels.numel() != 1:
                raise ValueError(f"Inconsistent labels in graph {graph_id}")
            labels.append(unique_labels[0])
        return torch.stack(labels).long()

    def forward(self, node_features: torch.Tensor, group_ids: torch.Tensor,
                num_graphs: int, segment_labels: torch.Tensor | None = None,
                return_graph_batch: bool = False):
        if node_features.ndim != 2:
            raise ValueError("node_features must be [total_segments, feature_dim]")
        if group_ids.ndim != 1 or group_ids.numel() != node_features.size(0):
            raise ValueError("group_ids must have one ID per node")

        graph_labels = None
        if segment_labels is not None:
            graph_labels = self.graph_labels_from_segments(
                segment_labels, group_ids, num_graphs
            )

        graphs = []
        for graph_id in range(num_graphs):
            node_mask = group_ids == graph_id
            x_graph = node_features[node_mask]
            y = None if graph_labels is None else int(graph_labels[graph_id].item())
            # Similarity topology is calculated directly from standardized
            # statistical node features (not CNN embeddings).
            graph = self.graph_constructor.build(
                node_features=x_graph,
                similarity_features=x_graph,
                label=y,
            )
            graphs.append(graph)

        graph_batch = Batch.from_data_list(graphs)
        x = graph_batch.x
        if self.gcn is not None:
            x = self.gcn(x, graph_batch.edge_index, graph_batch.edge_weight)
        if self.gat is not None:
            x = self.gat(x, graph_batch.edge_index, graph_batch.edge_weight)

        graph_embeddings = self.pool(x, graph_batch.batch).squeeze(1)
        logits = self.classifier(graph_embeddings)
        if return_graph_batch:
            return logits, graph_batch
        return logits
