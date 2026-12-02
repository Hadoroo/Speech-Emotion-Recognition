from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.data import Batch

from models.dual_branch_cnn import DualBranchCNN
from models.graph_constructor import GraphConstructor
from models.gcn import GCNEncoder
from models.gat import GATEncoder
from models.mha_pool import MHAPool
from models.mlp import MLPClassifier


class CNNGNNClassifier(nn.Module):
    """End-to-end utterance-level CNN + dynamic graph + GNN classifier."""

    def __init__(
        self,
        num_classes: int,
        gnn_type: str = "gcn",
        cnn_input_dim: int = 288,
        node_dim: int = 120,
        gnn_hidden_dim: int = 64,
        gnn_layers: int = 2,
        gnn_dropout: float = 0.3,
        gat_heads: int = 4,
        graph_k: int = 6,
        graph_sigma: float | None = None,
        graph_similarity_metric: str = "euclidean",
        temporal_edge_weight: float = 1.0,
        similarity_edge_weight: float = 1.0,
        mha_heads: int = 4,
        mha_dropout: float = 0.0,
        mlp_hidden_dim: int = 32,
        mlp_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        gnn_type = gnn_type.lower().replace("+", "_").replace("-", "_")
        if gnn_type not in {"gcn", "gat", "gcn_gat"}:
            raise ValueError("gnn_type must be 'gcn', 'gat', or 'gcn_gat' (sequential).")
        if node_dim != 120:
            raise ValueError("Current DualBranchCNN produces 120D node embeddings.")

        self.gnn_type = gnn_type
        self.cnn = DualBranchCNN(input_dim=cnn_input_dim, num_classes=None)
        self.graph_constructor = GraphConstructor(
            method="combined",
            k=graph_k,
            sigma=graph_sigma,
            undirected=True,
            similarity_metric=graph_similarity_metric,
            combined_similarity_weight=similarity_edge_weight,
            combined_temporal_weight=temporal_edge_weight,
        )

        self.gcn = None
        self.gat = None
        if gnn_type in {"gcn", "gcn_gat"}:
            self.gcn = GCNEncoder(
                input_dim=node_dim,
                hidden_dim=gnn_hidden_dim,
                num_layers=gnn_layers,
                dropout=gnn_dropout,
                activation="relu",
                cached=False,
                add_self_loops=True,
                normalize=True,
            )
        if gnn_type in {"gat", "gcn_gat"}:
            gat_input_dim = gnn_hidden_dim if gnn_type == "gcn_gat" else node_dim
            self.gat = GATEncoder(
                input_dim=gat_input_dim,
                hidden_dim=gnn_hidden_dim,
                num_layers=gnn_layers,
                heads=gat_heads,
                dropout=gnn_dropout,
                add_self_loops=True,
            )

        self.pool = MHAPool(
            input_dim=gnn_hidden_dim,
            num_seeds=1,
            num_heads=mha_heads,
            dropout=mha_dropout,
        )
        self.classifier = MLPClassifier(
            input_dim=gnn_hidden_dim,
            num_classes=num_classes,
            hidden_dim=mlp_hidden_dim,
            dropout=mlp_dropout,
        )

    @staticmethod
    def _validate_group_labels(
        segment_labels: torch.Tensor,
        group_ids: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        graph_labels = []
        for graph_id in range(num_graphs):
            mask = group_ids == graph_id
            if not torch.any(mask):
                raise ValueError(f"No segments found for graph_id={graph_id}.")
            labels = torch.unique(segment_labels[mask])
            if labels.numel() != 1:
                raise ValueError(
                    f"Utterance graph {graph_id} contains inconsistent segment labels."
                )
            graph_labels.append(labels[0])
        return torch.stack(graph_labels).long()

    def forward(
        self,
        mfcc: torch.Tensor,
        mfmc: torch.Tensor,
        group_ids: torch.Tensor,
        num_graphs: int,
        segment_labels: torch.Tensor | None = None,
        return_graph_batch: bool = False,
    ):
        """Inputs are flattened segments from a batch of utterances."""
        if mfcc.ndim != 2 or mfmc.ndim != 2:
            raise ValueError("mfcc and mfmc must have shape [total_segments, 288].")
        if group_ids.ndim != 1 or group_ids.numel() != mfcc.size(0):
            raise ValueError("group_ids must have one entry per segment.")
        if mfmc.shape != mfcc.shape:
            raise ValueError("MFCC and MFMC shapes must match.")

        node_embeddings = self.cnn(mfcc, mfmc, classify=False)
        graph_labels = None
        if segment_labels is not None:
            graph_labels = self._validate_group_labels(
                segment_labels, group_ids, num_graphs
            )

        graph_list = []
        for graph_id in range(num_graphs):
            node_mask = group_ids == graph_id
            graph_nodes = node_embeddings[node_mask]
            label = int(graph_labels[graph_id].item()) if graph_labels is not None else None
            graph = self.graph_constructor.build(
                node_features=graph_nodes,
                similarity_features=graph_nodes,
                label=label,
            )
            graph_list.append(graph)

        graph_batch = Batch.from_data_list(graph_list)
        # Sequential hybrid: GCN first updates node features, then GAT
        # applies attention-based aggregation to the GCN representations.
        node_out = graph_batch.x
        if self.gcn is not None:
            node_out = self.gcn(
                node_out, graph_batch.edge_index, graph_batch.edge_weight
            )
        if self.gat is not None:
            node_out = self.gat(
                node_out, graph_batch.edge_index, graph_batch.edge_weight
            )
        pooled = self.pool(node_out, graph_batch.batch).squeeze(1)
        logits = self.classifier(pooled)

        if return_graph_batch:
            return logits, graph_batch
        return logits
