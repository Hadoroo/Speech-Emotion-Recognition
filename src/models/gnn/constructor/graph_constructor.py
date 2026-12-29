"""Graph construction for utterance-level Speech Emotion Recognition.

Design:
    one utterance -> one PyG Data graph
    one MFCC segment / CNN segment embedding -> one graph node

Node features:
    MFCC segments [N, 1, n_mfcc, n_frames] or [N, n_mfcc, n_frames]
        -> flattened inside GraphConstructor to [N, n_mfcc * n_frames]
    CNN embeddings [N, embedding_dim]
        -> kept as-is

Graph methods:
    temporal   : connect temporally adjacent nodes
    similarity : connect k-nearest nodes using an RBF/Gaussian edge weight
    combined   : union of temporal and similarity edges

Self-loops are not added here. Let the selected GNN layer handle them where
supported. edge_weight and edge_type are retained in the Data object for
inspection and future weighted-edge experiments. The initial common GCN/GAT/
GraphSAGE baseline can use edge_index only.
"""
from __future__ import annotations

from typing import Any, Optional, Union

import torch
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data


TensorLike = Union[Tensor, Any]


class GraphConstructor:
    """Build one utterance graph and prepare its node feature matrix.

    With flatten_node_features=True, MFCC tensors are flattened here, so the
    training loop does not need to know the MFCC feature dimensions. Already
    vectorized CNN embeddings [N, D] pass through unchanged.
    """

    VALID_METHODS = {"temporal", "similarity", "combined"}
    VALID_METRICS = {"euclidean", "cosine"}

    TEMPORAL = 0
    SIMILARITY = 1
    TEMPORAL_AND_SIMILARITY = 2

    def __init__(
        self,
        method: str = "temporal",
        k: int = 2,
        sigma: Optional[float] = None,
        undirected: bool = True,
        similarity_metric: str = "euclidean",
        temporal_window: int = 1,
        temporal_weight: float = 1.0,
        similarity_weight: float = 1.0,
        merge_strategy: str = "max",
        flatten_node_features: bool = True,
    ) -> None:
        method = method.lower()
        similarity_metric = similarity_metric.lower()
        merge_strategy = merge_strategy.lower()

        if method not in self.VALID_METHODS:
            raise ValueError(f"method must be one of {sorted(self.VALID_METHODS)}.")
        if similarity_metric not in self.VALID_METRICS:
            raise ValueError("similarity_metric must be 'euclidean' or 'cosine'.")
        if k < 1:
            raise ValueError("k must be >= 1.")
        if sigma is not None and sigma <= 0:
            raise ValueError("sigma must be > 0 when provided.")
        if temporal_window < 1:
            raise ValueError("temporal_window must be >= 1.")
        if temporal_weight < 0 or similarity_weight < 0:
            raise ValueError("Edge weights must be non-negative.")
        if merge_strategy not in {"max", "sum", "mean"}:
            raise ValueError("merge_strategy must be 'max', 'sum', or 'mean'.")

        self.method = method
        self.k = int(k)
        self.sigma = sigma
        self.undirected = bool(undirected)
        self.similarity_metric = similarity_metric
        self.temporal_window = int(temporal_window)
        self.temporal_weight = float(temporal_weight)
        self.similarity_weight = float(similarity_weight)
        self.merge_strategy = merge_strategy
        self.flatten_node_features = bool(flatten_node_features)

    @staticmethod
    def _to_2d_tensor(
        features: TensorLike, name: str, flatten: bool = True
    ) -> Tensor:
        """Return [num_nodes, feature_dim], flattening all non-node axes."""
        x = torch.as_tensor(features, dtype=torch.float32)

        if x.ndim < 2:
            raise ValueError(
                f"{name} must have at least 2 dimensions; got {tuple(x.shape)}."
            )

        if x.ndim > 2:
            if not flatten:
                raise ValueError(
                    f"{name} has shape {tuple(x.shape)}. GNN node features must be "
                    "[num_nodes, feature_dim]; enable flatten_node_features."
                )
            x = x.reshape(x.size(0), -1)

        if x.size(0) < 1 or x.size(1) < 1:
            raise ValueError(f"{name} must contain at least one node and feature.")
        if not torch.isfinite(x).all():
            raise ValueError(f"{name} contains NaN or infinite values.")

        return x.contiguous()

    @staticmethod
    def _empty_edges(device: torch.device):
        return (
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
        )

    def _canonicalize_edges(self, edge_records, num_nodes: int, device: torch.device):
        """Merge duplicate directed edges and optionally add reverse edges.

        Each record is (source, target, weight, edge_type).
        """
        merged = {}

        for src, dst, weight, edge_type in edge_records:
            pairs = [(src, dst)]
            if self.undirected and src != dst:
                pairs.append((dst, src))

            for pair in pairs:
                old = merged.get(pair)
                if old is None:
                    merged[pair] = [float(weight), int(edge_type), 1]
                else:
                    old_weight, old_type, count = old
                    if self.merge_strategy == "max":
                        new_weight = max(old_weight, float(weight))
                    elif self.merge_strategy == "sum":
                        new_weight = old_weight + float(weight)
                    else:
                        new_weight = (old_weight * count + float(weight)) / (count + 1)
                    merged[pair] = [
                        new_weight,
                        old_type if old_type == int(edge_type) else self.TEMPORAL_AND_SIMILARITY,
                        count + 1,
                    ]

        if not merged:
            return self._empty_edges(device)

        ordered = sorted(merged.items())
        edge_index = torch.tensor(
            [[pair[0] for pair, _ in ordered],
             [pair[1] for pair, _ in ordered]],
            dtype=torch.long,
            device=device,
        )
        edge_weight = torch.tensor(
            [values[0] for _, values in ordered],
            dtype=torch.float32,
            device=device,
        )
        edge_type = torch.tensor(
            [values[1] for _, values in ordered],
            dtype=torch.long,
            device=device,
        )
        return edge_index, edge_weight, edge_type

    def _temporal_records(self, num_nodes: int):
        records = []
        for offset in range(1, self.temporal_window + 1):
            for src in range(num_nodes - offset):
                dst = src + offset
                records.append((src, dst, self.temporal_weight, self.TEMPORAL))
        return records

    def _similarity_records(self, similarity_features: Tensor):
        num_nodes = similarity_features.size(0)
        if num_nodes < 2:
            return []

        k = min(self.k, num_nodes - 1)

        if self.similarity_metric == "euclidean":
            distances = torch.cdist(similarity_features, similarity_features, p=2)
        else:
            normalized = F.normalize(similarity_features, p=2, dim=1)
            cosine_similarity = normalized @ normalized.transpose(0, 1)
            distances = (1.0 - cosine_similarity).clamp_min(0.0)

        distances.fill_diagonal_(float("inf"))
        nearest_distances, nearest_indices = torch.topk(
            distances, k=k, dim=1, largest=False
        )

        if self.sigma is None:
            finite_distances = nearest_distances[torch.isfinite(nearest_distances)]
            positive_distances = finite_distances[finite_distances > 0]
            sigma = (
                float(positive_distances.median().item())
                if positive_distances.numel() > 0
                else 1.0
            )
        else:
            sigma = float(self.sigma)

        weights = torch.exp(
            -(nearest_distances ** 2) / (2.0 * sigma ** 2)
        ) * self.similarity_weight

        records = []
        for src in range(num_nodes):
            for rank in range(k):
                dst = int(nearest_indices[src, rank].item())
                weight = float(weights[src, rank].item())
                records.append((src, dst, weight, self.SIMILARITY))

        return records

    def build(
        self,
        node_features: TensorLike,
        label: Optional[Union[int, Tensor]] = None,
        similarity_features: Optional[TensorLike] = None,
        **data_kwargs,
    ) -> Data:
        """Build one utterance graph.

        Args:
            node_features:
                [N, D], MFCC [N, 1, n_mfcc, n_frames], or
                [N, n_mfcc, n_frames]. If flatten_node_features=True, every
                dimension after N is flattened into one node vector.
            label:
                Optional utterance emotion class index.
            similarity_features:
                Optional representation used only to calculate similarity
                edges. It may be MFCC [N, 1, n_mfcc, n_frames] or [N, D],
                and must have the same number of segments as node_features.
            **data_kwargs:
                Extra graph metadata, e.g. utterance_id and speaker_id.

        Returns:
            PyG Data with x, edge_index, edge_weight, edge_type, and optional y.
        """
        x = self._to_2d_tensor(
            node_features,
            name="node_features",
            flatten=self.flatten_node_features,
        )
        num_nodes = x.size(0)

        if similarity_features is None:
            topology_x = x
        else:
            topology_x = self._to_2d_tensor(
                similarity_features,
                name="similarity_features",
                flatten=self.flatten_node_features,
            ).to(device=x.device)

            if topology_x.size(0) != num_nodes:
                raise ValueError(
                    "similarity_features and node_features must have the "
                    "same number of segments."
                )

        if self.method == "temporal":
            records = self._temporal_records(num_nodes)
        elif self.method == "similarity":
            records = self._similarity_records(topology_x)
        else:
            records = (
                self._temporal_records(num_nodes)
                + self._similarity_records(topology_x)
            )

        edge_index, edge_weight, edge_type = self._canonicalize_edges(
            records, num_nodes, x.device
        )

        data = Data(
            x=x,
            edge_index=edge_index,
            edge_weight=edge_weight,
            edge_type=edge_type,
            num_nodes=num_nodes,
        )

        if label is not None:
            data.y = torch.as_tensor(label, dtype=torch.long).reshape(1)

        for key, value in data_kwargs.items():
            setattr(data, key, value)

        return data

    def __call__(self, node_features: TensorLike, **kwargs) -> Data:
        return self.build(node_features, **kwargs)
