"""Flexible graph construction for utterance-level SER.

One utterance -> one graph; one segment -> one node.

Node features can be:
- Statistical features, e.g. [num_segments, 288]
- CNN embeddings, e.g. [num_segments, 60] or [num_segments, 120]

Supported graph structures:
- "temporal": connect adjacent segments
- "similarity": connect k-nearest neighbors using a Gaussian kernel
- "combined": union of temporal and similarity edges

The returned object is a torch_geometric.data.Data instance.
Self-loops are intentionally not added here; GCNConv/GATConv can manage them.
"""

from __future__ import annotations

from typing import Optional, Union

import torch
from torch import Tensor
from torch_geometric.data import Data


TensorLike = Union[Tensor, "numpy.ndarray"]


class GraphConstructor:
    """Construct a PyG graph from segment-level feature vectors."""

    VALID_METHODS = {"temporal", "similarity", "combined"}

    def __init__(
        self,
        method: str = "temporal",
        k: int = 5,
        sigma: Optional[float] = None,
        undirected: bool = True,
        similarity_metric: str = "euclidean",
        combined_similarity_weight: float = 1.0,
        combined_temporal_weight: float = 1.0,
    ) -> None:
        method = method.lower()
        if method not in self.VALID_METHODS:
            raise ValueError(
                f"method must be one of {sorted(self.VALID_METHODS)}; got {method!r}"
            )
        if k < 1:
            raise ValueError("k must be >= 1.")
        if sigma is not None and sigma <= 0:
            raise ValueError("sigma must be > 0 when provided.")
        if similarity_metric not in {"euclidean", "cosine"}:
            raise ValueError("similarity_metric must be 'euclidean' or 'cosine'.")
        if combined_similarity_weight < 0 or combined_temporal_weight < 0:
            raise ValueError("Combined edge weights must be non-negative.")

        self.method = method
        self.k = int(k)
        self.sigma = sigma
        self.undirected = undirected
        self.similarity_metric = similarity_metric
        self.combined_similarity_weight = float(combined_similarity_weight)
        self.combined_temporal_weight = float(combined_temporal_weight)

    @staticmethod
    def _as_tensor(features: TensorLike) -> Tensor:
        x = torch.as_tensor(features, dtype=torch.float32)
        if x.ndim != 2:
            raise ValueError(
                "features must have shape [num_segments, feature_dim]; "
                f"received shape {tuple(x.shape)}"
            )
        if x.size(0) < 1 or x.size(1) < 1:
            raise ValueError("features must contain at least one node and one feature.")
        if not torch.isfinite(x).all():
            raise ValueError("features contain NaN or infinite values.")
        return x

    @staticmethod
    def _empty_edges(device: torch.device) -> tuple[Tensor, Tensor]:
        return (
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
        )

    def _temporal_edges(self, n: int, device: torch.device):
        if n < 2:
            return self._empty_edges(device)

        src = torch.arange(n - 1, device=device, dtype=torch.long)
        dst = src + 1
        edge_index = torch.stack([src, dst], dim=0)
        edge_weight = torch.full(
            (n - 1,), self.combined_temporal_weight
            if self.method == "combined" else 1.0,
            dtype=torch.float32,
            device=device,
        )
        return self._make_undirected(edge_index, edge_weight)

    def _similarity_edges(self, features: Tensor):
        n = features.size(0)
        device = features.device
        if n < 2:
            return self._empty_edges(device)

        k = min(self.k, n - 1)

        if self.similarity_metric == "euclidean":
            distances = torch.cdist(features, features, p=2)
        else:
            normalized = torch.nn.functional.normalize(features, p=2, dim=1)
            similarities = normalized @ normalized.T
            # Convert cosine similarity to a non-negative distance.
            distances = (1.0 - similarities).clamp_min(0.0)

        diagonal_mask = torch.eye(
            n,
            dtype=torch.bool,
            device=device
        )

        distances = distances.masked_fill(
            diagonal_mask,
            float("inf")
        )
        nearest_distances, nearest_indices = torch.topk(
            distances, k=k, dim=1, largest=False
        )

        if self.sigma is None:
            finite = nearest_distances[torch.isfinite(nearest_distances)]
            positive = finite[finite > 0]
            sigma = positive.median().item() if positive.numel() else 1.0
        else:
            sigma = self.sigma

        weights = torch.exp(-(nearest_distances ** 2) / (2.0 * sigma ** 2))
        weights = weights.reshape(-1).to(torch.float32)

        src = torch.arange(n, device=device).repeat_interleave(k)
        dst = nearest_indices.reshape(-1)
        edge_index = torch.stack([src, dst], dim=0)

        if self.method == "combined":
            weights = weights * self.combined_similarity_weight

        return self._make_undirected(edge_index, weights)

    def _make_undirected(self, edge_index: Tensor, edge_weight: Tensor):
        if edge_index.numel() == 0 or not self.undirected:
            return edge_index, edge_weight

        reverse = edge_index.flip(0)
        both_edges = torch.cat([edge_index, reverse], dim=1)
        both_weights = torch.cat([edge_weight, edge_weight], dim=0)

        # Deduplicate repeated (source, destination) pairs. If an edge is
        # contributed by multiple rules, retain the maximum weight.
        keys = both_edges[0] * (int(both_edges.max().item()) + 1) + both_edges[1]
        unique_keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
        merged_weights = torch.zeros(
            unique_keys.numel(), dtype=both_weights.dtype, device=both_weights.device
        )
        merged_weights.scatter_reduce_(
            0, inverse, both_weights, reduce="amax", include_self=True
        )
        num_nodes = int(both_edges.max().item()) + 1
        merged_src = torch.div(unique_keys, num_nodes, rounding_mode="floor")
        merged_dst = unique_keys % num_nodes
        merged_index = torch.stack([merged_src, merged_dst], dim=0)
        return merged_index, merged_weights

    def _merge_edge_sets(self, first, second, num_nodes: int):
        edge_a, weight_a = first
        edge_b, weight_b = second
        if edge_a.numel() == 0:
            return edge_b, weight_b
        if edge_b.numel() == 0:
            return edge_a, weight_a

        all_edges = torch.cat([edge_a, edge_b], dim=1)
        all_weights = torch.cat([weight_a, weight_b], dim=0)
        keys = all_edges[0] * num_nodes + all_edges[1]
        unique_keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
        merged_weights = torch.zeros(
            unique_keys.numel(), dtype=all_weights.dtype, device=all_weights.device
        )
        merged_weights.scatter_reduce_(
            0, inverse, all_weights, reduce="amax", include_self=True
        )
        src = torch.div(unique_keys, num_nodes, rounding_mode="floor")
        dst = unique_keys % num_nodes
        return torch.stack([src, dst], dim=0), merged_weights

    def build(
        self,
        node_features: TensorLike,
        label: Optional[Union[int, Tensor]] = None,
        similarity_features: Optional[TensorLike] = None,
        **data_kwargs,
    ) -> Data:
        """Build a graph for one utterance.

        Args:
            node_features:
                Node input features [num_segments, feature_dim]. Can be raw
                statistical vectors or CNN embeddings.
            label:
                Optional utterance-level emotion class index.
            similarity_features:
                Optional separate representation used only to determine
                similarity edges. Useful when node_features are CNN embeddings
                but a fixed statistical representation should define topology.
                Must have the same number of rows as node_features.
            **data_kwargs:
                Extra attributes passed to PyG Data, e.g. utterance_id.

        Returns:
            torch_geometric.data.Data with x, edge_index, edge_weight, and
            optional y.
        """
        x = self._as_tensor(node_features)
        n = x.size(0)

        if self.method == "temporal":
            edge_index, edge_weight = self._temporal_edges(n, x.device)
        elif self.method == "similarity":
            topology_x = (
                self._as_tensor(similarity_features).to(x.device)
                if similarity_features is not None else x
            )
            if topology_x.size(0) != n:
                raise ValueError(
                    "similarity_features and node_features must have the same "
                    "number of segments."
                )
            edge_index, edge_weight = self._similarity_edges(topology_x)
        else:  # combined
            topology_x = (
                self._as_tensor(similarity_features).to(x.device)
                if similarity_features is not None else x
            )
            if topology_x.size(0) != n:
                raise ValueError(
                    "similarity_features and node_features must have the same "
                    "number of segments."
                )
            temporal = self._temporal_edges(n, x.device)
            similarity = self._similarity_edges(topology_x)
            edge_index, edge_weight = self._merge_edge_sets(
                temporal, similarity, n
            )

        kwargs = {
            "x": x,
            "edge_index": edge_index,
            "edge_weight": edge_weight,
        }
        if label is not None:
            kwargs["y"] = torch.as_tensor(label, dtype=torch.long).view(1)
        kwargs.update(data_kwargs)
        return Data(**kwargs)

    def __call__(self, node_features: TensorLike, **kwargs) -> Data:
        return self.build(node_features, **kwargs)
