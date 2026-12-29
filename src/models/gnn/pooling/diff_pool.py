"""Differentiable Pooling (DiffPool) for graph-level representation learning.

Implements one hierarchical DiffPool step:
    Z = GNN_embed(X, A)
    S = softmax(GNN_assign(X, A), dim=-1)
    X_pool = S^T Z
    A_pool = S^T A S

The pooled node features are flattened to a fixed-size graph vector so this
module can be used before a graph-level MLP classifier.
"""

from typing import Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class DiffPool(nn.Module):
    """One DiffPool layer followed by fixed-size graph readout.

    Args:
        in_channels: Input node-feature dimension.
        hidden_channels: Dimension of each pooled cluster embedding.
        num_clusters: Number of latent clusters per graph.
        link_loss_weight: Multiplier for the DiffPool link-prediction loss.
            This is returned as an auxiliary loss, not automatically added
            to the model's classification loss.
        entropy_loss_weight: Multiplier for assignment entropy regularization.
            This is returned as an auxiliary loss.
        add_self_loops: Whether internal GCNConv layers add self-loops.
        normalize: Whether internal GCNConv layers normalize adjacency.

    Forward:
        x: FloatTensor [total_nodes, in_channels].
        edge_index: LongTensor [2, num_edges].
        batch: LongTensor [total_nodes], graph assignment vector.
        return_aux: If True, return (graph_embedding, link_loss, entropy_loss).

    Returns:
        graph_embedding: [num_graphs, num_clusters * hidden_channels].
        If return_aux=True, also returns scalar link and entropy losses.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        num_clusters: int = 4,
        link_loss_weight: float = 1.0,
        entropy_loss_weight: float = 1.0,
        add_self_loops: bool = True,
        normalize: bool = True,
    ):
        super().__init__()
        if in_channels <= 0 or hidden_channels <= 0 or num_clusters <= 0:
            raise ValueError("in_channels, hidden_channels, and num_clusters must be positive.")

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_clusters = num_clusters
        self.link_loss_weight = float(link_loss_weight)
        self.entropy_loss_weight = float(entropy_loss_weight)
        self.output_dim = num_clusters * hidden_channels

        self.embedding_gnn = GCNConv(
            in_channels,
            hidden_channels,
            add_self_loops=add_self_loops,
            normalize=normalize,
        )
        self.assignment_gnn = GCNConv(
            in_channels,
            num_clusters,
            add_self_loops=add_self_loops,
            normalize=normalize,
        )

    @staticmethod
    def _make_local_graph(
        x: torch.Tensor,
        edge_index: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract one graph and remap its global node indices to local indices."""
        selected_global = torch.nonzero(node_mask, as_tuple=False).view(-1)
        local_x = x[selected_global]

        if edge_index.numel() == 0 or selected_global.numel() == 0:
            local_edge_index = edge_index.new_empty((2, 0))
            return local_x, local_edge_index

        # Map global node index -> local node index; -1 means outside this graph.
        global_to_local = torch.full(
            (x.size(0),), -1, dtype=torch.long, device=x.device
        )
        global_to_local[selected_global] = torch.arange(
            selected_global.numel(), device=x.device
        )

        src, dst = edge_index[0], edge_index[1]
        keep = node_mask[src] & node_mask[dst]
        local_edge_index = torch.stack(
            [global_to_local[src[keep]], global_to_local[dst[keep]]], dim=0
        )
        return local_x, local_edge_index

    def _pool_one_graph(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_nodes = x.size(0)
        if num_nodes == 0:
            empty_embedding = x.new_zeros(self.output_dim)
            zero = x.new_zeros(())
            return empty_embedding, zero, zero

        # DiffPool's embedding and assignment networks.
        z = self.embedding_gnn(x, edge_index)
        z = F.relu(z)

        assignment_logits = self.assignment_gnn(x, edge_index)
        assignment = torch.softmax(assignment_logits, dim=-1)

        # Build dense adjacency for this graph.
        adjacency = x.new_zeros((num_nodes, num_nodes))
        if edge_index.numel() > 0:
            adjacency[edge_index[0], edge_index[1]] = 1.0

        # Core DiffPool equations.
        pooled_x = assignment.transpose(0, 1) @ z
        pooled_adjacency = assignment.transpose(0, 1) @ adjacency @ assignment

        # Fixed-size graph vector: [num_clusters, hidden_channels] -> flat.
        graph_embedding = pooled_x.reshape(-1)

        # Auxiliary objectives commonly associated with DiffPool.
        reconstructed_adjacency = assignment @ assignment.transpose(0, 1)
        link_loss = torch.norm(adjacency - reconstructed_adjacency, p="fro")
        link_loss = link_loss / max(num_nodes * num_nodes, 1)

        assignment_entropy = -(
            assignment * torch.log(assignment.clamp_min(1e-15))
        ).sum(dim=-1).mean()

        # Keep a reference to pooled adjacency for optional inspection/debugging.
        # It is not returned by default because graph-level classifiers need X_pool.
        return graph_embedding, link_loss, assignment_entropy

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if x.ndim != 2 or x.size(1) != self.in_channels:
            raise ValueError(f"x must have shape [num_nodes, {self.in_channels}].")
        if edge_index.ndim != 2 or edge_index.size(0) != 2:
            raise ValueError("edge_index must have shape [2, num_edges].")
        if batch.ndim != 1 or batch.numel() != x.size(0):
            raise ValueError("batch must have shape [num_nodes].")
        if batch.numel() == 0:
            empty = x.new_zeros((0, self.output_dim))
            zero = x.new_zeros(())
            return (empty, zero, zero) if return_aux else empty

        graph_ids = torch.unique(batch, sorted=True)
        graph_embeddings = []
        link_losses = []
        entropy_losses = []

        for graph_id in graph_ids:
            node_mask = batch == graph_id
            local_x, local_edge_index = self._make_local_graph(
                x, edge_index, node_mask
            )
            graph_embedding, link_loss, entropy_loss = self._pool_one_graph(
                local_x, local_edge_index
            )
            graph_embeddings.append(graph_embedding)
            link_losses.append(link_loss)
            entropy_losses.append(entropy_loss)

        output = torch.stack(graph_embeddings, dim=0)
        if not return_aux:
            return output

        link_loss = torch.stack(link_losses).mean() * self.link_loss_weight
        entropy_loss = torch.stack(entropy_losses).mean() * self.entropy_loss_weight
        return output, link_loss, entropy_loss
