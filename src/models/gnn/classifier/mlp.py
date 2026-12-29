
"""MLP graph-level classifier for SER GNN experiments."""

from typing import Optional

import torch
from torch import nn


class MLPClassifier(nn.Module):
    """Two-layer MLP classifier for graph-level embeddings."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 32,
        dropout: float = 0.0,
        activation: str = "relu",
    ) -> None:
        super().__init__()

        if input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if num_classes <= 1:
            raise ValueError("num_classes must be greater than 1.")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        activation = activation.lower()

        if activation == "relu":
            activation_layer = nn.ReLU()
        elif activation == "gelu":
            activation_layer = nn.GELU()
        elif activation == "leaky_relu":
            activation_layer = nn.LeakyReLU(negative_slope=0.01)
        else:
            raise ValueError(
                "activation must be 'relu', 'gelu', or 'leaky_relu'."
            )

        self.input_dim = input_dim
        self.num_classes = num_classes

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            activation_layer,
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, graph_embeddings: torch.Tensor) -> torch.Tensor:

        if graph_embeddings.ndim == 3:
            if graph_embeddings.size(1) != 1:
                raise ValueError(
                    "3D input must have shape [num_graphs, 1, input_dim]."
                )
            graph_embeddings = graph_embeddings.squeeze(1)

        if graph_embeddings.ndim != 2:
            raise ValueError(
                "Expected [num_graphs, input_dim]."
            )

        if graph_embeddings.size(-1) != self.input_dim:
            raise ValueError(
                f"Expected input_dim={self.input_dim}, "
                f"received {graph_embeddings.size(-1)}."
            )

        # Return raw logits. Do not apply Softmax here.
        return self.classifier(graph_embeddings)
