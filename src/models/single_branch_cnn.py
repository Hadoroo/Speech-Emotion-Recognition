from __future__ import annotations

import torch
import torch.nn as nn


class SingleBranchCNN(nn.Module):
    def __init__(self, num_classes: int, input_dim: int = 288):
        super().__init__()
        if input_dim < 16:
            raise ValueError("input_dim must be >= 16 for four pooling blocks.")

        self.input_dim = input_dim

        self.features = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=5, stride=1, padding="same"),
            nn.BatchNorm1d(8),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(8, 16, kernel_size=5, stride=1, padding="same"),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(16, 32, kernel_size=5, stride=1, padding="same"),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),

            # Diagram for the single-feature model specifies 62 filters.
            nn.Conv1d(32, 62, kernel_size=5, stride=1, padding="same"),
            nn.BatchNorm1d(62),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

        pooled_length = input_dim // 16
        flattened_dim = 62 * pooled_length

        self.dropout1 = nn.Dropout(p=0.30)
        self.fc1 = nn.Linear(flattened_dim, 120)
        self.relu1 = nn.ReLU()
        self.dropout2 = nn.Dropout(p=0.20)
        self.fc2 = nn.Linear(120, num_classes)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            if x.shape[1] != self.input_dim:
                raise ValueError(
                    f"Expected input dimension {self.input_dim}, got {x.shape[1]}."
                )
            x = x.unsqueeze(1)
        elif x.ndim == 3:
            if x.shape[1] != 1 or x.shape[2] != self.input_dim:
                raise ValueError(
                    f"Expected (B, 1, {self.input_dim}), got {tuple(x.shape)}."
                )
        else:
            raise ValueError(
                f"Expected input shape (B, {self.input_dim}) or "
                f"(B, 1, {self.input_dim}), got {tuple(x.shape)}."
            )

        x = self.features(x)
        return torch.flatten(x, start_dim=1)

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        
        x = self._encode(x)
        x = self.dropout1(x)
        x = self.relu1(self.fc1(x))
        return x

    def forward(
        self,
        x: torch.Tensor,
        return_embedding: bool = False,
    ):

        x = self._encode(x)
        x = self.dropout1(x)
        embedding = self.relu1(self.fc1(x))
        logits = self.fc2(self.dropout2(embedding))

        if return_embedding:
            return logits, embedding
        return logits
