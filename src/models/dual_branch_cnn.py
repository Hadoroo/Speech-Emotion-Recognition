from __future__ import annotations

import torch
import torch.nn as nn


class CNNEmbeddingBranch(nn.Module):
    def __init__(self, input_dim: int = 288):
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

            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding="same"),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

        flattened_dim = 64 * (input_dim // 16)
        self.fc1 = nn.Linear(flattened_dim, 120)
        self.relu1 = nn.ReLU()
        self.dropout = nn.Dropout(p=0.50)
        self.fc2 = nn.Linear(120, 60)
        self.relu2 = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
                f"Expected (B, {self.input_dim}) or "
                f"(B, 1, {self.input_dim}), got {tuple(x.shape)}."
            )

        x = self.features(x)
        x = torch.flatten(x, start_dim=1)
        x = self.relu1(self.fc1(x))
        x = self.dropout(x)
        x = self.relu2(self.fc2(x))
        return x


class DualBranchCNN(nn.Module):

    def __init__(self, num_classes: int, input_dim: int = 288):
        super().__init__()
        self.input_dim = input_dim
        self.mfcc_branch = CNNEmbeddingBranch(input_dim=input_dim)
        self.mfmc_branch = CNNEmbeddingBranch(input_dim=input_dim)

        self.fc3 = nn.Linear(120, 30)
        self.relu3 = nn.ReLU()
        self.dropout3 = nn.Dropout(p=0.20)

        self.fc4 = nn.Linear(30, 15)
        self.relu4 = nn.ReLU()
        self.dropout4 = nn.Dropout(p=0.20)

        self.fc5 = nn.Linear(15, num_classes)

    def extract_embeddings(
        self,
        mfcc: torch.Tensor,
        mfmc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return separate branch embeddings; classification head is bypassed."""
        if mfcc.shape != mfmc.shape:
            raise ValueError(
                f"MFCC and MFMC shapes must match; got "
                f"{tuple(mfcc.shape)} and {tuple(mfmc.shape)}."
            )

        if mfcc.ndim == 2:
            return self.mfcc_branch(mfcc), self.mfmc_branch(mfmc)

        if mfcc.ndim == 3:
            batch_size, num_segments, feature_dim = mfcc.shape
            if feature_dim != self.input_dim:
                raise ValueError(
                    f"Expected final dimension {self.input_dim}, got {feature_dim}."
                )

            mfcc_flat = mfcc.reshape(batch_size * num_segments, feature_dim)
            mfmc_flat = mfmc.reshape(batch_size * num_segments, feature_dim)

            mfcc_emb = self.mfcc_branch(mfcc_flat)
            mfmc_emb = self.mfmc_branch(mfmc_flat)

            return (
                mfcc_emb.reshape(batch_size, num_segments, 60),
                mfmc_emb.reshape(batch_size, num_segments, 60),
            )

        raise ValueError(
            "Expected full inputs (B, 288) or segmented inputs (B, N, 288)."
        )

    def forward(
        self,
        mfcc: torch.Tensor,
        mfmc: torch.Tensor,
        return_embeddings: bool = False,
    ):
        """
        Supervised training forward.
        Fusion for training is concatenation, as in the reference architecture.
        """
        mfcc_embedding, mfmc_embedding = self.extract_embeddings(mfcc, mfmc)

        # Classification is utterance-level; segmented tensors are not accepted
        # by this forward path. Segmented data is for later embedding extraction.
        if mfcc_embedding.ndim != 2:
            raise ValueError(
                "forward() for supervised classification expects full inputs "
                "(B, 288). Use extract_embeddings() for segmented inputs."
            )

        fused = torch.cat((mfcc_embedding, mfmc_embedding), dim=1)  # (B, 120)
        x = self.dropout3(self.relu3(self.fc3(fused)))
        x = self.dropout4(self.relu4(self.fc4(x)))
        logits = self.fc5(x)

        if return_embeddings:
            return logits, mfcc_embedding, mfmc_embedding
        return logits
