from __future__ import annotations

import torch
import torch.nn as nn


class CNNEmbeddingBranch(nn.Module):
    """CNN feature extractor for one acoustic feature type."""

    def __init__(self, input_dim: int = 288):
        super().__init__()

        if input_dim < 16:
            raise ValueError("input_dim must be >= 16.")

        self.input_dim = input_dim

        self.features = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=5, padding="same"),
            nn.BatchNorm1d(8),
            nn.ReLU(),
            nn.MaxPool1d(2, 2),

            nn.Conv1d(8, 16, kernel_size=5, padding="same"),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2, 2),

            nn.Conv1d(16, 32, kernel_size=5, padding="same"),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2, 2),

            nn.Conv1d(32, 64, kernel_size=5, padding="same"),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2, 2),
        )
        
        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_dim)
            output = self.features(dummy)
            flattened_dim = output.flatten(start_dim=1).shape[1]

        flattened_dim = 64 * (input_dim // 16)

        self.fc1 = nn.Linear(flattened_dim, 120)
        self.relu1 = nn.ReLU()
        self.dropout = nn.Dropout(0.50)

        self.fc2 = nn.Linear(120, 60)
        self.relu2 = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:  (N, input_dim)
        Output: (N, 60)
        """

        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected (N, {self.input_dim}), "
                f"got {tuple(x.shape)}."
            )

        x = x.unsqueeze(1)
        x = self.features(x)
        x = torch.flatten(x, start_dim=1)

        x = self.relu1(self.fc1(x))
        x = self.dropout(x)
        x = self.relu2(self.fc2(x))

        return x


class DualBranchCNN(nn.Module):
    """
    Shared dual-branch CNN for:

    1. CNN + MLP baseline
    2. CNN + GNN proposed architecture

    Each branch produces 60D.
    Concatenated embedding produces 120D.
    """

    def __init__(
        self,
        input_dim: int = 288,
        num_classes: int | None = None,
        classifier_hidden_dims: tuple[int, ...] = (30, 15),
        classifier_dropout: float = 0.20,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = 120

        self.mfcc_branch = CNNEmbeddingBranch(input_dim)
        self.mfmc_branch = CNNEmbeddingBranch(input_dim)

        # Optional MLP classification head.
        self.classifier = None

        if num_classes is not None:
            if num_classes < 2:
                raise ValueError("num_classes must be >= 2.")

            layers = []
            in_dim = self.output_dim

            for hidden_dim in classifier_hidden_dims:
                if hidden_dim < 1:
                    raise ValueError("Hidden dimensions must be positive.")

                layers.extend([
                    nn.Linear(in_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(classifier_dropout),
                ])
                in_dim = hidden_dim

            layers.append(nn.Linear(in_dim, num_classes))
            self.classifier = nn.Sequential(*layers)

    def extract_embeddings(
        self,
        mfcc: torch.Tensor,
        mfmc: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract fused embeddings.

        Accepted inputs:
            (B, 288)       : full utterance features
            (N, 288)       : segment features
            (B, S, 288)    : batched segmented features

        Outputs:
            (B, 120)
            (N, 120)
            (B, S, 120)
        """

        if mfcc.shape != mfmc.shape:
            raise ValueError(
                "MFCC and MFMC shapes must match."
            )

        if mfcc.ndim == 2:
            mfcc_emb = self.mfcc_branch(mfcc)
            mfmc_emb = self.mfmc_branch(mfmc)

        elif mfcc.ndim == 3:
            batch_size, num_segments, feature_dim = mfcc.shape

            if feature_dim != self.input_dim:
                raise ValueError(
                    f"Expected final dimension {self.input_dim}."
                )

            mfcc_flat = mfcc.reshape(
                batch_size * num_segments, feature_dim
            )
            mfmc_flat = mfmc.reshape(
                batch_size * num_segments, feature_dim
            )

            mfcc_emb = self.mfcc_branch(mfcc_flat)
            mfmc_emb = self.mfmc_branch(mfmc_flat)

            mfcc_emb = mfcc_emb.reshape(
                batch_size, num_segments, 60
            )
            mfmc_emb = mfmc_emb.reshape(
                batch_size, num_segments, 60
            )

        else:
            raise ValueError(
                "Expected 2D or 3D input tensors."
            )

        return torch.cat(
            [mfcc_emb, mfmc_emb],
            dim=-1
        )

    def forward(
        self,
        mfcc: torch.Tensor,
        mfmc: torch.Tensor,
        classify: bool = False,
    ):
        """
        classify=False:
            Return CNN embeddings.

        classify=True:
            Return utterance-level classification logits.
            Requires a configured MLP classifier and 2D inputs.
        """

        embeddings = self.extract_embeddings(mfcc, mfmc)

        if not classify:
            return embeddings

        if self.classifier is None:
            raise RuntimeError(
                "Classifier is not configured. "
                "Set num_classes during initialization."
            )

        if embeddings.ndim != 2:
            raise ValueError(
                "Classification requires 2D utterance-level inputs."
            )

        return self.classifier(embeddings)
