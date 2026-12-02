
from __future__ import annotations

import torch
import torch.nn as nn


class MLPEmbeddingBranch(nn.Module):
    """MLP feature extractor for one acoustic feature type."""

    def __init__(self, input_dim: int = 288):
        super().__init__()

        if input_dim < 1:
            raise ValueError("input_dim must be >= 1.")

        self.input_dim = input_dim

        self.network = nn.Sequential(
            # 288 -> 256
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.50),

            # 256 -> 128
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            # 128 -> 60
            nn.Linear(128, 60),
            nn.ReLU(),
        )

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

        return self.network(x)


class DualBranchMLP(nn.Module):
    """
    Dual-branch MLP for:

    1. MLP + MLP classifier baseline
    2. MLP + GNN architecture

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

        self.mfcc_branch = MLPEmbeddingBranch(input_dim)
        self.mfmc_branch = MLPEmbeddingBranch(input_dim)

        self.classifier = None

        if num_classes is not None:
            if num_classes < 2:
                raise ValueError("num_classes must be >= 2.")

            layers = []
            in_dim = self.output_dim

            for hidden_dim in classifier_hidden_dims:
                if hidden_dim < 1:
                    raise ValueError(
                        "Hidden dimensions must be positive."
                    )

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
