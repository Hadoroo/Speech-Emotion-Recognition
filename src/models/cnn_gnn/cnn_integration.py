"""PaperCNN feature extraction and projection for CNN-GNN experiments.

One MFCC segment is converted into one fixed-size node embedding:
    MFCC -> PaperCNN.extract_segment_features -> flatten -> Linear projection

This module deliberately does not construct graphs or contain a GNN.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..cnn.mdfe_mscff_gmlp_model import PaperCNN


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "cnn_state_dict"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                checkpoint = value
                break
    if not isinstance(checkpoint, dict) or not checkpoint:
        raise ValueError("Checkpoint CNN tidak berisi state_dict yang valid.")

    # Remove the common DataParallel prefix, if present.
    cleaned = {}
    for key, value in checkpoint.items():
        if not isinstance(value, torch.Tensor):
            continue
        cleaned[key[7:] if key.startswith("module.") else key] = value
    if not cleaned:
        raise ValueError("Tidak ditemukan tensor parameter dalam checkpoint CNN.")
    return cleaned


def load_cnn_checkpoint(
    cnn: PaperCNN,
    checkpoint_path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """Load a PaperCNN checkpoint and return missing/unexpected keys."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint CNN tidak ditemukan: {path}")
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # compatibility with older PyTorch versions
        checkpoint = torch.load(path, map_location=map_location)
    state_dict = _extract_state_dict(checkpoint)
    result = cnn.load_state_dict(state_dict, strict=strict)
    return list(result.missing_keys), list(result.unexpected_keys)


class CNNIntegration(nn.Module):
    """Turn each MFCC segment into a projected CNN node embedding.

    Args:
        cnn: The existing PaperCNN instance.
        embedding_dim: Output feature dimension passed to the GNN.
        freeze_cnn: Freeze PaperCNN parameters while keeping projection trainable.
        projection_dropout: Optional dropout after the linear projection.

    Input:
        mfcc: [num_segments, 1, n_mfcc, n_frames] or
              [num_segments, n_mfcc, n_frames].
    Output:
        embeddings: [num_segments, embedding_dim].
    """

    def __init__(
        self,
        cnn: PaperCNN,
        embedding_dim: int = 128,
        freeze_cnn: bool = False,
        projection_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embedding_dim < 1:
            raise ValueError("embedding_dim harus >= 1.")
        if not 0.0 <= projection_dropout < 1.0:
            raise ValueError("projection_dropout harus berada pada [0, 1).")
        if not hasattr(cnn, "mscff_output_shape"):
            raise TypeError("cnn harus menyediakan mscff_output_shape seperti PaperCNN.")
        if not callable(getattr(cnn, "extract_segment_features", None)):
            raise TypeError("cnn harus menyediakan extract_segment_features().")

        self.cnn = cnn
        self.embedding_dim = int(embedding_dim)
        self.freeze_cnn = bool(freeze_cnn)
        channels, height, width = cnn.mscff_output_shape
        self.feature_map_shape = (int(channels), int(height), int(width))
        self.feature_dim = channels * height * width
        self.projection = nn.Linear(self.feature_dim, self.embedding_dim)
        self.projection_dropout = (
            nn.Dropout(projection_dropout)
            if projection_dropout > 0 else nn.Identity()
        )

        if self.freeze_cnn:
            for parameter in self.cnn.parameters():
                parameter.requires_grad_(False)
            self.cnn.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen CNN layers (including BatchNorm/dropout) in inference mode.
        if self.freeze_cnn:
            self.cnn.eval()
        return self

    def forward(
        self,
        mfcc: torch.Tensor,
        *,
        return_feature_map: bool = False,
    ):
        if mfcc.ndim not in (3, 4):
            raise ValueError(
                "mfcc harus berbentuk [N, n_mfcc, n_frames] atau "
                "[N, 1, n_mfcc, n_frames]."
            )

        if self.freeze_cnn:
            with torch.no_grad():
                feature_map = self.cnn.extract_segment_features(mfcc)
        else:
            feature_map = self.cnn.extract_segment_features(mfcc)

        if tuple(feature_map.shape[1:]) != self.feature_map_shape:
            raise RuntimeError(
                "Ukuran feature map PaperCNN berubah. Expected "
                f"{self.feature_map_shape}, got {tuple(feature_map.shape[1:])}."
            )

        flattened = feature_map.flatten(start_dim=1)
        embeddings = self.projection(flattened)
        embeddings = self.projection_dropout(embeddings)

        if return_feature_map:
            return embeddings, feature_map
        return embeddings
