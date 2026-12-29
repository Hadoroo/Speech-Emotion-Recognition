from __future__ import annotations

import torch
import torch.nn as nn

try:
    # Package-style imports, e.g. from models.mdfe_mscff.paper_cnn import ...
    from .mdfe import MultiDimensionalFeatureExtraction
    from .mscff import MultiScaleConvolutionFeatureFusion
    from .gmlp import GlobalFeatureFusionClassifier
except ImportError:
    # Flat imports when this file is run from the same directory.
    from mdfe import MultiDimensionalFeatureExtraction
    from mscff import MultiScaleConvolutionFeatureFusion
    from gmlp import GlobalFeatureFusionClassifier


class PaperCNN(nn.Module):
    """
    Integrated MDFE -> MSCFF -> gMLP -> MLP classifier architecture.

    This is a segment-level forward model:
        Input MFCC segment: (B, n_mfcc, n_frames)
        MDFE:               (B, 48, 10, 28) for default 20x57 input
        MSCFF:              (B, 2592, 2, 7)
        BatchNorm2d
        gMLP:               (B, 2592, 2, 7)
        Classifier:         (B, num_classes)
        -> logits

    It also exposes extract_segment_features(), which returns the MSCFF
    representation before gMLP. That is useful for the later graph approach,
    where each audio segment can be treated as a graph node.

    Important:
        This class processes one segment per batch item. It does not yet
        combine multiple overlapping segments belonging to one utterance.
        Utterance-level aggregation must be specified consistently with
        the paper before writing the training pipeline.
    """

    def __init__(
        self,
        num_classes: int,
        n_mfcc: int = 20,
        n_frames: int = 57,
        mdfe_in_channels: int = 1,
        mdfe_channels_per_branch: int = 16,
        mdfe_pool_kernel_size: int | tuple[int, int] = 2,
        mdfe_pool_stride: int | tuple[int, int] = 2,
        mscff_in_channels: int | None = None,
        classifier_hidden_dims: tuple[int, ...] = (256,),
        classifier_dropout: float = 0.2,
    ) -> None:
        super().__init__()

        if num_classes < 2:
            raise ValueError("num_classes must be >= 2.")
        if n_mfcc < 1 or n_frames < 1:
            raise ValueError("n_mfcc and n_frames must be >= 1.")

        self.num_classes = num_classes
        self.n_mfcc = n_mfcc
        self.n_frames = n_frames

        self.mdfe = MultiDimensionalFeatureExtraction(
            in_channels=mdfe_in_channels,
            out_channels_per_branch=mdfe_channels_per_branch,
            pool_kernel_size=mdfe_pool_kernel_size,
            pool_stride=mdfe_pool_stride,
            padding="same",
        )

        inferred_mscff_channels = 3 * mdfe_channels_per_branch
        if mscff_in_channels is None:
            mscff_in_channels = inferred_mscff_channels
        if mscff_in_channels != inferred_mscff_channels:
            raise ValueError(
                "mscff_in_channels must match MDFE output channels: "
                f"expected {inferred_mscff_channels}, got {mscff_in_channels}."
            )

        # Compute MDFE spatial dimensions for same-padded convolutions
        # followed by AvgPool2d(kernel=2, stride=2).
        mdfe_height = n_mfcc // 2
        mdfe_width = n_frames // 2

        # MSCFF has two MaxPool2d(kernel=2, stride=2) operations.
        if mdfe_height < 4 or mdfe_width < 4:
            raise ValueError(
                "MDFE output must be at least 4x4 before MSCFF's two "
                "2x2 max-pooling operations. Increase n_mfcc/n_frames."
            )

        self.mscff = MultiScaleConvolutionFeatureFusion(
            in_channels=mscff_in_channels
        )

        # Each MS residual block triples channels; there are three blocks
        # in each branch, then the two branches are concatenated.
        channels_per_branch = mscff_in_channels * (3 ** 3)
        fused_channels = channels_per_branch * 2

        # Floor division follows PyTorch MaxPool2d(kernel=2, stride=2).
        mscff_height = (mdfe_height // 2) // 2
        mscff_width = (mdfe_width // 2) // 2

        if mscff_height < 1 or mscff_width < 1:
            raise ValueError("MSCFF produced an empty spatial dimension.")

        self.mscff_output_shape = (
            fused_channels,
            mscff_height,
            mscff_width,
        )

        self.gmlp_classifier = GlobalFeatureFusionClassifier(
            channels=fused_channels,
            height=mscff_height,
            width=mscff_width,
            num_classes=num_classes,
            classifier_hidden_dims=classifier_hidden_dims,
            dropout=classifier_dropout,
        )

    def _validate_mfcc(self, mfcc: torch.Tensor) -> torch.Tensor:
        if not isinstance(mfcc, torch.Tensor):
            raise TypeError("mfcc must be a torch.Tensor.")

        if mfcc.ndim == 3:
            if tuple(mfcc.shape[-2:]) != (self.n_mfcc, self.n_frames):
                raise ValueError(
                    f"Expected MFCC spatial shape {(self.n_mfcc, self.n_frames)}, "
                    f"got {tuple(mfcc.shape[-2:])}."
                )
        elif mfcc.ndim == 4:
            if mfcc.shape[1] != 1:
                raise ValueError(
                    "4D MFCC input must have shape (B, 1, n_mfcc, n_frames)."
                )
            if tuple(mfcc.shape[-2:]) != (self.n_mfcc, self.n_frames):
                raise ValueError(
                    f"Expected MFCC spatial shape {(self.n_mfcc, self.n_frames)}, "
                    f"got {tuple(mfcc.shape[-2:])}."
                )
        else:
            raise ValueError(
                "Expected MFCC shape (B, n_mfcc, n_frames) or "
                "(B, 1, n_mfcc, n_frames)."
            )
        return mfcc

    def extract_segment_features(self, mfcc: torch.Tensor) -> torch.Tensor:
        """
        Return one MSCFF feature map per input segment, before gMLP.

        Input:
            (B, n_mfcc, n_frames) or (B, 1, n_mfcc, n_frames)

        Output:
            (B, C_mscff, H_mscff, W_mscff)

        This is the intended feature tap for a later graph model.
        """
        mfcc = self._validate_mfcc(mfcc)
        mdfe_features = self.mdfe(mfcc)
        segment_features = self.mscff(mdfe_features)
        return segment_features

    def forward(
        self,
        mfcc: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Segment-level classification.

        Args:
            mfcc: MFCC segments, one segment per batch item.
            return_features:
                False -> logits (B, num_classes)
                True  -> (logits, MSCFF features before gMLP)

        Returns:
            Raw class logits. Apply CrossEntropyLoss directly; do not add
            Softmax in the model during training.
        """
        segment_features = self.extract_segment_features(mfcc)
        logits = self.gmlp_classifier(segment_features)

        if return_features:
            return logits, segment_features
        return logits


if __name__ == "__main__":
    torch.manual_seed(42)

    # Example segment shape follows the assumed MFCC configuration:
    # 20 coefficients x 57 frames.
    model = PaperCNN(
        num_classes=6,
        n_mfcc=20,
        n_frames=57,
        classifier_hidden_dims=(256,),
        classifier_dropout=0.2,
    )

    x = torch.randn(2, 20, 57, requires_grad=True)
    logits, segment_features = model(x, return_features=True)

    print("Input MFCC shape       :", tuple(x.shape))
    print("MSCFF segment features :", tuple(segment_features.shape))
    print("Output logits          :", tuple(logits.shape))
    print("Total parameters       :", sum(p.numel() for p in model.parameters()))
    print(
        "Trainable parameters   :",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )

    assert tuple(segment_features.shape[1:]) == model.mscff_output_shape
    assert tuple(logits.shape) == (2, 6)
    assert torch.isfinite(logits).all()

    labels = torch.tensor([0, 1], dtype=torch.long)
    loss = nn.CrossEntropyLoss()(logits, labels)
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), (
                f"Non-finite gradient in {name}"
            )

    print("Forward pass : OK")
    print("Backward pass: OK")
    print("Integrated PaperCNN smoke test passed.")
