from __future__ import annotations

import torch
import torch.nn as nn


class MultiDimensionalFeatureExtraction(nn.Module):
    """
    Multi-Dimensional Feature Extraction (MDFE) module.

    Architecture described in the reference paper:
        - Three parallel 2D convolution branches receive the same MFCC input.
        - Spatial-temporal branch: 3x3 convolution.
        - Temporal branch:         3x1 convolution.
        - Spatial branch:          1x3 convolution.
        - Each branch produces 16 channels.
        - Batch normalization is applied after convolution.
        - Average pooling is applied after batch normalization.
        - The three branch outputs are concatenated along the channel axis.

    Input:
        (B, n_mfcc, n_frames), e.g. (B, 20, 57)
        or
        (B, 1, n_mfcc, n_frames), e.g. (B, 1, 20, 57)

    Default output for input (B, 20, 57):
        (B, 48, 10, 28)

    Paper-specified:
        - Convolution kernels: 3x3, 3x1, 1x3.
        - Output channels per branch: 16.
        - Batch normalization.
        - Average pooling.
        - Concatenation of the three branch outputs.

    Implementation choices (not specified in the provided paper excerpt):
        - Average-pooling kernel: 2x2.
        - Average-pooling stride: 2.
        - Convolution padding: "same", consistent with the paper's statement
          that all convolutional layers use same padding.
        - Convolution bias: False because batch normalization follows each
          convolution.
        - No ReLU/GELU is inserted in MDFE because the paper does not specify
          an activation function in this module.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels_per_branch: int = 16,
        pool_kernel_size: int | tuple[int, int] = 2,
        pool_stride: int | tuple[int, int] = 2,
        padding: str = "same",
        conv_bias: bool = False,
    ) -> None:
        super().__init__()

        if in_channels < 1:
            raise ValueError("in_channels must be >= 1.")
        if out_channels_per_branch < 1:
            raise ValueError("out_channels_per_branch must be >= 1.")
        if padding not in {"same", "valid"}:
            raise ValueError("padding must be 'same' or 'valid'.")

        self.in_channels = in_channels
        self.out_channels_per_branch = out_channels_per_branch
        self.out_channels = 3 * out_channels_per_branch

        def make_branch(
            kernel_size: tuple[int, int],
        ) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels_per_branch,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=padding,
                    bias=conv_bias,
                ),
                nn.BatchNorm2d(out_channels_per_branch),
                nn.AvgPool2d(
                    kernel_size=pool_kernel_size,
                    stride=pool_stride,
                ),
            )

        # Branch order follows the paper's MDFE diagram.
        self.spatial_temporal_branch = make_branch((3, 3))
        self.temporal_branch = make_branch((3, 1))
        self.spatial_branch = make_branch((1, 3))

    def forward(self, mfcc: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mfcc:
                (B, n_mfcc, n_frames), or
                (B, 1, n_mfcc, n_frames).

        Returns:
            Concatenated MDFE feature map:
                (B, 3 * out_channels_per_branch, H_out, W_out).
        """
        if not isinstance(mfcc, torch.Tensor):
            raise TypeError("mfcc must be a torch.Tensor.")

        if mfcc.ndim == 3:
            # Interpret input as (batch, MFCC coefficient, time frame).
            mfcc = mfcc.unsqueeze(1)
        elif mfcc.ndim != 4:
            raise ValueError(
                "Expected input shape (B, n_mfcc, n_frames) or "
                f"(B, 1, n_mfcc, n_frames), got {tuple(mfcc.shape)}."
            )

        if mfcc.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channel(s), "
                f"got {mfcc.shape[1]}."
            )

        if mfcc.shape[-2] < 1 or mfcc.shape[-1] < 1:
            raise ValueError("MFCC dimensions must be non-empty.")

        # The same MFCC map is processed by all three parallel branches.
        x_spatial_temporal = self.spatial_temporal_branch(mfcc)
        x_temporal = self.temporal_branch(mfcc)
        x_spatial = self.spatial_branch(mfcc)

        # All branches must have equal spatial dimensions for concatenation.
        spatial_shapes = {
            tuple(x.shape[-2:])
            for x in (x_spatial_temporal, x_temporal, x_spatial)
        }
        if len(spatial_shapes) != 1:
            raise RuntimeError(
                "MDFE branch output dimensions do not match: "
                f"{[tuple(x.shape) for x in (x_spatial_temporal, x_temporal, x_spatial)]}"
            )

        return torch.cat(
            [x_spatial_temporal, x_temporal, x_spatial],
            dim=1,
        )


if __name__ == "__main__":
    # Reproducible shape and gradient smoke test.
    torch.manual_seed(42)

    model = MultiDimensionalFeatureExtraction()
    mfcc = torch.randn(4, 20, 57, requires_grad=True)

    output = model(mfcc)

    print(f"Input shape : {tuple(mfcc.shape)}")
    print(f"Output shape: {tuple(output.shape)}")

    # same convolution preserves 20x57; AvgPool2d(2, 2) gives 10x28.
    # Three branches x 16 channels = 48 channels.
    assert output.shape == (4, 48, 10, 28), (
        f"Unexpected output shape: {tuple(output.shape)}"
    )

    output.mean().backward()

    for name in (
        "spatial_temporal_branch",
        "temporal_branch",
        "spatial_branch",
    ):
        branch = getattr(model, name)
        conv_grad = branch[0].weight.grad
        assert conv_grad is not None
        assert torch.isfinite(conv_grad).all()

    assert mfcc.grad is not None
    assert torch.isfinite(mfcc.grad).all()

    print("Forward pass : OK")
    print("Backward pass: OK")
    print("MDFE smoke test passed.")
