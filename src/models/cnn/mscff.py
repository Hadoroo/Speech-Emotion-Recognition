from __future__ import annotations

import torch
import torch.nn as nn


class MultiScaleResidualConvBlock(nn.Module):
    """
    Multi-scale residual convolutional block based on Fig. 3 / Section 3.2.

    Three parallel convolutions (3x3, 5x5, 7x7) process the same input.
    Their outputs are concatenated, followed by batch normalization.
    The residual shortcut is projected to the concatenated channel count
    with a 1x1 convolution when necessary, then added.

    Paper-grounded details:
      - parallel 3x3, 5x5, 7x7 convolutions
      - concatenation of the three outputs
      - output channels = 3 * input channels
      - residual shortcut
      - same padding for convolutions
      - batch normalization after the multi-scale block

    Implementation interpretation:
      The text says concatenate and then add the residual, while Eq. (8)
      writes a sum and does not explain channel alignment. Since the
      concatenated tensor has 3C channels, a 1x1 projection of the shortcut
      is used to map C -> 3C before residual addition.
    """

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError("in_channels must be >= 1.")

        self.in_channels = in_channels
        self.out_channels = in_channels * 3

        self.conv3 = nn.Conv2d(
            in_channels, in_channels, kernel_size=3,
            stride=1, padding="same", bias=False
        )
        self.conv5 = nn.Conv2d(
            in_channels, in_channels, kernel_size=5,
            stride=1, padding="same", bias=False
        )
        self.conv7 = nn.Conv2d(
            in_channels, in_channels, kernel_size=7,
            stride=1, padding="same", bias=False
        )

        self.bn = nn.BatchNorm2d(self.out_channels)

        # Needed because concatenation expands C channels to 3C channels.
        self.shortcut = nn.Conv2d(
            in_channels, self.out_channels,
            kernel_size=1, stride=1, padding=0, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        multi_scale = torch.cat(
            [self.conv3(x), self.conv5(x), self.conv7(x)],
            dim=1,
        )
        return self.bn(multi_scale + self.shortcut(x))


class ResidualConv5x5(nn.Module):
    """
    Final 5x5 residual convolutional layer in each MSCFF branch.

    The paper specifies a final 5x5 residual convolution and same padding.
    Batch normalization is used after the residual addition as a practical
    interpretation consistent with the preceding residual block design.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            channels, channels,
            kernel_size=5, stride=1, padding="same", bias=False
        )
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x) + x)


class MultiScaleFeatureExtractionBranch(nn.Module):
    """
    One of the two parallel feature extraction networks in MSCFF.

    Sequence from Fig. 1 / Section 3.2:
        MS residual block
        MaxPool 2x2
        MS residual block
        MaxPool 2x2
        MS residual block
        residual Conv 5x5
    """

    def __init__(self, in_channels: int) -> None:
        super().__init__()

        channels_1 = in_channels * 3
        channels_2 = channels_1 * 3
        channels_3 = channels_2 * 3

        self.block1 = MultiScaleResidualConvBlock(in_channels)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.block2 = MultiScaleResidualConvBlock(channels_1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.block3 = MultiScaleResidualConvBlock(channels_2)
        self.final_conv = ResidualConv5x5(channels_3)

        self.out_channels = channels_3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.pool1(x)

        x = self.block2(x)
        x = self.pool2(x)

        x = self.block3(x)
        x = self.final_conv(x)
        return x


class MultiScaleConvolutionFeatureFusion(nn.Module):
    """
    Multi-Scale Convolution Feature Fusion (MSCFF).

    Input:
        MDFE feature map, e.g. (B, 48, 10, 28).

    Two independent, parallel feature extraction branches process the same
    MDFE output. Their outputs are concatenated along the channel dimension.

    With the default MDFE output channels=48:
        Branch channels: 48 -> 144 -> 432 -> 1296
        Spatial size:    10x28 -> 5x14 -> 2x7
        MSCFF output:    (B, 2592, 2, 7)

    Note:
        The paper does not fully resolve how the residual shortcut is
        dimension-matched after concatenating the three convolution outputs.
        This implementation uses a 1x1 projection. It also follows the
        diagram's two max-pooling operations, placed between the three
        multi-scale residual blocks.
    """

    def __init__(self, in_channels: int = 48) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError("in_channels must be >= 1.")

        self.in_channels = in_channels
        self.branch1 = MultiScaleFeatureExtractionBranch(in_channels)
        self.branch2 = MultiScaleFeatureExtractionBranch(in_channels)

        self.out_channels_per_branch = self.branch1.out_channels
        self.out_channels = self.out_channels_per_branch * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                "Expected input shape (B, C, H, W), "
                f"got {tuple(x.shape)}."
            )
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, "
                f"got {x.shape[1]}."
            )
        if x.shape[-2] < 4 or x.shape[-1] < 4:
            raise ValueError(
                "Input spatial dimensions must be at least 4x4 "
                "for two 2x2/stride-2 max-pooling operations."
            )

        branch1_out = self.branch1(x)
        branch2_out = self.branch2(x)

        if branch1_out.shape[-2:] != branch2_out.shape[-2:]:
            raise RuntimeError("MSCFF branch spatial dimensions do not match.")

        return torch.cat([branch1_out, branch2_out], dim=1)


if __name__ == "__main__":
    torch.manual_seed(42)

    # The paper's MDFE output for an MFCC input of (B, 20, 57),
    # using 2x2 average pooling, is (B, 48, 10, 28).
    model = MultiScaleConvolutionFeatureFusion(in_channels=48)
    sample = torch.randn(1, 48, 10, 28)

    with torch.no_grad():
        output = model(sample)

    print("Input shape :", tuple(sample.shape))
    print("Output shape:", tuple(output.shape))
    print("Branch output channels:", model.out_channels_per_branch)

    assert output.shape == (1, 2592, 2, 7)
    print("MSCFF smoke test passed.")
