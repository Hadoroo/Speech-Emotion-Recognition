from __future__ import annotations

import torch
import torch.nn as nn


class GlobalFeatureFusionGMLP(nn.Module):
    """
    Global feature fusion block (gMLP), based on Section 3.3 and Fig. 4.

    Input/output:
        (B, C, N) -> (B, C, N)

    Paper-described flow:
        Norm & FC (N -> 4N)
        -> GELU
        -> split into Z1 and Z2
        -> Norm + Conv1x1 on Z2
        -> element-wise gate: Z1 * f(Z2)
        -> FC projection (back to N)
        -> residual addition

    Implementation interpretations:
        - LayerNorm is used for the unspecified normalization layers.
        - The expanded 4N dimension is split into two equal 2N parts.
        - Conv1d(2N, 2N, kernel_size=1) is applied to the Z2 feature axis.
        - The final FC maps 2N back to N so residual addition is possible.
    """

    def __init__(
        self,
        feature_dim: int,
        norm_eps: float = 1e-5,
        conv_bias: bool = True,
        fc_bias: bool = True,
    ) -> None:
        super().__init__()

        if feature_dim < 1:
            raise ValueError("feature_dim must be >= 1.")

        self.feature_dim = feature_dim
        expanded_dim = 4 * feature_dim
        split_dim = 2 * feature_dim

        self.norm = nn.LayerNorm(feature_dim, eps=norm_eps)
        self.fc_expand = nn.Linear(feature_dim, expanded_dim, bias=fc_bias)
        self.activation = nn.GELU()

        self.gate_norm = nn.LayerNorm(split_dim, eps=norm_eps)
        self.gate_conv = nn.Conv1d(
            in_channels=split_dim,
            out_channels=split_dim,
            kernel_size=1,
            bias=conv_bias,
        )
        self.fc_project = nn.Linear(split_dim, feature_dim, bias=fc_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"Expected input (B, C, N), got {tuple(x.shape)}."
            )
        if x.shape[-1] != self.feature_dim:
            raise ValueError(
                f"Expected last dimension {self.feature_dim}, "
                f"got {x.shape[-1]}."
            )

        residual = x

        z = self.activation(self.fc_expand(self.norm(x)))
        z1, z2 = torch.chunk(z, chunks=2, dim=-1)

        gate = self.gate_norm(z2)
        gate = self.gate_conv(gate.transpose(1, 2)).transpose(1, 2)

        update = self.fc_project(z1 * gate)
        return residual + update


class GlobalFeatureFusion(nn.Module):
    """
    Adapter for MSCFF feature maps shaped (B, C, H, W).

    The spatial dimensions are flattened to N=H*W for gMLP, then restored.
    Output shape is identical to input shape.
    """

    def __init__(
        self,
        channels: int,
        height: int,
        width: int,
    ) -> None:
        super().__init__()

        if min(channels, height, width) < 1:
            raise ValueError("channels, height, and width must be >= 1.")

        self.channels = channels
        self.height = height
        self.width = width
        self.sequence_length = height * width

        self.gmlp = GlobalFeatureFusionGMLP(
            feature_dim=self.sequence_length
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                "Expected feature map (B,C,H,W), "
                f"got {tuple(x.shape)}."
            )

        expected = (self.channels, self.height, self.width)
        actual = tuple(x.shape[1:])
        if actual != expected:
            raise ValueError(
                f"Expected feature map dimensions {expected}, got {actual}."
            )

        batch_size = x.shape[0]
        flattened = x.reshape(
            batch_size, self.channels, self.sequence_length
        )
        fused = self.gmlp(flattened)
        return fused.reshape(
            batch_size, self.channels, self.height, self.width
        )


class GlobalFeatureFusionClassifier(nn.Module):
    """
    Complete paper-baseline head: gMLP followed by an MLP classifier.

    Input:
        MSCFF feature map, e.g. (B, 2592, 2, 7).

    Flow:
        MSCFF feature map
        -> gMLP global feature fusion
        -> flatten
        -> configurable fully connected classifier
        -> class logits

    The paper states that the reshaped gMLP output is fed to a fully
    connected classification network, but does not specify its hidden
    dimensions or dropout configuration. Therefore these are configurable
    implementation choices.

    No Softmax is applied here. Use CrossEntropyLoss with the returned
    logits, as it performs the log-softmax operation internally.
    """

    def __init__(
        self,
        channels: int,
        height: int,
        width: int,
        num_classes: int,
        classifier_hidden_dims: tuple[int, ...] = (256,),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        if num_classes < 2:
            raise ValueError("num_classes must be >= 2.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if any(dim < 1 for dim in classifier_hidden_dims):
            raise ValueError("All classifier hidden dimensions must be >= 1.")

        self.channels = channels
        self.height = height
        self.width = width
        self.num_classes = num_classes
        self.feature_dim = channels * height * width

        self.global_feature_fusion = GlobalFeatureFusion(
            channels=channels,
            height=height,
            width=width,
        )
        
        self.backbone_bn = nn.BatchNorm2d(channels)

        layers: list[nn.Module] = []
        in_features = self.feature_dim

        for hidden_dim in classifier_hidden_dims:
            layers.extend([
                nn.Linear(in_features, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_features = hidden_dim

        layers.append(nn.Linear(in_features, num_classes))
        self.classifier = nn.Sequential(*layers)

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, C, H, W) MSCFF feature map.
            return_features:
                False -> return class logits (B, num_classes).
                True  -> return (logits, fused_feature_map).

        Returns:
            Logits only, or logits and the gMLP output feature map.
        """
        if x.ndim != 4:
            raise ValueError(
                "Expected MSCFF feature map (B,C,H,W), "
                f"got {tuple(x.shape)}."
            )

        # Batch normalization after MSCFF
        x = self.backbone_bn(x)

        # Global feature fusion through gMLP
        fused_map = self.global_feature_fusion(x)

        # Classification
        flattened = fused_map.flatten(start_dim=1)
        logits = self.classifier(flattened)

        if return_features:
            return logits, fused_map
        return logits


if __name__ == "__main__":
    torch.manual_seed(42)

    # Current MDFE + MSCFF configuration:
    # MSCFF output = (B, 2592, 2, 7).
    model = GlobalFeatureFusionClassifier(
        channels=2592,
        height=2,
        width=7,
        num_classes=6,
        classifier_hidden_dims=(256,),
        dropout=0.2,
    )

    x = torch.randn(2, 2592, 2, 7, requires_grad=True)
    logits, fused_features = model(x, return_features=True)

    print("Input shape         :", tuple(x.shape))
    print("Fused feature shape :", tuple(fused_features.shape))
    print("Logits shape        :", tuple(logits.shape))

    assert fused_features.shape == x.shape
    assert logits.shape == (2, 6)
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
    print("gMLP + classifier smoke test passed.")
