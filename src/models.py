from typing import Iterable

import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(
        self,
        num_classes: int,
        dropout: float = 0.5,
        input_channels: int = 3,
    ) -> None:
        super().__init__()

        self.features = nn.Sequential(
            self._conv_block(input_channels, 32),
            nn.MaxPool2d(2),
            self._conv_block(32, 64),
            nn.MaxPool2d(2),
            self._conv_block(64, 128),
            nn.MaxPool2d(2),
            self._conv_block(128, 256),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    @staticmethod
    def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class ConditionalAutoencoder(nn.Module):
    def __init__(
        self,
        image_channels: int,
        num_classes: int,
        image_size: int,
        latent_dim: int = 128,
        base_channels: int = 32,
        class_embedding_dim: int = 32,
    ) -> None:
        super().__init__()

        if image_size % 16 != 0:
            raise ValueError("image_size harus habis dibagi 16 untuk autoencoder ini.")

        self.latent_dim = latent_dim
        self.feature_size = image_size // 16
        self.bottleneck_channels = base_channels * 8
        self.class_embedding = nn.Embedding(num_classes, class_embedding_dim)
        self.skip_dropout = nn.Dropout2d(p=0.10)

        self.stem = self._conv_refinement_block(image_channels, base_channels)
        self.down1 = self._encoder_block(base_channels, base_channels * 2)
        self.down2 = self._encoder_block(base_channels * 2, base_channels * 4)
        self.down3 = self._encoder_block(base_channels * 4, base_channels * 8)
        self.down4 = self._encoder_block(base_channels * 8, base_channels * 8)
        self.bottleneck = self._conv_refinement_block(
            base_channels * 8,
            base_channels * 8,
        )

        flattened_dim = (
            self.bottleneck_channels * self.feature_size * self.feature_size
        )

        self.to_latent = nn.Sequential(
            nn.Linear(flattened_dim + class_embedding_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )

        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim + class_embedding_dim, flattened_dim),
            nn.ReLU(inplace=True),
        )

        self.up1 = self._decoder_block(self.bottleneck_channels, base_channels * 8)
        self.fuse1 = self._fuse_block(base_channels * 16, base_channels * 8)
        self.up2 = self._decoder_block(base_channels * 8, base_channels * 4)
        self.fuse2 = self._fuse_block(base_channels * 8, base_channels * 4)
        self.up3 = self._decoder_block(base_channels * 4, base_channels * 2)
        self.fuse3 = self._fuse_block(base_channels * 4, base_channels * 2)
        self.up4 = self._decoder_block(base_channels * 2, base_channels)
        self.fuse4 = self._fuse_block(base_channels * 2, base_channels)

        self.output_head = nn.Sequential(
            self._conv_refinement_block(base_channels, base_channels),
            nn.Conv2d(base_channels, image_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    @staticmethod
    def _conv_refinement_block(
        in_channels: int,
        out_channels: int,
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    @staticmethod
    def _fuse_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    @staticmethod
    def _encoder_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    @staticmethod
    def _decoder_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def _encode_features(self, x: torch.Tensor):
        skip1 = self.stem(x)
        skip2 = self.down1(skip1)
        skip3 = self.down2(skip2)
        skip4 = self.down3(skip3)
        bottleneck = self.down4(skip4)
        bottleneck = self.bottleneck(bottleneck)
        return bottleneck, (skip1, skip2, skip3, skip4)

    def encode(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        bottleneck, _ = self._encode_features(x)
        features = bottleneck.flatten(start_dim=1)
        label_embedding = self.class_embedding(labels)
        latent = self.to_latent(torch.cat([features, label_embedding], dim=1))
        return latent

    def _merge_skip(
        self,
        x: torch.Tensor,
        skip: torch.Tensor | None,
        expected_channels: int,
    ) -> torch.Tensor:
        if skip is None:
            skip = x.new_zeros(
                x.size(0),
                expected_channels,
                x.size(2),
                x.size(3),
            )
        elif self.training:
            skip = self.skip_dropout(skip)
        return torch.cat([x, skip], dim=1)

    def decode(
        self,
        latent: torch.Tensor,
        labels: torch.Tensor,
        skip_features=None,
    ) -> torch.Tensor:
        label_embedding = self.class_embedding(labels)
        decoded = self.from_latent(torch.cat([latent, label_embedding], dim=1))
        decoded = decoded.view(
            -1,
            self.bottleneck_channels,
            self.feature_size,
            self.feature_size,
        )

        skip1 = skip2 = skip3 = skip4 = None
        if skip_features is not None:
            skip1, skip2, skip3, skip4 = skip_features

        x = self.up1(decoded)
        x = self.fuse1(self._merge_skip(x, skip4, self.bottleneck_channels))
        x = self.up2(x)
        x = self.fuse2(self._merge_skip(x, skip3, self.bottleneck_channels // 2))
        x = self.up3(x)
        x = self.fuse3(self._merge_skip(x, skip2, self.bottleneck_channels // 4))
        x = self.up4(x)
        x = self.fuse4(self._merge_skip(x, skip1, self.bottleneck_channels // 8))
        return self.output_head(x)

    def forward(self, x: torch.Tensor, labels: torch.Tensor):
        bottleneck, skip_features = self._encode_features(x)
        features = bottleneck.flatten(start_dim=1)
        label_embedding = self.class_embedding(labels)
        latent = self.to_latent(torch.cat([features, label_embedding], dim=1))
        reconstruction = self.decode(latent, labels, skip_features=skip_features)
        return reconstruction, latent

    def generate_from_reference(
        self,
        x: torch.Tensor,
        labels: torch.Tensor,
        noise_scale: float = 0.0,
    ):
        bottleneck, skip_features = self._encode_features(x)
        features = bottleneck.flatten(start_dim=1)
        label_embedding = self.class_embedding(labels)
        latent = self.to_latent(torch.cat([features, label_embedding], dim=1))

        if noise_scale > 0:
            latent = latent + torch.randn_like(latent) * noise_scale

        generated = self.decode(latent, labels, skip_features=skip_features)
        return generated, latent


def freeze_parameters(parameters: Iterable) -> None:
    for parameter in parameters:
        parameter.requires_grad = False


def build_pretrained_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = False,
):
    from torchvision import models

    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)

        if freeze_backbone:
            freeze_parameters(model.parameters())

        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    if model_name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)

        if freeze_backbone:
            freeze_parameters(model.parameters())

        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)

        if freeze_backbone:
            freeze_parameters(model.parameters())

        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Pretrained model '{model_name}' belum tersedia.")


def build_model(
    model_name: str,
    num_classes: int,
    dropout: float = 0.5,
    pretrained: bool = False,
    freeze_backbone: bool = False,
    input_channels: int = 3,
):
    if model_name == "simple_cnn":
        return SimpleCNN(
            num_classes=num_classes,
            dropout=dropout,
            input_channels=input_channels,
        )

    return build_pretrained_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    )


def build_autoencoder(config, num_classes: int) -> ConditionalAutoencoder:
    return ConditionalAutoencoder(
        image_channels=config.image_channels,
        num_classes=num_classes,
        image_size=config.image_size,
        latent_dim=config.ae_latent_dim,
        base_channels=config.ae_base_channels,
        class_embedding_dim=config.ae_class_embedding_dim,
    )
