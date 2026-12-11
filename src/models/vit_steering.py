import torch
import torch.nn as nn
import timm


class ViTSteering(nn.Module):
    """Single-frame Vision Transformer for continuous steering prediction.

    Input: (B, 3, 224, 224) ImageNet-normalized RGB road crop.
    Output: (B, 1) predicted steering angle.
    """

    def __init__(
        self,
        backbone_name: str = "vit_tiny_patch16_224",
        pretrained: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        embed_dim = self.backbone.num_features

        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)  # (B, embed_dim)
        return self.head(features)

