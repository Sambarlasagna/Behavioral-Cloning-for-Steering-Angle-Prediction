import torch
import torch.nn as nn
import timm


class ViTLSTMSteering(nn.Module):
    """Temporal Vision Transformer + LSTM for continuous steering prediction.

    Encodes a sequence of T frames (B, T, 3, 224, 224) using a shared ViT backbone,
    then models temporal road dynamics across frames with an LSTM.
    """

    def __init__(
        self,
        backbone_name: str = "vit_tiny_patch16_224",
        pretrained: bool = True,
        lstm_hidden: int = 128,
        lstm_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        embed_dim = self.backbone.num_features

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(lstm_hidden),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, T, C, H, W)
        b, t, c, h, w = x_seq.shape
        x_flat = x_seq.reshape(b * t, c, h, w)
        feats = self.backbone(x_flat)  # (B*T, embed_dim)
        feats_seq = feats.reshape(b, t, -1)  # (B, T, embed_dim)

        lstm_out, _ = self.lstm(feats_seq)  # (B, T, lstm_hidden)
        last_hidden = lstm_out[:, -1, :]    # (B, lstm_hidden)
        return self.head(last_hidden)

