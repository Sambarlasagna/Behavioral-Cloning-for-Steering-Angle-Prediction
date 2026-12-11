import torch
import torch.nn as nn
import torch.nn.functional as F


class NvidiaModel(nn.Module):
    """NVIDIA End-to-End Behavioral Cloning CNN (Bojarski et al., 2016 variant).

    Expects input tensor of shape (B, 3, 66, 200) in YUV color space, normalized to [0, 1].
    Outputs continuous steering angle of shape (B, 1).
    """

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        # Spatial feature extractor: 3 strided 5x5 convs + 1 3x3 conv
        self.conv1 = nn.Conv2d(3, 24, kernel_size=5, stride=2)
        self.conv2 = nn.Conv2d(24, 36, kernel_size=5, stride=2)
        self.conv3 = nn.Conv2d(36, 48, kernel_size=5, stride=2)
        self.conv4 = nn.Conv2d(48, 64, kernel_size=3)

        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        # Regression head: 64 * 3 * 20 = 3840 features for (66, 200) input
        self.fc1 = nn.Linear(3840, 100)
        self.fc2 = nn.Linear(100, 50)
        self.fc3 = nn.Linear(50, 10)
        self.fc4 = nn.Linear(10, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.elu(self.conv1(x))
        x = F.elu(self.conv2(x))
        x = F.elu(self.conv3(x))
        x = F.elu(self.conv4(x))

        x = x.reshape(x.size(0), -1)
        x = self.dropout(x)
        x = F.elu(self.fc1(x))
        x = F.elu(self.fc2(x))
        x = F.elu(self.fc3(x))
        return self.fc4(x)

