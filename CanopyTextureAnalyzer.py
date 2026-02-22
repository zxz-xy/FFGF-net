import torch
from torch import nn
import torch.nn.functional as F


class CanopyTextureAnalyzer(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, dilation=1)
        self.conv2 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=2, dilation=2)
        self.conv3 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=3, dilation=3)

        self.fusion = nn.Sequential(
            nn.Conv2d(192, 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, in_channels, kernel_size=1)  # 输出通道数与输入相同
        )

        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        f1 = F.relu(self.conv1(x))
        f2 = F.relu(self.conv2(x))
        f3 = F.relu(self.conv3(x))

        combined = torch.cat([f1, f2, f3], dim=1)
        texture_features = self.fusion(combined)

        gate_weights = self.gate(x)

        return x + self.alpha * gate_weights * texture_features