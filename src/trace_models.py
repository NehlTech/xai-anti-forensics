"""Model and metric definitions copied verbatim from notebooks/colab_eval_v16_test.ipynb
(the notebook that produced results/joint_v16_masked_r2_test_results.json)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


def conv(in_ch, out_ch, dilation=1):
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=dilation, dilation=dilation), nn.GroupNorm(8, out_ch))


class VGGBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = conv(in_ch, out_ch)
        self.conv2 = conv(out_ch, out_ch)
        self.conv3 = conv(out_ch, out_ch)
        self.relu = nn.LeakyReLU(0.1)

    def forward(self, x):
        return self.relu(self.conv3(self.relu(self.conv2(self.relu(self.conv1(x))))))


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.vgg = VGGBlock(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        feat = self.vgg(x)
        return self.pool(feat), feat


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = conv(in_ch, out_ch)
        self.relu = nn.LeakyReLU(0.1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.relu(self.conv(x))


class DilatedConvGroup(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.convs = nn.ModuleList([conv(channels, channels, dilation=r) for r in [2, 4, 8, 16]])
        self.relu = nn.LeakyReLU(0.1)

    def forward(self, x):
        for c in self.convs:
            x = self.relu(c(x))
        return x


class Concealer(nn.Module):
    def __init__(self, base_ch=32, eps=0.1):
        super().__init__()
        self.eps = eps
        self.down1 = DownBlock(3, base_ch)
        self.down2 = DownBlock(base_ch, base_ch * 2)
        self.down3 = DownBlock(base_ch * 2, base_ch * 4)
        self.bridge = DilatedConvGroup(base_ch * 4)
        self.up3 = UpBlock(base_ch * 4, base_ch * 4)
        self.up2 = UpBlock(base_ch * 8, base_ch * 2)
        self.up1 = UpBlock(base_ch * 4, base_ch)
        self.out_conv = nn.Conv2d(base_ch * 2, 3, 3, padding=1)
        nn.init.normal_(self.out_conv.weight, std=1e-3)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x):
        d1, s1 = self.down1(x)
        d2, s2 = self.down2(d1)
        d3, s3 = self.down3(d2)
        b = self.bridge(d3)
        u3 = torch.cat([self.up3(b), s3], dim=1)
        u2 = torch.cat([self.up2(u3), s2], dim=1)
        u1 = torch.cat([self.up1(u2), s1], dim=1)
        self.raw = self.out_conv(u1)
        return torch.tanh(self.raw) * self.eps


class Supervisor(nn.Module):
    """The target localiser (U-Net, ResNet-34 encoder)."""
    def __init__(self):
        super().__init__()
        self.model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1, activation=None)

    def forward(self, x):
        return self.model(x)


def attack(concealer, x, m):
    """Mask-gated attack: the change is zero outside the forged region by construction."""
    d = concealer(x)
    return torch.clamp(x + m * d, 0, 1), d


def f1_score(prob, m):
    pb = (prob > 0.5).float()
    tp = (pb * m).sum(); fp = (pb * (1 - m)).sum(); fn = ((1 - pb) * m).sum()
    p = tp / (tp + fp + 1e-8); r = tp / (tp + fn + 1e-8)
    return float(2 * p * r / (p + r + 1e-8))


def recall_inside(prob, m):
    return float(((prob > 0.5).float() * m).sum() / (m.sum() + 1e-8))


def false_alarm_area(prob, m):
    return float(((prob > 0.5).float() * (1 - m)).sum() / ((1 - m).sum() + 1e-8))


def psnr_from(diff):
    mse = float((diff ** 2).mean())
    return 10 * np.log10(1.0 / mse) if mse > 1e-12 else 99.0
