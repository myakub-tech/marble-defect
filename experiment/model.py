import torch
import torch.nn as nn
from torchvision import models


class ResNetEncoder(nn.Module):
    def __init__(self, freeze=True):
        super().__init__()
        resnet = models.resnet18(weights="IMAGENET1K_V1")

        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.layer1 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        if freeze:
            for p in self.parameters():
                p.requires_grad = False
            # Unfreeze only the deepest block
            for p in self.layer4.parameters():
                p.requires_grad = True

    def forward(self, x):
        c1 = self.layer0(x)   # 64
        c2 = self.layer1(c1)  # 64
        c3 = self.layer2(c2)  # 128
        c4 = self.layer3(c3)  # 256
        c5 = self.layer4(c4)  # 512
        return c1, c2, c3, c4, c5


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNetResNet18Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ResNetEncoder(freeze=True)

        self.dec4 = DecoderBlock(512, 256, 128)
        self.dec3 = DecoderBlock(128, 128, 64)
        self.dec2 = DecoderBlock(64, 64, 32)
        self.dec1 = DecoderBlock(32, 64, 16)

        self.out = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):
        c1, c2, c3, c4, c5 = self.encoder(x)

        d4 = self.dec4(c5, c4)
        d3 = self.dec3(d4, c3)
        d2 = self.dec2(d3, c2)
        d1 = self.dec1(d2, c1)

        return self.out(d1)  # logits (no sigmoid)



class UNetResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ResNetEncoder()
        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64)
        self.dec1 = DecoderBlock(64, 64, 32)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        c1, c2, c3, c4, c5 = self.encoder(x)
        d4 = self.dec4(c5, c4)
        d3 = self.dec3(d4, c3)
        d2 = self.dec2(d3, c2)
        d1 = self.dec1(d2, c1)
        return torch.sigmoid(self.out(d1))
