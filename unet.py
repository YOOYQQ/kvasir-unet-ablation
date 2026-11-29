import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch),
        )

    def forward(self, x):
        return self.pool_conv(x)


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)               # It scales up the x dimensions first (e.g., from 16x16 to 32x32)
        x = torch.cat([skip, x], dim=1)  # Then it concatenates it with the skip connection of the same dimensions
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, out_classes=1):
        super().__init__()
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)

        self.bottleneck = Down(512, 1024)

        self.up1 = Up(1024, 512)
        self.up2 = Up(512, 256)
        self.up3 = Up(256, 128)
        self.up4 = Up(128, 64)

        self.outc = nn.Conv2d(64, out_classes, kernel_size=1)

    def forward(self, x, debug=False):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        b = self.bottleneck(x4)

        d1 = self.up1(b, x4)
        d2 = self.up2(d1, x3)
        d3 = self.up3(d2, x2)
        d4 = self.up4(d3, x1)

        out = self.outc(d4)

        if debug:
            print("x1:", x1.shape)
            print("x2:", x2.shape)
            print("x3:", x3.shape)
            print("x4:", x4.shape)
            print("bottleneck:", b.shape)
            print("d1:", d1.shape)
            print("d2:", d2.shape)
            print("d3:", d3.shape)
            print("d4:", d4.shape)
            print("out:", out.shape)

        return out


if __name__ == "__main__":
    model = UNet(in_channels=3, out_classes=1)
    x = torch.randn(2, 3, 256, 256)
    out = model(x, debug=True)
    print("Final shape:", out.shape)  # Expected: torch.Size([2, 1, 256, 256])