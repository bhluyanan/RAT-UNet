import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
import torch.nn as nn
import torch.optim as optim
import os



class ChannelAttention(nn.Module):
    def __init__(self, in_planes, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.shared_mlp = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_planes // reduction, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.shared_mlp(self.avg_pool(x))
        max_out = self.shared_mlp(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x_cat))


class CBAM(nn.Module):
    def __init__(self, in_planes, reduction=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, reduction)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        out = x * self.ca(x)
        out = out * self.sa(out)
        return out


class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(input_dim + hidden_dim, hidden_dim * 4, kernel_size, padding=padding)

    def forward(self, x, h_prev, c_prev):
        combined = torch.cat([x, h_prev], dim=1)
        gates = self.conv(combined)
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i); f = torch.sigmoid(f)
        o = torch.sigmoid(o); g = torch.tanh(g)
        c = f * c_prev + i * g
        h = o * torch.tanh(c)
        return h, c




class UNetConvLSTM(nn.Module):
    def __init__(self, in_channels=6, out_channels=2, T_in=3, T_out=3):
        super().__init__()
        self.T_in = T_in
        self.T_out = T_out

        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
                nn.ReLU(inplace=True)
            )

        # Shared U-Net encoder
        self.enc1 = conv_block(in_channels, 64)
        self.enc2 = conv_block(64, 128)
        self.enc3 = conv_block(128, 256)
        self.pool = nn.MaxPool2d(2)


        self.convlstm = ConvLSTMCell(input_dim=256, hidden_dim=256, kernel_size=3)

        # Decoder
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = conv_block(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = conv_block(128, 64)
        self.out_conv = nn.Conv2d(64, out_channels, kernel_size=1)

        # Attention for skip connections
        self.att1 = CBAM(64)
        self.att2 = CBAM(128)

    def forward(self, x_seq):
        # x_seq: [B, T_in, 6, 40, 40]
        B, T, C, H, W = x_seq.shape


        e1_seq, e2_seq, e3_seq = [], [], []

        for t in range(T):
            x = x_seq[:, t]  # [B, 6, 40, 40]
            e1 = self.enc1(x)
            e1_att = self.att1(e1)

            e2 = self.enc2(self.pool(e1))
            e2_att = self.att2(e2)

            e3 = self.enc3(self.pool(e2))

            e1_seq.append(e1_att)
            e2_seq.append(e2_att)
            e3_seq.append(e3)

        # ConvLSTM over time
        h, c = torch.zeros_like(e3_seq[0]), torch.zeros_like(e3_seq[0])
        outputs = []
        for t in range(self.T_out):

            h, c = self.convlstm(e3_seq[-1], h, c)
            d2 = self.up2(h)
            d2 = torch.cat([d2, e2_seq[-1]], dim=1)
            d2 = self.dec3(d2)

            d1 = self.up1(d2)
            d1 = torch.cat([d1, e1_seq[-1]], dim=1)
            d1 = self.dec2(d1)

            out = self.out_conv(d1)
            outputs.append(out)

        out_seq = torch.stack(outputs, dim=1)  # [B, T_out, 2, 40, 40]
        return out_seq