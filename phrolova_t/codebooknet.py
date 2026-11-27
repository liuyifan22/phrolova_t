"""CodebookNet: classifies a character piece into the finite codebook.

A CIFAR-style ResNet-18 (3x3 stem, no max-pool; 13M parameters) maps a 32 x 32 crop to a softmax over 3,548 classes:
the 3,500 common characters (Level 1 of the Table of General Standard Chinese Characters), 47 symbols (digits, Latin
letters, punctuation) and `<junk>` (the last class: "this piece is not one character"). The full distribution
q(c | x) is kept for decoding, together with the 512-d penultimate feature used by GlyphBank.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import CROP, CTX, VIEW


def conv_bn(ci, co, s=1):
    return nn.Sequential(nn.Conv2d(ci, co, 3, s, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


class Block(nn.Module):
    def __init__(self, ci, co, s):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, s, 1, bias=False)
        self.b1 = nn.BatchNorm2d(co)
        self.c2 = nn.Conv2d(co, co, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(co)
        self.sc = (None if (s == 1 and ci == co)
                   else nn.Sequential(nn.Conv2d(ci, co, 1, s, bias=False), nn.BatchNorm2d(co)))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.sc is None else self.sc(x)), inplace=True)


class CodebookNet(nn.Module):
    """CIFAR-style ResNet: 32 -> 32 -> 16 -> 8 -> 4, global average pool, linear head over the codebook."""

    def __init__(self, n_cls, depths=(2, 2, 2, 2), width=64, in_ch=3):
        super().__init__()
        ws = [width, 2 * width, 4 * width, 8 * width]
        self.stem = conv_bn(in_ch, width)
        layers, ci = [], width
        for i, (d, co) in enumerate(zip(depths, ws)):
            for j in range(d):
                layers.append(Block(ci, co, 2 if (j == 0 and i > 0) else 1))
                ci = co
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(ci, n_cls)

    def features(self, x):
        return torch.flatten(F.adaptive_avg_pool2d(self.layers(self.stem(x)), 1), 1)

    def forward(self, x):
        return self.fc(self.features(x))


def load_codebooknet(path, device="cpu"):
    """-> (net, vocab). vocab[-1] is `<junk>`."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = CodebookNet(len(ck["vocab"]), tuple(ck.get("depths", (2, 2, 2, 2))), ck.get("width", 64))
    net.load_state_dict(ck["model"])
    return net.eval().to(device), ck["vocab"]


def view(x):
    """[B, 3, 32, 32] float crops over CTX em -> the central VIEW em, resampled to 32 x 32 and standardised."""
    B = x.shape[0]
    th = torch.zeros(B, 2, 3, device=x.device)
    th[:, 0, 0] = VIEW / CTX
    th[:, 1, 1] = VIEW / CTX
    x = F.grid_sample(x, F.affine_grid(th, (B, 3, CROP, CROP), align_corners=False), mode="bilinear",
                      padding_mode="border", align_corners=False)
    return (x - 0.5) / 0.25


@torch.no_grad()
def classify(net, crops):
    """crops: list of 32 x 32 x 3 uint8 RGB crops (geometry.crop_piece). -> (probabilities [B, C], features [B, 512]),
    both float32 on the network's device. Runs in full fp32 (no autocast), as the released results were computed."""
    dev = next(net.parameters()).device
    x = torch.from_numpy(np.stack(crops)).to(dev).permute(0, 3, 1, 2).float() / 255.0
    f = net.features(view(x)).float()
    return F.softmax(net.fc(f).float(), 1), f
