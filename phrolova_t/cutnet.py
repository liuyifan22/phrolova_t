"""CutNet: cuts a text line into character pieces.

A small CNN reads the line strip (3 x 24 x W, 15 px per em), collapses the height and runs dilated 1-D convolutions
along the line (receptive field about +-2 em). It predicts, for every strip column, the probability of a cut and of a
character centre; pieces lie between peaks of the cut probability.

The box variant (`box_head=True`, checkpoint `cutnet_box.pt`) also regresses the error of the line box (vertical centre
offset and log em ratio): at 5 px a detector's box is never exact, so the box is refined before cutting.
"""
import numpy as np
import torch
import torch.nn as nn

from .geometry import PX_EM, line_strip

BOX_SCALE = 0.15   # the box head predicts (centre offset in +-0.8 em units, log em ratio) / BOX_SCALE


class CutNet(nn.Module):
    def __init__(self, width=48, d1=160, box_head=False):
        super().__init__()
        self.box_head = box_head

        def cb(ci, co):
            return nn.Sequential(nn.Conv2d(ci, co, 3, 1, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))
        w = width
        self.f2 = nn.Sequential(cb(3, w), cb(w, w), nn.MaxPool2d((2, 1)),             # 24 -> 12
                                cb(w, 2 * w), cb(2 * w, 2 * w), nn.MaxPool2d((2, 1)),  # 12 -> 6
                                cb(2 * w, d1), cb(d1, d1), nn.MaxPool2d((2, 1)),       # 6 -> 3
                                nn.Conv2d(d1, d1, (3, 1)), nn.BatchNorm2d(d1), nn.ReLU(inplace=True))
        self.f1 = nn.ModuleList([nn.Sequential(nn.Conv1d(d1, d1, 5, 1, 2 * dl, dilation=dl, bias=False),
                                               nn.BatchNorm1d(d1), nn.ReLU(inplace=True)) for dl in (1, 2, 4, 8, 1)])
        self.out = nn.Conv1d(d1, 2, 1)
        if box_head:
            self.reg = nn.Sequential(nn.Linear(2 * d1, 128), nn.ReLU(inplace=True), nn.Linear(128, 2))

    def forward(self, x):
        h = self.f2(x)[:, :, 0]            # B x C x W
        for blk in self.f1:
            h = h + blk(h)
        if self.box_head:
            return self.out(h), self.reg(torch.cat([h.mean(-1), h.amax(-1)], 1))
        return self.out(h)                 # B x 2 x W: logits of [cut, centre]


def load_cutnet(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = CutNet(ck["width"], ck["d1"], ck["box_head"])
    net.load_state_dict(ck["model"])
    return net.eval().to(device)


@torch.no_grad()
def cut_probs(net, img, y0, y1, xa, xb, device="cpu"):
    """Per strip column p(cut) and p(centre) for the line (xa, y0, xb, y1) of `img`."""
    s, x_left, k = line_strip(img, y0, y1, xa, xb)
    x = torch.from_numpy(s).permute(2, 0, 1)[None].float().to(device) / 255.0
    out = net((x - 0.5) / 0.25)
    reg = None
    if isinstance(out, tuple):
        out, reg = out
        reg = (reg[0].float() * BOX_SCALE).cpu().numpy()
    p = torch.sigmoid(out)[0].cpu().numpy()
    return {"cut": p[0], "cen": p[1], "x_left": x_left, "k": k, "em": y1 - y0, "xa": xa, "xb": xb, "reg": reg}


def refine_box(net, img, x0, y0, x1, y1, iters=2, device="cpu"):
    """Correct the vertical centre and the em of a rough line box with the box head."""
    for _ in range(iters):
        pr = cut_probs(net, img, y0, y1, x0, x1, device)
        if pr["reg"] is None:
            break
        dc, lr = pr["reg"]
        em = y1 - y0
        cy = (y0 + y1) / 2 + float(dc) * 0.8 * em
        em2 = em * float(np.exp(np.clip(lr, -0.4, 0.4)))
        y0, y1 = cy - em2 / 2, cy + em2 / 2
    return x0, y0, x1, y1


def slice_peaks(pr, thr=0.5, min_sep_em=0.3):
    """Cut at the middle of every run of p(cut) > thr (at its peak for short runs); drop pieces without a centre
    peak (empty gaps). Returns [(x_start, x_end)] in image pixels."""
    c = pr["cut"]
    on = c > thr
    cuts, i = [], 0
    while i < len(c):
        if on[i]:
            j = i
            while j < len(c) and on[j]:
                j += 1
            cuts.append(i + int(np.argmax(c[i:j])) if j - i < 0.5 * PX_EM else (i + j - 1) / 2)
            i = j
        else:
            i += 1
    kept = []
    for x in cuts:
        if kept and x - kept[-1] < min_sep_em * PX_EM:
            continue
        kept.append(x)
    segs = [(a, b) for a, b in zip(kept[:-1], kept[1:]) if pr["cen"][int(a):int(b) + 1].max() > 0.3]
    return [(pr["x_left"] + (a + 0.5) * pr["k"], pr["x_left"] + (b + 0.5) * pr["k"]) for a, b in segs]
