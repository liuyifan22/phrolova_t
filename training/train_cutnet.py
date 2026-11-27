r"""Train CutNet: line strip (3 x 24 x W) -> per-column logits of [cut, centre], optionally with the box head.

Trained with BCE against the soft targets of build_line_strips.py. GPU-side augmentation: vertical shift (+-0.12 em)
and vertical scale (+-10%) of the strip for imprecise line boxes, channel permutation, inversion, contrast, noise.
--iso: a wrong box height rescales the strip in both axes (its px per em comes from the box height), so the strip and
its targets are also scaled isotropically (log-uniform within +- --iso-scale) and shifted along the line (+-0.3 em).
--box-head adds the regression of the line-box error (vertical centre offset, log em ratio) under that jitter.

Input: <data>/<set>_{x,cut,cen}.npy for every --train-sets prefix (assemble.py lines) and the validation set.
--rates resamples the sets per epoch (< 1 subsamples, > 1 oversamples with replacement), e.g. to mix H2L strips
into the synthetic ones. --init fine-tunes a trained CutNet.
Output: <out>/model.pt ({model, width, d1, box_head}, saved every epoch) and <out>/log.jsonl.

  python training/train_cutnet.py --data data --iso --width 64 --d1 192 --epochs 10 \
      --train-sets lines_train,lines_train2 --out runs/cutnet_synth
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from phrolova_t.cutnet import BOX_SCALE, CutNet

JIT = {"iso_scale": 0.15, "yshift": 0.12}


def box_targets(th):
    """Where the true line sits in the jittered strip: centre offset (normalised strip coordinates, +-1 = +-0.8 box em)
    and log(true em / box em), divided by BOX_SCALE."""
    syt, ty = th[:, 1, 1], th[:, 1, 2]
    return torch.stack([-ty / syt, -torch.log(syt)], 1) / BOX_SCALE


def prep(xb, train, y=None, iso=False):
    """uint8 strips [B, H, W, 3] -> standardised [B, 3, H, W] on the GPU; train: jitter (and the targets y with it).
    Returns (x, y, affine theta of the jitter or None)."""
    x = xb.cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    B, _, H, W = x.shape
    th = None
    if train:
        dev = x.device
        sy = 1 + (torch.rand(B, device=dev) * 2 - 1) * 0.10
        ty = (torch.rand(B, device=dev) * 2 - 1) * (JIT["yshift"] / 0.8)
        th = torch.zeros(B, 2, 3, device=dev)
        th[:, 0, 0] = 1
        th[:, 1, 1] = sy
        th[:, 1, 2] = ty
        if iso:
            s = torch.exp((torch.rand(B, device=dev) * 2 - 1) * np.log(1 + JIT["iso_scale"]))
            tx = (torch.rand(B, device=dev) * 2 - 1) * (0.3 * 15 / (W / 2))                  # +-0.3 em
            th[:, 0, 0] = s
            th[:, 1, 1] = sy * s
            th[:, 0, 2] = tx + (s - 1) * (1 - 15 * 2 / W)                                   # line start near 1 em
        g = F.affine_grid(th, (B, 3, H, W), align_corners=False)
        x = F.grid_sample(x, g, mode="bilinear", padding_mode="border", align_corners=False)
        if y is not None and iso:
            thy = torch.zeros(B, 2, 3, device=dev)
            thy[:, 0, 0] = th[:, 0, 0]
            thy[:, 0, 2] = th[:, 0, 2]
            thy[:, 1, 1] = 1
            gy = F.affine_grid(thy, (B, 2, 1, W), align_corners=False)
            y = F.grid_sample(y[:, :, None], gy, mode="bilinear", padding_mode="zeros", align_corners=False)[:, :, 0]
        if torch.rand(1).item() < 0.5:
            x = x[:, torch.randperm(3, device=dev)]
        inv = (torch.rand(B, 1, 1, 1, device=dev) < 0.2).float()
        x = inv * (1 - x) + (1 - inv) * x
        c = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.3
        m = x.mean((1, 2, 3), keepdim=True)
        x = ((x - m) * c + m).clamp(0, 1)
        x = (x + torch.randn_like(x) * torch.rand(B, 1, 1, 1, device=dev) * 0.04).clamp(0, 1)
    return (x - 0.5) / 0.25, y, th


class Concat:
    """Several memory-mapped arrays indexed as one; batches are sorted global indices (repeats allowed)."""

    def __init__(self, arrs):
        self.arrs = arrs
        self.offs = np.cumsum([0] + [len(x) for x in arrs])

    def __getitem__(self, b):
        parts = []
        for k, arr in enumerate(self.arrs):
            sel = b[(b >= self.offs[k]) & (b < self.offs[k + 1])] - self.offs[k]
            if len(sel):
                parts.append(arr[sel])
        return np.concatenate(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="directory with the assembled line arrays")
    ap.add_argument("--out", default="runs/cutnet", help="run directory")
    ap.add_argument("--train-sets", default="lines_train", help="comma list of prefixes <prefix>_{x,cut,cen}.npy")
    ap.add_argument("--val-set", default="lines_val", help="validation prefix")
    ap.add_argument("--rates", default="", help="comma list, one per train set: samples per epoch / set size "
                    "(< 1 subsamples, > 1 oversamples with replacement); default 1 each")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=500, help="warm-up steps")
    ap.add_argument("--width", type=int, default=48, help="channels of the first 2-D stage")
    ap.add_argument("--d1", type=int, default=160, help="channels of the 1-D stage")
    ap.add_argument("--iso", action="store_true", help="isotropic scale and x-shift augmentation (strip + targets)")
    ap.add_argument("--iso-scale", type=float, default=0.15, help="isotropic scale jitter (log-uniform, +-)")
    ap.add_argument("--yshift", type=float, default=0.12, help="vertical shift jitter (em, +-)")
    ap.add_argument("--box-head", action="store_true", help="also regress the line-box error")
    ap.add_argument("--box-weight", type=float, default=0.1, help="weight of the box-head MSE loss")
    ap.add_argument("--init", default="", help="start from this CutNet checkpoint (fine-tuning)")
    a = ap.parse_args()
    JIT["iso_scale"], JIT["yshift"] = a.iso_scale, a.yshift
    D, run = Path(a.data), Path(a.out)
    run.mkdir(parents=True, exist_ok=True)
    sets = a.train_sets.split(",")
    X, CUT, CEN = (Concat([np.load(D / f"{t}_{k}.npy", mmap_mode="r") for t in sets]) for k in ("x", "cut", "cen"))
    offs = X.offs
    VX, VC, VE = (np.load(D / f"{a.val_set}_{k}.npy") for k in ("x", "cut", "cen"))
    net = CutNet(a.width, a.d1, a.box_head).cuda()
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cuda", weights_only=False)["model"])
    rates = [float(r) for r in a.rates.split(",")] if a.rates else [1.0] * len(sets)

    def epoch_index(ep):
        rg = np.random.default_rng(ep)
        parts = []
        for k, r in enumerate(rates):
            n = int(offs[k + 1] - offs[k])
            m = int(round(n * r))
            parts.append(offs[k] + (rg.permutation(n)[:m] if r <= 1 else rg.integers(0, n, m)))
        return rg.permutation(np.concatenate(parts))

    def targets(cut, cen):
        return torch.stack([torch.from_numpy(v.astype(np.float32)) for v in (cut, cen)], 1).cuda()

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    N = len(epoch_index(0))
    spe = N // a.bs
    total = spe * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * s / total)))
    log = open(run / "log.jsonl", "a")
    log.write(json.dumps({"event": "start", "N": N, "params": sum(p.numel() for p in net.parameters()),
                          "args": vars(a), "time": time.time()}) + "\n")
    log.flush()
    for ep in range(a.epochs):
        idx = epoch_index(ep)
        net.train()
        t0, tl = time.time(), 0.0
        for i in range(0, N - a.bs + 1, a.bs):
            b = np.sort(idx[i:i + a.bs])
            x, y, th = prep(torch.from_numpy(X[b]), True, targets(CUT[b], CEN[b]), iso=a.iso)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(x)
            if a.box_head:
                lo, rg = out
                loss = (F.binary_cross_entropy_with_logits(lo.float(), y)
                        + a.box_weight * F.mse_loss(rg.float(), box_targets(th)))
            else:
                loss = F.binary_cross_entropy_with_logits(out.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item()
        net.eval()
        vl, nb, box_err = 0.0, 0, []
        with torch.no_grad():
            for i in range(0, len(VX), 512):
                y = targets(VC[i:i + 512], VE[i:i + 512])
                x, _, _ = prep(torch.from_numpy(VX[i:i + 512]), False)
                out = net(x)
                vl += F.binary_cross_entropy_with_logits((out[0] if a.box_head else out).float(), y).item()
                nb += 1
                if a.box_head:   # box error under random jitter: mean abs error in (em, log ratio) units
                    torch.manual_seed(i)
                    xj, _, th = prep(torch.from_numpy(VX[i:i + 512]), True, y, iso=a.iso)
                    box_err.append((net(xj)[1].float() - box_targets(th)).abs().mean(0) * BOX_SCALE)
        rec = {"event": "epoch", "epoch": ep + 1, "train_loss": tl / spe, "val_loss": vl / nb, "sec": time.time() - t0}
        if box_err:
            e = torch.stack(box_err).mean(0)
            rec["val_box_mae_centre"], rec["val_box_mae_logem"] = float(e[0]), float(e[1])
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)
        torch.save({"model": net.state_dict(), "width": a.width, "d1": a.d1, "box_head": a.box_head}, run / "model.pt")


if __name__ == "__main__":
    main()
