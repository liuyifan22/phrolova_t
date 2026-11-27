r"""Train CodebookNet (CIFAR-style ResNet-18) on 32 x 32 character crops: softmax over the whole codebook.

Input: <data>/<prefix>_{x,y,h}.npy for every --train-prefix (assemble.py chars / concat), the validation set
<data>/<val-prefix>_{x,y,h,typ}.npy and <data>/vocab.json. Arrays are memory-mapped.

GPU-side augmentation mimics cutting errors and rendering variety: the crop covers 1.6 em and the network sees the
central 1.3 em (codebooknet.view) after a random centre shift (up to --shift-x em across, --shift-y em up or down),
scale +-12% and aspect +-6%; then channel permutation, inversion (p 0.2), brightness / contrast and Gaussian noise.

H2L fine-tuning: --init starts from a trained CodebookNet; --mix <prefix>:<share>[,...] fills that share of every
batch from another array set (e.g. the H2L crops of unlabelled video, assemble.py h2l), cycling through a permutation
of it; --val-extra <prefix> also scores that set at every validation (logged as x_<prefix>_*).

Output: <out>/model.pt ({model, vocab, width, depths}, every epoch), <out>/last.pt (optimiser state: an interrupted
run resumes from it) and <out>/log.jsonl.

  python training/train_codebooknet.py --data data --train-prefix trainbig --steps 571168 \
      --shift-x 0.06 --shift-y 0.05 --out runs/codebooknet_synth
"""
import argparse
import json
import math
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from phrolova_t.codebooknet import CodebookNet
from phrolova_t.geometry import CROP, CTX, VIEW


class Pool:
    """Several (x, y, h) array sets addressed by one global index."""

    def __init__(self, sets):
        self.sets = sets
        self.off = np.cumsum([0] + [len(s[1]) for s in sets])

    def __len__(self):
        return int(self.off[-1])

    def get(self, b):
        b = np.sort(b)
        src = np.searchsorted(self.off, b, side="right") - 1
        parts = [[a[b[src == k] - self.off[k]] for a in s] for k, s in enumerate(self.sets) if (src == k).any()]
        return [np.concatenate([p[i] for p in parts]) for i in range(3)]


def n_mixed(mixes, bs):
    return sum(int(round(m[1] * bs)) for m in mixes)


def batches(pool, idx, bs, q, stop, mixes=()):
    """Producer thread. mixes = [(pool, share, permutation)]: that share of each batch comes from that pool."""
    m = n_mixed(mixes, bs)
    for k, i in enumerate(range(0, len(idx) - (bs - m) + 1, bs - m)):
        if stop.is_set():
            return
        x, y, h = pool.get(idx[i:i + bs - m])
        for mp, share, perm in mixes:
            n = int(round(share * bs))
            j = (k * n) % len(perm)
            xe, ye, he = mp.get(np.take(perm, range(j, j + n), mode="wrap"))
            x, y, h = np.concatenate([x, xe]), np.concatenate([y, ye]), np.concatenate([h, he])
        q.put((torch.from_numpy(x).pin_memory(), torch.from_numpy(y.astype(np.int64)).pin_memory(),
               torch.from_numpy(h.astype(np.float32)).pin_memory()))
    q.put(None)


def augment(xb, train, sx=0.15, sy=0.10):
    """uint8 crops [B, 32, 32, 3] -> standardised network input [B, 3, 32, 32] (central VIEW em, jittered if train)."""
    x = xb.cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    B, dev = x.shape[0], x.device
    s0 = VIEW / CTX
    th = torch.zeros(B, 2, 3, device=dev)
    if train:
        sc = s0 * (1 + (torch.rand(B, device=dev) * 2 - 1) * 0.12)
        asp = 1 + (torch.rand(B, device=dev) * 2 - 1) * 0.06
        th[:, 0, 0] = sc * asp
        th[:, 1, 1] = sc / asp
        th[:, 0, 2] = (torch.rand(B, device=dev) * 2 - 1) * sx / (CTX / 2)
        th[:, 1, 2] = (torch.rand(B, device=dev) * 2 - 1) * sy / (CTX / 2)
    else:
        th[:, 0, 0] = s0
        th[:, 1, 1] = s0
    g = F.affine_grid(th, (B, 3, CROP, CROP), align_corners=False)
    x = F.grid_sample(x, g, mode="bilinear", padding_mode="border", align_corners=False)
    if train:
        perm = torch.randperm(3, device=dev)
        if torch.rand(1).item() < 0.5:
            x = x[:, perm]
        inv = (torch.rand(B, 1, 1, 1, device=dev) < 0.2).float()
        x = inv * (1 - x) + (1 - inv) * x
        c = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.3
        b = (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.15
        m = x.mean((1, 2, 3), keepdim=True)
        x = ((x - m) * c + m + b).clamp(0, 1)
        x = (x + torch.randn_like(x) * torch.rand(B, 1, 1, 1, device=dev) * 0.04).clamp(0, 1)
    return (x - 0.5) / 0.25


@torch.no_grad()
def evaluate(model, data, n_cls, max_n=None):
    """Top-1 / top-5 / NLL by height band and type, and 10-bin calibration counts, on data = {x, y, h, typ}."""
    model.eval()
    x, y, h, typ = data["x"], data["y"], data["h"], data["typ"]
    n = len(y) if max_n is None else min(max_n, len(y))
    junk = n_cls - 1
    tot = {}
    for i in range(0, n, 2048):
        j = min(n, i + 2048)
        yb = torch.from_numpy(y[i:j].astype(np.int64)).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = model(augment(torch.from_numpy(x[i:j]), False).contiguous(memory_format=torch.channels_last)).float()
        lp = F.log_softmax(lo, 1)
        top5 = lo.topk(5, 1).indices
        hb = torch.from_numpy(h[i:j].astype(np.int64)).cuda()
        tb = torch.from_numpy(typ[i:j].astype(np.int64)).cuda()
        band = torch.where(hb <= 8, 0, torch.where(hb <= 13, 1, 2))
        ok1 = (top5[:, 0] == yb).float()
        ok5 = (top5 == yb[:, None]).any(1).float()
        nll = -lp.gather(1, yb[:, None])[:, 0]
        conf = lp.exp().max(1).values
        for name, mk in [("all", yb != junk), ("b05_08", (yb != junk) & (band == 0)),
                         ("b09_13", (yb != junk) & (band == 1)), ("b14_20", (yb != junk) & (band == 2)),
                         ("hanzi", tb == 0), ("nonhanzi", (tb > 0) & (tb < 4)), ("junk", yb == junk)]:
            t = tot.setdefault(name, [0, 0.0, 0.0, 0.0, torch.zeros(10), torch.zeros(10)])
            t[0] += int(mk.sum())
            t[1] += float(ok1[mk].sum())
            t[2] += float(ok5[mk].sum())
            t[3] += float(nll[mk].sum())
            if name == "all":
                bi = (conf[mk] * 10).clamp(max=9.999).long().cpu()
                t[4] += torch.bincount(bi, minlength=10).float()
                t[5] += torch.bincount(bi, weights=ok1[mk].cpu(), minlength=10).float()
    out = {k: {"n": t[0], "top1": t[1] / t[0], "top5": t[2] / t[0], "nll": t[3] / t[0]} for k, t in tot.items() if t[0]}
    model.train()
    return out, tot["all"][4].tolist(), tot["all"][5].tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="directory with the assembled crop arrays and vocab.json")
    ap.add_argument("--out", default="runs/codebooknet", help="run directory")
    ap.add_argument("--train-prefix", default="train", help="comma list of training array sets <prefix>_{x,y,h}.npy")
    ap.add_argument("--val-prefix", default="val", help="validation arrays <prefix>_{x,y,h,typ}.npy")
    ap.add_argument("--width", type=int, default=64, help="ResNet base width")
    ap.add_argument("--depths", default="2,2,2,2", help="blocks per ResNet stage")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=0, help="total optimisation steps (overrides --epochs)")
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=0, help="warm-up steps (default min(2000, total / 20))")
    ap.add_argument("--shift-x", type=float, default=0.15, help="max horizontal centre shift (em)")
    ap.add_argument("--shift-y", type=float, default=0.10, help="max vertical centre shift (em)")
    ap.add_argument("--val-every", type=int, default=2000, help="quick validation (100k crops) every N steps")
    ap.add_argument("--init", default="", help="start from this CodebookNet checkpoint (fine-tuning)")
    ap.add_argument("--mix", default="", help="<prefix>:<share>[,...]: share of each batch drawn from that array set")
    ap.add_argument("--val-extra", default="", help="also score <prefix>_{x,y,h,typ}.npy at each validation")
    a = ap.parse_args()
    run, D = Path(a.out), Path(a.data)
    run.mkdir(parents=True, exist_ok=True)
    load = lambda pre, keys: {k: np.load(D / f"{pre}_{k}.npy", mmap_mode="r") for k in keys}  # noqa: E731
    val = load(a.val_prefix, ("x", "y", "h", "typ"))
    extra = load(a.val_extra, ("x", "y", "h", "typ")) if a.val_extra else None
    pool = Pool([list(load(pre, ("x", "y", "h")).values()) for pre in a.train_prefix.split(",")])
    mix = []
    for spec in filter(None, a.mix.split(",")):
        pre, share = spec.split(":")
        mix.append((Pool([list(load(pre, ("x", "y", "h")).values())]), float(share)))
    vocab = json.loads((D / "vocab.json").read_text())
    n_cls, depths = len(vocab), tuple(int(d) for d in a.depths.split(","))
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = CodebookNet(n_cls, depths, a.width).cuda().to(memory_format=torch.channels_last)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cuda", weights_only=False)["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    N = len(pool)
    steps_per_epoch = N // (a.bs - n_mixed(mix, a.bs))
    if a.steps:   # fixed budget: as many epochs as needed for this many steps
        epochs, total = math.ceil(a.steps / steps_per_epoch), a.steps
    else:
        epochs, total = a.epochs, steps_per_epoch * a.epochs
    warm = a.warmup or max(1, min(2000, total // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    start_ep, step = 0, 0
    if (run / "last.pt").exists():
        st = torch.load(run / "last.pt", map_location="cuda", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_ep, step = st["epoch"], st["step"]
        print("resumed from epoch", start_ep, flush=True)
    log = open(run / "log.jsonl", "a")

    def write(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()

    def validate(max_n=None):
        ev, cnt, cor = evaluate(model, val, n_cls, max_n)
        if extra is not None:
            ev.update({f"x_{a.val_extra}_{k}": v for k, v in evaluate(model, extra, n_cls)[0].items()})
        return ev, cnt, cor

    meta = {"event": "start", "params": sum(p.numel() for p in model.parameters()), "N_train": N, "n_cls": n_cls,
            "epochs": epochs, "total_steps": total, "args": vars(a), "time": time.time()}
    write(meta)
    print(meta, flush=True)
    for ep in range(start_ep, epochs):
        rng = np.random.default_rng(1000 + ep)
        idx = rng.permutation(N)
        q, stop = queue.Queue(maxsize=16), threading.Event()
        perms = [rng.permutation(len(mp)) for mp, _ in mix]
        mixes = [[(mp, sh, pm[k::4]) for (mp, sh), pm in zip(mix, perms)] for k in range(4)]
        ths = [threading.Thread(target=batches, args=(pool, idx[k::4], a.bs, q, stop, mixes[k]), daemon=True)
               for k in range(4)]
        for t in ths:
            t.start()
        done, t0, run_loss, run_acc, nb = 0, time.time(), 0.0, 0.0, 0
        while done < len(ths):
            if step >= total:
                stop.set()
                break
            item = q.get()
            if item is None:
                done += 1
                continue
            xb, yb, _ = item
            yb = yb.cuda(non_blocking=True)
            xin = augment(xb, True, a.shift_x, a.shift_y).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = model(xin)
            loss = F.cross_entropy(lo.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                run_loss += loss.item()
                run_acc += (lo.argmax(1) == yb).float().mean().item()
                nb += 1
            if step % 500 == 0:
                rec = {"event": "train", "epoch": ep, "step": step, "loss": run_loss / max(1, nb),
                       "acc": run_acc / max(1, nb), "lr": sched.get_last_lr()[0],
                       "img_per_s": 500 * a.bs / (time.time() - t0)}
                t0 = time.time()
                write(rec)
                print(rec, flush=True)
                run_loss = run_acc = 0.0
                nb = 0
            if step % a.val_every == 0:
                write({"event": "val_quick", "epoch": ep, "step": step, **validate(100_000)[0]})
        stop.set()
        ev, cnt, cor = validate()
        write({"event": "val", "epoch": ep + 1, "step": step, "calib_count": cnt, "calib_correct": cor, **ev})
        print({k: v["top1"] for k, v in ev.items()}, flush=True)
        torch.save({"model": model.state_dict(), "vocab": vocab, "width": a.width, "depths": depths}, run / "model.pt")
        st = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep + 1,
              "step": step}
        torch.save(st, run / "tmp.pt")
        os.replace(run / "tmp.pt", run / "last.pt")
    write({"event": "done", "time": time.time()})


if __name__ == "__main__":
    main()
