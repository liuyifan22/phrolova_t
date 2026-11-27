r"""GlyphBank verifier: mine neighbour pairs, train P(same character | two pieces), evaluate (GPU).

pairs     Mines pairs the way GlyphBank uses them: per document, each target's top 24 neighbours by distribution
          similarity (Bhattacharyya coefficient of the CodebookNet distributions) plus its top 8 by feature cosine,
          among same-size pieces (other targets of the same height) and the library (fingerprints at the target's
          height). Training documents (--mode train) get a random role split per document (large share 0.1, 0.25,
          0.25 or 0.5; library from the l and m versions); evaluation documents (--mode eval) use role(sid, 0.25)
          and the l version only, as GlyphBank does at test time.
          -> pairs.npz: a, b (global piece indices), y (same character), sd, sf (the two similarities), kind
             (0 same-size, 1 library), h (target height), rank (by sd; 255 = mined by feature cosine only), doc.
train     Trains phrolova_t.glyphbank.Verifier on the pairs: random polarity flip of both crops, shift / scale jitter
          (verifier_input), BCE, AdamW with 1k warm-up and cosine decay. Checkpoint selection by AP on --select
          pairs of the first --val set.
          -> <out>/best.pt and last.pt ({model, width, side, feat}), <out>/log.jsonl.
evaluate  Scores a checkpoint on pair sets: AUC / AP (and those of the distribution similarity alone), precision and
          recall at 0.5, per kind and for the top-10 neighbours; calibration.

Pair sets are given as <feature prefix>:<pairs.npz>, relative to --data.

  python training/train_verifier.py pairs --feat features/train --mode train --out features/pairs_train.npz
  python training/train_verifier.py pairs --feat features/dev --mode eval --split dev --out features/pairs_dev.npz
  python training/train_verifier.py train --data features --train train:pairs_train.npz --val dev:pairs_dev.npz \
      --steps 60000 --width 32 --feat-in --out runs/glyphbank_verifier
"""
import argparse
import json
import math
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from glyphbank_data import Feat, crop_files, feature_files, role, to_gpu
from phrolova_t.glyphbank import Verifier, side_features, verifier_input

KD, KF = 24, 8          # neighbours per target and kind: by distribution similarity, plus by feature cosine


# ------------------------------------------------------------------ pairs
def flat_pieces(rows):
    idx, gt, h = [], [], []
    for r in rows:
        for j in range(r["nf"]):
            idx.append(r["f0"] + j)
            gt.append(r["piece_gt"][j])
            h.append(r["h"])
    return np.array(idx, np.int64), np.array(gt, np.int64), np.array(h, np.int64)


@torch.no_grad()
def embeds(X, W, b, idx, dev):
    f = torch.from_numpy(X[idx]).to(dev).float()
    ed = F.normalize(torch.softmax(f @ W.T + b, 1).sqrt(), dim=1)
    return ed, F.normalize(f, dim=1)


@torch.no_grad()
def mine(ed_t, ef_t, ed_o, ef_o, valid):
    """valid [nt, no]. -> (ti, oj, sd, sf, rank by sd) for the top KD by sd plus the top KF by sf, or None."""
    Sd, Sf = ed_t @ ed_o.T, ef_t @ ef_o.T
    Sd = torch.where(valid, Sd, torch.full_like(Sd, -9.0))
    Sf = torch.where(valid, Sf, torch.full_like(Sf, -9.0))
    kd, kf = min(KD, Sd.shape[1]), min(KF, Sd.shape[1])
    if kd == 0:
        return None
    nd = Sd.topk(kd, 1).indices
    sel = torch.zeros_like(Sd, dtype=torch.bool)
    sel.scatter_(1, nd, True)
    sel.scatter_(1, Sf.topk(kf, 1).indices, True)
    sel &= valid
    rank = torch.full_like(Sd, 255.0)
    rank.scatter_(1, nd, torch.arange(kd, device=Sd.device, dtype=Sd.dtype)[None].expand(len(nd), kd))
    ti, oj = sel.nonzero(as_tuple=True)
    return ti, oj, Sd[ti, oj], Sf[ti, oj], rank[ti, oj]


def cmd_pairs(a):
    dev = a.device
    Fs = Feat(a.feat, crops=False)
    W, b = torch.from_numpy(Fs.W).to(dev), torch.from_numpy(Fs.b).to(dev)
    by = defaultdict(list)
    for r in Fs.rows:
        by[(r["doc"], r["ver"])].append(r)
    docs = sorted(Fs.docs)
    if a.mode == "eval" and a.split != "all":
        docs = [d for d in docs if (d % 5 == 0) == (a.split == "dev")]
    rng = np.random.default_rng(a.seed)
    out = defaultdict(list)
    t0 = time.time()
    for n_d, d in enumerate(docs):
        srows = by.get((d, "s"), [])
        if a.mode == "eval":
            frac, seed = 0.25, 0
        else:
            frac, seed = float(rng.choice([0.1, 0.25, 0.25, 0.5])), int(rng.integers(1 << 30))
        rl = {s: role(s, frac, seed) for s in {r["id"] for r in srows}}
        small_rows = [r for r in srows if rl[r["id"]] == "s"]
        hs = srows[0]["h"] if srows else 0
        vers = [f"l>{hs}"] + ([f"m>{hs}"] if a.mode == "train" else [])
        lib_rows = [r for v in vers for r in by.get((d, v), []) if rl.get(r["id"]) == "l"]
        ti_, tg, th = flat_pieces(small_rows)
        if len(ti_) < 2:
            continue
        li_, lg, lh = flat_pieces(lib_rows)
        ed_t, ef_t = embeds(Fs.X, W, b, ti_, dev)
        th_t = torch.from_numpy(th).to(dev)
        same = th_t[:, None] == th_t[None, :]
        same.fill_diagonal_(False)
        kinds = [(0, ti_, tg, ed_t, ef_t, same)]
        if len(li_):
            lib_valid = th_t[:, None] == torch.from_numpy(lh).to(dev)[None]
            kinds.append((1, li_, lg) + embeds(Fs.X, W, b, li_, dev) + (lib_valid,))
        for kind, oi_, og, ed_o, ef_o, valid in kinds:
            m = mine(ed_t, ef_t, ed_o, ef_o, valid)
            if m is None:
                continue
            ti, oj, sd, sf, rk = (x.cpu().numpy() for x in m)
            ga, gb = tg[ti], og[oj]
            out["a"].append(ti_[ti].astype(np.int32))
            out["b"].append(oi_[oj].astype(np.int32))
            out["y"].append(((ga == gb) & (ga >= 0)).astype(np.uint8))
            out["sd"].append(sd.astype(np.float16))
            out["sf"].append(sf.astype(np.float16))
            out["kind"].append(np.full(len(ti), kind, np.uint8))
            out["h"].append(th[ti].astype(np.uint8))
            out["rank"].append(np.minimum(rk, 255).astype(np.uint8))
            out["doc"].append(np.full(len(ti), d, np.int32))
        if (n_d + 1) % 200 == 0:
            print(f"{n_d + 1}/{len(docs)} docs, {sum(len(x) for x in out['y'])} pairs, {time.time() - t0:.0f} s",
                  flush=True)
    res = {k: np.concatenate(v) for k, v in out.items()}
    np.savez(a.out, **res)
    y = res["y"]
    for k in (0, 1):
        m = res["kind"] == k
        top10 = m & (res["rank"] < 10)
        print(f"kind {'library' if k else 'same-size'}: {m.sum()} pairs, positive {y[m].mean():.3f}; "
              f"in top-10 {top10.sum()}, positive {y[top10].mean() if top10.any() else 0:.3f}")
    print("total", len(y), "pairs ->", a.out)


# ------------------------------------------------------------------ training
def load_set(spec, data, dev, feat=False):
    """-> (crops [N, 32, 32] uint8 on dev, features [N, 512] or None, pair columns on dev)."""
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
    prefix, pairs = spec.split(":")
    prefix = Path(data) / prefix
    C = to_gpu(crop_files(prefix), dev)
    X = to_gpu(feature_files(prefix), dev) if feat else None
    if X is not None:
        assert len(C) == len(X)
    z = np.load(Path(data) / pairs)
    P = {k: (torch.from_numpy(z[k]).to(dev).long() if k in ("a", "b", "doc") else torch.from_numpy(z[k]).to(dev))
         for k in z.files}
    return C, X, P


def auc_ap(score, y):
    o = np.argsort(-score, kind="stable")
    y = y[o].astype(np.float64)
    tp = np.cumsum(y)
    P, N = tp[-1], len(y) - tp[-1]
    auc = float(((1 - y) * tp).sum() / (P * N)) if P and N else float("nan")   # correctly ordered (pos, neg) pairs
    ap = float((tp / np.arange(1, len(y) + 1))[y > 0].mean()) if P else float("nan")
    return auc, ap


@torch.no_grad()
def evaluate(model, C, X, P, bs=8192):
    model.eval()
    n, out = len(P["y"]), []
    for i in range(0, n, bs):
        ix = torch.arange(i, min(n, i + bs), device=C.device)
        ia, ib = P["a"][ix], P["b"][ix]
        with torch.autocast("cuda", torch.bfloat16):
            lo = model(verifier_input(C[ia]), verifier_input(C[ib]), side_features(P, ix),
                       *((X[ia], X[ib]) if X is not None else ()))
        out.append(lo.float())
    lo = torch.cat(out)
    y = P["y"].float()
    p, yy, sd = torch.sigmoid(lo).cpu().numpy(), y.cpu().numpy(), P["sd"].float().cpu().numpy()
    kind, rank = P["kind"].cpu().numpy(), P["rank"].cpu().numpy()
    res = {"loss": float(F.binary_cross_entropy_with_logits(lo, y))}
    for name, m in (("all", np.ones_like(yy, bool)), ("same", kind == 0), ("lib", kind == 1), ("top10", rank < 10)):
        if m.sum() == 0 or yy[m].sum() == 0:
            continue
        auc, ap = auc_ap(p[m], yy[m])
        bauc, bap = auc_ap(sd[m], yy[m])
        sel = m & (p > 0.5)
        res[name] = {"n": int(m.sum()), "pos": round(float(yy[m].mean()), 4), "auc": round(auc, 4), "ap": round(ap, 4),
                     "dist_auc": round(bauc, 4), "dist_ap": round(bap, 4),
                     "prec@0.5": round(float(yy[sel].mean()), 4) if sel.any() else None,
                     "rec@0.5": round(float(yy[sel].sum() / yy[m].sum()), 4)}
    bins = np.minimum((p * 10).astype(int), 9)
    res["calib"] = [[round(float(p[bins == k].mean()), 3), round(float(yy[bins == k].mean()), 3),
                     int((bins == k).sum())] for k in range(10) if (bins == k).any()]
    model.train()
    return res


def checkpoint(model, a):
    return {"model": model.state_dict(), "width": a.width, "side": not a.no_side, "feat": a.feat_in}


def cmd_train(a):
    dev = a.device
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Ct, Xt, Pt = load_set(a.train, a.data, dev, a.feat_in)
    vals = {Path(s.split(":")[1]).stem: load_set(s, a.data, dev, a.feat_in) for s in a.val}
    n = len(Pt["y"])
    print(f"train pairs {n}, positive {Pt['y'].float().mean():.3f}, crops {len(Ct)}", flush=True)
    model = Verifier(a.width, not a.no_side, a.feat_in).to(dev).to(memory_format=torch.channels_last)
    print("parameters", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    steps = a.steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    log = open(out / "log.jsonl", "a")
    best, t0, perm, pi = -1, time.time(), torch.randperm(n, device=dev), 0
    for step in range(steps):
        if pi + a.bs > n:
            perm, pi = torch.randperm(n, device=dev), 0
        ix = perm[pi:pi + a.bs]
        pi += a.bs
        ia, ib = Pt["a"][ix], Pt["b"][ix]
        ca, cb = Ct[ia], Ct[ib]
        sw = torch.rand(len(ix), device=dev) < 0.5          # joint polarity flip
        ca = torch.where(sw[:, None, None], 255 - ca, ca)
        cb = torch.where(sw[:, None, None], 255 - cb, cb)
        side = side_features(Pt, ix)
        if a.side_drop > 0:   # hide the similarities sometimes, so that the pixels carry the decision
            keep = (torch.rand(len(ix), 1, device=dev) > a.side_drop).float()
            side = torch.cat([side[:, :2] * keep, side[:, 2:]], 1)
        with torch.autocast("cuda", torch.bfloat16):
            lo = model(verifier_input(ca, True), verifier_input(cb, True), side,
                       *((Xt[ia], Xt[ib]) if Xt is not None else ()))
        loss = F.binary_cross_entropy_with_logits(lo.float(), Pt["y"][ix].float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 200 == 0:
            el = time.time() - t0
            print(f"step {step + 1}/{steps} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{el / (step + 1) * 1000:.0f} ms/step, eta {el / (step + 1) * (steps - step - 1) / 60:.0f} min",
                  flush=True)
        if (step + 1) % a.eval_every == 0 or step + 1 == steps:
            rec = {"step": step + 1, "time": round(time.time() - t0), "train_loss": round(loss.item(), 4)}
            for name, (Cv, Xv, Pv) in vals.items():
                rec[name] = evaluate(model, Cv, Xv, Pv)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            score = rec[list(vals)[0]][a.select]["ap"]
            print(json.dumps({k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ("loss", "all", "top10")
                                                                     if kk in v}) for k, v in rec.items()}), flush=True)
            torch.save(checkpoint(model, a), out / "last.pt")
            if score > best:
                best = score
                torch.save(checkpoint(model, a), out / "best.pt")
    print(f"done; best {a.select} AP {best}", flush=True)


def cmd_evaluate(a):
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model = Verifier(ck["width"], ck["side"], ck["feat"])
    model.load_state_dict(ck["model"])
    model.to(a.device)
    for s in a.val:
        C, X, P = load_set(s, a.data, a.device, ck["feat"])
        print(s, json.dumps(evaluate(model, C, X, P)), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pairs", help="mine neighbour pairs of a feature set")
    p.add_argument("--feat", required=True, help="feature prefix (extract_doc_features.py --out)")
    p.add_argument("--mode", choices=["train", "eval"], default="train")
    p.add_argument("--split", default="dev", choices=["dev", "test", "all"], help="eval: documents of this split")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True, help="pairs .npz")
    t = sp.add_parser("train", help="train the verifier")
    t.add_argument("--data", default="features", help="directory of the feature sets and pairs")
    t.add_argument("--train", required=True, help="<feature prefix>:<pairs.npz>, relative to --data")
    t.add_argument("--val", nargs="+", required=True, help="validation pair sets, same form")
    t.add_argument("--out", default="runs/glyphbank_verifier", help="run directory")
    t.add_argument("--width", type=int, default=32)
    t.add_argument("--no-side", action="store_true", help="no side features (pixels only)")
    t.add_argument("--side-drop", type=float, default=0.0, help="hide the two similarities with this probability")
    t.add_argument("--feat-in", action="store_true", help="also feed both pieces' CodebookNet features")
    t.add_argument("--select", default="top10", help="checkpoint selection: AP on this subset of the first val set")
    t.add_argument("--steps", type=int, default=40000)
    t.add_argument("--bs", type=int, default=2048)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--eval-every", type=int, default=2000)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cuda")
    e = sp.add_parser("evaluate", help="score a verifier checkpoint on pair sets")
    e.add_argument("--data", default="features")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--val", nargs="+", required=True, help="<feature prefix>:<pairs.npz>, relative to --data")
    e.add_argument("--device", default="cuda")
    a = ap.parse_args()
    {"pairs": cmd_pairs, "train": cmd_train, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
