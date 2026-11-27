"""Build CutNet training strips and targets from a synthetic set.

Each text line of each low-resolution image becomes a strip like geometry.line_strip: 1.6 em tall around the line
centre, resampled to 24 px (15 px per em), from 1 em before the line, but padded to a fixed width of 400 px. Lines
that do not fit are skipped. Targets per strip column:
  cut     1 inside the gap between two neighbouring cells and at the outer edges, Gaussian edges (sigma 1 px);
  centre  Gaussian (sigma 0.08 em) at every character centre.

Input: a synthetic set directory (see build_char_crops.py). Samples --start .. --start + --n of index.jsonl are used.
Output: <out>/shard_XXXX.npz with x (N, 24, 400, 3) uint8, cut and cen (N, 400) float16, and <out>/shard_XXXX.json
with one record per strip (sid, file, line, h, cells_px: true cell intervals in strip px, types, font, stroke).

  python training/build_line_strips.py --set synth/train --n 40000 --out build/lines_train
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from phrolova_t.geometry import PX_EM, STRIP_H

W = 400   # strip width (px)


def strip(img, cy, em, x_left):
    """The band of height 1.6 em centred at cy, from x_left, resampled to STRIP_H x W."""
    k = em / PX_EM
    M = np.float32([[k, 0, x_left + 0.5 * k - 0.5], [0, k, cy - 0.8 * em + 0.5 * k - 0.5]])
    return cv2.warpAffine(img, M, (W, STRIP_H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def targets(cells_px):
    """Soft cut / centre targets for cell intervals given in strip px."""
    xs = np.arange(W) + 0.5
    cut = np.zeros(W, np.float32)
    cen = np.zeros(W, np.float32)
    edges = [(cells_px[0][0], cells_px[0][0])]
    edges += [(a[1], b[0]) for a, b in zip(cells_px[:-1], cells_px[1:])]
    edges.append((cells_px[-1][1], cells_px[-1][1]))
    for g0, g1 in edges:
        lo, hi = min(g0, g1), max(g0, g1)
        d = np.maximum(0, np.maximum(lo - xs, xs - hi))
        cut = np.maximum(cut, np.exp(-0.5 * (d / 1.0) ** 2))
    s = 0.08 * PX_EM
    for a, b in cells_px:
        cen = np.maximum(cen, np.exp(-0.5 * ((xs - (a + b) / 2) / s) ** 2))
    return cut, cen


def work(job):
    set_dir, sids, out, shard = job
    npz, meta_f = out / f"shard_{shard:04d}.npz", out / f"shard_{shard:04d}.json"
    if npz.exists() and meta_f.exists():
        return len(json.loads(meta_f.read_text()))
    X, CUT, CEN, META = [], [], [], []
    for sid in sids:
        m = json.loads((set_dir / "gt" / f"{sid}.json").read_text())
        for ver in m["lr"]:
            img = cv2.imread(str(set_dir / ver["file"]), cv2.IMREAD_COLOR)[:, :, ::-1]
            lines = {}
            for c, b in zip(m["chars"], ver["chars_cell_lr"]):
                lines.setdefault(c["line"], []).append((c, b))
            for li, it in lines.items():
                b0 = it[0][1]
                em = b0[3] - b0[1]
                cy = (b0[1] + b0[3]) / 2
                x_left = b0[0] - 1.0 * em
                k = PX_EM / em
                cells_px = [((b[0] - x_left) * k, (b[2] - x_left) * k) for _, b in it]
                if cells_px[-1][1] > W - 2:
                    continue
                X.append(strip(img, cy, em, x_left))
                cut, cen = targets(cells_px)
                CUT.append(cut)
                CEN.append(cen)
                META.append({"sid": sid, "file": ver["file"], "line": li, "h": ver["target_char_h"],
                             "cells_px": [[round(a, 2), round(b, 2)] for a, b in cells_px],
                             "types": [c["type"] for c, _ in it], "font": m["font"]["file"],
                             "stroke": m["stroke"]["width"] > 0})
    tmp = out / f"tmp_{shard:04d}.npz"
    np.savez_compressed(tmp, x=np.stack(X), cut=np.stack(CUT).astype(np.float16), cen=np.stack(CEN).astype(np.float16))
    tmp.rename(npz)
    meta_f.write_text(json.dumps(META, ensure_ascii=False))   # written last: marks the shard as done
    return len(X)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, help="synthetic set directory (index.jsonl, gt/, images)")
    ap.add_argument("--n", type=int, required=True, help="number of samples")
    ap.add_argument("--start", type=int, default=0, help="first sample")
    ap.add_argument("--out", required=True, help="output directory for the shards")
    ap.add_argument("--per-shard", type=int, default=250, help="samples per shard")
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    set_dir, out = Path(a.set), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = [json.loads(ln)["id"] for ln in open(set_dir / "index.jsonl")][a.start:a.start + a.n]
    jobs = [(set_dir, ids[i:i + a.per_shard], out, k) for k, i in enumerate(range(0, len(ids), a.per_shard))]
    with Pool(a.workers) as pool:
        n = sum(pool.imap_unordered(work, jobs))
    print(set_dir.name, "lines", n)


if __name__ == "__main__":
    main()
