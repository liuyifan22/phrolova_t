"""H2L cuts: CutNet training strips from unlabelled game video, labelled by native-resolution reading (GPU).

Lines of the given videos that are large in the recording (em >= --min-em, default 12 px) and on which our
native-resolution reading agrees exactly with PP-OCR (agree.py) are shrunk to --k random line heights in [4.5, 9] px
(INTER_AREA, random sub-pixel phase, JPEG q 55-90). Each copy becomes a CutNet strip (24 x 400, 15 px per em, from
1 em before the PP-OCR box, as at inference) with per-column cut / centre targets from the native cuts: inner cell
boundaries are the native cut positions, the outer ones the ink extent of the first / last piece (+- 0.04 em).
Copies whose cells do not fit in the strip are dropped. No hand labels are used.

WARNING: never pass a benchmark video; list every TinyHanzi video with --exclude.

Output (one shard):
  shard_XXXX.npz   x (N, 24, 400, 3) uint8 strips, cut and cen (N, 400) float16 targets
  shard_XXXX.json  per strip: vid, frame, text, h (line height after the shrink), q (JPEG quality), em_native,
                   cells_px (character cells in strip px), types (hanzi / digit / latin / punct per character)

  python data/h2l/h2l_cuts.py --root h2l_videos --videos v02,v03 --exclude v01 --out h2l/cuts --shard 0
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from data.h2l.agree import VideoLines, add_args, char_type, read_native, resolve_videos, shrink_copy
from phrolova_t.geometry import PX_EM, STRIP_H
from phrolova_t.reader import Reader

STRIP_W = 400      # training strips are padded to a fixed width


def strip(img, cy, em, x_left):
    """The band centred at cy (1.6 em tall) from x_left, resampled to 15 px per em: STRIP_H x STRIP_W."""
    k = em / PX_EM
    M = np.float32([[k, 0, x_left + 0.5 * k - 0.5], [0, k, cy - 0.8 * em + 0.5 * k - 0.5]])
    return cv2.warpAffine(img, M, (STRIP_W, STRIP_H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def targets(cells_px):
    """Per strip column: cut = 1 inside the gaps between neighbouring cells and at the outer edges (Gaussian edges,
    sigma 1 px); centre = Gaussian (sigma 0.08 em) at every cell centre."""
    xs = np.arange(STRIP_W) + 0.5
    cut = np.zeros(STRIP_W, np.float32)
    cen = np.zeros(STRIP_W, np.float32)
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


def ink_extent(gray, y0, y1, a, b):
    """Columns [a, b) of the band y0..y1 that carry ink (|horizontal gradient| > 15% of the piece maximum)."""
    ya, yb, xa, xb = int(max(0, y0)), int(np.ceil(y1)), int(max(1, np.floor(a))), int(np.ceil(b))
    band = gray[ya:yb, xa - 1:xb + 1]
    if band.shape[1] < 3 or band.shape[0] < 2:
        return a, b
    p = np.abs(np.diff(band, axis=1)).sum(0)
    on = np.nonzero(p > 0.15 * p.max())[0] if p.max() > 0 else []
    if not len(on):
        return a, b
    return xa - 1 + on[0], xa - 1 + on[-1] + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap, k=3, min_em=12.0)
    a = ap.parse_args()
    vids = resolve_videos(a.root, a.videos, a.exclude)
    reader = Reader(a.cutnet, a.cutnet_box, a.codebooknet, a.device)
    vocab = set(reader.vocab)
    rng = np.random.default_rng(1000 + a.shard)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    X, CUT, CEN, META = [], [], [], []
    st = {"lines": 0, "cand": 0, "accepted": 0}
    for vid in vids:
        lines = VideoLines(a.root, vid, vocab, a, st)
        for c in lines:
            img = c["image"]()
            hit = read_native(reader, reader.cut, img, c)
            if hit is None:
                continue
            bx, segs = hit
            lines.accepted(c["text"])
            t, x0, x1 = c["text"], c["x0"], c["x1"]
            emr, cyr = bx[3] - bx[1], (bx[1] + bx[3]) / 2
            gimg = img.mean(2).astype(np.float32)
            cells = [list(s) for s in segs]
            cells[0][0] = ink_extent(gimg, bx[1], bx[3], *segs[0])[0] - 0.04 * emr
            cells[-1][1] = ink_extent(gimg, bx[1], bx[3], *segs[-1])[1] + 0.04 * emr
            types = [char_type(ch) for ch in t]
            for _ in range(a.k):
                small, em_t, r, ox, oy, q = shrink_copy(img, x0, x1, cyr, emr, rng)
                em_l, cy_l = emr * r, (cyr - oy) * r
                xl = (x0 - ox) * r - 1.0 * em_l          # the strip starts 1 em before the PP-OCR box
                k = PX_EM / em_l
                cpx = [(((c0 - ox) * r - xl) * k, ((c1 - ox) * r - xl) * k) for c0, c1 in cells]
                if cpx[-1][1] > STRIP_W - 2 or cpx[0][0] < 0:
                    continue
                X.append(strip(small, cy_l, em_l, xl))
                cu, ce = targets(cpx)
                CUT.append(cu)
                CEN.append(ce)
                META.append({"vid": vid, "frame": c["frame"], "text": t, "h": round(em_t, 2), "q": q,
                             "em_native": round(float(emr), 2),
                             "cells_px": [[round(u, 2), round(v, 2)] for u, v in cpx], "types": types})
        print(vid, st, len(X), flush=True)
    if not X:
        raise SystemExit(f"no line accepted: {st}")
    tmp = out / f"tmp_{a.shard:04d}.npz"
    np.savez_compressed(tmp, x=np.stack(X), cut=np.stack(CUT).astype(np.float16), cen=np.stack(CEN).astype(np.float16))
    tmp.rename(out / f"shard_{a.shard:04d}.npz")
    (out / f"shard_{a.shard:04d}.json").write_text(json.dumps(META, ensure_ascii=False), encoding="utf-8")
    print("done", st, len(X), flush=True)


if __name__ == "__main__":
    main()
