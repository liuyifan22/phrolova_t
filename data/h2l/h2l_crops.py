"""H2L crops: CodebookNet training crops from unlabelled game video, labelled by native-resolution reading (GPU).

Line selection is the one of h2l_cuts.py (agree.py) with em >= --min-em (default 10 px). Each accepted line is shrunk
to --k random line heights in [4.5, 9] px (INTER_AREA, random sub-pixel phase, JPEG q 55-90) and then read the way
inference reads it:
  * the box is refined at low resolution (CutNet box head) from the PP-OCR box mapped to the shrunk image; when the
    refined em is implausible (outside 0.6-1.6 x the shrunk height) the mapped native box is used;
  * pieces come from the low-resolution cutter (--cutnet-lr). When it finds one piece per character and every piece
    centre lies within 0.3 em of the native cut centre mapped to the shrunk image, those pieces are used (source
    "lr"); otherwise the mapped native centres are used (source "nat");
  * each piece is cropped like inference (geometry.crop_piece: 32 x 32 over 1.6 em) at the box's centre line and em.
Labels are the PP-OCR characters. No hand labels are used.

WARNING: never pass a benchmark video; list every TinyHanzi video with --exclude.

Output (one shard):
  shard_XXXX.npz   x (N, 32, 32, 3) uint8 crops, y int16 (codebook index), h uint8 (line height after the shrink,
                   px), typ uint8 (0 hanzi, 1 punct, 2 digit, 3 latin), src uint8 (0 nat, 1 lr), line int32 (index
                   into the .json list)
  shard_XXXX.json  per accepted line: vid, frame, text, em_native, h (the shrink heights of its copies)

  python data/h2l/h2l_crops.py --root h2l_videos --videos v02 --exclude v01 --out h2l/crops --shard 1
"""
import argparse
import json
from pathlib import Path

import numpy as np

from data.common import CJK
from data.h2l.agree import VideoLines, add_args, read_native, resolve_videos, shrink_copy
from phrolova_t.cutnet import cut_probs, load_cutnet, refine_box, slice_peaks
from phrolova_t.geometry import crop_piece
from phrolova_t.reader import Reader


def typ(c):
    return 0 if CJK.match(c) else (2 if c.isdigit() else (3 if c.isascii() and c.isalpha() else 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap, k=12, min_em=10.0)
    ap.add_argument("--cutnet-lr", default="checkpoints/cutnet.pt", help="CutNet for the low-resolution cuts")
    a = ap.parse_args()
    vids = resolve_videos(a.root, a.videos, a.exclude)
    reader = Reader(a.cutnet, a.cutnet_box, a.codebooknet, a.device)
    dev = reader.dev
    c2i = {c: i for i, c in enumerate(reader.vocab)}
    cut_lr = reader.cut if a.cutnet_lr == a.cutnet else load_cutnet(a.cutnet_lr, dev)
    rng = np.random.default_rng(2000 + a.shard)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    X, Y, H, T, S, LI, META = [], [], [], [], [], [], []
    st = {"lines": 0, "cand": 0, "accepted": 0, "copies": 0, "lr_used": 0, "crops": 0}
    for vid in vids:
        lines = VideoLines(a.root, vid, c2i, a, st)
        for c in lines:
            img = c["image"]()
            hit = read_native(reader, reader.cut, img, c)
            if hit is None:
                continue
            bx, segs = hit
            lines.accepted(c["text"])
            t, x0, x1, cy, em = c["text"], c["x0"], c["x1"], c["cy"], c["em"]
            emr, cyr = bx[3] - bx[1], (bx[1] + bx[3]) / 2
            li = len(META)
            META.append({"vid": vid, "frame": c["frame"], "text": t, "em_native": round(float(emr), 2), "h": []})
            ncen = np.array([(s0 + s1) / 2 for s0, s1 in segs])
            for _ in range(a.k):
                small, em_t, r, ox, oy, q = shrink_copy(img, x0, x1, cyr, emr, rng)
                em_p = em * r  # the PP-OCR box, as inference gets it
                lb = refine_box(reader.box, small, (x0 - ox) * r, (cy - oy) * r - em_p / 2, (x1 - ox) * r,
                                (cy - oy) * r + em_p / 2, device=dev)
                cy_l, em_l = (lb[1] + lb[3]) / 2, lb[3] - lb[1]
                if not (0.6 * em_t < em_l < 1.6 * em_t):  # implausible box refinement: use the mapped native box
                    cy_l, em_l = (cyr - oy) * r, em_t
                cen = (ncen - ox) * r
                ls = slice_peaks(cut_probs(cut_lr, small, lb[1], lb[3], lb[0], lb[2], device=dev))
                lc = np.array([(s0 + s1) / 2 for s0, s1 in ls])
                use_lr = len(lc) == len(t) and np.abs(lc - cen).max() < 0.3 * em_t
                st["copies"] += 1
                st["lr_used"] += int(use_lr)
                META[li]["h"].append(round(em_t, 2))
                for j, ch in enumerate(t):
                    X.append(crop_piece(small, lc[j] if use_lr else cen[j], cy_l, em_l))
                    Y.append(c2i[ch])
                    H.append(int(round(em_t)))
                    T.append(typ(ch))
                    S.append(int(use_lr))
                    LI.append(li)
                st["crops"] += len(t)
        print(vid, st, flush=True)
    if not X:
        raise SystemExit(f"no line accepted: {st}")
    tmp = out / f"tmp_{a.shard:04d}.npz"
    np.savez_compressed(tmp, x=np.stack(X), y=np.array(Y, np.int16), h=np.array(H, np.uint8),
                        typ=np.array(T, np.uint8), src=np.array(S, np.uint8), line=np.array(LI, np.int32))
    tmp.rename(out / f"shard_{a.shard:04d}.npz")
    (out / f"shard_{a.shard:04d}.json").write_text(json.dumps(META, ensure_ascii=False), encoding="utf-8")
    print("done", st, flush=True)


if __name__ == "__main__":
    main()
