"""Read synthetic GlyphBank training documents: per-piece features, crops and fingerprints (GPU).

A document set renders every text segment (one sample) of a document in one font at three heights ("versions"):
s = the document's small height h_s (5-8 px), m = 9-13 px and l = 14-20 px. For every version and every line this
runs the reading pipeline (phrolova_t.reader.Reader.read_line): the ground-truth line box jittered by N(0, 0.12 em)
per edge, box head, CutNet cuts, CodebookNet; pieces read as `<junk>` are dropped. Per piece it stores
  * the CodebookNet 512-d penultimate feature (fp16; distributions are recomputed from it with the saved head), and
  * with --crops, the 32 x 32 grey crop (1.6 em) read by the verifier.
Fingerprints: every version taller than a target height t in {h_s, h_s - 1} is also shrunk to t (INTER_AREA on the
whole image, cuts scaled) and read again ("how this glyph would look at t px"), once plain (version "l>6") and once
after a JPEG round trip ("l>6j"). Pieces are labelled by 1-D IoU >= 0.5 matching with the true cells.
--lite keeps only what verifier and GlyphBank training need: the small pieces and their fingerprints at h_s from the
m and l versions, without JPEG (no rows for the m and l versions themselves).

Input: a document set directory: index.jsonl and gt/<id>.json as for build_char_crops.py, plus "doc" (document id)
per sample.
Output, for shard i of n (suffix __s<i> when n > 1):
  <out>[__s<i>].jsonl   one row per (sample, version, line): id, doc, ver, h, line, gt, n_gt, match [[true char,
                        piece]], piece_gt (class index per piece, -1 none), f0 (first piece index in this shard), nf
  <out>[__s<i>].npy     features [pieces, 512] fp16;   <out>[__s<i>]_crops.npy   crops [pieces, 32, 32] uint8
  <out>_head.pt         CodebookNet's last layer {W, b, vocab} (written by shard 0)

  python training/extract_doc_features.py --set docs/train --crops --lite --shard 0/16 --out features/train
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch

from phrolova_t import codebooknet as cb
from phrolova_t.geometry import crop_piece, jpeg
from phrolova_t.reader import Reader


def iou1d(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    uni = max(a[1], b[1]) - min(a[0], b[0])
    return inter / uni if uni > 0 else 0.0


def match(gt, pred):
    """Greedy one-to-one matching of true cells and pieces (x intervals) by IoU >= 0.5: [(i_gt, j_pred)]."""
    pairs = sorted(((iou1d(g, p), i, j) for i, g in enumerate(gt) for j, p in enumerate(pred)), reverse=True)
    ug, up, m = set(), set(), []
    for v, i, j in pairs:
        if v < 0.5:
            break
        if i in ug or j in up:
            continue
        ug.add(i)
        up.add(j)
        m.append((i, j))
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, help="document set directory (index.jsonl, gt/, images)")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--cutnet", default="runs/cutnet_synth/model.pt", help="CutNet checkpoint (cuts)")
    ap.add_argument("--cutnet-box", default="runs/cutnet_box/model.pt", help="CutNet checkpoint with the box head")
    ap.add_argument("--codebooknet", default="runs/codebooknet_synth/model.pt", help="CodebookNet checkpoint")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th sample from the i-th")
    ap.add_argument("--crops", action="store_true", help="also save the grey crops (needed by the verifier)")
    ap.add_argument("--lite", action="store_true", help="only small pieces and their fingerprints at h_s")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    D = Path(a.set)
    reader = Reader(a.cutnet, a.cutnet_box, a.codebooknet, a.device)
    vocab = reader.vocab
    vi = {c: i for i, c in enumerate(vocab)}
    si, sn = (int(v) for v in a.shard.split("/"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = f"__s{si}" if sn > 1 else ""
    if si == 0:
        torch.save({"W": torch.from_numpy(reader.W), "b": torch.from_numpy(reader.b), "vocab": vocab},
                   str(out) + "_head.pt")
    index = [json.loads(ln) for ln in open(D / "index.jsonl")][si::sn]
    fo = open(str(out) + suffix + ".jsonl", "w")
    feats, crops, nf = [], [], 0

    def write(row):
        fo.write(json.dumps(row, ensure_ascii=False) + "\n")

    for n_s, sample in enumerate(index):
        sid = sample["id"]
        m = json.loads((D / "gt" / f"{sid}.json").read_text())
        vers = sorted(m["lr"], key=lambda v: v["target_char_h"])
        hs = vers[0]["target_char_h"]
        targets = [hs] if a.lite else [t for t in (hs, hs - 1) if t >= 5]
        for k, ver in enumerate(vers):
            tag, h = "sml"[k], ver["target_char_h"]
            img = cv2.imread(str(D / ver["file"]), cv2.IMREAD_COLOR)[:, :, ::-1].copy()
            lines = {}
            for c, b in zip(m["chars"], ver["chars_cell_lr"]):
                lines.setdefault(c["line"], []).append((c, b))
            rng = random.Random(f"{sid}/{tag}")
            for li, it in lines.items():
                gt_text = "".join(c["c"] for c, _ in it)
                iv = [(b[0], b[2]) for _, b in it]
                base = {"id": sid, "doc": m.get("doc"), "line": li, "gt": gt_text, "n_gt": len(it)}
                y0, y1 = it[0][1][1], it[0][1][3]
                x0, x1 = iv[0][0], iv[-1][1]
                j = [rng.gauss(0, 0.12 * (y1 - y0)) for _ in range(4)]
                segs, P, Fe, pc, cy, emb = reader.read_line(img, (x0 + j[0], y0 + j[1], x1 + j[2], y1 + j[3]))
                if not segs:   # nothing read on this line: keep it so that its characters count as errors
                    write({**base, "ver": tag, "h": h, "match": [], "piece_gt": [], "f0": nf, "nf": 0})
                    continue
                gt_ids = [vi.get(c["c"], -1) for c, _ in it]
                mt = match(iv, segs)
                piece_gt = [-1] * len(segs)
                for ii, jj in mt:
                    piece_gt[jj] = gt_ids[ii]

                def emit(ver_name, h_, Fe_, cr):
                    nonlocal nf
                    write({**base, "ver": ver_name, "h": h_, "match": [[int(ii), int(jj)] for ii, jj in mt],
                           "piece_gt": piece_gt, "f0": nf, "nf": len(cr)})
                    feats.append(Fe_.half().cpu().numpy())
                    nf += len(cr)
                    if a.crops:
                        crops.append(np.stack([c.mean(2).round().astype(np.uint8) for c in cr]))

                if not (a.lite and tag != "s"):
                    emit(tag, h, Fe, pc)
                for t in targets:   # fingerprints: the same pieces seen at a smaller size
                    if t >= h:
                        continue
                    r = t / h
                    small = cv2.resize(img, None, fx=r, fy=r, interpolation=cv2.INTER_AREA)
                    for jv, im2 in ((("", small),) if a.lite else (("", small), ("j", jpeg(small)))):
                        cr = [crop_piece(im2, (s0 + s1) / 2 * r, cy * r, emb * r) for s0, s1 in segs]
                        emit(f"{tag}>{t}{jv}", t, cb.classify(reader.cls, cr)[1], cr)
        if (n_s + 1) % 100 == 0:
            print(f"{n_s + 1}/{len(index)} samples, {nf} pieces", flush=True)
            fo.flush()
    fo.close()
    np.save(str(out) + suffix + ".npy", np.concatenate(feats) if feats else np.zeros((0, 512), np.float16))
    if a.crops:
        np.save(str(out) + suffix + "_crops.npy", np.concatenate(crops) if crops else np.zeros((0, 32, 32), np.uint8))
    print("done", nf, "pieces", flush=True)


if __name__ == "__main__":
    main()
