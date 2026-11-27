"""Build CodebookNet training crops from a synthetic set.

For every low-resolution image and every ground-truth character cell, a 32 x 32 RGB crop of 1.6 em centred on the
cell (geometry.crop_piece). Shift / scale jitter that mimics cutting errors is added at training time, on the GPU.
Junk crops (label `<junk>`, the last class) are centred on the boundary between two neighbouring characters of a line
(12% of pairs) or just past the end of the last line (30% of images), so CodebookNet learns to say "this piece is not
one character".

Input: a synthetic set directory with index.jsonl ({"id", "text"} per sample) and gt/<id>.json (per sample: "chars"
[{"c", "type", "line"}], "lr" [{"file", "target_char_h", "chars_cell_lr": [[x0, y0, x1, y1]] per character}]).
Output: <out>/shard_XXXX.npz with x (N, 32, 32, 3) uint8, y int16 (class index), h uint8 (character height, px),
typ uint8 (0 hanzi, 1 punct, 2 digit, 3 latin, 4 junk), sid int32 (sample id), plus <out>/vocab.json.

The codebook (--vocab) is read from a JSON list or from the "vocab" of a CodebookNet checkpoint; if the file does
not exist it is built (the 3,500 characters of --charset, then every other character of the --vocab-sets texts,
sorted, then `<junk>`) and written there. Use the same vocab file for every set.

  python training/build_char_crops.py --set synth/train --out build/chars_train --vocab build/vocab.json
"""
import argparse
import json
import random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch

from phrolova_t.geometry import crop_piece

TYPES = {"hanzi": 0, "punct": 1, "digit": 2, "latin": 3, "junk": 4}


def build_vocab(charset, sets):
    """First column of the charset TSV (header skipped), then the other characters of the sets' texts, `<junk>`."""
    chars = [ln.split("\t")[0] for ln in Path(charset).read_text(encoding="utf-8").splitlines()[1:]]
    extra = set()
    for s in sets:
        for ln in open(Path(s) / "index.jsonl", encoding="utf-8"):
            extra |= set(json.loads(ln)["text"])
    base = set(chars)
    return chars + sorted(c for c in extra if c not in base and c != "\n") + ["<junk>"]


def load_vocab(a):
    p = Path(a.vocab)
    if p.suffix == ".pt":
        return torch.load(p, map_location="cpu", weights_only=False)["vocab"]
    if not p.exists():
        if not a.charset:
            raise SystemExit(f"{p} does not exist; pass --charset (and --vocab-sets) to build it")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(build_vocab(a.charset, a.vocab_sets or [a.set]), ensure_ascii=False))
    return json.loads(p.read_text())


def work(job):
    set_dir, sids, out, shard, c2i = job
    if (out / f"shard_{shard:04d}.npz").exists():
        return 0
    rng = random.Random(shard)
    X, Y, H, T, SID = [], [], [], [], []
    junk = c2i["<junk>"]

    def add(img, cx, cy, em, y, h, t, sid):
        X.append(crop_piece(img, cx, cy, em))
        Y.append(y)
        H.append(h)
        T.append(t)
        SID.append(int(sid))

    for sid in sids:
        m = json.loads((set_dir / "gt" / f"{sid}.json").read_text())
        for ver in m["lr"]:
            img = cv2.imread(str(set_dir / ver["file"]), cv2.IMREAD_COLOR)[:, :, ::-1]
            cells, h = ver["chars_cell_lr"], ver["target_char_h"]
            prev = None
            for c, b in zip(m["chars"], cells):
                em = b[3] - b[1]
                add(img, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, em, c2i[c["c"]], h, TYPES[c["type"]], sid)
                if prev is not None and prev[0]["line"] == c["line"] and rng.random() < 0.12:
                    add(img, (prev[1][2] + b[0]) / 2, (b[1] + b[3]) / 2, em, junk, h, TYPES["junk"], sid)
                prev = (c, b)
            if cells and rng.random() < 0.3:
                b = cells[-1]
                em = b[3] - b[1]
                add(img, b[2] + 0.75 * em, (b[1] + b[3]) / 2, em, junk, h, TYPES["junk"], sid)
    tmp = out / f"tmp_{shard:04d}.npz"
    np.savez_compressed(tmp, x=np.stack(X), y=np.array(Y, np.int16), h=np.array(H, np.uint8),
                        typ=np.array(T, np.uint8), sid=np.array(SID, np.int32))
    tmp.rename(out / f"shard_{shard:04d}.npz")   # the rename marks the shard as done
    return len(X)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, help="synthetic set directory (index.jsonl, gt/, images)")
    ap.add_argument("--out", required=True, help="output directory for the shards")
    ap.add_argument("--vocab", default="build/vocab.json", help="codebook: JSON list or CodebookNet checkpoint")
    ap.add_argument("--charset", default=None, help="TSV whose first column lists the 3,500 characters (to build "
                    "--vocab)")
    ap.add_argument("--vocab-sets", nargs="*", default=None, help="sets whose texts add symbols to a new --vocab "
                    "(default: --set)")
    ap.add_argument("--per-shard", type=int, default=1000, help="samples per shard")
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    set_dir, out = Path(a.set), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vocab = load_vocab(a)
    c2i = {c: i for i, c in enumerate(vocab)}
    (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    ids = [json.loads(ln)["id"] for ln in open(set_dir / "index.jsonl")]
    jobs = [(set_dir, ids[i:i + a.per_shard], out, k, c2i) for k, i in enumerate(range(0, len(ids), a.per_shard))]
    total = 0
    with Pool(a.workers) as pool:
        for n in pool.imap_unordered(work, jobs):
            total += n
    print(set_dir.name, "crops", total, "vocab", len(vocab))


if __name__ == "__main__":
    main()
