"""Compute CodebookNet's training class prior, used by LPD to turn the classifier posterior into a likelihood.

pi(c) = (count of class c in the training labels + 1) / (number of labels + number of classes), over the whole
codebook in vocab order (`<junk>` included).

Input: <data>/<prefix>_y.npy for every --prefix (the arrays CodebookNet was trained on) and <data>/vocab.json.
Output: JSON {character: pi}, the format of phrolova_t/resources/class_prior.json.

  python training/class_prior.py --data data --prefix trainbig --out class_prior.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

CHUNK = 10_000_000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="directory with the assembled crop arrays and vocab.json")
    ap.add_argument("--prefix", default="trainbig", help="comma list of training array sets <prefix>_y.npy")
    ap.add_argument("--out", default="class_prior.json")
    a = ap.parse_args()
    vocab = json.loads((Path(a.data) / "vocab.json").read_text())
    cnt = np.zeros(len(vocab), np.int64)
    for pre in a.prefix.split(","):
        y = np.load(Path(a.data) / f"{pre}_y.npy", mmap_mode="r")
        for i in range(0, len(y), CHUNK):
            cnt += np.bincount(np.asarray(y[i:i + CHUNK]).astype(np.int64), minlength=len(vocab))
    p = (cnt + 1) / (cnt.sum() + len(vocab))
    Path(a.out).write_text(json.dumps({c: float(v) for c, v in zip(vocab, p)}, ensure_ascii=False))
    print(f"{cnt.sum()} labels, {len(vocab)} classes -> {a.out}")


if __name__ == "__main__":
    main()
