"""Pseudo-documents for training GlyphBank (its same-character verifier and update rounds).

The text is random, so it overlaps no benchmark document. Each document mixes characters drawn at their true
frequency with a small document vocabulary (40 characters drawn with frequency ** 0.4, used for 20-50 % of the
characters, so rare characters also repeat inside a document, as names and topic words do in real text), plus Chinese
punctuation. Lines have 6-45 characters; 70 % end with a sentence-final mark.
render.py --docs then renders every document in one font, one sample per segment, each segment at h_s = 5 + doc mod
4 px, 9-13 px and 14-20 px.

  python data/synth/make_glyph_docs.py --n 2400 --out synth/glyph_docs.jsonl
  python data/synth/render.py --docs synth/glyph_docs.jsonl --seed 31 --out synth/glyph_docs
"""
import argparse
import json
from pathlib import Path

import numpy as np

from data.synth.render import load_charset

PUNCT_MID, PUNCT_END = "，，，、：；", "。。！？"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2400, help="documents")
    ap.add_argument("--lines", type=int, default=40, help="lines per document")
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--charset", default="resources/charset_3500_freq.tsv")
    ap.add_argument("--out", default="synth/glyph_docs.jsonl")
    a = ap.parse_args()
    chars, f = load_charset(a.charset)
    f = f / f.sum()
    f4 = f ** 0.4
    f4 /= f4.sum()
    rng = np.random.default_rng(a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as out:
        for d in range(a.n):
            voc = rng.choice(len(chars), 40, replace=False, p=f4)
            share = rng.uniform(0.2, 0.5)
            lines = []
            for _ in range(a.lines):
                n = int(rng.integers(6, 46))
                s = []
                for i in range(n):
                    k = int(rng.choice(voc)) if rng.random() < share else int(rng.choice(len(chars), p=f))
                    s.append(chars[k])
                    if i < n - 1 and rng.random() < 0.09:
                        s.append(PUNCT_MID[int(rng.integers(len(PUNCT_MID)))])
                if rng.random() < 0.7:
                    s.append(PUNCT_END[int(rng.integers(len(PUNCT_END)))])
                lines.append("".join(s))
            out.write(json.dumps({"id": d, "source": "glyph_random", "lines": lines}, ensure_ascii=False) + "\n")
    print(a.n, "documents ->", a.out)


if __name__ == "__main__":
    main()
