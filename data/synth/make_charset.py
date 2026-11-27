"""The codebook's 3,500 Chinese characters with sampling frequencies.

The characters are Level 1 of the Table of General Standard Chinese Characters (通用规范汉字表, 2013), the same set as
the first 3,500 classes of CodebookNet. A character's frequency is the sum of the wordfreq('zh') frequencies of the
words that contain it; characters that never occur get the smallest non-zero frequency. Frequencies depend on the
installed wordfreq version.

Input, one of
  --chars FILE          the Level-1 list, one character per line, in table order (tgscc_index = line number)
  --codebooknet CKPT    the CodebookNet checkpoint (tgscc_index is then the 1-based codebook index)
Output: TSV with columns char, tgscc_index, freq_rank, prob (sorted by frequency); render.py reads char and prob.

  python data/synth/make_charset.py --codebooknet checkpoints/codebooknet.pt --out resources/charset_3500_freq.tsv
"""
import argparse
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--chars", help="Level-1 character list, one per line")
    src.add_argument("--codebooknet", help="CodebookNet checkpoint; its first 3,500 classes are the characters")
    ap.add_argument("--out", default="resources/charset_3500_freq.tsv")
    a = ap.parse_args()
    import wordfreq
    if a.chars:
        chars = [ln.strip() for ln in open(a.chars, encoding="utf-8") if ln.strip()]
    else:
        from data.common import CJK, load_vocab
        chars = [c for c in load_vocab(a.codebooknet) if CJK.fullmatch(c)]
    assert len(chars) == 3500 and len(set(chars)) == 3500, f"expected 3,500 distinct characters, got {len(chars)}"
    cs = set(chars)
    f = defaultdict(float)
    for w, p in wordfreq.get_frequency_dict("zh").items():
        for c in w:
            if c in cs:
                f[c] += p
    floor = min(v for v in f.values() if v > 0)
    missing = [c for c in chars if f[c] == 0]
    tot = sum(max(f[c], floor) for c in chars)
    rows = sorted(((c, i, max(f[c], floor) / tot) for i, c in enumerate(chars)), key=lambda r: -r[2])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as o:
        o.write("char\ttgscc_index\tfreq_rank\tprob\n")
        for rank, (c, i, p) in enumerate(rows):
            o.write(f"{c}\t{i + 1}\t{rank + 1}\t{p:.8e}\n")
    cum = 0
    for k, (_, _, p) in enumerate(rows):
        cum += p
        if k + 1 in (100, 500, 1000, 2000, 3000):
            print(f"top {k + 1}: {cum:.3f} of mass")
    print("zero-frequency characters given the floor:", len(missing), "".join(missing[:40]))


if __name__ == "__main__":
    main()
