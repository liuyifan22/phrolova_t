"""Round-1 LPD readings of saved GlyphBank lattices: the readings the round-2 update model is trained with (GPU).

Each sample (text segment) of the lattice rows is decoded as one block: the lattices of its lines, in line order,
concatenated, with the fixed prompt (phrolova_t.lpd.HEAD) and k = 20, lam = 1, beta = 1, beam 8. The decoded string
is split back into lines by their piece counts.

Input: lattice rows of `train_glyphbank.py lattice --out` (JSONL: id, line, cands [[char, p]] per piece; globs ok).
Output: JSONL, one row per line: {"id", "line", "reading"} (train_glyphbank.py train-saved / lattice --decoded).

  python training/decode_em.py --lattices em/lat_train_0.jsonl --shard 0/8 --out em/readings_train_0__s0.jsonl
"""
import argparse
import glob
import json
import time
from collections import defaultdict
from pathlib import Path

from phrolova_t.lpd import HEAD, LPD


def load_blocks(patterns, k):
    """{sample id: [(line, positions)] in line order}."""
    by = defaultdict(list)
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            for ln in open(f):
                r = json.loads(ln)
                by[r["id"]].append((r["line"], [c[:k] for c in r["cands"]]))
    return {sid: sorted(rs, key=lambda x: x[0]) for sid, rs in by.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lattices", nargs="+", required=True, help="lattice-row JSONL files (globs ok)")
    ap.add_argument("--out", required=True, help="readings JSONL")
    ap.add_argument("--lm", default="Qwen/Qwen3.5-9B-Base", help="LPD language model (name or local path)")
    ap.add_argument("--prior", default=None, help="class prior JSON (default: the one shipped with phrolova_t)")
    ap.add_argument("--k", type=int, default=20, help="candidates per position")
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the classifier term")
    ap.add_argument("--beta", type=float, default=1.0, help="weight of the class-prior correction")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th sample from the i-th")
    ap.add_argument("--reference-decoder", action="store_true", help="LPD without cached states (slow, any LM)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    blocks = load_blocks(a.lattices, a.k)
    si, sn = (int(v) for v in a.shard.split("/"))
    sids = sorted(blocks)[si::sn]
    lpd = LPD(a.lm, k=a.k, lam=a.lam, beta=a.beta, cached=not a.reference_decoder, prior=a.prior, device=a.device)
    t0 = time.time()
    res = lpd.decode([(sid, [p for _, pos in blocks[sid] for p in pos], HEAD) for sid in sids])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fo:
        for sid in sids:
            text, o = res[sid], 0
            for line, pos in blocks[sid]:
                row = {"id": sid, "line": line, "reading": text[o:o + len(pos)]}
                fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                o += len(pos)
    print(f"{len(sids)} samples decoded in {time.time() - t0:.0f} s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
