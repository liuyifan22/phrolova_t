"""Merge data shards into flat memory-mappable .npy arrays <dst>/<prefix>_<key>.npy (run on the training node's local
disk; the training scripts memory-map these arrays, so several runs on one node share the page cache).

  chars   build_char_crops.py shards -> <prefix>_{x,y,h,typ,sid}.npy and vocab.json
  lines   build_line_strips.py (or H2L strip) shards -> <prefix>_{x,cut,cen}.npy and <prefix>_meta.jsonl
  concat  existing <base>_*.npy followed by more crop shards -> <prefix>_*.npy (sid of the added crops + 1,000,000)
  h2l     H2L crop shards (x, y, h, typ, src, line + a .json list of source lines per shard)
          -> <prefix>_{x,y,h,typ,src,line}.npy and <prefix>_lines.json (line re-indexed into the merged list)

  python training/assemble.py chars build/chars_train data train
  python training/assemble.py lines build/lines_train data lines_train
  python training/assemble.py concat build/chars_small data trainbig --base train
  python training/assemble.py h2l build/h2l_train data h2l_train
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

CHUNK = 500_000


def shard_list(src, pattern="shard_*.npz"):
    shards = sorted(Path(src).glob(pattern))
    if not shards:
        raise SystemExit(f"no shards in {src}")
    return shards


def open_arrays(dst, prefix, first, keys, n):
    """Output memmaps shaped like the arrays of `first` (an npz) with n rows."""
    return {k: np.lib.format.open_memmap(Path(dst) / f"{prefix}_{k}.npy", mode="w+", dtype=first[k].dtype,
                                         shape=(n,) + first[k].shape[1:]) for k in keys}


def fill(out, shards, sizes, o=0, edit=None):
    for s, n in zip(shards, sizes):
        d = np.load(s)
        for k in out:
            out[k][o:o + n] = edit(k, d[k]) if edit else d[k]
        o += n
    for v in out.values():
        v.flush()


def cmd_chars(a):
    shards = shard_list(a.src)
    sizes = [len(np.load(s)["y"]) for s in shards]
    first = np.load(shards[0])
    out = open_arrays(a.dst, a.prefix, first, ("x", "y", "h", "typ", "sid"), sum(sizes))
    fill(out, shards, sizes)
    shutil.copy(Path(a.src) / "vocab.json", Path(a.dst) / "vocab.json")
    print(a.prefix, sum(sizes))


def cmd_lines(a):
    shards = shard_list(a.src)
    metas = [json.loads(s.with_suffix(".json").read_text()) for s in shards]
    sizes = [len(m) for m in metas]
    out = open_arrays(a.dst, a.prefix, np.load(shards[0]), ("x", "cut", "cen"), sum(sizes))
    fill(out, shards, sizes)
    with open(Path(a.dst) / f"{a.prefix}_meta.jsonl", "w") as fo:
        for m in metas:
            for r in m:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(a.prefix, sum(sizes))


def cmd_concat(a):
    keys = ("x", "y", "h", "typ", "sid")
    base = {k: np.load(Path(a.dst) / f"{a.base}_{k}.npy", mmap_mode="r") for k in keys}
    shards = shard_list(a.src)
    sizes = [len(np.load(s)["y"]) for s in shards]
    n0 = len(base["y"])
    out = open_arrays(a.dst, a.prefix, base, keys, n0 + sum(sizes))
    for k in keys:
        for i in range(0, n0, CHUNK):
            out[k][i:min(i + CHUNK, n0)] = base[k][i:i + CHUNK]
    fill(out, shards, sizes, n0, lambda k, v: v + 1_000_000 if k == "sid" else v)   # marks the added samples
    print(a.prefix, "base", n0, "added", sum(sizes), "total", n0 + sum(sizes))


def cmd_h2l(a):
    shards = shard_list(a.src)
    metas = [json.loads(s.with_suffix(".json").read_text()) for s in shards]
    sizes = [len(np.load(s)["y"]) for s in shards]
    out = open_arrays(a.dst, a.prefix, np.load(shards[0]), ("x", "y", "h", "typ", "src", "line"), sum(sizes))
    o, lines = 0, []
    for s, n, m in zip(shards, sizes, metas):
        fill(out, [s], [n], o, lambda k, v, off=len(lines): v + off if k == "line" else v)
        lines += m
        o += n
    (Path(a.dst) / f"{a.prefix}_lines.json").write_text(json.dumps(lines, ensure_ascii=False))
    print(a.prefix, sum(sizes), "crops", len(lines), "lines")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name, hlp in (("chars", "merge character-crop shards"), ("lines", "merge CutNet strip shards"),
                      ("concat", "append crop shards to an existing array set"), ("h2l", "merge H2L crop shards")):
        p = sp.add_parser(name, help=hlp)
        p.add_argument("src", help="directory with shard_XXXX.npz (+ .json)")
        p.add_argument("dst", help="output directory")
        p.add_argument("prefix", help="output arrays <dst>/<prefix>_<key>.npy")
        if name == "concat":
            p.add_argument("--base", default="train", help="existing arrays <dst>/<base>_<key>.npy")
    a = ap.parse_args()
    Path(a.dst).mkdir(parents=True, exist_ok=True)
    {"chars": cmd_chars, "lines": cmd_lines, "concat": cmd_concat, "h2l": cmd_h2l}[a.cmd](a)


if __name__ == "__main__":
    main()
