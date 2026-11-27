"""Build a TinyHanzi sub-bench from hand-checked frame annotations (CPU).

Input: an annotation directory (format in data/README.md, "TinyHanzi annotation format"):
  frames/<frame>        the video's frames at native resolution
  gt.jsonl              one row per board (a block of text): frame, board, text (lines joined by "\\n"), box, ...
  draft/<stem>.json     optional PP-OCR draft (select_frames.py); its line boxes split multi-line boards
  item.json             optional {"frames": [...]}: the frame order (default: sorted file names in frames/)

Each video keeps both kinds of text, with a resolution hierarchy:
  * the frames are split into K contiguous blocks (--folds, default 2). For fold k, the frames of block k are shrunk
    as a whole by one factor, so that their median line is --target px (INTER_AREA, then JPEG q75); lines
    <= --s-max px (8.5) are the targets (ver "s"), lines that stay >= 10 px are context (ver "l");
  * the frames of the other blocks stay at native resolution; their lines >= 10 px are context ("l").
  Every fold is its own document (doc k + 1) and its ids get the suffix a, b, ...: the halves swap (cross-fitting).
  With --folds 1, the first --n-low frames (default: half) are shrunk, the rest are context; doc 0, no suffix.
  Lines in between (8.5-10 px), or below 4.5 px after the shrink, are dropped.

Boards are cut into text lines: a one-line board uses its box; a multi-line board takes the vertical band of each line
from the draft line boxes inside it, grouped into rows (one row per line of text), and the horizontal extent from the
board box; when the rows do not match the line count, the board is split at the valleys of its row ink profile.
Whitespace is removed from the text and punctuation normalised; vertical boards (taller than wide, >= 2 characters)
and lines below 6 px at native resolution are skipped. Line ids are <frame>_<board><line>[fold suffix], where
<frame> is the frame's stem with "_" replaced by "-", so the id prefix before the first "_" is the frame (the
bootstrap unit of score.py).

Output (layout in data/README.md, "Built sub-bench layout"): index.jsonl, gt/<id>.json, lr/<id>.png (the line window
in the shrunk or native frame: 1 em left / right, 1.5 em above / below the centre), native/<id>.png (the same window
in the native frame).

Variants: --scale fixes the shrink factor instead of --target (e.g. 0.333333: the simulated twin of 360p video);
--real-lr reads the shrunk frames from a directory of genuinely low-resolution frames with the same file names
(e.g. the 360p stream of the same video; twin_frames.py), which also fixes the scale.

  python data/tinyhanzi/build.py --bench annotation/genshin_large --target 6 --out tinyhanzi/genshin_large_h6
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from data.common import CJK, clean, imread_rgb, imwrite_rgb, line_em, load_vocab, new_set, window, write_line
from phrolova_t.geometry import shrink

CONTEXT_EM = 10.0     # context lines: >= 10 px
MIN_LR_EM = 4.5       # lines below this after the shrink are dropped
MIN_NATIVE_EM = 6.0   # lines below this at native resolution are skipped


def rows_of(boxes):
    """Group boxes into text rows (vertical overlap > half the smaller height), top to bottom."""
    rows = []
    for b in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
        for r in rows:
            u = r[-1]
            ov = min(u[3], b[3]) - max(u[1], b[1])
            if ov > 0.5 * min(u[3] - u[1], b[3] - b[1]):
                r.append(b)
                break
        else:
            rows.append([b])
    return [[min(b[0] for b in r), min(b[1] for b in r), max(b[2] for b in r), max(b[3] for b in r)] for r in rows]


def profile_rows(img, box, n):
    """Split a board into n text rows at the valleys of its row ink profile (|horizontal gradient| per pixel row);
    each cut is searched within +-35% of a line pitch around the equal split, each row is then trimmed to its ink."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    p = np.abs(np.diff(g, axis=1)).sum(1)
    p = np.convolve(p, np.ones(3) / 3, "same")
    H, pitch = len(p), len(p) / n
    cuts = [0]
    for k in range(1, n):
        c = k * pitch
        lo, hi = int(max(cuts[-1] + 2, c - 0.35 * pitch)), int(min(H - 2, c + 0.35 * pitch))
        cuts.append(lo + int(np.argmin(p[lo:hi + 1])) if hi > lo else int(c))
    cuts.append(H)
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        seg = p[a:b]
        on = np.nonzero(seg > 0.2 * seg.max())[0] if len(seg) and seg.max() > 0 else []
        ya, yb = (a + on[0], a + on[-1] + 1) if len(on) else (a, b)
        out.append([x0, y0 + ya - 1, x1, y0 + yb + 1])
    return out


def board_box(r):
    """The board's line box. With "char_px" (tight ink boxes, as annotated for the miHoYo sub-benches) the box is
    grown about its centre to max(height, 1.15 x char_px), the padding of the other annotations."""
    if "char_px" not in r:
        return r["box"]
    x0, y0, x1, y1 = r["box"]
    cy, hh = (y0 + y1) / 2, max(y1 - y0, 1.15 * r["char_px"]) / 2
    return [x0, round(cy - hh, 1), x1, round(cy + hh, 1)]


def line_boxes(r, box, draft, img):
    """Text-line boxes of a board. Draft rows give the vertical band only: PP-OCR often clips the first or last
    character, so every line spans the board box horizontally."""
    lines = r["text"].split("\n")
    if len(lines) == 1:
        return [box], "board"
    x0, y0, x1, y1 = box
    c = [ln["box"] for b in (draft or {}).get("boards", []) for ln in b.get("lines", [])
         if x0 - 4 <= (ln["box"][0] + ln["box"][2]) / 2 <= x1 + 4
         and y0 - 4 <= (ln["box"][1] + ln["box"][3]) / 2 <= y1 + 4]
    rw = rows_of(c)
    if len(rw) == len(lines):
        return [[x0, max(y0, b[1]), x1, min(y1, b[3])] for b in rw], "draft"
    return profile_rows(img, box, len(lines)), "profile"


def frame_list(bench):
    item = bench / "item.json"
    if item.exists():
        return [f if isinstance(f, str) else f["file"] for f in json.load(open(item, encoding="utf-8"))["frames"]]
    return sorted(p.name for p in (bench / "frames").iterdir() if p.is_file())


def candidates(bench, frames, vocab, stats):
    """All scorable lines of the annotation, at native resolution."""
    full, cand = {}, []
    for r in map(json.loads, open(bench / "gt.jsonl", encoding="utf-8")):
        if r.get("exclude"):
            continue
        if r["frame"] not in full:
            full[r["frame"]] = imread_rgb(bench / "frames" / r["frame"])
        dp = bench / "draft" / f"{Path(r['frame']).stem}.json"
        draft = json.load(open(dp, encoding="utf-8")) if dp.exists() else None
        boxes, how = line_boxes(r, board_box(r), draft, full[r["frame"]])
        stem = Path(r["frame"]).stem.replace("_", "-")
        for li, (t, b) in enumerate(zip(r["text"].split("\n"), boxes)):
            t = clean(t)
            if not t:
                continue
            x0, y0, x1, y1 = (float(v) for v in b)
            if len(t) >= 2 and (y1 - y0) > (x1 - x0):
                stats["vertical"] += 1
                continue
            em = line_em(t, x0, y0, x1, y1)
            if em < MIN_NATIVE_EM:
                stats["tiny_native"] += 1
                continue
            stats[how] += 1
            cand.append({"id": f"{stem}_{r['board']:02d}{li}", "frame": r["frame"], "board": r["board"], "line": li,
                         "kind": r.get("kind", ""), "partial": r.get("partial", False), "text": t, "x0": x0, "x1": x1,
                         "cy": (y0 + y1) / 2, "em": em, "how": how, "cjk": len(CJK.findall(t)),
                         "oov": sum(c not in vocab for c in t)})
    missing = {c["frame"] for c in cand} - set(frames)
    if missing:
        raise SystemExit(f"frames annotated in gt.jsonl but not in the frame list: {sorted(missing)[:5]}")
    return cand


def build(a):
    bench, out = Path(a.bench), Path(a.out)
    name = a.name or bench.name
    if a.target is None and a.scale is None and a.real_lr is None:
        raise SystemExit("give --target, --scale or --real-lr")
    vocab = set(load_vocab(a.codebooknet))
    frames = frame_list(bench)
    stats = Counter()
    cand = candidates(bench, frames, vocab, stats)
    if a.folds == 1:
        n_low = len(frames) // 2 if a.n_low is None else a.n_low
        blocks = [set(frames[:n_low])]
    else:
        blocks = [set(b) for b in np.array_split(np.array(frames, dtype=object), a.folds)]
    idx = new_set(out)
    for k, low_k in enumerate(blocks):
        doc, sfx = (0, "") if a.folds == 1 else (k + 1, chr(97 + k))
        for c in cand:
            c["low"] = c["frame"] in low_k
        f0 = next(c["frame"] for c in cand if c["low"])
        if a.real_lr:  # the real low-resolution frames fix the scale (640 / 1920 for 360p twins of 1080p video)
            f = (imread_rgb(Path(a.real_lr) / f0).shape[1] / imread_rgb(bench / "frames" / f0).shape[1])
        elif a.scale:
            f = a.scale
        else:
            f = a.target / float(np.median([c["em"] for c in cand if c["low"]]))
        print(f"{name}, target {a.target} px, fold {k}: scale {f:.3f} for {len(low_k)} low-resolution frames",
              flush=True)
        write_fold(a, bench, out, name, cand, f, doc, sfx, idx, stats)
    idx.close()
    stats["low_cjk_all"] = sum(c["cjk"] for c in cand if any(c["frame"] in b for b in blocks))
    print(dict(sorted(stats.items())))


def write_fold(a, bench, out, name, cand, f, doc, sfx, idx, stats):
    frames = {}
    for c in cand:
        s = f if c["low"] else 1.0
        h_lr = c["em"] * s
        ver = "s" if (c["low"] and h_lr <= a.s_max) else ("l" if h_lr >= CONTEXT_EM else None)
        if ver is None or h_lr < MIN_LR_EM:
            stats["dropped_" + ("low" if c["low"] else "high")] += 1
            continue
        if c["frame"] not in frames:
            img = imread_rgb(bench / "frames" / c["frame"])
            if c["low"] and a.real_lr:
                small = imread_rgb(Path(a.real_lr) / c["frame"])
                assert abs(small.shape[1] / img.shape[1] - f) < 1e-3 and abs(small.shape[0] / img.shape[0] - f) < 1e-2
            elif c["low"]:
                small = shrink(img, f, a.quality)
            else:
                small = img
            frames = {c["frame"]: (img, small)}
        img, small = frames[c["frame"]]
        rec = {}
        for sub, im, sc in (("lr", small, s), ("native", img, 1.0)):
            em = c["em"] * sc
            win, box = window(im, em, c["cy"] * sc, c["x0"] * sc, c["x1"] * sc)
            imwrite_rgb(out / sub / f"{c['id']}{sfx}.png", win)
            rec[sub] = (box, em)
        g = {"id": c["id"] + sfx, "doc": doc, "video": name, "frame": c["frame"], "text": c["text"], "ver": ver,
             "h": int(round(rec["lr"][1])), "em_lr": rec["lr"][1], "box_lr": rec["lr"][0],
             "em_native": rec["native"][1], "box_native": rec["native"][0], "scale": s,
             **{k: c[k] for k in ("board", "line", "kind", "partial", "how", "cjk", "oov", "low")}}
        write_line(out, idx, g)
        stats[f"{ver}_{'low' if c['low'] else 'high'}"] += 1
        stats[f"h{g['h']}" if ver == "s" else "l"] += 1
        stats[f"cjk_{ver}"] += c["cjk"]


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, help="annotation directory (frames/, gt.jsonl, draft/, item.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", help="sub-bench name stored as `video` (default: the annotation directory name)")
    ap.add_argument("--target", type=float, help="median line height (px) of the shrunk frames: 5, 6 or 7")
    ap.add_argument("--folds", type=int, default=2, help="cross-fitting: each of K contiguous frame blocks is shrunk "
                                                         "once (1: a single split, see --n-low)")
    ap.add_argument("--n-low", type=int, help="--folds 1: the first n frames are shrunk (default: half)")
    ap.add_argument("--quality", type=int, default=75, help="JPEG quality of the shrunk frames")
    ap.add_argument("--s-max", type=float, default=8.5, help="target lines: line height after the shrink <= this")
    ap.add_argument("--scale", type=float, help="fixed shrink factor instead of --target (0.333333: the simulated "
                                                "twin of 360p frames)")
    ap.add_argument("--real-lr", help="directory of genuinely low-resolution frames with the same file names, read "
                                      "instead of shrinking; fixes the scale")
    ap.add_argument("--codebooknet", default="checkpoints/codebooknet.pt", help="codebook for the oov counts")
    return ap


if __name__ == "__main__":
    build(parser().parse_args())
