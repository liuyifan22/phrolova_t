"""Pick frames of one video for text annotation and write a first draft from its PP-OCR readings.

Candidates are the deduplicated, PP-OCR-read frames of one video (h2l/read_videos.py output, <video dir> =
<root>/vNN). The video is cut into --n equal time slices; in each slice the candidate with the most confidently read
(conf >= 0.6) Chinese characters is kept, unless its text nearly repeats the previous pick (Jaccard overlap of its
line texts > 0.8; then the next best of the slice). Slices without a candidate are filled with the best remaining
frames. Draft lines are grouped into boards (paragraphs): lines that are left- or centre-aligned, overlap
horizontally and sit within about one line height of each other.

Output (<out>, the annotation directory build.py reads once gt.jsonl is written):
  frames/<t>.jpg, draft/<t>.json ({"frame", "time", "source", "boards": [{"box", "text", "lines": [{"box",
  "text", "conf"}]}]}), item.json ({"name", "video", "frames": [file names in time order]}).
Frames of commercial games are for research use only, no commercial use.

  python data/tinyhanzi/select_frames.py --video-dir h2l_videos/v01 --n 50 --out annotation/dino_park
"""
import argparse
import json
import re
import shutil
from pathlib import Path

CJK = re.compile(r"[一-鿿]")


def score(lines):
    return sum(len(CJK.findall(ln["text"])) for ln in lines if ln["conf"] >= 0.6)


def textset(lines):
    return {ln["text"] for ln in lines if ln["conf"] >= 0.6 and CJK.search(ln["text"])}


def rect(b):
    xs, ys = [p[0] for p in b], [p[1] for p in b]
    return [min(xs), min(ys), max(xs), max(ys)]


def paragraphs(lines):
    """Group PP-OCR lines into boards."""
    items = sorted(({"r": rect(ln["box"]), "text": ln["text"], "conf": ln["conf"]} for ln in lines
                    if ln["text"].strip()), key=lambda it: (it["r"][1], it["r"][0]))
    groups = []
    for it in items:
        x0, y0, x1, y1 = it["r"]
        h = y1 - y0
        best = None
        for g in groups:
            gx0, gy0, gx1, gy1 = g["r"]
            last = g["lines"][-1]["r"]
            lh = last[3] - last[1]
            gap = y0 - last[3]
            overlap = min(x1, gx1) - max(x0, gx0)
            aligned = abs(x0 - last[0]) < 0.8 * max(h, lh) or abs((x0 + x1) - (last[0] + last[2])) < 1.2 * max(h, lh)
            if -0.3 * h < gap < 0.9 * max(h, lh) and overlap > 0 and aligned and 0.6 < h / max(lh, 1) < 1.6:
                best = g
                break
        if best is None:
            groups.append({"r": list(it["r"]), "lines": [it]})
        else:
            best["lines"].append(it)
            best["r"] = [min(best["r"][0], x0), min(best["r"][1], y0), max(best["r"][2], x1), max(best["r"][3], y1)]
    return [{"box": [round(v, 1) for v in g["r"]], "text": "\n".join(ln["text"] for ln in g["lines"]),
             "lines": [{"box": [round(v, 1) for v in ln["r"]], "text": ln["text"], "conf": round(ln["conf"], 3)}
                       for ln in g["lines"]]} for g in groups]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video-dir", required=True, help="one video of read_videos.py: frames/ and ocr.jsonl")
    ap.add_argument("--n", type=int, required=True, help="frames to pick")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", help="sub-bench name (default: the output directory name)")
    a = ap.parse_args()
    D = Path(a.video_dir)
    rows = sorted((json.loads(ln) for ln in open(D / "ocr.jsonl", encoding="utf-8")), key=lambda r: r["frame"])
    t = [int(Path(r["frame"]).stem) for r in rows]
    T = t[-1] + 1
    picks, prev = [], set()
    for k in range(a.n):
        lo, hi = k * T / a.n, (k + 1) * T / a.n
        cand = sorted([r for r, ti in zip(rows, t) if lo <= ti < hi], key=lambda r: -score(r["lines"]))
        for r in cand:
            s = textset(r["lines"])
            if r in picks:
                continue
            if prev and s and len(s & prev) / len(s | prev) > 0.8 and r is not cand[-1]:
                continue
            picks.append(r)
            prev = s
            break
    rest = sorted([r for r in rows if r not in picks], key=lambda r: -score(r["lines"]))
    picks += rest[:a.n - len(picks)]
    picks.sort(key=lambda r: r["frame"])
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "draft").mkdir(exist_ok=True)
    for r in picks:
        shutil.copy(D / "frames" / r["frame"], out / "frames" / r["frame"])
        ti = int(Path(r["frame"]).stem)
        json.dump({"frame": r["frame"], "time": f"{ti // 60:02d}:{ti % 60:02d}", "source": "PP-OCR draft",
                   "boards": paragraphs(r["lines"])}, open(out / "draft" / f"{Path(r['frame']).stem}.json", "w"),
                  ensure_ascii=False, indent=1)
    json.dump({"name": a.name or out.name, "video": D.name, "frames": [r["frame"] for r in picks]},
              open(out / "item.json", "w"), ensure_ascii=False, indent=1)
    print(out.name, len(picks), "frames;", sum(score(r["lines"]) for r in picks), "draft Chinese characters;",
          "first", picks[0]["frame"], "last", picks[-1]["frame"])


if __name__ == "__main__":
    main()
