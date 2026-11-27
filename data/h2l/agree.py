"""H2L line selection and the agreement rule, shared by h2l_cuts.py and h2l_crops.py.

A PP-OCR line of an unlabelled video (read_videos.py) is a candidate when
  * PP-OCR's confidence is >= --conf, its normalised text has >= 2 characters, all in the codebook;
  * its box is horizontal (top edge tilt <= 15 % of the box height);
  * it is large in the recording: em = min(box height / 1.15, box width / character cells) >= --min-em, with at
    most 22 character cells and a cell pitch <= 1.8 x the box height;
  * the same text at the same place (16 px grid) was not seen before in the video, and the text was accepted fewer
    than --max-per-text times in the video.
It is accepted when our own pipeline, reading it at native resolution (CutNet box refinement, CutNet cuts,
CodebookNet top-1), finds exactly one piece per character, no piece labelled <junk>, and the same text as PP-OCR:
two independent readers agree, so the labels and the native cuts are right. No hand labels are used.
Each accepted line is then shrunk to random line heights in [4.5, 9] px (shrink_copy).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from data.common import CJK, NORM, imread_rgb, units
from phrolova_t.codebooknet import classify
from phrolova_t.cutnet import cut_probs, refine_box, slice_peaks
from phrolova_t.geometry import crop_piece, jpeg

H_RANGE = (4.5, 9.0)     # line heights after the shrink (px)
Q_RANGE = (55, 91)       # JPEG quality of the shrunk copy: integers 55..90
EXCLUDE_WARNING = ("Never pass a benchmark video (any video of TinyHanzi or of another test set) to H2L: its frames "
                   "would leak into training. List them with --exclude; the build refuses to read them.")


def add_args(ap, k, min_em):
    """The arguments common to both builders."""
    ap.add_argument("--root", default="h2l_videos", help="read_videos.py output directory")
    ap.add_argument("--videos", required=True, help="comma list of video ids (vNN) or file names to read")
    ap.add_argument("--exclude", default="", help="comma list of benchmark video ids or file names that must never "
                                                  "be read. " + EXCLUDE_WARNING)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0, help="shard number (output name and random seed)")
    ap.add_argument("--k", type=int, default=k, help="shrunk copies per accepted line")
    ap.add_argument("--min-em", type=float, default=min_em, help="candidate lines: native em >= this (px)")
    ap.add_argument("--conf", type=float, default=0.9, help="candidate lines: PP-OCR confidence >= this")
    ap.add_argument("--max-per-text", type=int, default=6, help="accepted copies of one text per video")
    ap.add_argument("--cutnet", default="checkpoints/cutnet.pt", help="CutNet for the native-resolution cuts")
    ap.add_argument("--cutnet-box", default="checkpoints/cutnet_box.pt")
    ap.add_argument("--codebooknet", default="checkpoints/codebooknet.pt")
    ap.add_argument("--device", default="cuda")


def resolve_videos(root, videos, exclude):
    """Video ids to read; refuses any video named in `exclude` (by id or file name)."""
    meta = {m["vid"]: m for m in json.load(open(Path(root) / "videos.json"))}
    by_file = {m["file"]: v for v, m in meta.items()}
    vids = [by_file.get(v, v) for v in videos.split(",") if v]
    ex = {by_file.get(v, v) for v in exclude.split(",") if v}
    if not ex:
        print("WARNING: --exclude is empty. " + EXCLUDE_WARNING, file=sys.stderr, flush=True)
    bad = [v for v in vids if v in ex]
    if bad:
        raise SystemExit(f"refusing to read excluded (benchmark) videos: {bad}")
    unknown = [v for v in vids if v not in meta]
    if unknown:
        raise SystemExit(f"unknown videos {unknown}; known: {sorted(meta)}")
    return vids


def candidate(ln, vocab, a):
    """-> (text, x0, y0, x1, y1, em) for a candidate PP-OCR line, else None."""
    t = ln["text"].translate(NORM).replace(" ", "")
    if ln["conf"] < a.conf or len(t) < 2 or not all(c in vocab for c in t):
        return None
    b = np.array(ln["box"])
    x0, x1, y0, y1 = b[:, 0].min(), b[:, 0].max(), b[:, 1].min(), b[:, 1].max()
    if abs(b[0, 1] - b[1, 1]) > 0.15 * (y1 - y0):
        return None
    u = units(t)
    em = min((y1 - y0) / 1.15, (x1 - x0) / u)
    if em < a.min_em or u > 22 or (x1 - x0) / u > 1.8 * (y1 - y0):
        return None
    return t, x0, y0, x1, y1, em


class VideoLines:
    """Candidate lines of one video in frame order. Iterating yields dicts with vid, frame, image (a callable that
    loads the RGB frame once), text, x0, y0, x1, y1, em, cy; call accepted(text) when a line is accepted."""

    def __init__(self, root, vid, vocab, a, stats):
        self.vd, self.vid, self.vocab, self.a, self.st = Path(root) / vid, vid, vocab, a, stats
        self.ntext = {}

    def accepted(self, t):
        self.st["accepted"] += 1
        self.ntext[t] = self.ntext.get(t, 0) + 1

    def __iter__(self):
        seen = set()
        for row in open(self.vd / "ocr.jsonl", encoding="utf-8"):
            fr = json.loads(row)
            cache = {}

            def image(name=fr["frame"]):
                if "img" not in cache:
                    cache["img"] = imread_rgb(self.vd / "frames" / name)
                return cache["img"]
            for ln in fr["lines"]:
                self.st["lines"] += 1
                c = candidate(ln, self.vocab, self.a)
                if c is None:
                    continue
                t, x0, y0, x1, y1, em = c
                cy = (y0 + y1) / 2
                key = (t, int(cy // 16), int((x0 + x1) / 2 // 16))
                if key in seen or self.ntext.get(t, 0) >= self.a.max_per_text:
                    continue
                seen.add(key)
                self.st["cand"] += 1
                yield {"vid": self.vid, "frame": fr["frame"], "image": image, "text": t, "x0": x0, "y0": y0,
                       "x1": x1, "y1": y1, "em": em, "cy": cy}


def read_native(reader, cut, img, c):
    """Our native-resolution reading of candidate c. -> (refined box, pieces) when it agrees with PP-OCR, else None."""
    dev = reader.dev
    bx = refine_box(reader.box, img, c["x0"], c["cy"] - c["em"] / 2, c["x1"], c["cy"] + c["em"] / 2, device=dev)
    emr, cyr = bx[3] - bx[1], (bx[1] + bx[3]) / 2
    segs = slice_peaks(cut_probs(cut, img, bx[1], bx[3], bx[0], bx[2], device=dev))
    if len(segs) != len(c["text"]):
        return None
    P, _ = classify(reader.cls, [crop_piece(img, (s0 + s1) / 2, cyr, emr) for s0, s1 in segs])
    ids = P.argmax(1).tolist()
    if reader.junk in ids or "".join(reader.vocab[i] for i in ids) != c["text"]:
        return None
    return bx, segs


def shrink_copy(img, x0, x1, cyr, emr, rng):
    """Crop around the line with a random integer origin (a random sub-pixel phase after the shrink), shrink it with
    INTER_AREA so that the line is em_t ~ U[4.5, 9] px tall, then JPEG with q ~ U{55..90}.
    -> (small image, em_t, scale r, crop origin ox, oy, q). Coordinates map as x_lr = (x - o) * r, in the continuous
    convention (pixel i spans [i, i + 1])."""
    em_t = rng.uniform(*H_RANGE)
    r = em_t / emr
    ox = int(max(0, np.floor(x0 - 3 * emr))) + int(rng.integers(0, max(1, int(np.ceil(1 / r)))))
    oy = int(max(0, np.floor(cyr - 2.5 * emr))) + int(rng.integers(0, max(1, int(np.ceil(1 / r)))))
    ex, ey = int(min(img.shape[1], np.ceil(x1 + 3 * emr))), int(min(img.shape[0], np.ceil(cyr + 2.5 * emr)))
    small = cv2.resize(img[oy:ey, ox:ex], None, fx=r, fy=r, interpolation=cv2.INTER_AREA)
    q = int(rng.integers(*Q_RANGE))
    return jpeg(small, q), em_t, r, ox, oy, q


def char_type(c):
    if CJK.match(c):
        return "hanzi"
    if c.isdigit():
        return "digit"
    return "latin" if c.isascii() and c.isalpha() else "punct"
