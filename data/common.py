"""Helpers shared by the data scripts: text normalisation, the em of a line box, RGB image I/O and the line window
of a built benchmark set.

The em of a line (the height of a full-width character cell) is estimated from its box and text as
min(box height / 1.15, box width / character cells), where a Chinese character or full-width punctuation mark is one
cell and anything else 0.55 cell.
"""
import json
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

# punctuation variants mapped to the codebook's forms (also used by tinyhanzi/score.py, which keeps its own copy)
NORM = str.maketrans({"「": "“", "」": "”", "『": "“", "』": "”", "…": "。", "～": "！", "~": "！", "·": "",
                      "?": "？", "!": "！", ",": "，", ":": "：", ";": "；", "(": "（", ")": "）"})
CJK = re.compile(r"[一-鿿]")
FULL_WIDTH_PUNCT = "，。！？：；“”（）、《》"
INDEX_KEYS = ("id", "doc", "ver", "h", "text", "low", "cjk", "oov")


def full_width(c):
    return 1.0 if CJK.match(c) or c in FULL_WIDTH_PUNCT else 0.55


def units(t):
    """Width of a text in character cells."""
    return sum(full_width(c) for c in t)


def line_em(t, x0, y0, x1, y1):
    return min((y1 - y0) / 1.15, (x1 - x0) / units(t))


def clean(t):
    """Normalised text with all whitespace removed."""
    return re.sub(r"\s+", "", t.translate(NORM))


def imread_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img[:, :, ::-1].copy()


def imwrite_rgb(path, img):
    cv2.imwrite(str(path), np.ascontiguousarray(img[:, :, ::-1]))


def window(im, em, cy, x0, x1):
    """The window stored for a benchmark line: 1 em left / right of the line, 1.5 em above / below its centre.
    -> (window, line box in window pixels)."""
    H, W = im.shape[:2]
    ya, yb = int(max(0, np.floor(cy - 1.5 * em))), int(min(H, np.ceil(cy + 1.5 * em)))
    xa, xb = int(max(0, np.floor(x0 - em))), int(min(W, np.ceil(x1 + em)))
    return im[ya:yb, xa:xb], [x0 - xa, cy - em / 2 - ya, x1 - xa, cy + em / 2 - ya]


def load_vocab(codebooknet):
    """The codebook (3,548 classes, last = <junk>) stored in a CodebookNet checkpoint."""
    import torch
    return torch.load(codebooknet, map_location="cpu", weights_only=False)["vocab"]


def new_set(out, clear=False):
    """Create the layout of a built set (lr/, native/, gt/) and open its index.jsonl for writing."""
    out = Path(out)
    if clear and out.exists():
        shutil.rmtree(out)
    for s in ("lr", "native", "gt"):
        (out / s).mkdir(parents=True, exist_ok=True)
    return open(out / "index.jsonl", "w", encoding="utf-8")


def write_line(out, idx, g):
    """Write one line record: gt/<id>.json (everything) and a row of index.jsonl (INDEX_KEYS)."""
    (Path(out) / "gt" / f"{g['id']}.json").write_text(json.dumps(g, ensure_ascii=False), encoding="utf-8")
    idx.write(json.dumps({k: g[k] for k in INDEX_KEYS}, ensure_ascii=False) + "\n")
