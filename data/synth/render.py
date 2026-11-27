"""Synthetic low-resolution Chinese text for game screens and videos.

For each sample:
  1. text: characters of the codebook charset drawn by frequency (prob ** alpha), with occasional punctuation and
     digit / Latin tokens; or, for a share of samples (--corpus-share, default 0.10), a passage of real sentences from
     the optional --corpus file (one paragraph per line; no corpus is distributed).
  2. render it with a random font, size, colour, outline and shadow, keeping a box for every character.
  3. composite it onto a background: a procedurally drawn board, a game screenshot (--bg-games) or a frame of a game
     video (--bg-video), avoiding places that already hold text; optionally on a translucent panel.
  4. save the text area at high resolution plus several low-resolution versions whose character height lies in
     given bands (default 5-8, 9-13 and 14-20 px), each with random degradations: sub-pixel shift, blur, resize
     kernel, 4:2:0 chroma, JPEG, noise. All parameters and boxes go into gt/<id>.json.

Document mode (--docs, GlyphBank training documents from make_glyph_docs.py): a JSONL of {"id", "lines"}; every
document is rendered in one font, one sample per text segment (at most 3 lines of L = 10-18 characters), with LR
bands (h_s, h_s), (9, 13), (14, 20) where h_s = 5 + document index mod 4.

Inputs: --charset (make_charset.py), --fonts (vet_fonts.py), optional --bg-games / --bg-video directories, each
indexed by index_backgrounds.py (bg_index.json). Without background directories every sample uses a drawn board.
Output: <out>/hr/<id>.png, <out>/lr/<id>_hNN.png, <out>/gt/<id>.json, <out>/index.jsonl, <out>/config.json.

  python data/synth/render.py --n 100000 --seed 2 --alpha 0.3 --out synth/balanced \\
      --bg-games resources/backgrounds/games --bg-video resources/backgrounds/video
"""
import argparse
import json
import math
import random
import re
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# font file, style tag, weight axis values (None = static font), native pixel size (pixel fonts), sampling weight.
# The Resource Han Rounded fonts have weight 0 by default and are used through --font-weights (game-style set).
FONTS = [
    ("NotoSansSC[wght].ttf", "sans", [400, 500, 700, 900], None, 4.0),
    ("NotoSerifSC[wght].ttf", "serif", [400, 600, 900], None, 2.0),
    ("DroidSansFallbackFull.ttf", "sans", None, None, 1.5),
    ("ZCOOLKuaiLe-Regular.ttf", "rounded_display", None, None, 1.0),
    ("ZCOOLQingKeHuangYou-Regular.ttf", "bold_display", None, None, 1.0),
    ("ZCOOLXiaoWei-Regular.ttf", "serif_display", None, None, 0.8),
    ("MaShanZheng-Regular.ttf", "calligraphy", None, None, 0.3),
    ("LongCang-Regular.ttf", "handwriting", None, None, 0.2),
    ("fusion-pixel-12px-monospaced-zh_hans.ttf", "pixel", None, 12, 1.2),
    ("fusion-pixel-10px-monospaced-zh_hans.ttf", "pixel", None, 10, 0.8),
    ("LXGWWenKai-Regular.ttf", "kai", None, None, 0.6),
    ("LXGWWenKai-Medium.ttf", "kai", None, None, 0.5),
    ("LXGWZhenKaiSlabGB-Regular.ttf", "kai_bold", None, None, 0.6),
    ("ChillKai.ttf", "kai", None, None, 0.4),
    ("LXGWMarkerGothic-Regular.ttf", "marker_sans", None, None, 0.8),
    ("LXGWNeoXiHei.ttf", "sans", None, None, 1.0),
    ("LXGWNeoZhiSong.ttf", "serif", None, None, 0.8),
    ("ZhuqueFangsong-Regular.ttf", "fangsong", None, None, 0.6),
    ("ChillRoundM.ttf", "rounded", None, None, 1.0),
    ("SmileySans-Oblique.ttf", "condensed_display", None, None, 0.8),
    ("Xiaolai-Regular.ttf", "handwriting", None, None, 0.6),
    ("Yozai-Regular.ttf", "handwriting_rounded", None, None, 0.5),
    ("Yozai-Medium.ttf", "handwriting_rounded", None, None, 0.5),
    ("ZhiMangXing-Regular.ttf", "calligraphy", None, None, 0.2),
    ("LiuJianMaoCao-Regular.ttf", "cursive", None, None, 0.1),
    ("fusion-pixel-8px-monospaced-zh_hans.ttf", "pixel", None, 8, 0.8),
    ("fusion-pixel-12px-proportional-zh_hans.ttf", "pixel", None, 12, 0.6),
    ("ChillBitmap_7px.ttf", "pixel", None, 8, 0.6),
    ("ChillBitmap_16px.ttf", "pixel", None, 16, 0.6),
    ("BoutiqueBitmap9x9_1.93.ttf", "pixel", None, 10, 0.5),
    ("BoutiqueBitmap9x9_Bold_1.93.ttf", "pixel", None, 10, 0.4),
    ("ResourceHanRoundedCN-Regular.ttf", "rounded", None, None, 0.0),
    ("ResourceHanRoundedCN-Medium.ttf", "rounded", None, None, 0.0),
    ("ResourceHanRoundedCN-Bold.ttf", "rounded_bold", None, None, 0.0),
    ("ResourceHanRoundedCN-Heavy.ttf", "rounded_bold", None, None, 0.0),
]
PUNCT = list("，。、！？：；") + ["“", "”", "…"]
PUNCT_W = [30, 25, 10, 8, 6, 5, 2, 3, 3, 2]
TOKENS = ["LV{n}", "{n}/{m}", "x{n}", "{n}", "+{n}", "HP", "MP", "VIP", "NEW", "OK", "No.{n}", "{n}%"]
VIVID = [(255, 220, 60), (255, 90, 60), (90, 220, 255), (120, 255, 120), (255, 160, 40), (255, 120, 200),
         (200, 160, 255), (255, 255, 255), (250, 240, 200)]
DARK = [(20, 20, 20), (40, 30, 20), (30, 40, 80), (90, 30, 20), (20, 70, 40), (60, 60, 60)]
LIGHT = [(255, 255, 255), (245, 245, 235), (230, 240, 255), (255, 250, 210)]
DEFAULT_BANDS = [(5, 8), (9, 13), (14, 20)]

G = {}  # per-process settings, filled by init()


# ------------------------------------------------------------------ resources
def load_charset(path):
    rows = [ln.split("\t") for ln in open(path, encoding="utf-8").read().splitlines()[1:]]
    return [r[0] for r in rows], np.array([float(r[3]) for r in rows])


@lru_cache(maxsize=1024)
def font(file, size, weight):
    f = ImageFont.truetype(str(Path(G["fonts"]) / file), size)
    if weight is not None:
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
    return f


@lru_cache(maxsize=64)
def asc_frac(file, native):
    """Baseline position inside the em cell (fraction from the top), chosen so the ink of typical
    Chinese characters is centred in the cell. Pixel fonts are snapped to their native pixel grid."""
    S = native * 8 if native else 200
    f = font(file, S, None)
    d = ImageDraw.Draw(Image.new("L", (1, 1)))
    cs = [d.textbbox((0, 0), c, font=f, anchor="ls") for c in "国圆量福鼎"]
    centre = np.median([(b[1] + b[3]) / 2 for b in cs])  # negative: above the baseline
    a = 0.5 - centre / S
    return round(a * native) / native if native else a


@lru_cache(maxsize=None)
def font_cmap(file):
    """Code points the font covers (only fonts that are sampled need to be installed)."""
    from fontTools.ttLib import TTFont
    return set(TTFont(str(Path(G["fonts"]) / file), lazy=True).getBestCmap())


def load_backgrounds(root, kind):
    """Background images of one directory, from its bg_index.json (index_backgrounds.py)."""
    if not root:
        return []
    root = Path(root)
    idx = json.loads((root / "bg_index.json").read_text(encoding="utf-8"))
    return [dict(b, kind=kind, file=str(root / b["path"])) for b in idx]


@lru_cache(maxsize=256)
def bg_image(path):
    return Image.open(path).convert("RGB")


# ------------------------------------------------------------------ text
def ctype(c):
    if "一" <= c <= "鿿":
        return "hanzi"
    if c.isdigit():
        return "digit"
    if c.isascii() and c.isalpha():
        return "latin"
    return "punct" if not c.isspace() else "space"


def sample_text(rng, chars, probs, cmap, corpus, alpha):
    if corpus and rng.random() < G["corpus_share"]:
        src = rng.choice(corpus)
        L = rng.randint(6, 18)
        n = rng.choices([1, 2, 3, 4, 5], [2, 3, 3, 2, 1])[0]
        start = rng.randint(0, max(0, len(src) - L * n))
        body = [c for c in src[start:start + L * n] if ord(c) in cmap or c in "，。！？、：；“”"]
        lines = [body[i:i + L] for i in range(0, len(body), L)][:n]
        lines = [[(c, ctype(c)) for c in ln] for ln in lines if ln]
        if lines:
            return lines, "corpus"
    ok = np.array([ord(c) in cmap for c in chars])
    p = np.where(ok, probs ** alpha, 0)
    p /= p.sum()
    n_lines = rng.choices([1, 2, 3, 4, 5, 6], [30, 25, 20, 12, 8, 5])[0]
    L = rng.randint(3, 18) if n_lines == 1 else rng.randint(6, 18)
    npr = np.random.default_rng(rng.randrange(2 ** 32))
    lines = []
    for li in range(n_lines):
        n = L if li < n_lines - 1 else max(2, rng.randint(L // 3, L))
        out = []
        while len(out) < n:
            r = rng.random()
            if out and r < 0.07 and out[-1][1] == "hanzi":
                out.append((rng.choices(PUNCT, PUNCT_W)[0], "punct"))
            elif r < 0.10:
                tok = rng.choice(TOKENS).format(n=rng.randint(0, 99), m=rng.randint(1, 99))
                out += [(c, ctype(c)) for c in tok]
            else:
                out.append((chars[npr.choice(len(chars), p=p)], "hanzi"))
        lines.append(out[:max(n, 1)])
    if rng.random() < 0.4 and lines[-1][-1][1] == "hanzi":
        lines[-1].append((rng.choice("。！？"), "punct"))
    lines = [[(c, t) for c, t in ln if ord(c) in cmap] for ln in lines]
    return [ln for ln in lines if ln], "random_freq"


# ------------------------------------------------------------------ colour helpers
def lum(c):
    c = np.asarray(c, float) / 255
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]


def contrast(a, b):
    la, lb = lum(a), lum(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def jitter(rng, c, d=20):
    return tuple(int(np.clip(v + rng.randint(-d, d), 0, 255)) for v in c)


# ------------------------------------------------------------------ background
def draw_board(rng, W, H):
    base = tuple(rng.randint(0, 255) for _ in range(3))
    im = Image.new("RGB", (W, H), base)
    if rng.random() < 0.5:  # gradient
        c2 = jitter(rng, base, 70)
        a = np.linspace(0, 1, H if rng.random() < 0.7 else W)
        g = (np.outer(1 - a, base) + np.outer(a, c2)).astype(np.uint8)
        arr = np.repeat(g[:, None, :], W, 1) if len(a) == H else np.repeat(g[None, :, :], H, 0)
        im = Image.fromarray(arr)
    if rng.random() < 0.3:  # subtle texture
        n = np.random.default_rng(rng.randrange(2 ** 32)).normal(0, rng.uniform(3, 10), (H, W, 1))
        im = Image.fromarray(np.clip(np.asarray(im, float) + n, 0, 255).astype(np.uint8))
    return im, {"kind": "board", "base": base}


def pick_image_bg(rng, pool, W, H, scale_hint):
    """Random crop (W x H) from a background image, avoiding its existing text when possible."""
    for _ in range(6):
        b = rng.choice(pool)
        img = bg_image(b["file"])
        s = max(W / img.width, H / img.height, scale_hint * rng.uniform(0.7, 1.6))
        iw, ih = int(math.ceil(img.width * s)), int(math.ceil(img.height * s))
        boxes = [[v * s for v in bx] for bx in b["text_boxes"]]
        for _ in range(30):
            x, y = rng.randint(0, iw - W), rng.randint(0, ih - H)
            if not any(bx[0] < x + W and bx[2] > x and bx[1] < y + H and bx[3] > y for bx in boxes):
                crop = img.resize((iw, ih), Image.BICUBIC).crop((x, y, x + W, y + H))
                return crop, {"kind": b["kind"], "src": f"{b['kind']}/{b['path']}", "scale": round(s, 4),
                              "crop_xywh": [x, y, W, H], "avoided_text_boxes": len(boxes)}
    return None, None


# ------------------------------------------------------------------ render one sample
def render(sid, seed, alpha, lr_per_sample, chars, probs, corpus, doc=None):
    """doc (document mode): {"lines": [str], "font": index into FONTS, "weight", "bands"} fixes the text,
    the font and the LR height bands (one font per document, as in one game)."""
    rng = random.Random(seed)
    fdef = FONTS[doc["font"]] if doc else rng.choices(FONTS, G.get("fw") or [f[4] for f in FONTS])[0]
    ffile, style, weights, native, _ = fdef
    cmap = font_cmap(ffile)
    if doc:
        lines = [[(c, ctype(c)) for c in ln if ord(c) in cmap] for ln in doc["lines"]]
        lines, tsrc = [ln for ln in lines if ln], "doc"
        if not lines:
            raise ValueError("font covers none of the segment")
    else:
        for _ in range(10):  # retry if the font filter removed every character
            lines, tsrc = sample_text(rng, chars, probs, cmap, corpus, alpha)
            if lines:
                break
    weight = doc["weight"] if doc else (rng.choice(weights) if weights else None)
    size = native * rng.choice([k for k in range(1, 9) if 24 <= native * k <= 64]) if native else rng.randint(28, 48)
    f = font(ffile, size, weight)
    spacing = int(round(size * rng.choice([0, 0, 0.05, 0.1, 0.15])))
    line_gap = int(round(size * rng.uniform(0.15, 0.7)))
    align = "left" if rng.random() < 0.75 else "center"

    # layout: per-character cells (advance x em box)
    asc = int(round(size * asc_frac(ffile, native)))
    widths = [sum(f.getlength(c) + spacing for c, _ in ln) - spacing for ln in lines]
    tw = int(math.ceil(max(widths)))
    th = len(lines) * size + (len(lines) - 1) * line_gap
    stroke = 0
    pad = int(size * rng.uniform(0.25, 1.0))
    W, H = tw + 2 * pad, th + 2 * pad

    # background
    games, video = G["bg_games"], G["bg_video"]
    r = rng.random()
    bg, bginfo = None, None
    if r < 0.35 and games:
        bg, bginfo = pick_image_bg(rng, games, W, H, scale_hint=size / 40)
    elif 0.35 <= r < 0.65 and video:
        bg, bginfo = pick_image_bg(rng, video, W, H, scale_hint=size / 12)
    if bg is None:
        bg, bginfo = draw_board(rng, W, H)
    bg = bg.convert("RGBA")

    panel = None
    if bginfo["kind"] != "board" and rng.random() < 0.35:  # translucent UI panel behind the text
        pc = rng.choice([(0, 0, 0), (20, 30, 60), (255, 255, 255), (250, 240, 210), (40, 20, 10)])
        pa = int(255 * rng.uniform(0.45, 0.9))
        inset = int(pad * rng.uniform(0.0, 0.6))
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(layer).rounded_rectangle((inset, inset, W - 1 - inset, H - 1 - inset),
                                                radius=int(size * rng.uniform(0, 0.6)), fill=pc + (pa,))
        bg = Image.alpha_composite(bg, layer)
        panel = {"color": pc, "alpha": pa, "inset": inset}
    elif bginfo["kind"] == "board" and rng.random() < 0.4:  # board border
        bc = jitter(rng, rng.choice(DARK + LIGHT + VIVID), 30)
        ImageDraw.Draw(bg).rounded_rectangle((1, 1, W - 2, H - 2), radius=int(size * rng.uniform(0, 0.5)),
                                             outline=bc + (255,), width=max(1, size // 12))
        bginfo["border"] = bc

    # text colour with a contrast guarantee
    region = np.asarray(bg.convert("RGB"))[pad:pad + th, pad:pad + tw].reshape(-1, 3)
    bg_mean = tuple(region.mean(0).astype(int)) if region.size else (128, 128, 128)
    if rng.random() < 0.35:
        color = jitter(rng, rng.choice(VIVID), 15)
    else:
        color = jitter(rng, rng.choice(DARK if lum(bg_mean) > 0.35 else LIGHT), 15)
    stroke_fill = None
    if region.size:
        L = lum(region)
        lo_c, hi_c = region[L <= np.percentile(L, 10)].mean(0), region[L >= np.percentile(L, 90)].mean(0)
        worst = min(contrast(color, lo_c), contrast(color, hi_c), contrast(color, bg_mean))
    else:
        worst = contrast(color, bg_mean)
    if worst < 2.5 or rng.random() < G["outline_p"]:  # outline (very common in game UIs)
        stroke = max(1, int(round(size * rng.uniform(0.04, 0.12))))
        stroke_fill = (0, 0, 0) if lum(color) > 0.3 else (255, 255, 255)
        stroke_fill = jitter(rng, stroke_fill, 25)
    shadow = None
    if rng.random() < G["shadow_p"]:
        shadow = {"dx": max(1, size // 16), "dy": max(1, size // 16), "blur": rng.choice([0, 0, 1, 2]),
                  "color": (0, 0, 0)}

    # draw text
    txt = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    shd = Image.new("RGBA", (W, H), (0, 0, 0, 0)) if shadow else None
    d = ImageDraw.Draw(txt)
    ds = ImageDraw.Draw(shd) if shd else None
    char_gt, line_gt = [], []
    for li, (ln, lw) in enumerate(zip(lines, widths)):
        x = pad + (0 if align == "left" else (tw - lw) / 2)
        y = pad + li * (size + line_gap)
        x0_line = x
        for ci, (c, ct) in enumerate(ln):
            adv = f.getlength(c)
            base = (x, y + asc)
            kw = dict(font=f, anchor="ls")
            if stroke:
                kw.update(stroke_width=stroke, stroke_fill=stroke_fill + (255,))
            if ds:
                ds.text((base[0] + shadow["dx"], base[1] + shadow["dy"]), c, fill=shadow["color"] + (200,), **kw)
            d.text(base, c, fill=color + (255,), **kw)
            ink = d.textbbox(base, c, font=f, anchor="ls", stroke_width=stroke)
            char_gt.append({"c": c, "type": ct, "line": li, "idx": ci,
                            "cell_hr": [round(x, 2), y, round(x + adv, 2), y + size],
                            "ink_hr": [int(v) for v in ink]})
            x += adv + spacing
        line_gt.append({"text": "".join(c for c, _ in ln),
                        "box_hr": [round(x0_line, 2), y, round(x - spacing, 2), y + size]})
    if shd:
        if shadow["blur"]:
            shd = shd.filter(ImageFilter.GaussianBlur(shadow["blur"]))
        bg = Image.alpha_composite(bg, shd)
    hr = Image.alpha_composite(bg, txt).convert("RGB")
    hr_np = np.asarray(hr)

    # low-resolution versions: one per height band, so the smallest sizes are always present
    bands = list((doc or {}).get("bands") or G.get("bands") or DEFAULT_BANDS)
    rng.shuffle(bands)
    lrs = []
    for lo, hi in sorted(bands[:lr_per_sample]):
        target = rng.randint(lo, hi)
        lrs.append(degrade(rng, hr_np, size, target, char_gt))

    meta = {
        "id": sid, "seed": seed, "text_source": tsrc,
        "text": "\n".join(ln["text"] for ln in line_gt),
        "n_lines": len(lines), "n_chars": len(char_gt),
        "hr_size": [W, H], "char_em_px_hr": size,
        "font": {"file": ffile, "style": style, "weight": weight, "size": size, "letter_spacing": spacing,
                 "line_gap": line_gap, "align": align},
        "color": color, "stroke": {"width": stroke, "color": stroke_fill}, "shadow": shadow,
        "background": bginfo | {"mean_rgb_under_text": [int(v) for v in bg_mean]}, "panel": panel,
        "lines": line_gt, "chars": char_gt,
        "lr": [{k: v for k, v in ln.items() if k != "img"} for ln in lrs],
        "box_note": "cell = advance width x em square (use for slicing); ink = tight glyph bbox incl. outline. "
                    "LR box = (HR box + shift_hr) * scale; see lr[].chars_cell_lr.",
    }
    return hr, lrs, meta


def degrade(rng, hr, em, target, char_gt):
    """One low-resolution version with character height `target` px and random degradations."""
    H, W = hr.shape[:2]
    s = target / em
    w, h = max(1, int(round(W * s))), max(1, int(round(H * s)))
    sx, sy = w / W, h / H
    img = hr.astype(np.float32)
    p = {"target_char_h": target}
    # sub-pixel phase: shift the HR image by a random fraction of one LR pixel
    dx, dy = rng.uniform(0, 1 / sx), rng.uniform(0, 1 / sy)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    p["shift_hr"] = [round(dx, 3), round(dy, 3)]
    if rng.random() < 0.5:
        sig = rng.uniform(0.3, 1.2)  # in LR pixels
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=sig / sx, sigmaY=sig / sy)
        p["blur_sigma_lr"] = round(sig, 3)
    method = rng.choices(["area", "linear", "cubic", "lanczos"], [4, 2, 2, 2])[0]
    flag = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC,
            "lanczos": cv2.INTER_LANCZOS4}[method]
    img = cv2.resize(img, (w, h), interpolation=flag)
    p["resize"] = method
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.4 and w >= 2 and h >= 2:  # 4:2:0 chroma, as in video
        ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
        for k in (1, 2):
            ch = cv2.resize(ycc[:, :, k], ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
            ycc[:, :, k] = cv2.resize(ch, (w, h), interpolation=cv2.INTER_LINEAR)
        img = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
        p["chroma420"] = True
    if rng.random() < 0.5:
        q = rng.randint(35, 95)
        ok, buf = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
        p["jpeg_quality"] = q
    if rng.random() < 0.3:
        sig = rng.uniform(1, 4)
        n = np.random.default_rng(rng.randrange(2 ** 32)).normal(0, sig, img.shape)
        img = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
        p["noise_sigma"] = round(sig, 2)
    p["size"] = [w, h]
    p["scale_xy"] = [round(sx, 6), round(sy, 6)]
    p["chars_cell_lr"] = [[round((b["cell_hr"][0] + dx) * sx, 2), round((b["cell_hr"][1] + dy) * sy, 2),
                           round((b["cell_hr"][2] + dx) * sx, 2), round((b["cell_hr"][3] + dy) * sy, 2)]
                          for b in char_gt]
    p["img"] = img
    return p


# ------------------------------------------------------------------ driver
def init(cfg):
    G.update(cfg)
    G["chars"], G["probs"] = load_charset(cfg["charset"])
    G["corpus"] = [ln.strip() for ln in open(cfg["corpus"], encoding="utf-8") if ln.strip()] if cfg["corpus"] else []
    G["bg_games"] = load_backgrounds(cfg["bg_games_dir"], "games")
    G["bg_video"] = load_backgrounds(cfg["bg_video_dir"], "video")


def work(job):
    sid, seed, out, doc = job
    try:
        hr, lrs, meta = render(sid, seed, G["alpha"], G["lr_per"], G["chars"], G["probs"], G["corpus"], doc)
        if doc:
            meta.update({k: doc[k] for k in ("doc", "seg", "short")})
    except Exception as e:
        return {"id": sid, "error": repr(e)}
    out = Path(out)
    used = set()
    hr.save(out / "hr" / f"{sid}.png")
    for ln, m in zip(lrs, meta["lr"]):
        name = f"{sid}_h{ln['target_char_h']:02d}.png"
        k = 1
        while name in used:  # several versions at the same height (e.g. --bands 5-8,5-8,5-8)
            k += 1
            name = f"{sid}_h{ln['target_char_h']:02d}_{k}.png"
        used.add(name)
        Image.fromarray(ln["img"]).save(out / "lr" / name)
        m["file"] = f"lr/{name}"
    meta["hr_file"] = f"hr/{sid}.png"
    (out / "gt" / f"{sid}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return {"id": sid, "text": meta["text"], "n_chars": meta["n_chars"], "n_lines": meta["n_lines"],
            "font": meta["font"]["file"], "bg": meta["background"]["kind"], "text_source": meta["text_source"],
            "lr_heights": [m["target_char_h"] for m in meta["lr"]],
            **({k: meta[k] for k in ("doc", "seg", "short")} if doc else {})}


def segments(text, L):
    """Split one document line into segments of at most 3 lines of L characters, at sentence ends."""
    if len(text) <= L:
        return [[text]]
    sents = [x for x in re.split(r"(?<=[。！？；])", text) if x]
    segs, cur = [], ""
    for x in sents:
        while len(x) > 3 * L:  # very long sentence: hard split
            segs.append(cur + x[:3 * L - len(cur)]) if len(cur) < 3 * L else segs.append(cur)
            x, cur = x[3 * L - len(cur):], ""
        if len(cur) + len(x) > 3 * L:
            segs.append(cur)
            cur = ""
        cur += x
    if cur:
        segs.append(cur)
    return [[s[i:i + L] for i in range(0, len(s), L)] for s in segs if s]


def doc_jobs(path, seed, out, max_seg):
    """One job per text segment of every document; calligraphy and cursive fonts are not used for documents."""
    ok = [i for i, f in enumerate(FONTS) if f[1] not in ("calligraphy", "cursive")]
    jobs = []
    for di, ln in enumerate(open(path, encoding="utf-8")):
        d = json.loads(ln)
        rng = random.Random(seed * 1_000_003 + di)
        fi = rng.choices(ok, [FONTS[i][4] for i in ok])[0]
        weight = rng.choice(FONTS[fi][2]) if FONTS[fi][2] else None
        L = rng.randint(10, 18)
        hs = 5 + di % 4
        segs = [(sg, len(x) <= L) for x in d["lines"] for sg in segments(x, L)][:max_seg]
        for si, (sg, short) in enumerate(segs):
            jobs.append((f"{di:04d}_{si:03d}", seed * 10_000_000 + di * 1000 + si, out,
                         {"lines": sg, "font": fi, "weight": weight, "bands": [(hs, hs), (9, 13), (14, 20)],
                          "doc": di, "seg": si, "short": short}))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--out", default="synth/render")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--charset", default="resources/charset_3500_freq.tsv", help="make_charset.py output")
    ap.add_argument("--fonts", default="resources/fonts", help="directory with the font files of FONTS")
    ap.add_argument("--bg-games", help="game screenshots (fetch_game_backgrounds.py) with bg_index.json")
    ap.add_argument("--bg-video", help="game video frames (sample_video_frames.py) with bg_index.json")
    ap.add_argument("--alpha", type=float, default=1.0, help="sampling prob ∝ freq**alpha (1 = true frequency)")
    ap.add_argument("--lr-per-sample", type=int, default=3)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--corpus", help="optional text file of real sentences, one paragraph per line")
    ap.add_argument("--corpus-share", type=float, default=0.10, help="share of samples drawn from --corpus")
    ap.add_argument("--docs", help="document mode: JSONL of {id, lines} (make_glyph_docs.py)")
    ap.add_argument("--max-seg", type=int, default=40, help="document mode: segments kept per document")
    ap.add_argument("--font-weights", help="<font file>=<weight>,... replaces the font mix (unlisted fonts get 0)")
    ap.add_argument("--outline-p", type=float, default=0.25, help="probability of an outline (besides low contrast)")
    ap.add_argument("--shadow-p", type=float, default=0.25, help="probability of a drop shadow")
    ap.add_argument("--bands", help="comma list of LR height bands, e.g. 5-8,5-8,5-8 (default 5-8,9-13,14-20)")
    a = ap.parse_args()
    out = Path(a.out)
    for s in ("hr", "lr", "gt"):
        (out / s).mkdir(parents=True, exist_ok=True)
    if not (a.bg_games or a.bg_video):
        print("no background directories given: every sample uses a drawn board", flush=True)
    jobs = [(f"{i:06d}", a.seed * 10_000_000 + i, str(out), None) for i in range(a.n)] if not a.docs else \
        doc_jobs(a.docs, a.seed, str(out), a.max_seg)
    cfg = {"charset": a.charset, "fonts": a.fonts, "bg_games_dir": a.bg_games, "bg_video_dir": a.bg_video,
           "alpha": a.alpha, "lr_per": a.lr_per_sample, "corpus": a.corpus, "corpus_share": a.corpus_share,
           "outline_p": a.outline_p, "shadow_p": a.shadow_p,
           "bands": [tuple(int(v) for v in b.split("-")) for b in a.bands.split(",")] if a.bands else None}
    if a.font_weights:
        fw = dict((k, float(v)) for k, v in (x.split("=") for x in a.font_weights.split(",")))
        assert set(fw) <= {f[0] for f in FONTS}, set(fw) - {f[0] for f in FONTS}
        cfg["fw"] = [fw.get(f[0], 0.0) for f in FONTS]
    rows, errs = [], []
    with Pool(a.workers, initializer=init, initargs=(cfg,)) as pool:
        for k, r in enumerate(pool.imap_unordered(work, jobs, chunksize=8)):
            (errs if "error" in r else rows).append(r)
            if (k + 1) % 500 == 0:
                print(k + 1, "done", flush=True)
    rows.sort(key=lambda r: r["id"])
    with open(out / "index.jsonl", "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"n": a.n, "seed": a.seed, "alpha": a.alpha, "lr_per_sample": a.lr_per_sample, "bands": a.bands,
               "corpus": a.corpus, "corpus_share": a.corpus_share, "docs": a.docs,
               "font_weights": a.font_weights, "outline_p": a.outline_p, "shadow_p": a.shadow_p,
               "errors": errs}, open(out / "config.json", "w"), ensure_ascii=False, indent=1)
    print(len(rows), "samples,", len(errs), "errors", errs[:3])


if __name__ == "__main__":
    main()
