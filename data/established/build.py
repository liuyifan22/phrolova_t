"""Established Chinese OCR benchmarks in the TinyHanzi layout, shrunk to 5-7 px with the TinyHanzi protocol (CPU;
omni-det needs PaddleOCR and a GPU).

Sources (download them yourself; nothing is redistributed):
  BCTR          Chen et al., "Benchmarking Chinese Text Recognition" (FudanVI): test LMDBs of the web, scene and
                document subsets. https://github.com/FudanVI/benchmarking-chinese-text-recognition (the paper's sets
                were taken from the Hugging Face copy https://huggingface.co/datasets/Yesianrohn/BCTR_Filter, whose
                test LMDBs hold web 8,033 of 14,059, scene 51,767 of 63,646 and document all 50,000 samples).
                --bctr is the directory holding web_test/, scene_test/ and document_test/.
  OmniDocBench  CVPR 2025, https://huggingface.co/datasets/opendatalab/OmniDocBench. --omnidoc holds
                OmniDocBench.json and images/.
  Real-CE       ICCV 2023, https://github.com/mjq11302010044/Real-CE. --realce is its val directory (annos/, 13mm/,
                52mm/).

BCTR protocol: lines with native crop height >= 24 px, width >= 1.5 x height, 2-25 characters, >= 2 Chinese
characters; --n (1,000) sampled with seed 0, the same lines at every height. The crop is padded by 1.6 em on every
side (edge replication) so that the window has the margins of TinyHanzi, shrunk with INTER_AREA so that one em is
--target px, then JPEG q75. Every line is its own document (no context exists).

OmniDocBench protocol: --per (8) pages per data source (seeded), simplified Chinese, historical documents excluded.
Blocks of the text-like categories without LaTeX ($) or HTML and with >= 2 Chinese characters. omni-det detects and
reads the lines of each block at native resolution (PP-OCRv5 server det + rec); omni splits the block's human
transcript at the line boundaries of the alignment between the concatenated readings and the transcript, keeps a
block when that reading is within CER 5 % of the transcript and a line when its own reading is within NED 0.15 of
its transcript piece (this only checks the split; the scored text is the human transcript). Each page is shrunk as a
whole so that its median line em is --target px, JPEG q75: lines <= 8.5 px are targets ("s"), lines >= 10 px
(titles, headings) context ("l"). One page = one document.

Real-CE protocol (val split): horizontal lines (quad tilt <= 10 deg) with 2-25 characters, >= 2 Chinese.
--target 0 keeps the 13 mm shot at its real resolution (the registered image x 1/4, INTER_AREA, no JPEG); --target
5/6/7 shrinks the 13 mm window so that one em is t px, then JPEG q75. native/ holds the 52 mm shot. Score with
score.py --t2s (labels are simplified even on traditional signs).

Document ids skip multiples of 5 (as in the paper's runs). Output: <out-dir>/<set>_h<target> (bctr_web, bctr_scene,
bctr_doc, omnidoc, realce) in the built sub-bench layout, plus meta.json.

  python data/established/build.py bctr --sub web --target 6 --bctr downloads/bctr
  python data/established/build.py omni-det --omnidoc downloads/omnidoc --det established/omnidoc_det.jsonl
  python data/established/build.py omni --target 6 --omnidoc downloads/omnidoc --det established/omnidoc_det.jsonl
  python data/established/build.py realce --target 6 --realce downloads/RealCE/val
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from data.common import CJK, clean, imread_rgb, imwrite_rgb, line_em, load_vocab, new_set, units, window, write_line
from phrolova_t.geometry import jpeg

TEXTY = {"text_block", "title", "figure_caption", "table_caption", "figure_footnote", "table_footnote", "header",
         "footer", "page_footnote"}
LMDB = {"web": "web_test", "scene": "scene_test", "document": "document_test"}
SUB_NAME = {"web": "web", "scene": "scene", "document": "doc"}


def docid(k):
    """Document ids that are never multiples of 5."""
    return 5 * (k // 4) + k % 4 + 1


# ---------------------------------------------------------------- BCTR
def bctr_pick(path, sub, n=1000, seed=0):
    import lmdb
    env = lmdb.open(str(path), readonly=True, lock=False)
    cand = []
    with env.begin() as t:
        N = int(t.get(b"num-samples"))
        for i in range(1, N + 1):
            lab = clean(t.get(f"label-{i:09d}".encode()).decode())
            if not (2 <= len(lab) <= 25 and len(CJK.findall(lab)) >= 2):
                continue
            buf = t.get(f"image-{i:09d}".encode())
            im = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            H, W = im.shape[:2]
            if H >= 24 and W >= 1.5 * H:
                cand.append((i, lab, buf))
    random.Random(seed).shuffle(cand)
    print(f"bctr {sub}: {N} samples, {len(cand)} eligible", flush=True)
    return cand[:n], N, len(cand)


def cmd_bctr(a, V):
    src = Path(a.bctr) / LMDB[a.sub]
    pick, N, n_ok = bctr_pick(src, a.sub, a.n)
    out = Path(a.out_dir) / f"bctr_{SUB_NAME[a.sub]}_h{a.target}"
    idx = new_set(out, clear=True)
    for k, (i, lab, buf) in enumerate(pick):
        im = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
        H, W = im.shape[:2]
        em = min(H / 1.15, W / units(lab))
        p = int(np.ceil(1.6 * em))
        nat = cv2.copyMakeBorder(np.ascontiguousarray(im), p, p, p, p, cv2.BORDER_REPLICATE)
        cy, x0, x1 = p + H / 2, p, p + W
        f = a.target / em
        small = jpeg(cv2.resize(nat, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))
        sid = f"{a.sub[:3]}{i:06d}_000"
        win_n, box_n = window(nat, em, cy, x0, x1)
        win_l, box_l = window(small, em * f, cy * f, x0 * f, x1 * f)
        imwrite_rgb(out / "native" / f"{sid}.png", win_n)
        imwrite_rgb(out / "lr" / f"{sid}.png", win_l)
        write_line(out, idx, {
            "id": sid, "doc": docid(k), "video": f"bctr_{a.sub}", "frame": f"{a.sub}-{i}", "text": lab, "ver": "s",
            "h": int(round(em * f)), "em_lr": em * f, "box_lr": box_l, "em_native": em, "box_native": box_n,
            "scale": f, "board": 0, "line": 0, "kind": "", "partial": False, "how": "crop",
            "cjk": len(CJK.findall(lab)), "oov": sum(c not in V for c in lab), "low": True, "lmdb_index": i})
    idx.close()
    json.dump({"source": f"BCTR {a.sub} test", "samples": N, "eligible": n_ok, "picked": len(pick),
               "target": a.target}, open(out / "meta.json", "w"))
    print(out.name, len(pick), "lines", flush=True)


# ---------------------------------------------------------------- OmniDocBench
def omni_pages(root, per=8, seed=0):
    D = json.load(open(Path(root) / "OmniDocBench.json", encoding="utf-8"))
    by = defaultdict(list)
    for p in D:
        at = p["page_info"]["page_attribute"]
        if at["language"] == "simplified_chinese" and at["data_source"] != "historical_document":
            by[at["data_source"]].append(p)
    pages = []
    for src in sorted(by):
        L = sorted(by[src], key=lambda p: p["page_info"]["image_path"])
        random.Random(f"{seed}{src}").shuffle(L)
        pages += L[:per]
    return pages


def blocks(p):
    for d in p["layout_dets"]:
        t = d.get("text") or ""
        if d["category_type"] in TEXTY and not d.get("ignore") and t and "$" not in t and "<" not in t \
                and len(CJK.findall(t)) >= 2:
            xs, ys = d["poly"][0::2], d["poly"][1::2]
            yield d, [min(xs), min(ys), max(xs), max(ys)]


def cmd_omni_det(a, V):
    from paddleocr import TextDetection, TextRecognition
    det = TextDetection(model_name="PP-OCRv5_server_det", device=a.paddle_device)
    rec = TextRecognition(model_name="PP-OCRv5_server_rec", device=a.paddle_device)
    Path(a.det).parent.mkdir(parents=True, exist_ok=True)
    fo = open(a.det, "w", encoding="utf-8")
    for n, p in enumerate(omni_pages(a.omnidoc, a.per)):
        img = cv2.imread(str(Path(a.omnidoc) / "images" / p["page_info"]["image_path"]))
        H, W = img.shape[:2]
        out = []
        for d, (x0, y0, x1, y1) in blocks(p):
            pad = 6
            xa, ya, xb, yb = int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(W, x1 + pad)), int(min(H, y1 + pad))
            crop = img[ya:yb, xa:xb]
            if crop.size == 0:
                continue
            r = det.predict(crop)[0]
            lines = []
            for poly in r["dt_polys"]:
                poly = np.asarray(poly, float)
                lx0, ly0 = poly.min(0)
                lx1, ly1 = poly.max(0)
                if lx1 - lx0 >= 1.2 * (ly1 - ly0):
                    lines.append([float(lx0 + xa), float(ly0 + ya), float(lx1 + xa), float(ly1 + ya)])
            lines.sort(key=lambda b: ((b[1] + b[3]) / 2, b[0]))
            ims = [img[int(b[1]):int(np.ceil(b[3])), int(b[0]):int(np.ceil(b[2]))] for b in lines]
            reads = [o["rec_text"] for o in rec.predict(ims)] if ims else []
            out.append({"anno_id": d["anno_id"], "cat": d["category_type"], "box": [x0, y0, x1, y1], "text": d["text"],
                        "lines": lines, "reads": reads})
        info = p["page_info"]
        fo.write(json.dumps({"image": info["image_path"], "src": info["page_attribute"]["data_source"], "H": H, "W": W,
                             "blocks": out}, ensure_ascii=False) + "\n")
        print(n, p["page_info"]["image_path"], len(out), flush=True)
    fo.close()


def lev_ops(a, b):
    """Levenshtein alignment: for each position of a (and its end) the matching position in b; and the distance."""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1), np.int32)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ai != b[j - 1]))
    pos = [0] * (n + 1)
    i, j = n, m
    pos[n] = m
    while i > 0:
        if j > 0 and D[i, j] == D[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
            continue
        pos[i] = j
    return pos, int(D[n, m])


def ned(a, b):
    return lev_ops(a, b)[1] / max(1, len(a), len(b))


def omni_lines(r, st):
    """(box, transcript piece, block index, line index) per kept line of one page."""
    out = []
    for bi, b in enumerate(r["blocks"]):
        G = clean(b["text"])
        reads = [clean(t) for t in b["reads"]]
        if not b["lines"] or not G:
            st["block_empty"] += 1
            continue
        R = "".join(reads)
        pos, d = lev_ops(R, G)
        if d > 0.05 * max(len(G), len(R)):
            st["block_cer"] += 1
            continue
        st["block_ok"] += 1
        c = 0
        for li, (box, t) in enumerate(zip(b["lines"], reads)):
            piece = G[pos[c] if c else 0: pos[c + len(t)] if li < len(reads) - 1 else len(G)]
            c += len(t)
            if not piece or ned(t, piece) > 0.15:
                st["line_split"] += 1
                continue
            out.append((box, piece, bi, li))
    return out


def cmd_omni(a, V):
    out = Path(a.out_dir) / f"omnidoc_h{a.target}"
    idx = new_set(out, clear=True)
    st = Counter()
    for doc, r in enumerate(map(json.loads, open(a.det, encoding="utf-8"))):
        L = []
        for (x0, y0, x1, y1), t, bi, li in omni_lines(r, st):
            if len(t) >= 2 and y1 - y0 > x1 - x0:
                continue
            em = line_em(t, x0, y0, x1, y1)
            if em >= 6:
                L.append(dict(box=(x0, y0, x1, y1), text=t, bi=bi, li=li, em=em))
        if not L:
            continue
        img = imread_rgb(Path(a.omnidoc) / "images" / r["image"])
        f = a.target / float(np.median([ln["em"] for ln in L]))
        small = jpeg(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))
        stem = Path(r["image"]).stem.replace("_", "-")
        for ln in L:
            h = ln["em"] * f
            ver = "s" if h <= 8.5 else ("l" if h >= 10 else None)
            if ver is None or h < 4.5:
                st["dropped"] += 1
                continue
            x0, y0, x1, y1 = ln["box"]
            cy = (y0 + y1) / 2
            sid = f"{stem}_{ln['bi']:03d}{ln['li']:02d}"
            win_l, box_l = window(small, ln["em"] * f, cy * f, x0 * f, x1 * f)
            win_n, box_n = window(img, ln["em"], cy, x0, x1)
            imwrite_rgb(out / "lr" / f"{sid}.png", win_l)
            imwrite_rgb(out / "native" / f"{sid}.png", win_n)
            g = {"id": sid, "doc": docid(doc), "video": "omnidoc", "frame": r["image"], "src": r["src"],
                 "text": ln["text"], "ver": ver, "h": int(round(h)), "em_lr": ln["em"] * f, "box_lr": box_l,
                 "em_native": ln["em"], "box_native": box_n, "scale": f, "board": ln["bi"], "line": ln["li"],
                 "kind": "", "partial": False, "how": "det+align", "cjk": len(CJK.findall(ln["text"])),
                 "oov": sum(c not in V for c in ln["text"]), "low": ver == "s"}
            write_line(out, idx, g)
            st[ver] += 1
            st[f"cjk_{ver}"] += g["cjk"]
    idx.close()
    json.dump(dict(st), open(out / "meta.json", "w"))
    print(out.name, dict(st), flush=True)


# ---------------------------------------------------------------- Real-CE
def realce_lines(root):
    """Real-CE val lines. Annotations are GBK, quads in the 2680 x 1872 grid all three focal lengths are registered
    to."""
    out = []
    for f in sorted((Path(root) / "annos").glob("*.txt")):
        for li, ln in enumerate(f.read_bytes().decode("gbk", "replace").splitlines()):
            p = ln.split(",", 8)
            if len(p) < 9:
                continue
            q = np.array(list(map(float, p[:8]))).reshape(4, 2)
            t = clean(p[8])
            ang = abs(np.degrees(np.arctan2(q[1, 1] - q[0, 1], q[1, 0] - q[0, 0])))
            x0, y0 = q.min(0)
            x1, y1 = q.max(0)
            if 2 <= len(t) <= 25 and len(CJK.findall(t)) >= 2 and ang <= 10 and x1 - x0 >= y1 - y0:
                out.append(dict(image=f.stem, li=li, text=t, box=(x0, y0, x1, y1)))
    return out


def cmd_realce(a, V):
    root = Path(a.realce)
    out = Path(a.out_dir) / f"realce_h{a.target}"
    idx = new_set(out, clear=True)
    L = realce_lines(root)
    cache = {}
    for k, ln in enumerate(L):
        if ln["image"] not in cache:
            cache = {ln["image"]: (imread_rgb(root / "13mm" / f"{ln['image']}.JPG"),
                                   imread_rgb(root / "52mm" / f"{ln['image']}.JPG"))}
        lo, hi = cache[ln["image"]]
        x0, y0, x1, y1 = ln["box"]
        t = ln["text"]
        em = line_em(t, x0, y0, x1, y1)
        cy = (y0 + y1) / 2
        f = 0.25 if a.target == 0 else a.target / em
        win13, _ = window(lo, 1.6 * em, cy, x0, x1)  # a wider crop first, so the shrink sees its neighbourhood
        wn, bn = window(hi, em, cy, x0, x1)
        ya, xa = int(max(0, np.floor(cy - 1.5 * 1.6 * em))), int(max(0, np.floor(x0 - 1.6 * em)))
        small = cv2.resize(win13, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        if a.target:
            small = jpeg(small)
        wl, bl = window(small, em * f, (cy - ya) * f, (x0 - xa) * f, (x1 - xa) * f)
        sid = f"rce{k:05d}_000"
        imwrite_rgb(out / "lr" / f"{sid}.png", wl)
        imwrite_rgb(out / "native" / f"{sid}.png", wn)
        write_line(out, idx, {
            "id": sid, "doc": docid(k), "video": "realce", "frame": f"{ln['image']}#{ln['li']}", "text": t,
            "ver": "s", "h": int(round(em * f)), "em_lr": em * f, "box_lr": bl, "em_native": em, "box_native": bn,
            "scale": f, "board": 0, "line": ln["li"], "kind": "", "partial": False, "how": "anno",
            "cjk": len(CJK.findall(t)), "oov": sum(c not in V for c in t), "low": True})
    idx.close()
    json.dump({"source": "Real-CE val (ICCV 2023), 13 mm low-resolution shot", "lines": len(L), "target": a.target},
              open(out / "meta.json", "w"))
    print(out.name, len(L), "lines", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["bctr", "omni-det", "omni", "realce"])
    ap.add_argument("--target", type=int, default=6, help="line height after the shrink (px); realce: 0 = real")
    ap.add_argument("--out-dir", default="established")
    ap.add_argument("--sub", choices=["web", "scene", "document"], help="bctr subset")
    ap.add_argument("--n", type=int, default=1000, help="bctr: lines sampled per subset")
    ap.add_argument("--per", type=int, default=8, help="omni-det: OmniDocBench pages per data source")
    ap.add_argument("--bctr", default="downloads/bctr", help="directory with the BCTR test LMDBs")
    ap.add_argument("--omnidoc", default="downloads/omnidoc", help="OmniDocBench.json and images/")
    ap.add_argument("--det", default="established/omnidoc_det.jsonl", help="omni-det output, omni input")
    ap.add_argument("--realce", default="downloads/RealCE/val", help="Real-CE val directory")
    ap.add_argument("--paddle-device", default="gpu:0", help="omni-det: PaddleOCR device")
    ap.add_argument("--codebooknet", default="checkpoints/codebooknet.pt", help="codebook for the oov counts")
    a = ap.parse_args()
    if a.cmd == "bctr" and not a.sub:
        ap.error("bctr needs --sub")
    V = set(load_vocab(a.codebooknet)) if a.cmd != "omni-det" else None
    {"bctr": cmd_bctr, "omni-det": cmd_omni_det, "omni": cmd_omni, "realce": cmd_realce}[a.cmd](a, V)


if __name__ == "__main__":
    main()
