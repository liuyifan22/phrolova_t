"""Read unlabelled game videos at native resolution: frame sampling and PP-OCR detection + recognition (CPU).

Every video becomes one directory <out>/vNN (the next free number; <out>/videos.json maps ids to files). One frame
every --every seconds is kept unless it is nearly identical to the previous kept frame (mean absolute difference
<= 4 grey levels on a 64 x 36 thumbnail); kept frames are saved as frames/<seconds>.jpg (JPEG q95). PP-OCR
(RapidOCR, PP-OCRv4, default settings) then reads every kept frame at native resolution, where game text is 10-90 px
tall and reliably legible. Videos narrower than --min-width px are skipped.

Output per video: frames/<t>.jpg and ocr.jsonl, one row per frame:
  {"frame": "000042.jpg", "lines": [{"box": [[x, y] x 4], "text": str, "conf": float}, ...]}
The H2L builders (h2l_cuts.py, h2l_crops.py) and tinyhanzi/select_frames.py read this layout.
Needs ffmpeg / ffprobe and rapidocr_onnxruntime.

  python data/h2l/read_videos.py videos/*.mp4 --out h2l_videos
"""
import argparse
import json
import subprocess
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ENG = None


def probe(f):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", str(f)], capture_output=True, text=True).stdout.strip().split(",")
    return int(r[0]), int(r[1])


def sample(f, every, out):
    """Keep one frame every `every` seconds unless it repeats the previous kept frame. -> kept file names."""
    w, h = probe(f)
    cmd = ["ffmpeg", "-v", "error", "-i", str(f), "-vf", f"fps=1/{every}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n, k, last, kept = w * h * 3, 0, None, []
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        img = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        sm = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
        sm = sm.astype(np.float32)
        if last is None or np.abs(sm - last).mean() > 4.0:
            name = f"{int(round(k * every)):06d}.jpg"
            cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            kept.append(name)
            last = sm
        k += 1
    return kept


def init():
    global ENG
    from rapidocr_onnxruntime import RapidOCR
    ENG = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)


def read(path):
    res, _ = ENG(str(path))
    return str(path), [{"box": [[float(x), float(y)] for x, y in b], "text": t, "conf": float(c)}
                       for b, t, c in (res or [])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", help="video files")
    ap.add_argument("--out", default="h2l_videos")
    ap.add_argument("--every", type=float, default=3.0, help="seconds between sampled frames")
    ap.add_argument("--min-width", type=int, default=900, help="skip videos narrower than this (px); 0 keeps all")
    ap.add_argument("--workers", type=int, default=40)
    a = ap.parse_args()
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    vj = root / "videos.json"
    meta = json.load(open(vj)) if vj.exists() else []
    new = []
    for f in map(Path, sorted(a.videos)):
        size = probe(f)
        if size[0] < a.min_width:
            print("skip (narrow)", f.name, size, flush=True)
            continue
        vid = f"v{len(meta):02d}"
        od = root / vid / "frames"
        od.mkdir(parents=True, exist_ok=True)
        kept = sample(f, a.every, od)
        meta.append({"vid": vid, "file": f.name, "size": list(size), "frames": len(kept)})
        new.append(meta[-1])
        json.dump(meta, open(vj, "w"), ensure_ascii=False, indent=1)
        print(meta[-1], flush=True)
    with Pool(a.workers, initializer=init) as pool:
        for m in new:
            d = root / m["vid"]
            paths = sorted((d / "frames").glob("*.jpg"))
            with open(d / "ocr.jsonl", "w", encoding="utf-8") as fo:
                for p, lines in pool.imap(read, paths, chunksize=4):
                    fo.write(json.dumps({"frame": Path(p).name, "lines": lines}, ensure_ascii=False) + "\n")
            print(m["vid"], "read", len(paths), "frames", flush=True)


if __name__ == "__main__":
    main()
