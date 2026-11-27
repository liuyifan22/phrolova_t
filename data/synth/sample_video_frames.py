"""Background frames from game videos (the target domain; the paper used ALO7 recordings).

Random times of each video are grabbed with ffmpeg; near-black or flat frames (fades, loading screens: mean < 20 or
std < 12) and frames nearly identical to one already kept (mean absolute difference < 6 on a 32 x 18 thumbnail) are
skipped. Frames go to <out>/<video stem>/NNN.jpg (JPEG q95), numbering continues after existing files, until the
directory holds --per-video frames or 6 x --per-video times were tried. Index the directory with
index_backgrounds.py before rendering. Frames of commercial games are for research use only, no commercial use.

  python data/synth/sample_video_frames.py videos/*.mp4 --out resources/backgrounds/video --per-video 200
"""
import argparse
import random
import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


def duration(f):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                          "-of", "csv=p=0", str(f)]).decode())


def grab(f, t, vf):
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(f), "-frames:v", "1"]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-f", "image2pipe", "-vcodec", "png", "-"]
    return Image.open(BytesIO(subprocess.check_output(cmd))).convert("RGB")


def thumb(im):
    return np.asarray(im.resize((32, 18), Image.BILINEAR), float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", default="resources/backgrounds/video")
    ap.add_argument("--per-video", type=int, default=200, help="frames per video after this run")
    ap.add_argument("--vf", help="ffmpeg filter applied to every frame, e.g. format=rgb24,crop=360:214:0:210 to keep "
                                 "the picture band of a portrait recording")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    for f in map(Path, a.videos):
        d = Path(a.out) / f.stem
        d.mkdir(parents=True, exist_ok=True)
        have = sorted(d.glob("*.jpg"))
        thumbs = [thumb(Image.open(p).convert("RGB")) for p in have]
        nxt = max((int(p.stem) for p in have), default=0) + 1
        dur = duration(f)
        added, tries = 0, 0
        while len(have) + added < a.per_video and tries < a.per_video * 6:
            tries += 1
            t = rng.uniform(1.0, dur - 1.0)
            try:
                im = grab(f, t, a.vf)
            except Exception:
                continue
            arr = np.asarray(im, float)
            if arr.mean() < 20 or arr.std() < 12:  # black / fade / flat
                continue
            th = thumb(im)
            if thumbs and min(np.abs(th - o).mean() for o in thumbs) < 6:  # near-duplicate scene
                continue
            im.save(d / f"{nxt:03d}.jpg", quality=95)
            thumbs.append(th)
            nxt += 1
            added += 1
        print(f.name, "added", added, "now", len(list(d.glob("*.jpg"))), flush=True)


if __name__ == "__main__":
    main()
