"""Real low-resolution twins of annotated frames: grab the same instants from a low-resolution copy of the video.

For the real-vs-simulated check, a video is available both at high resolution (the annotated frames, e.g. 1080p)
and as a genuinely low-resolution stream (e.g. the 360p stream of the same upload). For every annotated frame whose
file name ends in its time in seconds (<prefix>_<t>.jpg or <t>.jpg, as written by select_frames.py), the frame at
the same time is grabbed from the low-resolution video (ffmpeg -ss t -frames:v 1 -q:v 1) and saved under the same
file name. build.py --real-lr then reads these frames instead of shrinking.

  python data/tinyhanzi/twin_frames.py --video genshin_p10_360p.mp4 --frames annotation/genshin_large/frames \\
      --glob "genshin_p10_*.jpg" --out annotation/genshin_large/frames_360p
"""
import argparse
import subprocess
from pathlib import Path


def grab(video, t, out):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1", "-q:v", "1",
                    str(out)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="the low-resolution video")
    ap.add_argument("--frames", required=True, help="directory of annotated (high-resolution) frames")
    ap.add_argument("--glob", default="*.jpg", help="frames of this video")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(Path(a.frames).glob(a.glob)):
        grab(a.video, float(p.stem.rsplit("_", 1)[-1]), out / p.name)
        n += 1
    print(n, "frames ->", out)


if __name__ == "__main__":
    main()
