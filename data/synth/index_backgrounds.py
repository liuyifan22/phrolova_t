"""Find the existing text in every background image, so that render.py avoids pasting text over it (GPU).

Images are <dir>/<group>/*.jpg (fetch_game_backgrounds.py, sample_video_frames.py); images whose shorter side is
below 100 px are skipped. Text is detected with CnStd (DB ResNet-34, box score >= 0.3, boxes >= 6 px); images whose
longer side is below 500 px are upscaled x3 first so that small text is found.
Output: <dir>/bg_index.json, [{path (relative to dir), w, h, group, text_boxes: [[x0, y0, x1, y1], ...]}].

  python data/synth/index_backgrounds.py resources/backgrounds/games resources/backgrounds/video
"""
import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    logging.disable(logging.WARNING)
    from cnstd import CnStd
    std = CnStd(model_name="db_resnet34", rotated_bbox=True, model_backend="pytorch", context=a.device)
    for root in map(Path, a.dirs):
        out = []
        for p in sorted(root.glob("*/*.jpg")):
            im = cv2.imread(str(p))
            if im is None or min(im.shape[:2]) < 100:
                continue
            h, w = im.shape[:2]
            up = 3 if max(h, w) < 500 else 1
            img = cv2.resize(im, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC) if up > 1 else im
            r = std.detect(np.ascontiguousarray(img[:, :, ::-1]), resized_shape=(1088, 1088), box_score_thresh=0.3,
                           min_box_size=6)
            boxes = []
            for b in r["detected_texts"]:
                q = np.asarray(b["box"], float) / up
                boxes.append([round(float(v), 1) for v in (*q.min(0), *q.max(0))])
            out.append({"path": str(p.relative_to(root)), "w": w, "h": h, "group": p.parent.name, "text_boxes": boxes})
        (root / "bg_index.json").write_text(json.dumps(out, ensure_ascii=False))
        print(root, len(out), "backgrounds;", sum(len(o["text_boxes"]) for o in out), "existing text boxes")


if __name__ == "__main__":
    main()
