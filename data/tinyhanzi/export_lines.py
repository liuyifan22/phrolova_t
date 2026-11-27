"""Turn built sub-benches into the lines.jsonl input of `python -m phrolova_t`.

Every line of every given set (build.py output; also established/build.py sets) becomes one row:
  {"id": "<set>/<line id>", "doc": "<set>/<doc>", "image": "<path of lr/<id>.png relative to the output>",
   "box": box_lr, "em": em_lr, "h": h, "role": "target" (ver "s") | "context" (ver "l")}
<set> is the set directory's name (e.g. dino_park_h6), so ids and documents stay distinct across sets; score.py uses
the same keys.

  python data/tinyhanzi/export_lines.py tinyhanzi/*_h[567] --out tinyhanzi/lines.jsonl
  python -m phrolova_t --lines tinyhanzi/lines.jsonl --checkpoints checkpoints --out tinyhanzi/readings.jsonl
"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

ROLE = {"s": "target", "l": "context"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="+", help="built set directories")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = Counter()
    with open(out, "w", encoding="utf-8") as fo:
        for sd in map(Path, a.sets):
            for r in map(json.loads, open(sd / "index.jsonl", encoding="utf-8")):
                g = json.loads((sd / "gt" / f"{r['id']}.json").read_text(encoding="utf-8"))
                img = os.path.relpath(sd / "lr" / f"{g['id']}.png", out.parent)
                fo.write(json.dumps({"id": f"{sd.name}/{g['id']}", "doc": f"{sd.name}/{g['doc']}", "image": img,
                                     "box": g["box_lr"], "em": g["em_lr"], "h": g["h"], "role": ROLE[g["ver"]]},
                                    ensure_ascii=False) + "\n")
                n[ROLE[g["ver"]]] += 1
    print(f"{n['target']} target and {n['context']} context lines from {len(a.sets)} sets -> {out}")


if __name__ == "__main__":
    main()
