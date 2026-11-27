"""Read tiny Chinese text with Phrolova-t.

  python -m phrolova_t --lines lines.jsonl --checkpoints checkpoints --out readings.jsonl

lines.jsonl, one text line per row:  {"id": "f001_03", "doc": "video_a", "image": "frames/f001.png",
                                      "box": [x0, y0, x1, y1]}
The box is the line's em box in image pixels (its height is the character height). Lines of one video share `doc`:
its lines of at least 10 px are context (GlyphBank library and LPD document prompt), smaller lines are targets.
"""
import argparse
import json

from .pipeline import Phrolova, load_lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lines", required=True)
    ap.add_argument("--checkpoints", required=True, help="directory with the six Phrolova-t checkpoints")
    ap.add_argument("--lm", default="Qwen/Qwen3.5-9B-Base", help="LPD language model (name or local path)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-glyphbank", action="store_true", help="ablation: no context layer 2")
    ap.add_argument("--no-lpd", action="store_true", help="ablation: no context layer 1 (lattice top-1)")
    ap.add_argument("--no-doc-prompt", action="store_true", help="ablation: LPD with the fixed prompt only")
    ap.add_argument("--reference-decoder", action="store_true", help="LPD without cached states (slow, any LM)")
    ap.add_argument("--max-active", type=int, default=16, help="lines decoded together (~30 GB at 16, 9B LM)")
    ap.add_argument("--max-batch", type=int, default=64, help="sequences per LM forward pass")
    a = ap.parse_args()
    model = Phrolova(a.checkpoints, a.lm, a.device, glyphbank=not a.no_glyphbank, lpd=not a.no_lpd,
                     doc_prompt=not a.no_doc_prompt, cached=not a.reference_decoder, max_active=a.max_active,
                     max_batch=a.max_batch)
    res = model.read(load_lines(a.lines))
    with open(a.out, "w") as fo:
        for i in sorted(res):
            fo.write(json.dumps({"id": i, **res[i]}, ensure_ascii=False) + "\n")
    print(f"{len(res)} lines -> {a.out}")


if __name__ == "__main__":
    main()
