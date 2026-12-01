# Phrolova-t

Reading 5–7 px Chinese text in game videos and screen recordings, as closed-set decoding with two layers of context.

A 6 × 6 RGB patch can take 2^864 values, but the character it shows is one of about 3,500, drawn in a handful of
fonts and degraded by a known channel. Phrolova-t therefore classifies each character into this finite codebook,
keeps the whole distribution over candidates, and lets context choose among the characters the pixels allow:

| Module | Role | Code |
|---|---|---|
| **CutNet** | cuts a line into character pieces (a box variant first refines the line box) | `phrolova_t/cutnet.py` |
| **CodebookNet** | classifies each piece into 3,548 classes (3,500 characters, 47 symbols, `<junk>`) | `phrolova_t/codebooknet.py` |
| **LPD** | lattice product decoding, context layer 1 (sentence): multiplies the classifier's and a frozen LLM's distributions over the candidate lattice | `phrolova_t/lpd.py`, `lpd_cached.py` |
| **GlyphBank** | context layer 2 (video): the video's large glyphs, shrunk to the target size, and its other tiny pieces correct each piece's distribution | `phrolova_t/glyphbank.py` |
| **H2L** | high-to-low self-labelling: large text of unlabelled videos becomes low-resolution training data (training only) | `data/h2l/` |
| **TinyHanzi** | the benchmark: eight sub-benches from six games, 5–7 px targets next to native-resolution context | `data/tinyhanzi/` |

```
line image ─▶ CutNet ─▶ pieces ─▶ CodebookNet ─▶ lattice q_i(c)
                                                    │
        video's large text ─▶ GlyphBank round 1 ────┤─▶ LPD (fixed prompt) ─▶ readings
                              GlyphBank round 2 ◀───┘          │
                                     │  (neighbours' readings) ◀┘
                                     └─▶ LPD (document prompt: the video's large text) ─▶ final reading
```

## Install

```bash
pip install -r requirements.txt
export PYTHONPATH=$PWD        # or: pip install -e .
```

The pinned versions reproduce the paper's results (see [Reproduction](#reproduction)). The LPD language model,
Qwen3.5-9B-Base, is downloaded from the Hugging Face hub on first use, or pass a local copy with `--lm`. With the
default settings decoding needs a GPU with about 40 GB; lower `--max-active` on smaller GPUs.

## Reading text

Describe every text line in a JSONL file, one row per line:

```json
{"id": "f0012_03", "doc": "video_a", "image": "frames/f0012.png", "box": [212.4, 88.0, 301.7, 94.1]}
```

- `box` is the line's **em box** in image pixels: its height is the character height (the em), and it spans the line
  horizontally. A detector's box is fine; CutNet's box head refines it.
- `doc` groups the lines of one video. Lines of at least 10 px are **context**: they form GlyphBank's library and LPD's
  document prompt. Smaller lines are **targets**. Optional fields `role` (`target` / `context`), `em` and `h` override
  the defaults.
- `image` paths are relative to the JSONL file.

```bash
python -m phrolova_t --lines lines.jsonl --checkpoints checkpoints --out readings.jsonl
```

Each output row is `{"id", "text", "role"}`: targets get the full pipeline's reading, context lines CodebookNet's
reading at their own size. Ablations: `--no-glyphbank`, `--no-doc-prompt`, `--no-lpd`. `--reference-decoder` uses the
slow decoder without cached model states, which works with any causal LM.

From Python:

```python
from phrolova_t.pipeline import Phrolova, load_lines
model = Phrolova("checkpoints", lm="Qwen/Qwen3.5-9B-Base")
readings = model.read(load_lines("lines.jsonl"))
```

## TinyHanzi

The benchmark's frames and text will be released upon copyright authorization; game frames are for research use only,
no commercial use. `data/tinyhanzi/` holds the full construction code, so the same protocol can be applied to your own
frames and annotations (`data/README.md` documents the annotation format and the build flags of every sub-bench).
To read and score built sub-benches:

```bash
python data/tinyhanzi/export_lines.py tinyhanzi/*_h[567] --out tinyhanzi/lines.jsonl
python -m phrolova_t --lines tinyhanzi/lines.jsonl --checkpoints checkpoints --out tinyhanzi/readings.jsonl
python data/tinyhanzi/score.py tinyhanzi/readings.jsonl --sets tinyhanzi/*_h[567]
```

The scorer reports Chinese AR (1 − CER over U+4E00–U+9FFF, insertions count), line accuracy and 1 − NED per
sub-bench, height and game family, with frame-bootstrap intervals for paired comparisons (`--vs`).
`data/established/` shrinks BCTR, OmniDocBench and Real-CE to 5–7 px with the same protocol.

## Training

`training/README.md` gives the full recipe for the six checkpoints, with exact hyper-parameters:

1. synthetic text (`data/synth/`) → CutNet, the box CutNet and CodebookNet;
2. H2L data from unlabelled video (`data/h2l/`) → CutNet and CodebookNet fine-tuned with H2L;
3. synthetic documents → GlyphBank's verifier, round-1 update, round-1 LPD readings and the round-2 update.

GlyphBank never sees the benchmark games: its verifier and update models are trained on synthetic documents only, and
neither sees label identities or priors.

## Reproduction

On TinyHanzi Dino Park at 6 px, a fresh environment with `requirements.txt` reads 445 of 454 target lines identically
to the paper's run (Chinese AR 61.30 vs 61.25). The other nine are number-heavy lines, where bf16 decoding depends on
batch composition; given the same lattices, LPD reproduces the paper's readings exactly. Other OpenCV builds change
sub-pixel resampling slightly: about 3% of lines are cut or classified differently, and on the same set 9% of final
readings change, at the same accuracy (AR 61.47).

## Layout

```
phrolova_t/      inference package (python -m phrolova_t)
checkpoints/     cutnet.pt, cutnet_box.pt, codebooknet.pt, glyphbank_{verifier,round1,round2}.pt
training/        training scripts and recipe
data/            synthetic text, H2L, TinyHanzi construction and scoring, established benchmarks
```

## Citation

```bibtex
@misc{liu20266pxworthchinesecharacter,
      title={6px Is Worth a Chinese Character: Context Learning for Visually Ambiguous Symbolic Systems}, 
      author={Yifan Liu},
      year={2026},
      eprint={2611.38978},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.38978}, 
}
```

## License

Copyright © 2026 Yifan Liu.

This work is licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/).
