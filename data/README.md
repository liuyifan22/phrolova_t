# Data construction for Phrolova-t

This folder holds the code that builds every dataset of the paper:

- `synth/`: the synthetic training text, including the GlyphBank training documents;
- `h2l/`: H2L (high-to-low) self-labelling of unlabelled game video, for CutNet and CodebookNet;
- `tinyhanzi/`: building TinyHanzi sub-benches from annotated frames, exporting them for `python -m phrolova_t`, and
  scoring;
- `established/`: BCTR, OmniDocBench and Real-CE, shrunk to 5–7 px with the TinyHanzi protocol.

**Release policy.** Only code is released. There are no frames, no benchmark text, no corpus text, no fonts and no
downloaded images. The TinyHanzi frames and transcripts are not released (copyright pending), so `tinyhanzi/build.py`
runs on your own frames and annotations. Frames of commercial games (TinyHanzi, H2L inputs, video backgrounds) are
for research use only, no commercial use.

## Setup

Run every script from the repository root (the folder that holds `phrolova_t/` and `data/`), with the root on the
Python path:

```bash
export PYTHONPATH=.
python data/tinyhanzi/score.py --help
```

Every path is a command-line argument. Relative defaults assume `checkpoints/` (the released `cutnet.pt`,
`cutnet_box.pt` and `codebooknet.pt`) and `resources/` (charset, fonts, backgrounds) in the working directory.

Base requirements: `numpy`, `opencv-python`, `pillow`, `torch`, `fonttools`, and `ffmpeg` / `ffprobe` on the path.
Some steps need more:

| step | extra packages |
|---|---|
| `synth/make_charset.py` | `wordfreq` (the frequencies depend on its version) |
| `synth/index_backgrounds.py` | `cnstd` (text detection, GPU) |
| `synth/fetch_fonts.py` | `py7zr` (optional, unpacks Resource Han Rounded) |
| `h2l/read_videos.py` | `rapidocr_onnxruntime` (PP-OCRv4) |
| `established/build.py bctr` | `lmdb` |
| `established/build.py omni-det` | `paddleocr` (PP-OCRv5, GPU) |
| `tinyhanzi/score.py --t2s` | `opencc` |
| `tinyhanzi/real_vs_sim.py --plot` | `matplotlib` |

## Pipeline order

1. **Synthetic text** (`synth/`): `make_charset` → `fetch_fonts` → `vet_fonts` → `fetch_game_backgrounds` and
   `sample_video_frames` → `index_backgrounds` → `render` (training sets); `make_glyph_docs` → `render --docs`
   (GlyphBank documents).
2. **H2L** (`h2l/`): `read_videos` on unlabelled videos → `h2l_cuts` (CutNet strips) and `h2l_crops`
   (CodebookNet crops). Benchmark videos are never passed (`--exclude`).
3. **TinyHanzi** (`tinyhanzi/`): `read_videos` on the benchmark videos (a separate output directory) →
   `select_frames` → hand annotation (`gt.jsonl`) → `build` (5, 6 and 7 px) → `sweep` (8–12 px) → optionally
   `twin_frames` + `build --real-lr` / `--scale` (real vs simulated) → `export_lines` → `python -m phrolova_t` →
   `score` → `real_vs_sim`.
4. **Established benchmarks** (`established/`): `build.py bctr | omni-det | omni | realce` → `export_lines` →
   `python -m phrolova_t` → `score`.

Training code is not part of `data/`.

---

## 1. Synthetic text (`data/synth/`)

| script | purpose |
|---|---|
| `make_charset.py` | The codebook's 3,500 characters (Level 1 of the Table of General Standard Chinese Characters, the first 3,500 classes of CodebookNet) with wordfreq frequencies → `charset_3500_freq.tsv`. |
| `fetch_fonts.py` | Downloads the open-licence fonts of the renderer's font table (GitHub releases at least 14 days old, Google Fonts). |
| `vet_fonts.py` | Checks charset coverage of every font of the table and installs those missing at most 2 characters, with their licences. |
| `fetch_game_backgrounds.py` | Store-page screenshots of popular non-adult games (Steam: required age < 17 and no sexual-content descriptor; App Store: rating below 17+). |
| `sample_video_frames.py` | Background frames from game videos (fades, flat and near-duplicate frames skipped). |
| `index_backgrounds.py` | Detects existing text in every background (`bg_index.json`), so that the renderer does not paste over it. |
| `render.py` | The renderer: text, font, colour, outline, shadow, background, panel; a high-resolution image plus low-resolution versions with random degradations, with character boxes. `--docs` renders GlyphBank documents. |
| `make_glyph_docs.py` | Random pseudo-documents with a per-document vocabulary, for GlyphBank training. |

```bash
python data/synth/make_charset.py --codebooknet checkpoints/codebooknet.pt --out resources/charset_3500_freq.tsv
python data/synth/fetch_fonts.py --out resources/fonts_download
#   add DroidSansFallbackFull.ttf (Debian / Ubuntu package fonts-droid-fallback) to resources/fonts_download/
python data/synth/vet_fonts.py --download resources/fonts_download --fonts resources/fonts
python data/synth/fetch_game_backgrounds.py --out resources/backgrounds/games
python data/synth/sample_video_frames.py my_game_videos/*.mp4 --out resources/backgrounds/video --per-video 200
python data/synth/index_backgrounds.py resources/backgrounds/games resources/backgrounds/video

BG="--bg-games resources/backgrounds/games --bg-video resources/backgrounds/video"
python data/synth/render.py --n 100000 --seed 2 --alpha 0.3 --out synth/balanced $BG --workers 48
python data/synth/render.py --n 10000  --seed 3 --alpha 1.0 --out synth/eval $BG --workers 48
python data/synth/render.py --n 100000 --seed 4 --alpha 0.3 --bands 5-8,5-8,5-8 --out synth/small $BG --workers 64
FW="ResourceHanRoundedCN-Regular.ttf=1,ResourceHanRoundedCN-Medium.ttf=1.5,ResourceHanRoundedCN-Bold.ttf=2"
FW="$FW,ResourceHanRoundedCN-Heavy.ttf=2,ZCOOLKuaiLe-Regular.ttf=1.5,ChillRoundM.ttf=1.5,Yozai-Medium.ttf=0.8"
FW="$FW,Yozai-Regular.ttf=0.5,ZCOOLQingKeHuangYou-Regular.ttf=1,NotoSansSC[wght].ttf=3,LXGWNeoXiHei.ttf=1"
FW="$FW,DroidSansFallbackFull.ttf=1,SmileySans-Oblique.ttf=0.5"
python data/synth/render.py --n 60000 --seed 31 --alpha 0.3 --bands 5-8,5-8,5-8 --out synth/game_style $BG \
    --outline-p 0.5 --shadow-p 0.4 --font-weights "$FW"

python data/synth/make_glyph_docs.py --n 2400 --out synth/glyph_docs.jsonl
python data/synth/render.py --docs synth/glyph_docs.jsonl --seed 31 --out synth/glyph_docs $BG
```

These are the settings of the paper's synthetic sets. Without `--bg-games` / `--bg-video`, every sample uses a
procedurally drawn board. `--corpus FILE` (one paragraph per line, default share `--corpus-share 0.10`) mixes in
passages of real sentences; no corpus is distributed and none is needed.

**Renderer output** (`<out>/`): `hr/<id>.png` (text area at high resolution, character height 28–64 px),
`lr/<id>_hNN.png` (low-resolution versions, NN = character height in px), `gt/<id>.json`, `index.jsonl` (one row per
sample: id, text, n_chars, n_lines, font, bg, text_source, lr_heights) and `config.json`. `gt/<id>.json` holds the
text, the font and style parameters, the background, `lines` (`box_hr` per line), `chars` (per character: `c`,
`type`, `line`, `idx`, `cell_hr` = advance width × em square, `ink_hr` = tight glyph box), and `lr` (per
low-resolution version: `file`, `target_char_h`, the degradation parameters and `chars_cell_lr`, the character cells
in its pixels).

**Background index** (`bg_index.json` in each background directory): `[{"path": "<group>/<file>.jpg", "w", "h",
"group", "text_boxes": [[x0, y0, x1, y1], ...]}]`.

## 2. H2L self-labelling (`data/h2l/`)

| script | purpose |
|---|---|
| `read_videos.py` | Samples one frame every 3 s (dropping near-repeats) and reads it with PP-OCR at native resolution → `<root>/vNN/{frames/, ocr.jsonl}`. |
| `agree.py` | Shared: candidate lines, the agreement rule, the random shrink. |
| `h2l_cuts.py` | H2L cuts: CutNet strips (24 × 400) with cut / centre targets. |
| `h2l_crops.py` | H2L crops: 32 × 32 CodebookNet crops, cut the way inference cuts. |

Large text lines of unlabelled game videos are read at native resolution by our pipeline (CutNet box refinement,
CutNet cuts, CodebookNet top-1) and by PP-OCR. A line is kept only when both readings are exactly equal, with one
piece per character and no `<junk>` piece. Kept lines are shrunk to `--k` random line heights in [4.5, 9] px
(INTER_AREA, random sub-pixel phase, JPEG quality 55–90). Candidates need PP-OCR confidence ≥ 0.9, ≥ 2 characters
(all in the codebook), a horizontal box, at most 22 character cells and a native em ≥ 12 px (cuts) or ≥ 10 px
(crops). A text is kept at most 6 times per video. No hand labels are used.

> **Never pass a benchmark video to H2L.** List every TinyHanzi video (and any other test video) with `--exclude`
> (video ids or file names). The builders refuse excluded videos and warn when `--exclude` is empty.

```bash
python data/h2l/read_videos.py unlabelled_videos/*.mp4 --out h2l_videos      # CPU; appends vNN ids
python data/h2l/h2l_cuts.py  --root h2l_videos --videos v02,v03 --exclude v01 --out h2l/cuts  --shard 0
python data/h2l/h2l_crops.py --root h2l_videos --videos v02     --exclude v01 --out h2l/crops --shard 1
```

The paper used one crop shard per training video and held two videos out as a development split. Both builders take
`--cutnet`, `--cutnet-box` and `--codebooknet` (default `checkpoints/*.pt`); `h2l_crops.py` also takes `--cutnet-lr`,
the cutter for the shrunk copies. In the paper, the native-resolution reading used CutNet and CodebookNet trained on
synthetic text only, and the shrunk copies were cut by the CutNet fine-tuned on H2L cuts. The released `cutnet.pt`
and `codebooknet.pt` already include H2L data. To rebuild H2L from scratch, train the synthetic-only models first and
pass them here.

**Formats.**

- `<root>/videos.json`: `[{"vid": "v00", "file", "size": [w, h], "frames"}]`.
- `<root>/vNN/ocr.jsonl`: one row per kept frame, `{"frame": "000042.jpg", "lines": [{"box": [[x, y] × 4], "text",
  "conf"}]}`. The frame name is its time in seconds.
- `h2l_cuts.py` → `shard_XXXX.npz` holds `x` (N, 24, 400, 3) uint8 strips at 15 px per em, starting 1 em before the
  PP-OCR box, and `cut`, `cen` (N, 400) float16 per-column targets. `shard_XXXX.json` holds per strip: `vid`,
  `frame`, `text`, `h`, `q`, `em_native`, `cells_px` and `types`.
- `h2l_crops.py` → `shard_XXXX.npz` holds `x` (N, 32, 32, 3) uint8, `y` int16 (codebook index), `h` uint8 (shrunk
  height), `typ` uint8 (0 hanzi, 1 punct, 2 digit, 3 latin), `src` uint8 (1 if the low-resolution cutter's piece was
  used, 0 for the mapped native centre) and `line` int32. `shard_XXXX.json` holds per line: `vid`, `frame`, `text`,
  `em_native` and `h` (list).

## 3. TinyHanzi (`data/tinyhanzi/`)

| script | purpose |
|---|---|
| `select_frames.py` | Picks frames of one video for annotation (one per time slice, most legible Chinese text) and writes PP-OCR drafts. |
| `build.py` | Builds a sub-bench from an annotation directory: line splitting, shrink to a target median height, cross-fitting folds. |
| `sweep.py` | The resolution sweep: `build.py` at 8, 9, 10 and 12 px with `--s-max` = 8.5 · t / 7. |
| `twin_frames.py` | Grabs the same instants from a genuinely low-resolution copy of a video, for `build.py --real-lr`. |
| `export_lines.py` | Built sets → the `lines.jsonl` input of `python -m phrolova_t`. |
| `score.py` | Self-contained scorer: Chinese AR, CR, 1-NED, line accuracy, frame bootstrap. |
| `real_vs_sim.py` | Compares the scores on real low-resolution video with those on its simulated twin. |

TinyHanzi has eight sub-benches from six games:

| sub-bench | source | frames | `build.py` flags used in the paper |
|---|---|---|---|
| `dino_park` | ALO7 children's learning game | 32 | `--folds 1 --n-low 15` |
| `zodiac_buddies` | ALO7 (100 frames + 6 from the Dino Park video) | 106 | `--folds 1 --n-low 53` |
| `alo7_general` | ALO7 shared screens | 8 | `--folds 2` |
| `word_star` | ALO7, three videos | 150 | `--folds 2` |
| `genshin_large` | Genshin Impact story video, three episodes | 150 | `--folds 2` |
| `genshin_small` | Genshin Impact, one episode | 50 | `--folds 2` |
| `starrail_large` | Honkai: Star Rail story video, three episodes | 150 | `--folds 2` |
| `starrail_small` | Honkai: Star Rail, one episode | 50 | `--folds 2` |

**Protocol.** Each video keeps both kinds of text. Frames are split into contiguous blocks. One block is shrunk as a
whole, so that its median line is 5, 6 or 7 px (INTER_AREA, then JPEG q75), while the other block stays at native
resolution as context. Then the blocks swap (cross-fitting, `--folds 2`: ids end in `a` / `b`, documents 1 / 2). Lines
≤ 8.5 px after the shrink are targets (ver `s`). Lines ≥ 10 px, in either block, are context (ver `l`). Lines in
between are not scored. For the miHoYo videos only the dialogue block (speaker name and subtitle lines) was annotated,
one frame per voiced utterance spread evenly over the video. Other on-screen text there is neither target nor
context.

### Annotation format (input of `build.py`)

```
annotation/<sub-bench>/
  frames/<frame>.jpg     native-resolution frames (research use only, no commercial use)
  gt.jsonl               the hand-checked boards
  draft/<frame stem>.json  optional: PP-OCR draft (select_frames.py), used to split multi-line boards
  item.json              optional: {"frames": [...]} frame order (default: sorted file names in frames/)
```

`gt.jsonl` has one row per **board** (a block of text: a button, a label, a dialogue box):

| field | required | meaning |
|---|---|---|
| `frame` | yes | file name in `frames/` |
| `board` | yes | board number, unique within the frame (an int) |
| `text` | yes | the verified text, lines joined by `"\n"`. Whitespace is ignored, punctuation variants are normalised (`?` → `？`, `…` → `。`, …). Use `""` with `exclude` for illegible text. |
| `box` | yes | `[x0, y0, x1, y1]` in frame pixels, around all lines of the board, padded like a detector box: a one-line board is about 1.15 character heights tall |
| `char_px` | no | give it when `box` is tight to the ink. The box is then grown about its centre to max(height, 1.15 × `char_px`), as done for the miHoYo sub-benches. |
| `kind` | no | free label (ui, title, dialog, label, number, other), copied to the output |
| `partial` | no | `true` when the text is cut off or partly hidden. It is still scored. |
| `exclude` | no | non-empty means not scored (e.g. `video_overlay`, `site_logo`, `illegible`) |

Example rows:

```json
{"frame": "000105.jpg", "board": 3, "text": "开始游戏", "box": [412, 300, 498, 324], "kind": "ui"}
{"frame": "000105.jpg", "board": 4, "text": "第一行文字\n第二行文字", "box": [80, 410, 300, 462], "kind": "dialog"}
{"frame": "000105.jpg", "board": 5, "text": "", "box": [786, 10, 864, 30], "exclude": "illegible"}
```

A multi-line board is split into lines as follows. If the draft holds one row of line boxes per text line inside the
board, those rows give the vertical bands (`how` = `draft`). Otherwise the board is cut at the valleys of its row ink
profile (`profile`). One-line boards use `box` (`board`). Every line spans the board box horizontally. Vertical
boards (taller than wide, ≥ 2 characters) and lines below 6 px at native resolution are skipped. Icons are not part of
the text.

Draft files (`draft/<stem>.json`): `{"frame", "boards": [{"box", "text", "lines": [{"box", "text", "conf"}]}]}`;
`build.py` uses only `lines[].box`.

### Building

```bash
python data/h2l/read_videos.py my_bench_video.mp4 --out bench_videos            # separate from the H2L videos
python data/tinyhanzi/select_frames.py --video-dir bench_videos/v00 --n 50 --out annotation/my_game
#   correct the drafts by hand into annotation/my_game/gt.jsonl
for t in 5 6 7; do
  python data/tinyhanzi/build.py --bench annotation/my_game --target $t --out tinyhanzi/my_game_h$t
done
python data/tinyhanzi/sweep.py --bench annotation/my_game --out tinyhanzi/my_game        # my_game_h8 ... _h12
```

Name the output `<sub-bench>_h<t>`. `score.py` takes the sub-bench and the height from this name, and groups the
ALO7 sub-benches (`dino_park`, `zodiac_buddies`, `alo7_general`, `word_star`) and the miHoYo sub-benches
(`genshin_*`, `starrail_*`) into families. `--codebooknet` (default `checkpoints/codebooknet.pt`) is read only to
count characters outside the codebook (`oov`).

### Built sub-bench layout (output of `build.py`)

```
tinyhanzi/<sub-bench>_h<t>/
  index.jsonl       one row per line: id, doc, ver, h, text, low, cjk, oov
  gt/<id>.json      the full record of the line
  lr/<id>.png       the line window in the frame it is read from (shrunk frame for targets and shrunk-frame context,
                    native frame for native context): 1 em left / right of the line, 1.5 em above / below its centre
  native/<id>.png   the same window cut from the native-resolution frame (reference)
```

`gt/<id>.json` fields:

| field | meaning |
|---|---|
| `id` | `<frame>_<board:02d><line>[fold suffix]`, where `<frame>` is the frame stem with `_` replaced by `-`. The prefix before the first `_` is the frame, which is the bootstrap unit. |
| `doc` | document (fold) number: 0 with `--folds 1`, else k + 1. Lines of one document form one video context. |
| `video` | the sub-bench name |
| `frame` | the frame file |
| `text` | normalised ground truth |
| `ver` | `s` (target) or `l` (context) |
| `h`, `em_lr`, `box_lr` | line height (rounded, and exact) and line em box `[x0, y0, x1, y1]` in `lr/<id>.png` |
| `em_native`, `box_native` | the same in `native/<id>.png` |
| `scale` | the shrink factor of the line's frame (1.0 for native frames) |
| `low` | whether the frame was shrunk in this fold |
| `board`, `line`, `kind`, `partial` | from the annotation |
| `how` | `board`, `draft` or `profile` (how the line box was found) |
| `cjk`, `oov` | Chinese characters, and characters outside the codebook, in `text` |

Box coordinates use the continuous convention (pixel i spans [i, i + 1]).

### Resolution sweep

`sweep.py` builds the 8, 9, 10 and 12 px versions with the same flags as the 5–7 px ones and `--s-max` = 8.5 · t / 7.
A line is a target at height t when it would be a target at 7 px.

### Real low-resolution twin

The miHoYo episodes are also published as a 640 × 360 stream. Real and simulated 360p are compared on the same lines:

```bash
python data/tinyhanzi/twin_frames.py --video genshin_p10_360p.mp4 --frames annotation/genshin_large/frames \
    --glob "genshin_p10_*.jpg" --out annotation/genshin_large/frames_360p        # once per episode
python data/tinyhanzi/build.py --bench annotation/genshin_large --real-lr annotation/genshin_large/frames_360p \
    --s-max 13 --out tinyhanzi/genshin_large_h360
python data/tinyhanzi/build.py --bench annotation/genshin_large --scale 0.333333 --s-max 13 \
    --out tinyhanzi/genshin_large_hs360
# read both with every system, score each (--out), then
python data/tinyhanzi/real_vs_sim.py --real table_real.json --sim table_sim.json
```

With `--real-lr` the low-resolution frames, which have the same file names, replace the shrink and fix the scale.
`--scale 0.333333` applies the TinyHanzi degradation by the same factor. At 360p the dialogue lines are 8–13 px.
`--s-max 13` keeps all of them as targets, as in the paper.

### Reading and scoring

```bash
python data/tinyhanzi/export_lines.py tinyhanzi/*_h[567] --out tinyhanzi/lines.jsonl
python -m phrolova_t --lines tinyhanzi/lines.jsonl --checkpoints checkpoints --out tinyhanzi/readings.jsonl
python data/tinyhanzi/score.py tinyhanzi/readings.jsonl --sets tinyhanzi/*_h[567] --out tinyhanzi/table.json
python data/tinyhanzi/score.py other_system.jsonl --sets tinyhanzi/*_h[567] --vs tinyhanzi/readings.jsonl
```

`lines.jsonl` rows: `{"id": "<set>/<line id>", "doc": "<set>/<doc>", "image": "<relative path of lr/<id>.png>",
"box": box_lr, "em": em_lr, "h": h, "role": "target" | "context"}`.

Prediction files: `{"id": "<set>/<line id>", "text"}` rows (the output of `python -m phrolova_t`) or `{"key", "pred"}`
rows, with an optional first row `{"meta": {"name": ...}}`. Every target is scored. A missing reading counts as empty.

Metrics, after normalisation (punctuation variants, NFKC, lower case, no whitespace) and keeping only Chinese
characters (U+4E00–U+9FFF) on both sides, as in the paper:

- **AR** = 1 − CER = (N − S − D − I) / N, over all characters of a group;
- CR = (N − S − D) / N;
- 1-NED, averaged over lines;
- **LA**, line accuracy (exact match).

The groups are each sub-bench by height and pooled, the ALO7 and miHoYo families, and all. `--vs` adds paired
differences with a 2,000-draw frame bootstrap. `--all-chars` scores every character (`--nopunct` then drops
punctuation and symbols), and `--t2s` compares in simplified Chinese.

## 4. Established benchmarks (`data/established/`)

`build.py` puts BCTR, OmniDocBench and Real-CE into the built sub-bench layout, shrunk with the TinyHanzi protocol.
Download the sources yourself:

| benchmark | source | `build.py` input |
|---|---|---|
| BCTR (FudanVI) | https://github.com/FudanVI/benchmarking-chinese-text-recognition; the paper used the Hugging Face copy https://huggingface.co/datasets/Yesianrohn/BCTR_Filter (test LMDBs) | `--bctr DIR` with `web_test/`, `scene_test/`, `document_test/` |
| OmniDocBench | https://huggingface.co/datasets/opendatalab/OmniDocBench | `--omnidoc DIR` with `OmniDocBench.json`, `images/` |
| Real-CE | https://github.com/mjq11302010044/Real-CE | `--realce DIR`: the `val` split (`annos/`, `13mm/`, `52mm/`) |

```bash
for t in 5 6 7; do for s in web scene document; do
  python data/established/build.py bctr --sub $s --target $t --bctr downloads/bctr; done; done
python data/established/build.py omni-det --omnidoc downloads/omnidoc --det established/omnidoc_det.jsonl   # GPU
for t in 5 6 7; do python data/established/build.py omni --target $t --omnidoc downloads/omnidoc; done
for t in 0 5 6 7; do python data/established/build.py realce --target $t --realce downloads/RealCE/val; done
python data/tinyhanzi/score.py readings.jsonl --sets established/realce_h[567] --t2s
```

- **BCTR.** 1,000 test lines per subset (seed 0, the same lines at every height), each its own document with no
  context.
- **OmniDocBench.** 8 simplified-Chinese pages per data source. Each page is shrunk as a whole and is one document,
  with its titles as context.
- **Real-CE.** `--target 0` keeps the 13 mm shot at its real resolution. 5–7 px shrink the 13 mm shot. `native/` holds
  the 52 mm shot.

Details are in the docstring of `established/build.py`. Outputs: `established/{bctr_web, bctr_scene, bctr_doc,
omnidoc, realce}_h<t>`.

## Research names

Internal names of the research code and how they map to this release (for readers of earlier notes):

| research name | release name |
|---|---|
| konglong / xingzuo / alo7general / danci | `dino_park` / `zodiac_buddies` / `alo7_general` / `word_star` |
| genshin_large, genshin_small, starrail_large, starrail_small | unchanged |
| `<bench>_h360`, `<bench>_hs360` (real360 / sim360) | real 360p sets and their simulated twins (same names) |
| selfcut / selfcls | H2L cuts (`h2l_cuts.py`) / H2L crops (`h2l_crops.py`) |
| estab | established benchmarks (`data/established/`) |
| synth_render.py / make_verifier_docs.py / konglong_build.py / estab_build.py | `render.py` / `make_glyph_docs.py` / `tinyhanzi/build.py` / `established/build.py` |
| real_docs_ocr.py + add_videos_ocr.py / selfcut_build.py / selfcls_build.py | `h2l/read_videos.py` / `h2l_cuts.py` / `h2l_crops.py` |
| detect_bg_text.py / sample_alo7_frames.py | `index_backgrounds.py` / `sample_video_frames.py` |
| E1 build (8 / 9 / 10 / 12 px) | `tinyhanzi/sweep.py` |
| cutnet_v5, cutnet_v4, cls_g50 | `cutnet.pt`, `cutnet_box.pt`, `codebooknet.pt` |
| cutnet_v3, scale_2_long | synthetic-only CutNet and CodebookNet (native-resolution reading in H2L; not released) |
