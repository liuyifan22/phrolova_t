# Phrolova-t training

Training code for the six released checkpoints. Run every command from the repository root, with the inference
package importable:

```bash
export PYTHONPATH=.        # or install phrolova_t
python training/<script>.py --help
```

All scripts take their paths as arguments. The defaults assume this layout: `build/` for raw shards, `data/` for
assembled arrays (keep it on a fast local disk), `runs/` for training runs, `features/` for GlyphBank document
features and `em/` for the round-2 training data. No data ships with this folder.

## Files

| File | What it does |
|---|---|
| `build_char_crops.py` | 32 x 32 character crops (and `<junk>` crops) from a synthetic set, in shards |
| `build_line_strips.py` | CutNet strips (24 x 400) with cut / centre targets from a synthetic set, in shards |
| `assemble.py` | merges shards into memory-mapped arrays: `chars`, `lines`, `concat`, `h2l` |
| `train_cutnet.py` | trains CutNet, optionally with the box head |
| `train_codebooknet.py` | trains CodebookNet; H2L fine-tuning with `--init`, `--mix`, `--val-extra` |
| `class_prior.py` | CodebookNet's training class prior, used by LPD |
| `extract_doc_features.py` | features, crops and fingerprints of synthetic GlyphBank documents |
| `glyphbank_data.py` | feature sets, document graphs, lattice rows and training documents (library) |
| `train_verifier.py` | GlyphBank verifier: `pairs`, `train`, `evaluate` |
| `train_glyphbank.py` | GlyphBank update model: `vlogit`, `train`, `lattice`, `train-saved` |
| `decode_em.py` | round-1 LPD readings of saved lattices, for the round-2 model |

## Input data

**Synthetic sets** (for CutNet and CodebookNet) and **document sets** (for GlyphBank) are rendered text images with
ground truth, one directory per set:

- `index.jsonl`: one row per sample, `{"id", "text", ...}`;
- `gt/<id>.json`: `chars` (`[{"c", "type", "line"}]`, type one of hanzi / punct / digit / latin), `font.file`,
  `stroke.width`, and `lr`, the low-resolution renderings of the sample: `[{"file", "target_char_h",
  "chars_cell_lr": [[x0, y0, x1, y1] per character]}]`;
- document sets also give `doc` (an integer document id) per sample. Each sample (one text segment) is rendered in
  the document's font at three heights: the document's small height (5-8 px), 9-13 px and 14-20 px.

The recipe uses:

| Set | Content |
|---|---|
| `synth/train` | 100,000 samples of random common-character text, each at three line heights |
| `synth/small` | 100,000 samples, all three renderings at 5-8 px |
| `synth/eval` | the held-out synthetic evaluation set |
| `docs/train` | 2,400 documents of random text, all four small heights |
| `docs/dev_a`, `docs/dev_b` | documents of real text (two domains); their dev split (doc id % 5 == 0) is used |
| H2L shards | crops and strips self-labelled from unlabelled video by the H2L data builder (outside `training/`) |

## Recipe

Hyper-parameters not shown are the script defaults, which are the values the released checkpoints were trained
with.

### 1. Synthetic data

```bash
# the codebook: the 3,500 characters of the charset TSV, the other characters of the train / eval texts, <junk>
# (to reproduce the released class order exactly, pass --vocab checkpoints/codebooknet.pt instead)
python training/build_char_crops.py --set synth/train --out build/chars_train --vocab build/vocab.json \
    --charset charset_3500.tsv --vocab-sets synth/train synth/eval
python training/build_char_crops.py --set synth/eval  --out build/chars_val   --vocab build/vocab.json
python training/build_char_crops.py --set synth/small --out build/chars_small --vocab build/vocab.json --per-shard 500

python training/build_line_strips.py --set synth/train --n 40000 --out build/lines_train
python training/build_line_strips.py --set synth/train --start 40000 --n 60000 --out build/lines_train2
python training/build_line_strips.py --set synth/eval --n 2000 --out build/lines_val

python training/assemble.py chars build/chars_train data train
python training/assemble.py chars build/chars_val   data val
python training/assemble.py chars build/chars_small data small
python training/assemble.py concat build/chars_small data trainbig --base train     # train followed by small
python training/assemble.py lines build/lines_train  data lines_train
python training/assemble.py lines build/lines_train2 data lines_train2
python training/assemble.py lines build/lines_val    data lines_val
```

### 2. Synthetic-only models

```bash
# box head -> cutnet_box.pt (width 48, d1 160, lr 2e-3, batch 256, 500 warm-up steps)
python training/train_cutnet.py --data data --iso --box-head --iso-scale 0.35 --yshift 0.25 \
    --train-sets lines_train,lines_train2 --epochs 10 --out runs/cutnet_box

# synthetic CutNet (starting point of the H2L CutNet; also cuts the GlyphBank training documents)
python training/train_cutnet.py --data data --iso --width 64 --d1 192 \
    --train-sets lines_train,lines_train2 --epochs 10 --out runs/cutnet_synth

# synthetic-only CodebookNet (batch 512, lr 2e-3, weight decay 0.05, 2,000 warm-up steps, cosine)
python training/train_codebooknet.py --data data --train-prefix trainbig --steps 571168 \
    --shift-x 0.06 --shift-y 0.05 --out runs/codebooknet_synth

# LPD class prior (phrolova_t/resources/class_prior.json): training labels of the synthetic-only CodebookNet
python training/class_prior.py --data data --prefix trainbig --out class_prior.json
```

### 3. H2L fine-tuning

H2L reads large text of unlabelled video at native resolution with the synthetic-only models, keeps lines that an
independent reader agrees with, and shrinks them to 4.5-9 px. Assemble its shards:

```bash
python training/assemble.py lines build/h2l_strips data lines_h2l
python training/assemble.py h2l build/h2l_crops_train data h2l_train
python training/assemble.py h2l build/h2l_crops_dev   data h2l_dev
```

```bash
# CutNet -> cutnet.pt: a quarter of the second synthetic strip set per epoch plus all H2L strips
python training/train_cutnet.py --data data --iso --width 64 --d1 192 --epochs 4 --lr 5e-4 --warmup 200 \
    --init runs/cutnet_synth/model.pt --train-sets lines_train2,lines_h2l --rates 0.25,1 --out runs/cutnet

# CodebookNet -> codebooknet.pt: half of every batch from H2L crops, 20k steps
python training/train_codebooknet.py --data data --init runs/codebooknet_synth/model.pt --train-prefix train,small \
    --steps 20000 --lr 3e-4 --warmup 1000 --shift-x 0.06 --shift-y 0.05 --val-every 5000 \
    --mix h2l_train:0.5 --val-extra h2l_dev --out runs/codebooknet
```

### 4. GlyphBank

The released GlyphBank models were trained on the features of the **synthetic-only** CodebookNet
(`runs/codebooknet_synth`) with the cuts of the **synthetic** CutNet (`runs/cutnet_synth`) and the box head
(`runs/cutnet_box`), i.e. the pipeline before H2L, not the H2L models. These are the defaults of
`extract_doc_features.py`. At inference they run on top of the H2L models.

```bash
# features (+ crops): training documents in 16 shards (lite), dev documents in 2 shards
for i in $(seq 0 15); do
  python training/extract_doc_features.py --set docs/train --crops --lite --shard $i/16 --out features/train
done
for s in dev_a dev_b; do for i in 0 1; do
  python training/extract_doc_features.py --set docs/$s --crops --shard $i/2 --out features/$s
done; done

# verifier pairs: random role split per training document; dev documents with the test-time split
python training/train_verifier.py pairs --feat features/train --mode train --out features/pairs_train.npz
for s in dev_a dev_b; do
  python training/train_verifier.py pairs --feat features/$s --mode eval --split dev --out features/pairs_$s.npz
done
VAL="dev_a:pairs_dev_a.npz dev_b:pairs_dev_b.npz"

# verifier -> glyphbank_verifier.pt (width 32, pixels + similarities + features, batch 2048, lr 2e-3,
# selected by top-10 AP on the first dev set)
python training/train_verifier.py train --data features --train train:pairs_train.npz --val $VAL \
    --steps 60000 --width 32 --feat-in --out runs/glyphbank_verifier

# verifier logits of all pairs, then round 1 -> glyphbank_round1.pt (2 rounds, hidden 64, 6 epochs, lr 1e-3,
# 4 documents per step)
python training/train_glyphbank.py vlogit --data features --verifier runs/glyphbank_verifier/best.pt \
    --pairs train:pairs_train.npz $VAL
python training/train_glyphbank.py train --data features --train train:pairs_train.npz --val $VAL \
    --rounds 2 --out runs/glyphbank_round1

# round-2 training data: round-1 lattices and saved graphs of half of the training documents (all four heights)
# and of the dev documents ...
L="python training/train_glyphbank.py lattice --model runs/glyphbank_round1/best.pt \
   --verifier runs/glyphbank_verifier/best.pt"
for i in 0 1 2 3 4 5; do
  $L --feat features/train --split all --doc-filter 2:0:4 --shard $i/6 \
     --save-docs features/em/docs_train_$i.pt --out em/lat_train_$i.jsonl
done
for s in dev_a dev_b; do
  $L --feat features/$s --split dev --save-docs features/em/docs_$s.pt --out em/lat_$s.jsonl
done

# ... their round-1 LPD readings (fixed prompt, k 20, lam 1, beta 1; shards run in parallel on several GPUs) ...
for i in 0 1 2 3 4 5; do for j in $(seq 0 7); do
  python training/decode_em.py --lattices em/lat_train_$i.jsonl --shard $j/8 --out features/em/rd_train_$i__s$j.jsonl
done; done
for s in dev_a dev_b; do for j in 0 1; do
  python training/decode_em.py --lattices em/lat_$s.jsonl --shard $j/2 --out features/em/rd_${s}__s$j.jsonl
done; done

# ... and round 2 -> glyphbank_round2.pt (warm start from round 1, readings, 8 epochs, lr 5e-4)
python training/train_glyphbank.py train-saved --data features \
    --train "train:em/docs_train_*.pt:em/rd_train_*.jsonl" \
    --val "a=dev_a:em/docs_dev_a.pt:em/rd_dev_a__s*.jsonl" "b=dev_b:em/docs_dev_b.pt:em/rd_dev_b__s*.jsonl" \
    --init runs/glyphbank_round1/best.pt --readings --epochs 8 --out runs/glyphbank_round2
```

### 5. Release checkpoints

| Checkpoint | Run |
|---|---|
| `cutnet.pt` | `runs/cutnet/model.pt` |
| `cutnet_box.pt` | `runs/cutnet_box/model.pt` |
| `codebooknet.pt` | `runs/codebooknet/model.pt` |
| `glyphbank_verifier.pt` | `runs/glyphbank_verifier/best.pt` |
| `glyphbank_round1.pt` | `runs/glyphbank_round1/best.pt` |
| `glyphbank_round2.pt` | `runs/glyphbank_round2/best.pt` |

## Notes

- **Verifier data order.** The released verifier was trained before a data-loading fix: for 7 of the 16 training
  feature shards its crops and features belonged to other pieces. This code reads aligned data. A verifier
  retrained on aligned data matched the released one on synthetic dev pairs (AP 0.951 / 0.948 against
  0.950 / 0.951) and was slightly lower on real video (0.874 against 0.889). The GlyphBank update models were
  trained on aligned data.
- **Round-1 decode.** The released round-2 model was trained on readings of the reference LPD decoder;
  `decode_em.py` uses the cached decoder by default (the one that produced the released results).
  `--reference-decoder` selects the reference one.
- Random seeds are fixed per epoch and per document, but GPU kernels are not deterministic, so retrained models
  differ slightly from the released ones.

## Research names

| Research name | Release name |
|---|---|
| `cutnet_v4` (`--regress`, "v4 regress head") | box head, `runs/cutnet_box`, `cutnet_box.pt` |
| `cutnet_v3` | synthetic CutNet, `runs/cutnet_synth` |
| `cutnet_v5` (selfcut) | H2L CutNet, `runs/cutnet`, `cutnet.pt` |
| `scale_2_long` (resnet18c) | synthetic-only CodebookNet, `runs/codebooknet_synth` |
| `cls_g50` (selfcls, game share 0.5) | H2L CodebookNet, `runs/codebooknet`, `codebooknet.pt` |
| `vD` | `glyphbank_verifier.pt` |
| `gB` (graph net) | `glyphbank_round1.pt` |
| `gL` (`--llm-feat`) | `glyphbank_round2.pt` (`--readings`) |
| `synth_v2_balanced`, `synth_v2_small`, `synth_v2_eval` | `synth/train`, `synth/small`, `synth/eval` |
| `doc_vtrain` | `docs/train` |
| `lines_selfcut`, `game_train`, `game_dev` | `lines_h2l`, `h2l_train`, `h2l_dev` |
