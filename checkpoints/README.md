# Checkpoints

| File | Module | Parameters | Trained on |
|---|---|---|---|
| `cutnet.pt` | CutNet: per-column cut / centre probabilities | 1.85M | synthetic text + H2L cut strips |
| `cutnet_box.pt` | CutNet with the box head: refines the line box before cutting | 1.28M | synthetic text |
| `codebooknet.pt` | CodebookNet: ResNet-18 over 3,548 classes (`vocab` inside) | 13.0M | synthetic text + H2L crops (half of every batch) |
| `glyphbank_verifier.pt` | GlyphBank verifier: P(same character) of two pieces | 0.38M | synthetic documents |
| `glyphbank_round1.pt` | GlyphBank update, round 1 | 103k (2 x 51k) | synthetic documents |
| `glyphbank_round2.pt` | GlyphBank update, round 2 (with neighbours' LPD readings) | 103k (2 x 51k) | synthetic documents |

The LPD language model is not included: Qwen3.5-9B-Base, frozen, loaded from the Hugging Face hub or a local copy
(`--lm`). The class prior used by LPD is `phrolova_t/resources/class_prior.json`.

The H2L data come from unlabelled ALO7 game recordings that are disjoint from the TinyHanzi videos; no frames or text
are released, only the weights.
