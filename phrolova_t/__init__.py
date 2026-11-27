"""Phrolova-t: reading 5-7 px Chinese text as closed-set decoding with two layers of context.

  CutNet       cuts a line into character pieces                          (cutnet.py)
  CodebookNet  classifies a piece into the finite codebook                (codebooknet.py)
  LPD          lattice product decoding: coherence within a sentence      (lpd.py, lpd_cached.py)
  GlyphBank    the video's glyph library: coherence within a video        (glyphbank.py)
  H2L          high-to-low self-labelling of unlabelled video (training)  (data/h2l)
"""
__version__ = "1.0.0"
