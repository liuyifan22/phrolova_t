"""Phrolova-t end to end: cut, classify into the codebook, and decode with two layers of context.

  1. CutNet cuts every line into pieces and CodebookNet classifies each piece (reader.py).
  2. GlyphBank round 1 rewrites the target lattices with the video's glyphs (glyphbank.py).
  3. LPD round 1 decodes them with the fixed prompt (lpd.py).
  4. GlyphBank round 2 also uses the round-1 readings of the neighbours.
  5. LPD round 2 decodes the round-2 lattices with the document prompt: the video's native-resolution text.
Target lines get the round-2 reading; context lines get CodebookNet's reading at their own size.
"""
import json
from pathlib import Path

import cv2

from .glyphbank import GlyphBank
from .lpd import HEAD, LPD, document_prompt
from .reader import Reader, group_documents

CHECKPOINTS = {"cutnet": "cutnet.pt", "cutnet_box": "cutnet_box.pt", "codebooknet": "codebooknet.pt",
               "verifier": "glyphbank_verifier.pt", "round1": "glyphbank_round1.pt", "round2": "glyphbank_round2.pt"}


class Phrolova:
    def __init__(self, checkpoints, lm="Qwen/Qwen3.5-9B-Base", device="cuda", glyphbank=True, lpd=True,
                 doc_prompt=True, cached=True, max_active=16, max_batch=64):
        ck = {k: str(Path(checkpoints) / v) for k, v in CHECKPOINTS.items()}
        self.reader = Reader(ck["cutnet"], ck["cutnet_box"], ck["codebooknet"], device)
        self.use_glyphbank, self.use_lpd, self.use_doc = glyphbank, lpd, doc_prompt
        self.gb = GlyphBank(ck["verifier"], ck["round1"], ck["round2"], self.reader.vocab, self.reader.W, self.reader.b,
                            device)
        self.lpd = LPD(lm, cached=cached, max_active=max_active, max_batch=max_batch, device=device) if lpd else None

    def read(self, lines, log=print):
        """lines: dicts with id, doc (video), image (RGB uint8 array) and box (em box: x0, y0, x1, y1).
        -> {line id: {"text", "role"}}."""
        docs = {}
        for d, ls in sorted(group_documents(lines).items(), key=lambda kv: str(kv[0])):
            docs[d] = self.reader.read_document(ls)
        log(f"read {len(docs)} documents, {sum(len(i) for _, i in docs.values())} lines")
        out = {i: {"text": r["reading"], "role": r["role"]} for _, info in docs.values() for i, r in info.items()}
        if not self.use_lpd and not self.use_glyphbank:
            return out
        lat = {d: (self.gb.lattice(s, i, 1) if self.use_glyphbank else self.gb.classifier_lattice(s, i))
               for d, (s, i) in docs.items()}
        if not self.use_lpd:
            for d in lat:
                for i, pos in lat[d].items():
                    out[i]["text"] = "".join(p[0][0] for p in pos)
            return out
        if self.use_glyphbank:   # round 1, fixed prompt; its readings feed GlyphBank round 2
            r1 = self.lpd.decode([(i, pos, HEAD) for d in lat for i, pos in sorted(lat[d].items())])
            log(f"LPD round 1: {len(r1)} lines")
            lat = {d: self.gb.lattice(s, i, 2, readings=r1) for d, (s, i) in docs.items()}
        jobs = []
        for d, (_, info) in docs.items():
            ctx = [info[i]["reading"] for i in sorted(info) if info[i]["role"] == "context"]
            prompt = document_prompt(ctx) if self.use_doc else HEAD
            jobs += [(i, pos, prompt) for i, pos in sorted(lat[d].items())]
        for i, text in self.lpd.decode(jobs).items():
            out[i]["text"] = text
        log(f"LPD: {len(jobs)} lines")
        return out


def load_lines(path):
    """JSONL of lines: {"id", "doc", "image": path, "box": [x0, y0, x1, y1]} (+ optional "role", "h", "em").
    Relative image paths are resolved against the JSONL's directory."""
    base, cache, lines = Path(path).parent, {}, []
    for row in map(json.loads, open(path)):
        p = str(base / row["image"])
        if p not in cache:
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(p)
            cache[p] = img[:, :, ::-1].copy()
        lines.append({**row, "image": cache[p]})
    return lines
