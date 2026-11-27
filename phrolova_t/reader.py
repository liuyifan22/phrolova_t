"""Reading pieces: line box -> CutNet cuts -> 32 x 32 crops -> CodebookNet distributions and features.

Every line of a document (one video) has a role:
  * target  (em < 10 px): tiny text to read. Its pieces become lattice positions.
  * context (em >= 10 px): text large enough to read. It is read once at its own size (its classifier reading feeds
    the document prompt of LPD), and its pieces are shrunk to every target height t in 5..8 px below its em
    ("how this glyph would look at t px"). These fingerprints, whose labels are near certain, form GlyphBank.
TinyHanzi uses targets of at most 8.5 px and context of at least 10 px; lines in between are not scored.
"""
from collections import defaultdict

import cv2
import numpy as np

from . import codebooknet as cb
from . import cutnet as cn
from .geometry import crop_piece

FP_HEIGHTS = (5, 6, 7, 8)     # heights at which context glyphs are fingerprinted
CONTEXT_EM = 10.0             # lines at least this tall are context


def line_role(em):
    return "context" if em >= CONTEXT_EM else "target"


class Pieces:
    """All pieces of one document: features (fp16, as stored for GlyphBank), grey crops, height, owning line."""

    def __init__(self):
        self.X, self.C, self.h, self.line = [], [], [], []

    def add(self, feats, crops, h, line_id):
        i0 = len(self.h)
        self.X.append(feats.half().cpu().numpy())
        self.C.append(np.stack([c.mean(2).round().astype(np.uint8) for c in crops]))
        self.h += [h] * len(crops)
        self.line += [line_id] * len(crops)
        return list(range(i0, len(self.h)))

    def arrays(self):
        X = np.concatenate(self.X).astype(np.float32) if self.X else np.zeros((0, 512), np.float32)
        C = np.concatenate(self.C) if self.C else np.zeros((0, 32, 32), np.uint8)
        return X, C, np.array(self.h, np.int64)


class Reader:
    """CutNet (+ its box variant) and CodebookNet on one device."""

    def __init__(self, cutnet, cutnet_box, codebooknet, device="cuda"):
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.dev = device
        self.cut = cn.load_cutnet(cutnet, device)
        self.box = cn.load_cutnet(cutnet_box, device)
        self.cls, self.vocab = cb.load_codebooknet(codebooknet, device)
        self.junk = len(self.vocab) - 1
        head = self.cls.fc
        self.W = head.weight.detach().float().cpu().numpy()
        self.b = head.bias.detach().float().cpu().numpy()

    def read_line(self, img, box):
        """-> (pieces [(x0, x1)], probabilities, features, crops, centre y, em); empty lists when nothing is found.
        Pieces that CodebookNet labels <junk> are dropped."""
        x0, y0, x1, y1 = cn.refine_box(self.box, img, *box, device=self.dev)
        cy, em = (y0 + y1) / 2, y1 - y0
        segs = cn.slice_peaks(cn.cut_probs(self.cut, img, y0, y1, x0, x1, device=self.dev))
        if not segs:
            return [], None, None, [], cy, em
        crops = [crop_piece(img, (s0 + s1) / 2, cy, em) for s0, s1 in segs]
        P, Fe = cb.classify(self.cls, crops)
        keep = [k for k in range(len(segs)) if int(P[k].argmax()) != self.junk]
        if not keep:
            return [], None, None, [], cy, em
        return [segs[k] for k in keep], P[keep], Fe[keep], [crops[k] for k in keep], cy, em

    def top1(self, P):
        return "".join(self.vocab[int(i)] for i in P.argmax(1)) if P is not None else ""

    def read_document(self, lines):
        """lines: dicts with id, image (H x W x 3 RGB uint8), box (em box), and optionally role, h, em.
        -> (Pieces, {line id: info}); info has role, h, pieces (indices) for targets, and reading / fp
        ({t: indices}) for context lines."""
        store, info = Pieces(), {}
        for ln in sorted(lines, key=lambda r: r["id"]):
            img, box = ln["image"], ln["box"]
            em_box = float(ln.get("em", box[3] - box[1]))
            role = ln.get("role") or line_role(em_box)
            h = int(ln.get("h", round(em_box)))
            segs, P, Fe, crops, cy, emb = self.read_line(img, box)
            rec = {"role": role, "h": h, "em": em_box, "pieces": [], "reading": self.top1(P), "fp": {}}
            info[ln["id"]] = rec
            if not segs:
                continue
            if role == "target":
                rec["pieces"] = store.add(Fe, crops, h, ln["id"])
                rec["P"] = P
                continue
            for t in FP_HEIGHTS:            # fingerprints of the context glyphs at every target height below em
                if t >= em_box:
                    continue
                r = t / em_box
                small = cv2.resize(img, None, fx=r, fy=r, interpolation=cv2.INTER_AREA)
                cr = [crop_piece(small, (s0 + s1) / 2 * r, cy * r, emb * r) for s0, s1 in segs]
                _, F2 = cb.classify(self.cls, cr)
                rec["fp"][t] = store.add(F2, cr, t, ln["id"])
        return store, info


def group_documents(lines):
    docs = defaultdict(list)
    for ln in lines:
        docs[ln.get("doc", 0)].append(ln)
    return docs
