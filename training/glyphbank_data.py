"""Data for GlyphBank training: feature sets of synthetic documents (extract_doc_features.py), document graphs,
lattice rows and the per-document edge lists the update model is trained on.

A feature set is a prefix with shards <prefix>__s<i>.{jsonl,npy} and _crops.npy (or one unsharded set) and
<prefix>_head.pt. The global piece index runs over the shards in the order of the sorted .jsonl names (s0, s1, s10,
..., s2, ...); every array is read in that same order, so pieces, features and crops stay aligned.

A synthetic document splits its segments (samples) into small ones (targets, read at the document's small height h_s)
and large ones (whose fingerprints at h_s form the library) by a hash of the sample id: role(sid, frac).
"""
import glob
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from phrolova_t.glyphbank import LATTICE_K, log_softmax_np, side_features, unit, verifier_input


# ------------------------------------------------------------------ feature sets
def shard_files(prefix):
    """Row files of a feature set in global piece order."""
    return sorted(glob.glob(str(prefix) + "__s*.jsonl")) or [str(prefix) + ".jsonl"]


def feature_files(prefix):
    return [f[:-len(".jsonl")] + ".npy" for f in shard_files(prefix)]


def crop_files(prefix):
    return [f[:-len(".jsonl")] + "_crops.npy" for f in shard_files(prefix)]


def load_head(prefix):
    """CodebookNet's last layer {W, b, vocab} (torch tensors) the features were extracted with."""
    return torch.load(str(prefix) + "_head.pt", map_location="cpu", weights_only=False)


def load_rows(prefix):
    """All rows of a feature set, with f0 shifted to the global piece index; and the number of pieces."""
    rows, off = [], 0
    for f, xf in zip(shard_files(prefix), feature_files(prefix)):
        for ln in open(f):
            r = json.loads(ln)
            r["f0"] += off
            rows.append(r)
        off += len(np.load(xf, mmap_mode="r"))
    return rows, off


def piece_labels(rows, n):
    """True class index per piece (-1 = no matching true character)."""
    g = np.full(n, -1, np.int64)
    for r in rows:
        g[r["f0"]:r["f0"] + r["nf"]] = r["piece_gt"]
    return g


def to_gpu(files, dev, chunk=1 << 18):
    """Concatenate .npy files into one tensor on `dev`, memory-mapped and in chunks (little host RAM needed)."""
    arrs = [np.load(f, mmap_mode="r") for f in files]
    out = torch.empty((sum(len(x) for x in arrs),) + arrs[0].shape[1:],
                      dtype=torch.from_numpy(np.zeros(1, arrs[0].dtype)).dtype, device=dev)
    o = 0
    for x in arrs:
        for i in range(0, len(x), chunk):
            ch = np.array(x[i:i + chunk])
            out[o + i:o + i + len(ch)] = torch.from_numpy(ch).to(dev)
        o += len(x)
    return out


class Feat:
    """A feature set in host memory: rows (indexed by (sample id, version), in line order), features X (fp16),
    optionally crops C, CodebookNet head W, b, vocab, and documents (doc id -> sample ids)."""

    def __init__(self, prefix, crops=True):
        self.rows, n = load_rows(prefix)
        self.X = np.concatenate([np.load(f) for f in feature_files(prefix)])
        assert len(self.X) == n
        self.C = np.concatenate([np.load(f) for f in crop_files(prefix)]) if crops else None
        hd = load_head(prefix)
        self.W, self.b, self.vocab = hd["W"].float().numpy(), hd["b"].float().numpy(), hd["vocab"]
        self.vi = {c: i for i, c in enumerate(self.vocab)}
        self.by = defaultdict(list)
        for r in self.rows:
            self.by[(r["id"], r["ver"])].append(r)
        for v in self.by.values():
            v.sort(key=lambda r: r["line"])
        self.docs = defaultdict(set)
        for r in self.rows:
            self.docs[r["doc"]].add(r["id"])

    def x(self, idx):
        return self.X[idx].astype(np.float32)

    def logp(self, idx):
        return log_softmax_np(self.x(idx), self.W, self.b)


def role(sid, frac, seed=0):
    """'l' (large: library) for a share `frac` of the samples, else 's' (small: targets); a hash of the id."""
    u = int(hashlib.md5(f"{seed}/{sid}".encode()).hexdigest()[:8], 16) / 2 ** 32
    return "l" if u < frac else "s"


def split_docs(F, split):
    """Documents of a split: dev = doc id % 5 == 0, test = the others, all."""
    ds = sorted(F.docs)
    if split == "all":
        return ds
    return [d for d in ds if (d % 5 == 0) == (split == "dev")] if len(ds) > 1 else ds


def pieces(F, sid, ver):
    """[(row, piece j, global piece index)] of one sample version."""
    return [(r, j, r["f0"] + j) for r in F.by.get((sid, ver), []) for j in range(r["nf"])]


def gt_of(p):
    r, j, _ = p
    return r["piece_gt"][j]


# ------------------------------------------------------------------ document graph
def doc_graph(F, d, frac=0.25):
    """Targets T (small pieces), library LIB (fingerprints of the large samples at 5..8 px) and distribution
    similarities (Bhattacharyya coefficient of the classifier distributions), restricted to equal heights."""
    sids = sorted(F.docs[d])
    small = [s for s in sids if role(s, frac) == "s"]
    large = [s for s in sids if role(s, frac) == "l"]
    T = [p for s in small for p in pieces(F, s, "s")]
    LIB, LH = [], []
    for s in large:
        for t in range(5, 9):
            fp = pieces(F, s, f"l>{t}")
            LIB += fp
            LH += [t] * len(fp)
    out = {"T": T, "LIB": LIB, "small": small}
    if not T:
        return out
    emb = lambda ps: unit(np.sqrt(np.exp(F.logp(np.array([p[2] for p in ps])))))  # noqa: E731
    th, lh = np.array([p[0]["h"] for p in T]), np.array(LH)
    E_t = emb(T)
    E_l = emb(LIB) if LIB else np.zeros((0, E_t.shape[1]))
    S_tl, S_tt = E_t @ E_l.T, E_t @ E_t.T
    if LIB:
        S_tl = np.where(th[:, None] == lh[None, :], S_tl, -1.0)
    S_tt = np.where(th[:, None] == th[None, :], S_tt, -1.0)
    np.fill_diagonal(S_tt, -1)
    out.update(S_tl=S_tl, S_tt=S_tt)
    return out


@torch.no_grad()
def verifier_rho(F, g, kind, S, nb, model, dev):
    """Verifier probability that each neighbour nb (into LIB for kind 'lib', else into T) shows the target's
    character; 0 for neighbours of another height."""
    ia = np.array([p[2] for p in g["T"]])
    ib = np.array([p[2] for p in (g["LIB"] if kind == "lib" else g["T"])])
    A, B = np.repeat(ia, nb.shape[1]), ib[nb.reshape(-1)]
    sd = np.take_along_axis(S, nb, 1).reshape(-1)
    xa, xb = F.x(A), F.x(B)
    sf = (xa * xb).sum(1) / (np.linalg.norm(xa, axis=1) * np.linalg.norm(xb, axis=1) + 1e-8)
    h = np.repeat(np.array([p[0]["h"] for p in g["T"]]), nb.shape[1])
    out = np.zeros(len(A), np.float32)
    for i in range(0, len(A), 8192):
        sl = slice(i, i + 8192)
        n = len(sd[sl])
        P = {"sd": torch.tensor(sd[sl], device=dev), "sf": torch.tensor(sf[sl], device=dev),
             "kind": torch.full((n,), float(kind == "lib"), device=dev), "h": torch.tensor(h[sl], device=dev)}
        ix = torch.arange(n, device=dev)
        ca, cb = torch.from_numpy(F.C[A[sl]]).to(dev), torch.from_numpy(F.C[B[sl]]).to(dev)
        fx = (torch.from_numpy(xa[sl]).to(dev), torch.from_numpy(xb[sl]).to(dev)) if model.feat else ()
        lo = model(verifier_input(ca), verifier_input(cb), side_features(P, ix), *fx)
        out[sl] = torch.sigmoid(lo.float()).cpu().numpy()
    return np.where(sd > -1, out, 0.0).reshape(nb.shape)


# ------------------------------------------------------------------ lattices
def lattice_rows(F, g, new):
    """One row per small line with the new lattice: id, doc, h, line, gt, f0, n_gt, match, ranks (rank of the true
    character per true character; -1 not cut, 999 not among the candidates) and cands ([[char, p]] per piece)."""
    out = []
    by_row = defaultdict(list)
    for p, q in zip(g["T"], new):
        by_row[id(p[0])].append((p, q))
    for s in g["small"]:
        for r in F.by.get((s, "s"), []):
            items = by_row.get(id(r), [])
            cands, ranks = [], [-1] * r["n_gt"]
            for _, q in items:
                top = sorted(q.items(), key=lambda kv: -kv[1])[:LATTICE_K]
                cands.append([(F.vocab[c], round(p, 6)) for c, p in top])
            for ii, jj in r["match"]:
                gidx = r["piece_gt"][jj]
                if gidx >= 0 and jj < len(items):
                    q = items[jj][1]
                    pg = q.get(gidx, -1.0)
                    ranks[ii] = sum(1 for v in q.values() if v >= pg) - 1 if pg >= 0 else 999
            out.append({"id": r["id"], "doc": r["doc"], "h": r["h"], "line": r["line"], "gt": r["gt"], "f0": r["f0"],
                        "n_gt": r["n_gt"], "match": r["match"], "ranks": ranks, "cands": cands})
    return out


def ocr_acc(rows, k=1):
    """Share (%) of true characters cut correctly with the true character among the top k; number of characters."""
    n = sum(r["n_gt"] for r in rows)
    ok = sum(1 for r in rows for ii, jj in r["match"] if jj < len(r["cands"])
             and any(c == r["gt"][ii] for c, _ in r["cands"][jj][:k]))
    return 100 * ok / max(1, n), n


# ------------------------------------------------------------------ update-model training documents
MAXRANK = 24   # neighbours per target and kind (dist-similarity rank)


def docs_from_pairs(data, spec):
    """Training documents from mined pairs and their verifier logits. spec = <feature prefix>:<pairs.npz>, relative
    to data; needs <pairs>_vl.npy (train_glyphbank.py vlogit). -> (prefix, [dict(pieces: global indices, targets
    first; nt; ti, nj: edge target / neighbour (local); kind, sd, sf, vl per edge; gt per piece; h per target)])."""
    prefix, pairs = spec.split(":")
    pf = Path(data) / pairs
    z = np.load(pf)
    vl = np.load(str(pf)[:-4] + "_vl.npy")
    gt = piece_labels(*load_rows(Path(data) / prefix))
    keep = z["rank"] < MAXRANK
    cols = {k: z[k][keep] for k in ("a", "b", "kind", "sd", "sf", "doc", "h")}
    cols["vl"] = vl[keep]
    order = np.argsort(cols["doc"], kind="stable")
    cols = {k: v[order] for k, v in cols.items()}
    docs = []
    for sl in np.split(np.arange(len(order)), np.flatnonzero(np.diff(cols["doc"])) + 1):
        a, b = cols["a"][sl].astype(np.int64), cols["b"][sl].astype(np.int64)
        targets = np.unique(a)
        others = np.setdiff1d(np.unique(b), targets)
        nj = np.where(np.isin(b, targets), np.searchsorted(targets, b), len(targets) + np.searchsorted(others, b))
        ti = np.searchsorted(targets, a)
        pcs = np.concatenate([targets, others])
        h = np.zeros(len(targets), np.int64)
        h[ti] = cols["h"][sl]
        docs.append({"pieces": pcs, "nt": len(targets), "ti": ti, "nj": nj, "kind": cols["kind"][sl].astype(np.float32),
                     "sd": cols["sd"][sl].astype(np.float32), "sf": cols["sf"][sl].astype(np.float32),
                     "vl": cols["vl"][sl].astype(np.float32), "gt": gt[pcs].astype(np.int64), "h": h,
                     "doc": int(cols["doc"][sl][0])})
    return prefix, docs


def to_dev(d, dev):
    return {k: (torch.from_numpy(v).to(dev) if isinstance(v, np.ndarray) else v) for k, v in d.items()}
