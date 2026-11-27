"""GlyphBank: context layer 2, coherence within a video.

A video uses a few fonts, and the same character looks the same every time it appears. For each target piece,
GlyphBank retrieves its 24 nearest neighbours (by the similarity of the classifier distributions, at the same height)
among
  * the library: fingerprints of the video's context glyphs, shrunk to the target height (reader.py), and
  * the other target pieces of the video (two tiny pieces that look alike are probably the same character).
A learned verifier estimates the probability that each neighbour shows the same character, from the two pieces'
pixels, features and similarities. A small learned update (GraphNet, 51k parameters per round) pools the neighbours'
evidence into a correction of the piece's log-distribution over a candidate set that also includes labels proposed by
confident neighbours:  log q'_i(c) = log q_i(c) + delta_i(c).

Round 1 uses the classifier distributions only. Round 2 (a model trained with `readings=True`) also sees what each
same-size neighbour was read as by LPD in its own sentence, so a character read correctly in one sentence helps read the
same character in another. Neither the verifier nor the update sees label identities or priors, and both are trained
on synthetic documents only.
"""
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NEIGHBOURS = 24     # neighbours per target and kind (library / same-size), scored by the verifier
N_CAND = 32         # candidate labels per target in the update
NB_TOP = 5          # labels each neighbour may propose
LATTICE_K = 20      # candidates per lattice position handed to LPD


# ------------------------------------------------------------------ verifier
VIEW = 1.3 / 1.6    # the classifier's centre view inside the 1.6 em crop
RES = 16            # the verifier reads 16 x 16 crops
N_SIDE = 3 + 4      # distribution similarity, feature similarity, is-library, one-hot target height 5..8


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Verifier(nn.Module):
    """P(same character) for a pair of pieces. Pixels: a shared 4-conv trunk per crop (16 x 16 -> 8 x 8), symmetric
    fusion [a + b, |a - b|, a * b], two convs, avg + max pool. Features (`feat`): a learned metric on the classifier's
    512-d features with the same symmetric fusion. Side features: the two similarities, kind, target height."""

    def __init__(self, width=32, side=True, feat=False):
        super().__init__()
        w = width
        self.side, self.feat = side, feat
        self.trunk = nn.Sequential(block(1, w), block(w, w), nn.MaxPool2d(2), block(w, 2 * w), block(2 * w, 2 * w))
        c = 2 * w
        self.fuse = nn.Sequential(block(3 * c, 2 * w), block(2 * w, 2 * w))
        if feat:
            self.fproj = nn.Sequential(nn.Linear(512, 128), nn.ReLU(inplace=True), nn.Linear(128, 128))
            self.ffuse = nn.Sequential(nn.Linear(384, 128), nn.ReLU(inplace=True))
        self.mlp = nn.Sequential(nn.Linear(4 * w + (N_SIDE if side else 0) + (128 if feat else 0), 128),
                                 nn.ReLU(inplace=True), nn.Linear(128, 1))

    def forward(self, xa, xb, side, fa=None, fb=None):
        B = xa.shape[0]
        f = self.trunk(torch.cat([xa, xb]))
        ta, tb = f[:B], f[B:]
        g = self.fuse(torch.cat([ta + tb, (ta - tb).abs(), ta * tb], 1))
        g = torch.cat([g.mean((2, 3)), g.amax((2, 3))], 1)
        if self.side:
            g = torch.cat([g, side], 1)
        if self.feat:
            pa, pb = self.fproj(F.normalize(fa.float(), dim=1) * 8), self.fproj(F.normalize(fb.float(), dim=1) * 8)
            g = torch.cat([g, self.ffuse(torch.cat([pa + pb, (pa - pb).abs(), pa * pb], 1))], 1)
        return self.mlp(g)[:, 0]


def verifier_input(c, train=False):
    """uint8 grey crops [B, 32, 32] -> standardised [B, 1, 16, 16] over the central 1.43 em; train: random
    shift / scale (+-1.5 crop px, +-6%)."""
    x = c.float()[:, None] / 255.0
    B = x.shape[0]
    th = torch.zeros(B, 2, 3, device=x.device)
    s = torch.ones(B, device=x.device)
    t = torch.zeros(B, 2, device=x.device)
    if train:
        s = 1 + (torch.rand(B, device=x.device) - 0.5) * 0.12
        t = (torch.rand(B, 2, device=x.device) - 0.5) * (3.0 / 16)
    th[:, 0, 0] = s * VIEW * 1.1
    th[:, 1, 1] = s * VIEW * 1.1
    th[:, :, 2] = t
    x = F.grid_sample(x, F.affine_grid(th, (B, 1, RES, RES), align_corners=False), mode="bilinear",
                      padding_mode="border", align_corners=False)
    m, sd = x.mean((2, 3), keepdim=True), x.std((2, 3), keepdim=True)
    return (x - m) / (sd + 0.02)


def side_features(P, ix):
    h = P["h"][ix].long().clamp(5, 8) - 5
    return torch.cat([P["sd"][ix].float()[:, None], P["sf"][ix].float()[:, None], P["kind"][ix].float()[:, None],
                      F.one_hot(h, 4).float()], 1)


# ------------------------------------------------------------------ update model
def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n - 1):
        layers += [nn.Linear(d, h), nn.ReLU(inplace=True)]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


class Round(nn.Module):
    """One message-passing round. Per (neighbour j, candidate c) an evidence vector (log q_j(c), its gap to j's top-1,
    [c = top-1 of j], verifier logit, similarities, kind; with readings: [c = reading of j], [j has a reading],
    [reading = top-1 of j]) is encoded by phi and pooled over neighbours (mean, sum / 8, max); with the target's own
    log q_i(c), punctuation flag, height and degree, an MLP gives delta_i(c)."""
    FE, FT, FR = 9, 9, 3

    def __init__(self, hidden=64, readings=False):
        super().__init__()
        self.readings = readings
        self.phi = mlp(self.FE + (self.FR if readings else 0), hidden, hidden, 3)
        self.out = mlp(self.FT + 3 * hidden, 128, 1, 3)
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)      # start at the classifier

    def forward(self, Q, cand, D, punct, use_v):
        nt, ti, nj = D["nt"], D["ti"], D["nj"]
        lt = Q[:nt].gather(1, cand)                                   # [nt, C]
        le = Q[nj[:, None], cand[ti]]                                 # [E, C]
        qmax, qarg = Q.max(1)
        E, Cn = le.shape
        is_top = (cand[ti] == qarg[nj][:, None]).float()
        bc = lambda v: v[:, None].expand(E, Cn)  # noqa: E731
        vl = D["vl"] if use_v else torch.zeros_like(D["vl"])
        ef = torch.stack([le.clamp(min=-20) / 10, (le - qmax[nj][:, None]).clamp(min=-20) / 10, is_top,
                          bc(vl / 8), bc(torch.sigmoid(vl)), bc(D["sd"]), bc(D["sf"]), bc(D["kind"]),
                          bc(1 - D["kind"])], -1)
        if self.readings:   # the neighbour's round-1 LPD reading (-1: none, e.g. library fingerprints)
            rj = D["rd"][nj]
            has = (rj >= 0).float()
            ef = torch.cat([ef, torch.stack([(cand[ti] == rj[:, None]).float() * has[:, None], bc(has),
                                             bc((rj == qarg[nj]).float() * has)], -1)], -1)
        h = self.phi(ef)                                               # [E, C, H]
        H = h.shape[-1]
        hs = torch.zeros(nt, Cn, H, device=h.device, dtype=h.dtype).index_add_(0, ti, h)
        hm = torch.full((nt, Cn, H), -1e4, device=h.device, dtype=h.dtype)
        hm = hm.index_reduce_(0, ti, h, "amax", include_self=True)
        deg = torch.bincount(ti, minlength=nt).float()
        hm = torch.where(deg[:, None, None] > 0, hm, torch.zeros_like(hm))
        hmean = hs / deg.clamp(min=1)[:, None, None]
        hh = F.one_hot((D["h"] - 5).clamp(0, 3), 4).float()
        tf = torch.cat([torch.stack([lt.clamp(min=-20) / 10, (lt - lt.max(1, keepdim=True).values).clamp(min=-20) / 10,
                                     punct[cand].float(), (deg.log1p() / 3)[:, None].expand(nt, Cn)], -1),
                        hh[:, None, :].expand(nt, Cn, 4), torch.ones(nt, Cn, 1, device=lt.device)], -1)
        delta = self.out(torch.cat([tf, hmean, hs / 8, hm], -1))[..., 0]
        return lt, delta


class GraphNet(nn.Module):
    def __init__(self, rounds=2, hidden=64, use_v=True, readings=False):
        super().__init__()
        self.rounds, self.use_v, self.readings = rounds, use_v, readings
        self.r = nn.ModuleList([Round(hidden, readings) for _ in range(rounds)])

    def warm_start(self, sd):
        """Load a model trained without reading features; the new input columns of phi start at zero."""
        own = self.state_dict()
        for k, v in sd.items():
            if own[k].shape != v.shape:
                w = torch.zeros_like(own[k])
                w[:, :v.shape[1]] = v
                v = w
            own[k] = v
        self.load_state_dict(own)

    def forward(self, D, Xp, W, b, punct):
        with torch.autocast("cuda", enabled=False):                    # classifier log q for all pieces, in fp32
            Q = torch.log_softmax(Xp.float() @ W.T + b, 1)
        nt, ti, nj = D["nt"], D["ti"], D["nj"]
        prop = Q[:nt].exp().clone()                                    # candidates: own distribution, or a
        tv, tix = Q.topk(NB_TOP, 1)                                    # confident neighbour's top labels
        val = torch.sigmoid(D["vl"] if self.use_v else D["sd"] * 8 - 4)[:, None] * tv[nj].exp()
        prop.view(-1).scatter_reduce_(0, (ti[:, None] * Q.shape[1] + tix[nj]).view(-1), val.view(-1), "amax")
        if self.readings:   # a neighbour's reading proposes that label too
            rj = D["rd"][nj]
            ok = rj >= 0
            vr = 0.5 * torch.sigmoid(D["vl"] if self.use_v else D["sd"] * 8 - 4)
            prop.view(-1).scatter_reduce_(0, (ti * Q.shape[1] + rj.clamp(min=0))[ok], vr[ok], "amax")
        cand = prop.topk(N_CAND, 1).indices
        outs = []
        for k, rnd in enumerate(self.r):
            lt, delta = rnd(Q, cand, D, punct, self.use_v)
            logits = lt + delta
            outs.append(logits)
            if k + 1 < self.rounds:   # neighbours' beliefs for the next round (candidate mass kept)
                M = torch.logsumexp(lt, 1, keepdim=True)
                Q = Q.clone()
                Q[:nt] = Q[:nt].scatter(1, cand, torch.log_softmax(logits, 1) + M)
        return cand, outs


def punct_mask(vocab, device):
    return torch.tensor([not re.match(r"[一-鿿]", c) for c in vocab], device=device)


def load_verifier(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = Verifier(ck["width"], ck["side"], ck.get("feat", False))
    m.load_state_dict(ck["model"])
    return m.eval().to(device)


def load_graphnet(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = GraphNet(ck["rounds"], ck["hidden"], ck["use_v"], ck.get("readings", False))
    m.load_state_dict(ck["model"])
    return m.eval().to(device)


# ------------------------------------------------------------------ document graph and lattices
def log_softmax_np(X, W, b):
    lo = X @ W.T + b
    lo -= lo.max(1, keepdims=True)
    return lo - np.log(np.exp(lo).sum(1, keepdims=True))


def unit(v):
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)


def knn(S, k):
    if S.shape[1] == 0:
        return np.zeros((S.shape[0], 0), int)
    return np.argsort(-S, 1)[:, :min(k, S.shape[1])]


def topk_belief(lp_row, k=LATTICE_K):
    idx = np.argpartition(-lp_row, k)[:k]
    return {int(c): float(np.exp(lp_row[c])) for c in idx}


class GlyphBank:
    def __init__(self, verifier, round1, round2, vocab, W, b, device="cuda"):
        self.dev = device
        self.verifier = load_verifier(verifier, device)
        self.models = {1: load_graphnet(round1, device), 2: load_graphnet(round2, device)}
        self.vocab, self.vi = vocab, {c: i for i, c in enumerate(vocab)}
        self.Wn, self.bn = W, b
        self.W, self.b = torch.from_numpy(W).to(device).float(), torch.from_numpy(b).to(device).float()
        self.punct = punct_mask(vocab, device)

    def graph(self, store, info):
        """Targets T (pieces of target lines, in line order) and library L (fingerprints of context lines, by line
        and height), with distribution similarities restricted to equal heights."""
        X, C, H = store.arrays()
        small = sorted(i for i, r in info.items() if r["role"] == "target")
        large = sorted(i for i, r in info.items() if r["role"] == "context")
        T = np.array([p for i in small for p in info[i]["pieces"]], np.int64)
        L = np.array([p for i in large for t in (5, 6, 7, 8) for p in info[i]["fp"].get(t, [])], np.int64)
        g = {"X": X, "C": C, "H": H, "T": T, "L": L, "small": small}
        if not len(T):
            return g
        emb = lambda idx: unit(np.sqrt(np.exp(log_softmax_np(X[idx], self.Wn, self.bn))))  # noqa: E731
        E_t = emb(T)
        E_l = emb(L) if len(L) else np.zeros((0, E_t.shape[1]))
        S_tl, S_tt = E_t @ E_l.T, E_t @ E_t.T
        if len(L):
            S_tl = np.where(H[T][:, None] == H[L][None, :], S_tl, -1.0)
        S_tt = np.where(H[T][:, None] == H[T][None, :], S_tt, -1.0)
        np.fill_diagonal(S_tt, -1)
        g.update(S_tl=S_tl, S_tt=S_tt)
        return g

    @torch.no_grad()
    def rho(self, g, kind, S, nb):
        """Verifier probability that each neighbour in nb shows the target's character."""
        X, C, T = g["X"], g["C"], g["T"]
        other = g["L"] if kind == "lib" else T
        A = np.repeat(T, nb.shape[1])
        B = other[nb.reshape(-1)]
        sd = np.take_along_axis(S, nb, 1).reshape(-1)
        xa, xb = X[A], X[B]
        sf = (xa * xb).sum(1) / (np.linalg.norm(xa, axis=1) * np.linalg.norm(xb, axis=1) + 1e-8)
        h = np.repeat(g["H"][T], nb.shape[1])
        out = np.zeros(len(A), np.float32)
        dev, m = self.dev, self.verifier
        for i in range(0, len(A), 8192):
            sl = slice(i, i + 8192)
            P = {"sd": torch.tensor(sd[sl], device=dev), "sf": torch.tensor(sf[sl], device=dev),
                 "kind": torch.full((len(sd[sl]),), float(kind == "lib"), device=dev),
                 "h": torch.tensor(h[sl], device=dev)}
            ix = torch.arange(len(sd[sl]), device=dev)
            ca, cb_ = torch.from_numpy(C[A[sl]]).to(dev), torch.from_numpy(C[B[sl]]).to(dev)
            fx = (torch.from_numpy(X[A[sl]]).to(dev), torch.from_numpy(X[B[sl]]).to(dev)) if m.feat else ()
            logit = m(verifier_input(ca), verifier_input(cb_), side_features(P, ix), *fx)
            out[sl] = torch.sigmoid(logit.float()).cpu().numpy()
        return np.where(sd > -1, out, 0.0).reshape(nb.shape)

    def edges(self, g):
        """Edge lists of the document graph: target index, neighbour index (targets first, then library), kind,
        distribution / feature similarity and verifier logit."""
        X, T, nt = g["X"], g["T"], len(g["T"])
        cols = {k: [] for k in ("ti", "nj", "kind", "sd", "sf", "vl")}
        for kind, S, other, off in (("same", g["S_tt"], T, 0), ("lib", g["S_tl"], g["L"], nt)):
            if S.shape[1] == 0 or (kind == "same" and nt < 2):
                continue
            nb = knn(S, NEIGHBOURS)
            rho = self.rho(g, kind, S, nb)
            s = np.take_along_axis(S, nb, 1)
            xa, xb = X[np.repeat(T, nb.shape[1])], X[other[nb.reshape(-1)]]
            sf = ((xa * xb).sum(1) / (np.linalg.norm(xa, axis=1) * np.linalg.norm(xb, axis=1) + 1e-8)).reshape(nb.shape)
            ii, kk = np.nonzero(s > -1)
            p = np.clip(rho[ii, kk], 1e-6, 1 - 1e-6)
            cols["ti"].append(ii)
            cols["nj"].append(nb[ii, kk] + off)
            cols["kind"].append(np.full(len(ii), float(kind == "lib")))
            cols["sd"].append(s[ii, kk])
            cols["sf"].append(sf[ii, kk])
            cols["vl"].append(np.log(p / (1 - p)))
        if not cols["ti"]:
            return None
        D = {k: np.concatenate(v) for k, v in cols.items()}
        D = {"nt": nt, "ti": D["ti"].astype(np.int64), "nj": D["nj"].astype(np.int64),
             "kind": D["kind"].astype(np.float32), "sd": D["sd"].astype(np.float32), "sf": D["sf"].astype(np.float32),
             "vl": D["vl"].astype(np.float32), "h": g["H"][T].astype(np.int64)}
        return D

    def classifier_lattice(self, store, info):
        """The lattice without GlyphBank: each piece's own top LATTICE_K classifier candidates."""
        X, _, _ = store.arrays()
        out = {}
        for i in sorted(i for i, r in info.items() if r["role"] == "target"):
            out[i] = []
            for p in info[i]["pieces"]:
                top = sorted(topk_belief(log_softmax_np(X[[p]], self.Wn, self.bn)[0]).items(), key=lambda kv: -kv[1])
                out[i].append([(self.vocab[c], round(q, 6)) for c, q in top[:LATTICE_K]])
        return out

    @torch.no_grad()
    def lattice(self, store, info, rnd=1, readings=None):
        """-> {target line id: [[(character, probability)] x LATTICE_K per piece]}. rnd 2 needs `readings`
        ({target line id: round-1 LPD reading})."""
        g = self.graph(store, info)
        T, nt = g["T"], len(g["T"])
        out = {i: [] for i in g["small"]}
        if not nt:
            return out
        model = self.models[rnd]
        D = self.edges(g)
        if D is None:   # no neighbours at all: keep the classifier lattice
            new = [topk_belief(log_softmax_np(g["X"][[p]], self.Wn, self.bn)[0]) for p in T]
        else:
            pieces = np.concatenate([T, g["L"]]).astype(np.int64)
            if model.readings:
                rd = {}
                for i in g["small"]:
                    for p, ch in zip(info[i]["pieces"], (readings or {}).get(i, "")):
                        if ch in self.vi:
                            rd[p] = self.vi[ch]
                D["rd"] = np.array([rd.get(int(p), -1) for p in pieces], np.int64)
                D["rd"][nt:] = -1
            Dt = {k: (torch.from_numpy(v).to(self.dev) if isinstance(v, np.ndarray) else v) for k, v in D.items()}
            Xp = torch.from_numpy(g["X"][pieces]).to(self.dev)
            cand, outs = model(Dt, Xp, self.W, self.b, self.punct)
            Q = torch.log_softmax(Xp.float() @ self.W.T + self.b, 1)[:nt]
            M = torch.logsumexp(Q.gather(1, cand), 1, keepdim=True)
            Qn = Q.scatter(1, cand, torch.log_softmax(outs[-1].float(), 1) + M)
            tv, tix = Qn.topk(LATTICE_K, 1)
            new = [dict(zip(tix[i].tolist(), tv[i].exp().tolist())) for i in range(nt)]
        k = 0
        for i in g["small"]:
            for _ in info[i]["pieces"]:
                top = sorted(new[k].items(), key=lambda kv: -kv[1])[:LATTICE_K]
                out[i].append([(self.vocab[c], round(p, 6)) for c, p in top])
                k += 1
        return out
