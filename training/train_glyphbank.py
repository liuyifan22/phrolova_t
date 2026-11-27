r"""Train the GlyphBank update model (phrolova_t.glyphbank.GraphNet) on synthetic documents (GPU).

vlogit       Verifier logits for mined pair sets -> <pairs>_vl.npy next to each pairs file.
train        Round-1 model: per document, targets and their neighbours (the 24 nearest by distribution similarity,
             same-size pieces and library), with the verifier logits; cross-entropy on the true label over the 32
             candidates, both message-passing rounds supervised (weights 0.5, 1). AdamW, 200-step warm-up, cosine.
             Selection on the first --val set by top-1 - 0.5 NLL. -> <out>/best.pt, last.pt, log.jsonl.
lattice      GlyphBank lattices of a feature set's documents (role split 0.25) with a trained model and verifier
             -> lattice rows (JSONL, the input of decode_em.py) and, with --save-docs, the document graphs with
             ground truth (the training documents of the round-2 model).
train-saved  Round-2 model (--readings): trained on saved documents plus round-1 LPD readings (decode_em.py) of the
             same lattices. Each same-size neighbour carries its reading; library fingerprints carry none. --init
             warm-starts from the round-1 model (new input weights at zero, so it starts as the round-1 model).

Checkpoints: {model, rounds, hidden, use_v, readings}, the format phrolova_t.glyphbank loads.
Specs are relative to --data:  train / val: <feature prefix>:<pairs.npz>;  train-saved: <feature prefix>:<docs glob>:
<readings glob>[,<glob>] (val: name=<spec>).

  python training/train_glyphbank.py vlogit --data features --verifier glyphbank_verifier.pt \
      --pairs train:pairs_train.npz dev:pairs_dev.npz
  python training/train_glyphbank.py train --data features --train train:pairs_train.npz --val dev:pairs_dev.npz \
      --rounds 2 --out runs/glyphbank_round1
"""
import argparse
import glob
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from glyphbank_data import (MAXRANK, Feat, docs_from_pairs, doc_graph, feature_files, gt_of, lattice_rows, load_head,
                            ocr_acc, split_docs, to_dev, to_gpu, verifier_rho)
from phrolova_t.glyphbank import (LATTICE_K, GraphNet, knn, load_graphnet, load_verifier, punct_mask, side_features,
                                  topk_belief, verifier_input)
from train_verifier import load_set


# ------------------------------------------------------------------ verifier logits for mined pairs
@torch.no_grad()
def cmd_vlogit(a):
    dev = a.device
    m = load_verifier(a.verifier, dev)
    for spec in a.pairs:
        C, X, P = load_set(spec, a.data, dev, m.feat)
        n = len(P["y"])
        out = torch.empty(n, dtype=torch.float16, device=dev)
        for i in range(0, n, 32768):
            ix = torch.arange(i, min(n, i + 32768), device=dev)
            ia, ib = P["a"][ix], P["b"][ix]
            with torch.autocast("cuda", torch.bfloat16):
                lo = m(verifier_input(C[ia]), verifier_input(C[ib]), side_features(P, ix),
                       *((X[ia], X[ib]) if X is not None else ()))
            out[ix] = lo.float().clamp(-30, 30).half()
        path = str(Path(a.data) / spec.split(":")[1])[:-4] + "_vl.npy"
        np.save(path, out.cpu().numpy())
        print(spec, n, "pairs ->", path, flush=True)
        del C, X, P


# ------------------------------------------------------------------ training
def metrics(model, sets, W, b, punct, dev):
    """Per set: classifier top-1, model top-1 / top-10, candidate recall (%), NLL of the true label."""
    model.eval()
    res = {}
    with torch.no_grad():
        for name, (Xd, docs) in sets.items():
            n = c0 = c1 = c10 = cc = 0
            nll = 0.0
            for d in docs:
                D = to_dev(d, dev)
                cand, outs = model(D, Xd[D["pieces"]], W, b, punct)
                g = D["gt"][:D["nt"]]
                ok = g >= 0
                lp = torch.log_softmax(outs[-1], 1)
                top1 = cand.gather(1, lp.argmax(1, keepdim=True))[:, 0]
                q0 = (Xd[D["pieces"][:D["nt"]]].float() @ W.T + b).argmax(1)
                hit = cand == g[:, None]
                inC = hit.any(1)
                n += int(ok.sum())
                c0 += int((q0 == g)[ok].sum())
                c1 += int((top1 == g)[ok].sum())
                glp = lp.masked_fill(~hit, -1e9).max(1).values
                r = (lp > glp[:, None]).sum(1)                       # rank of the true label among the candidates
                c10 += int((inC & (r < 10))[ok].sum())
                cc += int(inC[ok].sum())
                nll += float(-(lp * hit).sum(1)[ok & inC].sum())
            res[name] = {"n": n, "top1_classifier": round(100 * c0 / n, 2), "top1": round(100 * c1 / n, 2),
                         "top10": round(100 * c10 / n, 2), "in_cand": round(100 * cc / n, 2),
                         "nll": round(nll / max(cc, 1), 4)}
    model.train()
    return res


def fit(a, model, Xt, train_docs, vals, W, b, punct, dev):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"train docs {len(train_docs)}, val {[(k, len(v[1])) for k, v in vals.items()]}", flush=True)
    print("parameters", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * len(train_docs) // a.accum
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    log = open(out / "log.jsonl", "a")

    def write(rec):
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    write({"epoch": 0, **metrics(model, vals, W, b, punct, dev)})
    best, t0 = -1e9, time.time()
    for ep in range(a.epochs):
        perm = np.random.default_rng(a.seed + ep).permutation(len(train_docs))
        tot, cnt = 0.0, 0
        for k, di in enumerate(perm):
            D = to_dev(train_docs[di], dev)
            with torch.autocast("cuda", torch.bfloat16):
                cand, outs = model(D, Xt[D["pieces"]], W, b, punct)
            g = D["gt"][:D["nt"]]
            hit = cand == g[:, None]
            ok = (g >= 0) & hit.any(1)
            tgt = hit.float().argmax(1)
            loss = 0
            for r, lo in enumerate(outs):
                loss = loss + (1.0 if r == len(outs) - 1 else 0.5) * F.cross_entropy(lo.float()[ok], tgt[ok])
            (loss / a.accum).backward()
            tot += float(loss)
            cnt += 1
            if (k + 1) % a.accum == 0:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if (k + 1) % 400 == 0:
                print(f"epoch {ep + 1} doc {k + 1}/{len(perm)} loss {tot / cnt:.4f} {time.time() - t0:.0f} s",
                      flush=True)
                tot, cnt = 0.0, 0
        rec = {"epoch": ep + 1, "time": round(time.time() - t0), **metrics(model, vals, W, b, punct, dev)}
        write(rec)
        key = list(vals)[0]
        score = rec[key]["top1"] - 0.5 * rec[key]["nll"]
        ck = {"model": model.state_dict(), "rounds": model.rounds, "hidden": a.hidden, "use_v": model.use_v,
              "readings": model.readings}
        torch.save(ck, out / "last.pt")
        if score > best:
            best = score
            torch.save(ck, out / "best.pt")
    print("done", flush=True)


def head_tensors(prefix, dev):
    head = load_head(prefix)
    return head["W"].to(dev).float(), head["b"].to(dev).float(), punct_mask(head["vocab"], dev), head["vocab"]


def cmd_train(a):
    dev = a.device
    torch.manual_seed(a.seed)

    def load(spec):
        prefix, docs = docs_from_pairs(a.data, spec)
        return to_gpu(feature_files(Path(a.data) / prefix), dev), docs, prefix

    Xt, train_docs, prefix = load(a.train)
    W, b, punct, _ = head_tensors(Path(a.data) / prefix, dev)
    vals = {}
    for s in a.val:
        Xv, dv, _ = load(s)
        vals[Path(s.split(":")[1]).stem] = (Xv, dv)
    fit(a, GraphNet(a.rounds, a.hidden, True, False).to(dev), Xt, train_docs, vals, W, b, punct, dev)


# ------------------------------------------------------------------ round-1 readings on saved documents
def read_decoded(patterns):
    """{(sample id, line): round-1 LPD reading} from decode_em.py outputs."""
    out = {}
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            for ln in open(f):
                r = json.loads(ln)
                out[(r["id"], r["line"])] = r["reading"]
    return out


def readings(rows, dec, vi):
    """{global piece index: class index of its reading}. rows: [(sample id, line, f0, nf)]."""
    rd = {}
    for sid, line, f0, nf in rows:
        for j, ch in enumerate(dec.get((sid, line), "")[:nf]):
            if ch in vi:
                rd[f0 + j] = vi[ch]
    return rd


def attach(d, rd):
    d["rd"] = np.array([rd.get(int(p), -1) for p in d["pieces"]], np.int64)
    d["rd"][d["nt"]:] = -1     # library fingerprints carry no reading
    return d


def cmd_train_saved(a):
    dev = a.device
    torch.manual_seed(a.seed)

    def load(spec):
        prefix, dpat, rpat = spec.split(":")
        docs = [d for f in sorted(glob.glob(str(Path(a.data) / dpat))) for d in torch.load(f, weights_only=False)]
        vocab = load_head(Path(a.data) / prefix)["vocab"]
        vi = {c: i for i, c in enumerate(vocab)}
        dec = read_decoded([str(Path(a.data) / x) for x in rpat.split(",")]) if rpat else {}
        n0 = n1 = 0
        for d in docs:
            attach(d, readings(d.pop("rows"), dec, vi))
            n0 += d["nt"]
            n1 += int((d["rd"][:d["nt"]] >= 0).sum())
        print(f"{spec}: {len(docs)} docs, {n0} targets, {100 * n1 / max(n0, 1):.1f}% with a reading", flush=True)
        return to_gpu(feature_files(Path(a.data) / prefix), dev), docs, prefix

    Xt, train_docs, prefix = load(a.train)
    W, b, punct, _ = head_tensors(Path(a.data) / prefix, dev)
    vals = {}
    for s in a.val:
        name, spec = s.split("=", 1)
        Xv, dv, _ = load(spec)
        vals[name] = (Xv, dv)
    ck = torch.load(a.init, map_location="cpu", weights_only=False) if a.init else None
    model = GraphNet(ck["rounds"] if ck else a.rounds, a.hidden, ck["use_v"] if ck else True, a.readings)
    if ck:
        model.warm_start(ck["model"])
    fit(a, model.to(dev), Xt, train_docs, vals, W, b, punct, dev)


# ------------------------------------------------------------------ lattices (and saved documents)
def cmd_lattice(a):
    dev = a.device
    Fs = Feat(a.feat)
    vm = load_verifier(a.verifier, dev)
    model = load_graphnet(a.model, dev)
    W, b = torch.from_numpy(Fs.W).to(dev).float(), torch.from_numpy(Fs.b).to(dev).float()
    punct = punct_mask(Fs.vocab, dev)
    dec = read_decoded(a.decoded) if a.decoded else {}
    if model.readings and not dec:
        raise SystemExit("this model needs --decoded (round-1 decode of the same documents)")
    docs = split_docs(Fs, a.split)
    if a.doc_filter:
        m_, r_, dv = ([int(v) for v in a.doc_filter.split(":")] + [1])[:3]
        docs = [d for d in docs if (d // dv) % m_ == r_]
    si, sn = (int(v) for v in a.shard.split("/"))
    docs = docs[si::sn]
    rows, saved, t0 = [], [], time.time()
    for n_d, d in enumerate(docs):
        if (n_d + 1) % 50 == 0:
            print(f"{n_d + 1}/{len(docs)} docs  {time.time() - t0:.0f} s", flush=True)
        g = doc_graph(Fs, d, 0.25)
        T = g["T"]
        if not T:
            continue
        nt = len(T)
        cols = {k: [] for k in ("ti", "nj", "kind", "sd", "sf", "vl")}
        for kind, S, others, off in (("same", g.get("S_tt"), T, 0), ("lib", g.get("S_tl"), g["LIB"], nt)):
            if S is None or S.shape[1] == 0 or (kind == "same" and nt < 2):
                continue
            nb = knn(S, MAXRANK)
            rho = verifier_rho(Fs, g, kind, S, nb, vm, dev)
            s = np.take_along_axis(S, nb, 1)
            ia, ib = np.array([p[2] for p in T]), np.array([p[2] for p in others])
            xa, xb = Fs.x(np.repeat(ia, nb.shape[1])), Fs.x(ib[nb.reshape(-1)])
            sf = ((xa * xb).sum(1) / (np.linalg.norm(xa, axis=1) * np.linalg.norm(xb, axis=1) + 1e-8)).reshape(nb.shape)
            ii, kk = np.nonzero(s > -1)
            p = np.clip(rho[ii, kk], 1e-6, 1 - 1e-6)
            cols["ti"].append(ii)
            cols["nj"].append(nb[ii, kk] + off)
            cols["kind"].append(np.full(len(ii), float(kind == "lib")))
            cols["sd"].append(s[ii, kk])
            cols["sf"].append(sf[ii, kk])
            cols["vl"].append(np.log(p / (1 - p)))
        pieces = np.array([p[2] for p in T] + [p[2] for p in g["LIB"]], np.int64)
        if not cols["ti"]:   # no neighbours at all: keep the classifier lattice
            rows += lattice_rows(Fs, g, [topk_belief(Fs.logp(np.array([p[2]]))[0]) for p in T])
            continue
        D = {k: np.concatenate(v).astype(np.int64 if k in ("ti", "nj") else np.float32) for k, v in cols.items()}
        D.update(nt=nt, h=np.array([p[0]["h"] for p in T], np.int64))
        srows = [(r["id"], r["line"], r["f0"], r["nf"]) for s_ in g["small"] for r in Fs.by.get((s_, "s"), [])]
        if a.save_docs:
            gt = np.full(len(pieces), -1, np.int64)
            gt[:nt] = [max(gt_of(p), -1) for p in T]
            saved.append({**D, "pieces": pieces, "gt": gt, "doc": int(d), "rows": srows})
        if model.readings:
            D["rd"] = attach({"pieces": pieces, "nt": nt}, readings(srows, dec, Fs.vi))["rd"]
        D = to_dev(D, dev)
        with torch.no_grad():
            Xp = torch.from_numpy(Fs.x(pieces)).to(dev)
            cand, outs = model(D, Xp, W, b, punct)
            Q = torch.log_softmax(Xp.float() @ W.T + b, 1)[:nt]
            M = torch.logsumexp(Q.gather(1, cand), 1, keepdim=True)
            Qn = Q.scatter(1, cand, torch.log_softmax(outs[-1].float(), 1) + M)
            tv, tix = Qn.topk(LATTICE_K, 1)
        rows += lattice_rows(Fs, g, [dict(zip(tix[i].tolist(), tv[i].exp().tolist())) for i in range(nt)])
    if a.save_docs:
        Path(a.save_docs).parent.mkdir(parents=True, exist_ok=True)
        torch.save(saved, a.save_docs)
        print(f"saved {len(saved)} documents -> {a.save_docs}", flush=True)
    acc1, n = ocr_acc(rows, 1)
    acc10, _ = ocr_acc(rows, 10)
    acc20, _ = ocr_acc(rows, 20)
    print(f"{a.model}  n={n}  top1 {acc1:.2f}  top10 {acc10:.2f}  top20 {acc20:.2f}", flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as fo:
            for r in rows:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("vlogit", help="verifier logits for pair sets")
    p.add_argument("--data", default="features", help="directory of the feature sets and pairs")
    p.add_argument("--pairs", nargs="+", required=True, help="<feature prefix>:<pairs.npz>, relative to --data")
    p.add_argument("--verifier", required=True, help="verifier checkpoint")
    t = sp.add_parser("train", help="train the round-1 model on mined pairs")
    t.add_argument("--data", default="features")
    t.add_argument("--train", required=True, help="<feature prefix>:<pairs.npz>")
    t.add_argument("--val", nargs="+", required=True, help="<feature prefix>:<pairs.npz> (selection: the first)")
    t.add_argument("--out", default="runs/glyphbank_round1", help="run directory")
    t.add_argument("--rounds", type=int, default=1, help="message-passing rounds")
    t.add_argument("--hidden", type=int, default=64)
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--accum", type=int, default=4, help="documents per optimiser step")
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    la = sp.add_parser("lattice", help="GlyphBank lattices (and saved documents) of a feature set")
    la.add_argument("--feat", required=True, help="feature prefix (with crops)")
    la.add_argument("--split", default="test", choices=["dev", "test", "all"])
    la.add_argument("--model", required=True, help="GlyphBank update-model checkpoint")
    la.add_argument("--verifier", required=True, help="verifier checkpoint")
    la.add_argument("--out", default=None, help="lattice rows (JSONL)")
    la.add_argument("--doc-filter", default=None, help="m:r[:div] = only documents with (id // div) %% m == r")
    la.add_argument("--shard", default="0/1", help="i/n over the (filtered) documents")
    la.add_argument("--save-docs", default=None, help="save the document graphs (+ ground truth) for train-saved")
    la.add_argument("--decoded", nargs="*", default=None, help="round-1 decode_em.py outputs (round-2 models)")
    s2 = sp.add_parser("train-saved", help="train the round-2 model on saved documents and round-1 readings")
    s2.add_argument("--data", default="features")
    s2.add_argument("--train", required=True, help="<feature prefix>:<docs glob>:<readings glob>[,<glob>]")
    s2.add_argument("--val", nargs="+", required=True, help="name=<feature prefix>:<docs glob>:<readings glob>")
    s2.add_argument("--out", default="runs/glyphbank_round2", help="run directory")
    s2.add_argument("--init", default=None, help="warm start from this checkpoint (the round-1 model)")
    s2.add_argument("--readings", action="store_true", help="feed the neighbours' round-1 readings")
    s2.add_argument("--rounds", type=int, default=2, help="rounds when training from scratch")
    s2.add_argument("--hidden", type=int, default=64)
    s2.add_argument("--epochs", type=int, default=6)
    s2.add_argument("--accum", type=int, default=4)
    s2.add_argument("--lr", type=float, default=5e-4)
    s2.add_argument("--seed", type=int, default=0)
    for q in (p, t, la, s2):
        q.add_argument("--device", default="cuda")
    a = ap.parse_args()
    {"vlogit": cmd_vlogit, "train": cmd_train, "lattice": cmd_lattice, "train-saved": cmd_train_saved}[a.cmd](a)


if __name__ == "__main__":
    main()
