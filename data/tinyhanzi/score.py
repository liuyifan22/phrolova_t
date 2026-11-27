"""Score readings of TinyHanzi (or any set built in the same layout). Self-contained: needs only numpy (and opencc
for --t2s).

  python data/tinyhanzi/score.py readings.jsonl [other.jsonl ...] --sets tinyhanzi/*_h[567] [--vs readings.jsonl]
      [--out table.json]

Scored lines: the targets (ver "s") of every --sets directory. A target without a reading counts as an empty reading.
Predictions: JSONL rows {"id": "<set>/<line id>", "text"} (the output of `python -m phrolova_t` on the lines.jsonl of
export_lines.py) or {"key": "<set>/<line id>", "pred"}; an optional first row {"meta": {"name": ...}} names the
system (default: the file name). <set> is the set directory's name, e.g. dino_park_h6.

Normalisation of both sides: punctuation variants mapped to the codebook forms, Unicode NFKC (full-width ASCII ->
half width), lower case, whitespace removed. By default only Chinese characters (U+4E00-U+9FFF) are kept on both
sides, so every metric is a Chinese-only metric and lines without Chinese characters are dropped (the paper's
tables). --all-chars keeps every character; --nopunct (with --all-chars) removes punctuation and symbols (Unicode P*,
S*); --t2s converts traditional to simplified on both sides (Real-CE).

Metrics (%):
  AR     accurate rate = (N - S - D - I) / N = 1 - CER over all characters of a group (insertions count)
  CR     correct rate = (N - S - D) / N; CR_cjk the same over Chinese characters of the ground truth
  1-NED  1 - edit distance / max(len(gt), len(pred)), averaged over lines
  LA     line accuracy: exact match after normalisation
Groups: <bench>/h<t>, <bench>/pooled (all heights), the family (alo7, mihoyo, other) by height and pooled, and all;
<bench> and <t> come from the set name <bench>_h<t>. --vs gives paired differences against a reference with a frame
bootstrap (2,000 draws, frames resampled within the group; a frame is <bench>/<id prefix before the first "_">).
"""
import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

NORM = str.maketrans({"「": "“", "」": "”", "『": "“", "』": "”", "…": "。", "～": "！", "~": "！", "·": "",
                      "?": "？", "!": "！", ",": "，", ":": "：", ";": "；", "(": "（", ")": "）"})
CJK = re.compile(r"[一-鿿]")
ALO7 = ("dino_park", "zodiac_buddies", "alo7_general", "word_star")
MIHOYO = ("genshin_large", "genshin_small", "starrail_large", "starrail_small", "star_rail_large", "star_rail_small")


def norm(s, nopunct=False, cjk=True):
    s = unicodedata.normalize("NFKC", (s or "").translate(NORM)).lower()
    s = re.sub(r"\s+", "", s)
    if cjk:
        return "".join(CJK.findall(s))
    if nopunct:
        s = "".join(c for c in s if unicodedata.category(c)[0] not in "PS")
    return s


def load_sets(dirs):
    """Target lines of the built sets: key, set, bench, t, id, frame (bootstrap unit), text."""
    out = []
    for sd in map(Path, dirs):
        name = sd.name
        bench, t = name.rsplit("_h", 1) if "_h" in name else (name, "")
        for r in map(json.loads, open(sd / "index.jsonl", encoding="utf-8")):
            if r["ver"] != "s":
                continue
            out.append({"key": f"{name}/{r['id']}", "set": name, "bench": bench, "t": t, "id": r["id"],
                        "frame": f"{bench}/{r['id'].split('_')[0]}", "text": r["text"]})
    return out


def load_preds(path):
    """-> (meta, {key: prediction})."""
    rows = [json.loads(ln) for ln in open(path, encoding="utf-8") if ln.strip()]
    meta = rows[0]["meta"] if rows and "meta" in rows[0] else {}
    P = {}
    for r in rows:
        if "key" in r:
            P[r["key"]] = r.get("pred", "")
        elif "id" in r:
            P[str(r["id"])] = r.get("text", "")
    return meta, P


def edit_ops(gt, pr):
    """Levenshtein alignment: (S, D, I, per-gt-char correct flags)."""
    n, m = len(gt), len(pr)
    D = np.zeros((n + 1, m + 1), np.int32)
    D[:, 0] = range(n + 1)
    D[0, :] = range(m + 1)
    for i in range(1, n + 1):
        gi = gt[i - 1]
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (gi != pr[j - 1]))
    S = Dl = I = 0
    ok = [0] * n
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (gt[i - 1] != pr[j - 1]):
            if gt[i - 1] == pr[j - 1]:
                ok[i - 1] = 1
            else:
                S += 1
            i -= 1
            j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            Dl += 1
            i -= 1
        else:
            I += 1
            j -= 1
    return S, Dl, I, ok


def line_stats(gt, pr):
    """Per-line counts: N, S, D, I, correct, N_cjk, correct_cjk, 1-NED, exact."""
    S, Dl, I, ok = edit_ops(gt, pr)
    cj = [bool(CJK.match(c)) for c in gt]
    ed = S + Dl + I
    return np.array([len(gt), S, Dl, I, sum(ok), sum(cj), sum(o for o, c in zip(ok, cj) if c),
                     1 - ed / max(len(gt), len(pr), 1), float(gt == pr)], float)


def metrics(X):
    """X: lines x 9 counts -> metrics in %."""
    a = X.sum(0)
    n = max(a[0], 1)
    return {"AR": 100 * (a[0] - a[1] - a[2] - a[3]) / n, "CR": 100 * (a[0] - a[1] - a[2]) / n,
            "CR_cjk": 100 * a[6] / max(a[5], 1), "1-NED": 100 * X[:, 7].mean(), "LA": 100 * X[:, 8].mean(),
            "lines": int(len(X)), "chars": int(a[0]), "chars_cjk": int(a[5])}


def score_file(path, recs, nopunct, cjk, t2s):
    meta, P = load_preds(path)
    conv = None
    if t2s:
        from opencc import OpenCC
        conv = OpenCC("t2s").convert
        P = {k: conv(v) for k, v in P.items()}
    per, missing = {}, 0
    for r in recs:
        if r["key"] not in P:  # a line without a reading counts as an empty reading (never dropped)
            missing += 1
        gt = norm(conv(r["text"]) if conv else r["text"], nopunct, cjk)
        if not gt:
            continue
        per[r["key"]] = (r, line_stats(gt, norm(P.get(r["key"], ""), nopunct, cjk)))
    return meta, per, missing


def family(bench):
    return "alo7" if bench in ALO7 else "mihoyo" if bench in MIHOYO else "other"


def groups(per):
    G = defaultdict(list)
    for k, (r, _) in per.items():
        fam = family(r["bench"])
        for g in (f"{r['bench']}/h{r['t']}", f"{r['bench']}/pooled", f"{fam}/h{r['t']}", f"{fam}/pooled",
                  f"all/h{r['t']}", "all/pooled"):
            G[g].append(k)
    return G


def _vec(S):
    """Metrics from summed counts S (..., 10: the 9 line_stats columns summed + number of lines)."""
    n = np.maximum(S[..., 0], 1)
    return {"AR": 100 * (S[..., 0] - S[..., 1] - S[..., 2] - S[..., 3]) / n,
            "CR": 100 * (S[..., 0] - S[..., 1] - S[..., 2]) / n,
            "CR_cjk": 100 * S[..., 6] / np.maximum(S[..., 5], 1), "1-NED": 100 * S[..., 7] / S[..., 9],
            "LA": 100 * S[..., 8] / S[..., 9]}


def boot_diff(A, B, keys, metrics_=("AR",), n=2000, seed=0):
    """Paired frame bootstrap of metric(A) - metric(B) over the lines `keys` -> {metric: [d, lo, hi, frames]}."""
    fr = defaultdict(list)
    for k in keys:
        fr[A[k][0]["frame"]].append(k)
    F = list(fr)
    XA = np.array([np.r_[np.sum([A[k][1] for k in fr[f]], 0), len(fr[f])] for f in F])
    XB = np.array([np.r_[np.sum([B[k][1] for k in fr[f]], 0), len(fr[f])] for f in F])
    idx = np.random.default_rng(seed).integers(0, len(F), (n, len(F)))
    MA, MB = _vec(XA[idx].sum(1)), _vec(XB[idx].sum(1))
    A0, B0 = _vec(XA.sum(0)), _vec(XB.sum(0))
    out = {}
    for m in metrics_:
        lo, hi = np.percentile(MA[m] - MB[m], [2.5, 97.5])
        out[m] = [float(A0[m] - B0[m]), float(lo), float(hi), len(F)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", nargs="+", help="prediction files")
    ap.add_argument("--sets", nargs="+", required=True, help="built set directories (<bench>_h<t>)")
    ap.add_argument("--vs", help="reference predictions for paired bootstrap differences")
    ap.add_argument("--all-chars", action="store_true", help="score every character, not only Chinese characters")
    ap.add_argument("--nopunct", action="store_true", help="with --all-chars: drop punctuation and symbols")
    ap.add_argument("--t2s", action="store_true", help="traditional -> simplified (OpenCC t2s) on both sides")
    ap.add_argument("--out", help="JSON with every metric of every group")
    a = ap.parse_args()
    cjk = not a.all_chars
    recs = load_sets(a.sets)
    ref = score_file(a.vs, recs, a.nopunct, cjk, a.t2s)[1] if a.vs else None
    res = {}
    for p in a.preds:
        meta, per, missing = score_file(p, recs, a.nopunct, cjk, a.t2s)
        name = meta.get("name", Path(p).stem)
        G = groups(per)
        res[name] = {"meta": meta, "missing": missing,
                     "groups": {g: metrics(np.array([per[k][1] for k in ks])) for g, ks in sorted(G.items())}}
        print(f"== {name}  ({len(per)} lines scored, {missing} missing)")
        print(f"   {'group':24s} {'AR':>6s} {'CR':>6s} {'CR_cjk':>7s} {'1-NED':>6s} {'LA':>6s} {'lines':>6s}")
        for g, m in res[name]["groups"].items():
            print(f"   {g:24s} {m['AR']:6.1f} {m['CR']:6.1f} {m['CR_cjk']:7.1f} {m['1-NED']:6.1f} {m['LA']:6.1f} "
                  f"{m['lines']:6d}")
        if ref is not None:
            pooled = sorted(g for g in G if g.endswith("/pooled"))
            fams = {"alo7", "mihoyo", "other", "all"}
            order = [g for g in pooled if g.split("/")[0] not in fams] + [g for g in pooled if g.split("/")[0] in fams]
            for g in order:
                ks = [k for k in G[g] if k in ref]
                if ks:
                    d = boot_diff(per, ref, ks, ("AR", "CR_cjk", "LA", "1-NED"))
                    res[name].setdefault("vs", {})[g] = d
                    print(f"   vs ref {g:22s} " + "  ".join(f"{m} {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]"
                                                         for m, v in d.items()))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
