"""Real low-resolution video against its simulated twin: does the TinyHanzi degradation (INTER_AREA shrink + JPEG
q75) behave like genuinely low-resolution footage?

The same lines are built twice (build.py): from the real low-resolution stream (--real-lr, sets <bench>_h360) and
from the high-resolution frames shrunk by the same factor (--scale 0.333333 for 1080p -> 360p, sets <bench>_hs360).
Every system reads both, score.py scores each (--out), and this script compares the two tables: per system the AR,
LA and 1-NED of a group on real and simulated input, and over systems the Pearson and Spearman correlations of AR and
the mean and median gap. Systems whose name ends in "_native" are listed as references (read at native resolution).

  python data/tinyhanzi/score.py preds_real/*.jsonl --sets tinyhanzi/*_h360 --out table_real.json
  python data/tinyhanzi/score.py preds_sim/*.jsonl --sets tinyhanzi/*_hs360 --out table_sim.json
  python data/tinyhanzi/real_vs_sim.py --real table_real.json --sim table_sim.json [--plot real_vs_sim.png]
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", required=True, help="score.py --out table of the real low-resolution sets")
    ap.add_argument("--sim", required=True, help="score.py --out table of the simulated sets")
    ap.add_argument("--group", default="all/pooled")
    ap.add_argument("--plot", help="optional scatter plot (PNG) of real vs simulated AR")
    a = ap.parse_args()
    R, S = json.load(open(a.real)), json.load(open(a.sim))
    ks = sorted((k for k in R if k in S and not k.endswith("_native")), key=lambda k: -R[k]["groups"][a.group]["AR"])
    print("| system | real AR | simulated AR | sim - real | real LA | simulated LA | real 1-NED | simulated 1-NED |")
    print("|---|---|---|---|---|---|---|---|")
    xs, ys = [], []
    for k in ks:
        r, s = R[k]["groups"][a.group], S[k]["groups"][a.group]
        xs.append(r["AR"])
        ys.append(s["AR"])
        print(f"| {k} | {r['AR']:.1f} | {s['AR']:.1f} | {s['AR'] - r['AR']:+.1f} | {r['LA']:.1f} | {s['LA']:.1f} | "
              f"{r['1-NED']:.1f} | {s['1-NED']:.1f} |")
    for k in (k for k in R if k.endswith("_native")):
        print(f"| {k} (native reference) | {R[k]['groups'][a.group]['AR']:.1f} | | | "
              f"{R[k]['groups'][a.group]['LA']:.1f} | | | |")
    xs, ys = np.array(xs), np.array(ys)
    if len(xs) < 2:
        return
    rank = lambda v: np.argsort(np.argsort(v))  # noqa: E731
    r_p, r_s = np.corrcoef(xs, ys)[0, 1], np.corrcoef(rank(xs), rank(ys))[0, 1]
    print(f"\nPearson r = {r_p:.3f}, Spearman rho = {r_s:.3f} over {len(xs)} systems; mean sim - real = "
          f"{np.mean(ys - xs):+.2f} AR, median |sim - real| = {np.median(np.abs(ys - xs)):.2f}")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.4, 4.2))
        lo = min(xs.min(), ys.min()) - 2
        ax.plot([lo, 100], [lo, 100], color="#bbb", lw=1, zorder=0)
        ax.scatter(xs, ys, s=22, color="#1f5fa8", edgecolor="white", lw=0.8, zorder=2)
        ax.set_xlim(lo, 100.5)
        ax.set_ylim(lo, 100.5)
        ax.set_xlabel("Chinese AR, real low-resolution video (%)")
        ax.set_ylabel("Chinese AR, simulated (shrink + JPEG) (%)")
        ax.text(0.03, 0.97, f"{len(xs)} systems, r = {r_p:.2f}", transform=ax.transAxes, va="top")
        plt.tight_layout()
        plt.savefig(a.plot, dpi=170)


if __name__ == "__main__":
    main()
