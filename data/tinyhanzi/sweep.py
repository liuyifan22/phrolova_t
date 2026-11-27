"""Resolution sweep: one sub-bench at several median line heights (8, 9, 10 and 12 px by default).

Each height t is built exactly like the 5-7 px versions (build.py, same arguments), with the target cut-off scaled
with the height: --s-max = 8.5 * t / 7, so a line is a target at height t when it is a target at 7 px (relative size
to the median line <= 1.214); --target and --s-max are set per height. Output: <out>_h<t> for every height.

  python data/tinyhanzi/sweep.py --bench annotation/dino_park --folds 1 --n-low 15 --out tinyhanzi/dino_park
"""
from data.tinyhanzi.build import build, parser


def main():
    ap = parser()
    ap.description = __doc__
    ap.add_argument("--heights", default="8,9,10,12", help="comma list of median line heights (px)")
    a = ap.parse_args()
    prefix = a.out
    for t in (float(v) for v in a.heights.split(",")):
        a.target, a.s_max, a.out = t, round(8.5 * t / 7, 3), f"{prefix}_h{t:g}"
        build(a)


if __name__ == "__main__":
    main()
