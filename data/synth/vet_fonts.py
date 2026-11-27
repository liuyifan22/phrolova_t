"""Vet the downloaded fonts and install the ones render.py uses.

For every font file of render.FONTS found anywhere under --download (fetch_fonts.py output; also add
DroidSansFallbackFull.ttf there by hand), count the characters of the charset its cmap does not cover. A font is
installed (copied into --fonts) when it misses at most --max-missing characters; the renderer skips uncovered
characters per font. Licence files found next to installed fonts are copied to --fonts/licenses/<source>__<name>.
All fonts of the table cover the 3,500 characters except ZhiMangXing and LiuJianMaoCao, which miss 2 each.

  python data/synth/vet_fonts.py --download resources/fonts_download --fonts resources/fonts
"""
import argparse
import re
import shutil
from pathlib import Path

from data.synth.render import FONTS, load_charset


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", default="resources/fonts_download")
    ap.add_argument("--fonts", default="resources/fonts")
    ap.add_argument("--charset", default="resources/charset_3500_freq.tsv")
    ap.add_argument("--max-missing", type=int, default=2)
    a = ap.parse_args()
    from fontTools.ttLib import TTFont
    chars, _ = load_charset(a.charset)
    found = {}
    for p in sorted(Path(a.download).rglob("*")):
        if p.is_file() and p.name not in found:
            found[p.name] = p
    dst = Path(a.fonts)
    (dst / "licenses").mkdir(parents=True, exist_ok=True)
    installed, absent, rejected = [], [], []
    for ffile, style, *_ in FONTS:
        p = found.get(ffile)
        if p is None:
            absent.append(ffile)
            continue
        cmap = TTFont(str(p), lazy=True).getBestCmap()
        miss = [c for c in chars if ord(c) not in cmap]
        print(f"{ffile:45s} {style:20s} missing {len(miss):4d} {''.join(miss[:10])}")
        if len(miss) > a.max_missing:
            rejected.append(ffile)
            continue
        shutil.copy(p, dst / ffile)
        installed.append(ffile)
        for lic in p.parent.iterdir():
            if lic.is_file() and re.search(r"(OFL|LICENSE|license)", lic.name):
                shutil.copy(lic, dst / "licenses" / f"{p.parent.name}__{lic.name}")
    print(f"{len(installed)} installed, {len(rejected)} rejected {rejected}, {len(absent)} not found {absent}")


if __name__ == "__main__":
    main()
