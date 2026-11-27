"""Download the open-licence Chinese fonts used by render.py into <out>/<source>/.

GitHub releases: the newest non-prerelease release at least 14 days old whose assets match the pattern; zip archives
are unpacked (font and licence files only), and the repository's licence file is saved as REPO_<name>. Google Fonts:
single files from the google/fonts repository (all SIL OFL). The log of what was fetched is <out>/fetch_log.json.
Two fonts of the table in render.py are not fetched: DroidSansFallbackFull.ttf (Apache 2.0, AOSP; on Debian / Ubuntu
in the package fonts-droid-fallback) and Resource Han Rounded, whose release is a .7z archive (unpacked when py7zr is
installed, else saved for unpacking by hand). vet_fonts.py then checks coverage and installs the fonts.

  python data/synth/fetch_fonts.py --out resources/fonts_download
"""
import argparse
import io
import json
import re
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (font fetch)"}
MIN_AGE_DAYS = 14

GITHUB = {  # repo -> regex of release asset names
    "lxgw/LxgwWenKai": r"^LXGWWenKai-(Regular|Medium)\.ttf$",
    "lxgw/LxgwMarkerGothic": r"\.zip$",
    "lxgw/LxgwNeoXiHei": r"^LXGWNeoXiHei\.ttf$",
    "lxgw/LxgwNeoZhiSong": r"^LXGWNeoZhiSong\.ttf$",
    "lxgw/LxgwZhenKai": r"ZhenKai.*\.(ttf|zip)$",
    "lxgw/yozai-font": r"^Yozai-(Regular|Medium)\.ttf$",
    "lxgw/kose-font": r"^Xiaolai-Regular\.ttf$",
    "atelier-anchor/smiley-sans": r"\.zip$",
    "TrionesType/zhuque": r"\.zip$",
    "TakWolf/fusion-pixel-font":
        r"^fusion-pixel-font-(8px-monospaced|10px-monospaced|12px-monospaced|12px-proportional)-ttf-v.*\.zip$",
    "Warren2060/ChillKai": r"^ChillKai\.zip$",
    "Warren2060/ChillRound": r"^ChillRound.*\.zip$",
    "Warren2060/ChillBitmap": r"\.zip$",
    "scott0107000/BoutiqueBitmap9x9": r"\.zip$",
    "CyanoHao/Resource-Han-Rounded": r"^RHR-CN-.*\.7z$",
}
GOOGLE = {  # file -> directory in the google/fonts repository
    "NotoSansSC[wght].ttf": "ofl/notosanssc",
    "NotoSerifSC[wght].ttf": "ofl/notoserifsc",
    "ZCOOLKuaiLe-Regular.ttf": "ofl/zcoolkuaile",
    "ZCOOLQingKeHuangYou-Regular.ttf": "ofl/zcoolqingkehuangyou",
    "ZCOOLXiaoWei-Regular.ttf": "ofl/zcoolxiaowei",
    "MaShanZheng-Regular.ttf": "ofl/mashanzheng",
    "LongCang-Regular.ttf": "ofl/longcang",
    "ZhiMangXing-Regular.ttf": "ofl/zhimangxing",
    "LiuJianMaoCao-Regular.ttf": "ofl/liujianmaocao",
}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def save(d, name, data):
    d.mkdir(parents=True, exist_ok=True)
    if name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for m in z.namelist():
                if (re.search(r"\.(ttf|otf|ttc)$", m, re.I) or re.search(r"(OFL|LICENSE|license)", m)) and Path(m).name:
                    (d / Path(m).name).write_bytes(z.read(m))
    elif name.endswith(".7z"):
        (d / name).write_bytes(data)
        try:
            import py7zr
        except ImportError:
            print(f"   {name} saved; unpack it into {d} (py7zr is not installed)")
            return
        with py7zr.SevenZipFile(d / name) as z:
            z.extractall(d)
    else:
        (d / name).write_bytes(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="resources/fonts_download")
    a = ap.parse_args()
    dl = Path(a.out)
    cutoff = datetime.now(timezone.utc) - timedelta(days=MIN_AGE_DAYS)
    log = []
    for repo, pat in GITHUB.items():
        d = dl / repo.replace("/", "__")
        try:
            rels = json.loads(get(f"https://api.github.com/repos/{repo}/releases?per_page=20"))
            rel = next(r for r in rels if not r["prerelease"] and r["assets"]
                       and datetime.fromisoformat(r["published_at"].replace("Z", "+00:00")) < cutoff
                       and any(re.search(pat, x["name"]) for x in r["assets"]))
            assets = [x for x in rel["assets"] if re.search(pat, x["name"])]
            for x in assets:
                save(d, x["name"], get(x["browser_download_url"]))
            for lic in ("OFL.txt", "LICENSE", "LICENSE.txt", "LICENSE.md", "OFL-1.1.txt"):
                try:
                    (d / f"REPO_{lic}").write_bytes(get(f"https://raw.githubusercontent.com/{repo}/HEAD/{lic}"))
                    break
                except Exception:
                    pass
            log.append({"repo": repo, "tag": rel["tag_name"], "published": rel["published_at"],
                        "assets": [x["name"] for x in assets]})
            print("ok", repo, rel["tag_name"], [x["name"] for x in assets], flush=True)
        except StopIteration:
            print("no suitable release", repo, flush=True)
        except Exception as e:
            print("fail", repo, e, flush=True)
    for fn, path in GOOGLE.items():
        d = dl / ("google__" + fn.split("-")[0].split("[")[0])
        try:
            save(d, fn, get(f"https://raw.githubusercontent.com/google/fonts/main/{path}/{urllib.parse.quote(fn)}"))
            save(d, "OFL.txt", get(f"https://raw.githubusercontent.com/google/fonts/main/{path}/OFL.txt"))
            log.append({"repo": f"google/fonts/{path}", "assets": [fn]})
            print("ok", fn, flush=True)
        except Exception as e:
            print("fail", fn, e, flush=True)
    dl.mkdir(parents=True, exist_ok=True)
    (dl / "fetch_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
