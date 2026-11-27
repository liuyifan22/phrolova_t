"""Download public store-page screenshots of popular, non-adult games to use as backgrounds.

Steam: store search -> appdetails (screenshots). Games with required_age >= 17 or a sexual-content descriptor
(ids 1, 3, 4) are skipped. App Store: iTunes search API, for games not on Steam; ratings 17+ and 18+ are skipped.
At most 25 screenshots per game. Output: <out>/<source>_<slug>/NN.jpg and <out>/manifest.json; index the directory
with index_backgrounds.py before rendering. The screenshots are not redistributed.

  python data/synth/fetch_game_backgrounds.py --out resources/backgrounds/games
"""
import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (research data collection)"}

STEAM = [
    "Black Myth: Wukong", "Stardew Valley", "Hollow Knight", "Terraria", "Hades", "Celeste",
    "Ori and the Will of the Wisps", "Wuthering Waves", "NARAKA: BLADEPOINT", "Dota 2",
    "OCTOPATH TRAVELER II", "DAVE THE DIVER", "Slime Rancher 2", "Overcooked! 2",
    "Don't Starve Together", "Palworld", "Monster Hunter Rise", "Cult of the Lamb", "Sea of Stars",
    "Spiritfarer", "TUNIC", "Moonlighter", "Sword and Fairy: Together Forever", "The Scroll Of Taiwu",
    "Gujian 3", "Tale of Immortal", "Ni no Kuni Wrath of the White Witch Remastered",
    "DRAGON QUEST XI S: Echoes of an Elusive Age - Definitive Edition", "Genshin Impact", "Honkai: Star Rail",
    "Honkai Impact 3rd", "Tower of Fantasy", "Reverse: 1999", "Punishing: Gray Raven", "Snowbreak: Containment Zone",
    "Where Winds Meet", "Marvel Rivals", "Eternal Return", "Myth of Empires", "Sands of Salzaar",
    "Xuan-Yuan Sword VII",
    "Chinese Paladin: Sword and Fairy 7", "Dyson Sphere Program", "Dynasty Warriors: Origins",
    "ROMANCE OF THE THREE KINGDOMS XIV", "Total War: THREE KINGDOMS", "Undertale", "Cuphead", "Dead Cells",
    "Slay the Spire", "Balatro", "Vampire Survivors", "Hades II", "Hollow Knight: Silksong", "Ori and the Blind Forest",
    "Final Fantasy XIV Online", "DRAGON QUEST BUILDERS 2", "Monster Hunter Wilds", "Monster Hunter: World",
    "Civilization VI", "Age of Empires II: Definitive Edition", "Rune Factory 4 Special", "Atelier Ryza 3",
    "Tales of Arise", "Ys X: Nordics", "The Legend of Heroes: Trails through Daybreak", "Granblue Fantasy: Relink",
    "Yu-Gi-Oh! Master Duel", "Frostpunk", "Oxygen Not Included", "Factorio", "Satisfactory", "Cities: Skylines",
    "Two Point Hospital", "Planet Coaster", "Animal Well", "Unpacking", "A Short Hike", "Night in the Woods",
    "Chants of Sennaar", "Outer Wilds", "Portal 2", "It Takes Two", "Rocket League", "Fall Guys", "Among Us",
    "Palia", "Coral Island", "Fields of Mistria", "My Time at Portia", "My Time at Sandrock",
    "Disney Dreamlight Valley",
    "Hogwarts Legacy", "LEGO Star Wars: The Skywalker Saga", "Kingdom Two Crowns", "Terraria", "Starbound",
    "Little Witch in the Woods", "Potion Craft: Alchemist Simulator", "Wobbly Life", "Ooblets", "Cozy Grove",
    "Moonstone Island", "Lost Ark", "Genshin Impact", "Sky: Children of the Light", "Eggy Party",
    "Infinity Nikki", "Persona 5 Royal", "Metaphor: ReFantazio", "Sea of Thieves", "Minecraft Legends",
    "Pikmin", "Overwatch 2", "Teamfight Tactics", "Dota Underlords", "Legend of Mortal", "Wandering Sword",
    "Immortal Life", "Bright Memory: Infinite", "The Legend of Sword and Fairy", "Fantasy Westward Journey",
    "Super Auto Pets", "Bloons TD 6", "Plants vs. Zombies GOTY Edition", "Kingdom Rush", "Into the Breach",
    "FTL: Faster Than Light", "Darkest Dungeon", "Octopath Traveler", "Triangle Strategy", "Live A Live",
]
APPSTORE = ["Genshin Impact", "Honkai: Star Rail", "Zenless Zone Zero", "Arknights", "Pokemon UNITE",
            "Honor of Kings", "Identity V", "Onmyoji",
            "Wuthering Waves", "Infinity Nikki", "Honkai Impact 3rd", "Tower of Fantasy", "Punishing: Gray Raven",
            "Reverse: 1999", "Sky: Children of the Light", "Clash of Clans", "Clash Royale", "Brawl Stars",
            "Pokemon GO", "Pokemon TCG Pocket", "Candy Crush Saga", "Royal Match", "Eggy Party", "Sausage Man",
            "Cookie Run: Kingdom", "AFK Journey", "Rise of Kingdoms", "Whiteout Survival", "Summoners War",
            "Epic Seven", "Mobile Legends: Bang Bang", "League of Legends: Wild Rift", "Arena of Valor",
            "Subway Surfers", "Plants vs. Zombies 2", "Monument Valley 2", "Alto's Odyssey", "Shining Nikki",
            "Ni no Kuni: Cross Worlds", "Ragnarok Origin", "Dragon Quest Tact", "Fate/Grand Order",
            "Arknights: Endfield",
            "Stumble Guys", "Hay Day", "Township", "Gardenscapes", "Marvel Snap"]
SEXUAL = {1, 3, 4}  # Steam content descriptors: 1 some nudity or sexual content, 3 adult-only sexual content,
#                    4 frequent nudity or sexual content
MAX_AGE = 17             # skip Steam games with required_age >= 17 and App Store ratings 17+ / 18+
MAX_SHOTS = 25


def get(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40]


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def save_shots(urls, d, meta):
    d.mkdir(parents=True, exist_ok=True)
    n = 0
    for i, u in enumerate(urls[:MAX_SHOTS]):
        p = d / f"{i:02d}.jpg"
        if not p.exists():
            try:
                p.write_bytes(get(u))
            except Exception as e:
                print("   fail", u, e)
                continue
        n += 1
    meta["n_saved"] = n
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="resources/backgrounds/games")
    a = ap.parse_args()
    out = Path(a.out)
    manifest, seen = [], set()
    for name in dict.fromkeys(STEAM):
        try:
            q = urllib.parse.quote(name)
            res = json.loads(get(f"https://store.steampowered.com/api/storesearch/?term={q}&cc=us&l=english"))
            items = res.get("items", [])
            hit = next((it for it in items if norm(it["name"]) == norm(name)), None) or \
                next((it for it in items if norm(name) in norm(it["name"])), None)
            if not hit:
                print("steam: not found", name)
                continue
            appid = hit["id"]
            if appid in seen:
                continue
            seen.add(appid)
            det = json.loads(get(f"https://store.steampowered.com/api/appdetails?appids={appid}&cc=us&l=english"))
            data = det[str(appid)].get("data", {})
            age = int(data.get("required_age") or 0)
            desc = set(data.get("content_descriptors", {}).get("ids") or [])
            if age >= MAX_AGE or desc & SEXUAL:
                print(f"steam: skip {data.get('name')} (age {age}, descriptors {sorted(desc)})")
                continue
            shots = [s["path_full"] for s in data.get("screenshots", [])]
            meta = {"source": "steam", "query": name, "name": data.get("name"), "appid": appid,
                    "required_age": age, "content_descriptors": sorted(desc),
                    "dir": f"steam_{slug(data.get('name', name))}"}
            n = save_shots(shots, out / meta["dir"], meta)
            print(f"steam: {data.get('name')} -> {n} shots")
            manifest.append(meta)
            time.sleep(1.0)
        except Exception as e:
            print("steam error", name, e)
    for name in dict.fromkeys(APPSTORE):
        try:
            q = urllib.parse.quote(name)
            res = json.loads(get(f"https://itunes.apple.com/search?term={q}&entity=software&country=us&limit=5"))
            items = [r for r in res.get("results", []) if "Games" in r.get("genres", [])]
            hit = next((r for r in items if norm(name) in norm(r["trackName"])), None)
            if not hit:
                print("appstore: not found", name)
                continue
            if hit["trackId"] in seen:
                continue
            seen.add(hit["trackId"])
            rating = hit.get("contentAdvisoryRating", "")
            if rating in ("17+", "18+"):
                print(f"appstore: skip {hit['trackName']} ({rating})")
                continue
            shots = hit.get("screenshotUrls", []) + hit.get("ipadScreenshotUrls", [])
            meta = {"source": "appstore", "query": name, "name": hit["trackName"], "trackId": hit["trackId"],
                    "rating": rating, "dir": f"appstore_{slug(hit['trackName'])}"}
            n = save_shots(shots, out / meta["dir"], meta)
            print(f"appstore: {hit['trackName']} ({rating}) -> {n} shots")
            manifest.append(meta)
            time.sleep(1.0)
        except Exception as e:
            print("appstore error", name, e)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print("total", sum(m["n_saved"] for m in manifest), "images from", len(manifest), "games")


if __name__ == "__main__":
    main()
