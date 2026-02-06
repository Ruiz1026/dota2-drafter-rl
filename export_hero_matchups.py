import json
import time
from pathlib import Path

import requests

HERO_KEY_PATH = Path("hero_key.json")
OUTPUT_PATH = Path("hero_matchups.json")
OPENDOTA_MATCHUPS = "https://api.opendota.com/api/heroes/{}/matchups"

REQUEST_TIMEOUT = 10
MAX_RETRIES = 3
RETRY_BACKOFF = 2
SLEEP_BETWEEN = 0.2


def safe_get(url):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return requests.get(url, timeout=REQUEST_TIMEOUT)
        except requests.RequestException as exc:
            print(f"[warn] request failed attempt {attempt}/{MAX_RETRIES} url={url} error={exc}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF * attempt)
            else:
                return None


def fetch_matchups(hero_id):
    url = OPENDOTA_MATCHUPS.format(hero_id)
    resp = safe_get(url)
    if resp is None:
        return None
    if resp.status_code != 200:
        print(f"[warn] matchups failed hero_id={hero_id} status={resp.status_code}")
        return None
    return resp.json()


def main():
    if not HERO_KEY_PATH.exists():
        raise SystemExit(f"Missing {HERO_KEY_PATH}")

    hero_id_to_name = json.loads(HERO_KEY_PATH.read_text(encoding="utf-8"))
    hero_ids = sorted(int(hid) for hid in hero_id_to_name.keys())

    output = {
        "heroes": {},
        "total_heroes": len(hero_ids),
    }

    for idx, hero_id in enumerate(hero_ids, 1):
        name = hero_id_to_name.get(str(hero_id), f"Hero {hero_id}")
        matchups = fetch_matchups(hero_id)
        if matchups is None:
            output["heroes"][str(hero_id)] = {"name": name, "matchups": None}
            continue

        entries = []
        for item in matchups:
            games = item.get("games_played") or 0
            wins = item.get("wins") or 0
            winrate = (wins / games) if games else None
            entries.append(
                {
                    "opponent_id": item.get("hero_id"),
                    "games": games,
                    "wins": wins,
                    "winrate": winrate,
                }
            )

        output["heroes"][str(hero_id)] = {
            "name": name,
            "matchups": entries,
        }

        print(f"[{idx}/{len(hero_ids)}] {hero_id} {name} matchups={len(entries)}")
        time.sleep(SLEEP_BETWEEN)

    OUTPUT_PATH.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
