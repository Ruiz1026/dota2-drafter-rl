import argparse
import json
import time

import requests

OPENDOTA_MATCHUPS = "https://api.opendota.com/api/heroes/{}/matchups"

REQUEST_TIMEOUT = 10
MAX_RETRIES = 3
RETRY_BACKOFF = 2


def safe_get(url, params=None, headers=None):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return requests.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
        except requests.RequestException as exc:
            print(f"[warn] request failed attempt {attempt}/{MAX_RETRIES} url={url} error={exc}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF * attempt)
            else:
                return None


def fetch_matchups(hero_id, limit=None):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    params = {}
    if limit:
        params["limit"] = limit
    resp = safe_get(OPENDOTA_MATCHUPS.format(hero_id), params=params, headers=headers)
    if resp is None:
        return None
    if resp.status_code != 200:
        print(f"[warn] matchups failed hero_id={hero_id} status={resp.status_code}")
        return None
    return resp.json()


def main():
    parser = argparse.ArgumentParser(description="Test OpenDota hero matchups API")
    parser.add_argument("hero_id", type=int, help="Hero ID to query")
    parser.add_argument("--limit", type=int, default=None, help="Limit results")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON")
    args = parser.parse_args()

    matchups = fetch_matchups(args.hero_id, args.limit)
    if matchups is None:
        print("No data returned.")
        return

    print(f"hero_id={args.hero_id} matchups={len(matchups)}")
    if args.pretty:
        print(json.dumps(matchups, ensure_ascii=False, indent=2))
    else:
        for item in matchups:
            hero_id = item.get("hero_id")
            games = item.get("games_played")
            wins = item.get("wins")
            winrate = (wins / games) if games else None
            print(f"vs {hero_id}: games={games} wins={wins} winrate={winrate:.3f}" if winrate is not None else f"vs {hero_id}: games={games} wins={wins}")


if __name__ == "__main__":
    main()
