import argparse
import json
import time

import requests

OPENDOTA_MATCH = "https://api.opendota.com/api/matches/{}"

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


def fetch_match_details(match_id):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    resp = safe_get(OPENDOTA_MATCH.format(match_id), headers=headers)
    if resp is None:
        return None
    if resp.status_code != 200:
        print(f"[warn] match details failed match_id={match_id} status={resp.status_code}")
        return None
    return resp.json()


def format_pick_ban(entry):
    team = "Radiant" if entry.get("team") == 0 else "Dire"
    action = "Pick" if entry.get("is_pick") else "Ban"
    hero_id = entry.get("hero_id")
    order = entry.get("order")
    return f"{order:>2}. {action} - {team}: hero_id={hero_id}"


def main():
    parser = argparse.ArgumentParser(description="Test: fetch BP sequence and patch by match ID")
    parser.add_argument("match_ids", nargs="+", help="Match IDs to query")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print raw JSON")
    args = parser.parse_args()

    for match_id in args.match_ids:
        details = fetch_match_details(match_id)
        if not details:
            print(f"[skip] match not found: {match_id}")
            continue

        patch = details.get("patch")
        picks_bans = details.get("picks_bans") or []

        print(f"\nMatch {match_id}: patch={patch} picks_bans={len(picks_bans)}")
        if picks_bans:
            for entry in sorted(picks_bans, key=lambda x: x.get("order", 0)):
                print(format_pick_ban(entry))
        else:
            print("No BP data available.")

        if args.pretty:
            print("\nRaw JSON:")
            print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
