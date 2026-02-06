import argparse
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


def main():
    parser = argparse.ArgumentParser(description="Get team IDs from match ID(s)")
    parser.add_argument("match_ids", nargs="+", help="Match IDs to query")
    parser.add_argument("--sleep", type=float, default=0.3, help="Sleep between requests")
    args = parser.parse_args()

    for match_id in args.match_ids:
        details = fetch_match_details(match_id)
        if not details:
            print(f"[skip] match not found: {match_id}")
            continue

        radiant_team_id = details.get("radiant_team_id")
        dire_team_id = details.get("dire_team_id")
        game_mode = details.get("game_mode")
        patch = details.get("patch")

        print(
            f"{match_id}: radiant_team_id={radiant_team_id} "
            f"dire_team_id={dire_team_id} game_mode={game_mode} patch={patch}"
        )
        time.sleep(args.sleep)


if __name__ == "__main__":
    main()
