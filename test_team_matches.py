import argparse
import json
import time

import requests

OPENDOTA_TEAMS = "https://api.opendota.com/api/teams"
OPENDOTA_TEAM_MATCHES = "https://api.opendota.com/api/teams/{}/matches"
OPENDOTA_MATCH = "https://api.opendota.com/api/matches/{}"
TEAM_IDS_CACHE = "team_ids.json"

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


def load_team_id_cache(path=TEAM_IDS_CACHE):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "team_ids" in data and isinstance(data["team_ids"], dict):
            return data["team_ids"]
        if isinstance(data, dict):
            return data
    except FileNotFoundError:
        return {}
    except Exception as exc:
        print(f"[warn] failed to read team ID cache {path}: {exc}")
        return {}
    return {}


def save_team_id_cache(team_ids, path=TEAM_IDS_CACHE):
    payload = {"team_ids": team_ids, "total": len(team_ids)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def fetch_team_id(team_name):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    resp = safe_get(OPENDOTA_TEAMS, params={"search": team_name}, headers=headers)
    if resp is None:
        return None
    if resp.status_code != 200:
        print(f"[warn] team search failed name={team_name} status={resp.status_code}")
        return None
    teams = resp.json()
    if not teams:
        return None
    for team in teams:
        if team.get("name", "").strip().lower() == team_name.strip().lower():
            return team.get("team_id")
    return teams[0].get("team_id")


def fetch_team_matches(team_id, limit):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    resp = safe_get(OPENDOTA_TEAM_MATCHES.format(team_id), params={"limit": limit}, headers=headers)
    if resp is None:
        return []
    if resp.status_code != 200:
        print(f"[warn] team matches failed team_id={team_id} status={resp.status_code}")
        return []
    return resp.json()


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
    parser = argparse.ArgumentParser(description="Test: fetch match IDs and details by team name")
    parser.add_argument("teams", nargs="+", help="Team names to query")
    parser.add_argument("--limit", type=int, default=5, help="How many recent matches per team")
    parser.add_argument("--sleep", type=float, default=0.3, help="Sleep between requests")
    args = parser.parse_args()

    cache = load_team_id_cache()
    updated = False

    for team_name in args.teams:
        team_id = cache.get(team_name)
        if not team_id:
            team_id = fetch_team_id(team_name)
            if team_id:
                cache[team_name] = team_id
                updated = True

        if not team_id:
            print(f"[skip] team not found: {team_name}")
            continue

        print(f"\nTeam: {team_name} (team_id={team_id})")
        matches = fetch_team_matches(team_id, args.limit)
        print(f"Found {len(matches)} matches")

        for match in matches:
            match_id = match.get("match_id")
            print(f"- match_id={match_id} patch={match.get('patch')}")
            details = fetch_match_details(match_id)
            if details:
                print(
                    f"  details: game_mode={details.get('game_mode')} "
                    f"radiant_win={details.get('radiant_win')} "
                    f"duration={details.get('duration')}"
                )
            time.sleep(args.sleep)

    if updated:
        save_team_id_cache(cache)


if __name__ == "__main__":
    main()
