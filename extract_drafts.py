import requests
import time
import logging
import sqlite3
import json
from urllib.parse import urlencode
import csv

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
DB_FILE = "matches.db"
JSONL_FILE = "drafts.jsonl"
MATCH_IDS_JSON = "match_ids.json"
TEAM_IDS_CACHE = "team_ids.json"
OPENDOTA_PUBLIC_MATCHES = "https://api.opendota.com/api/publicMatches"
OPENDOTA_TEAMS = "https://api.opendota.com/api/teams"
OPENDOTA_TEAM_MATCHES = "https://api.opendota.com/api/teams/{}/matches"

TARGET_TEAMS = [
    "GamerLegion",
    "Amaru Gaming",
    "HEROIC",
    "AVULUS",
    "MOUZ",
    "Natus Vincere",
    "Team Liquid",
    "Tundra Esports",
    "Virtus.pro",
    "Zero Tenacity",
    "1w Team",
    "Aurora Gaming",
    "BetBoom Team",
    "L1GA TEAM",
    "PARIVISION",
    "Team Spirit",
    "Team Yandex",
    "Vici Gaming",
    "Xtreme Gaming",
    "Yakult Brothers",
    "Execration",
    "OG",
    "Team Lynx",
    "Navi Junior",
    "REKONIX",
    "Team Nemesis",
    "Nigma Galaxy",
    "Team Falcons"
]

MIN_PATCH = 59
MIN_MATCH_ID = 8606592816
TEAM_MATCH_LIMIT = 200

REQUEST_TIMEOUT = 10
MAX_RETRIES = 3
RETRY_BACKOFF = 2


def safe_get(url, params=None, headers=None):
    """GET with timeout/retry to avoid hanging."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return requests.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
        except requests.RequestException as exc:
            logger.warning(f"Request failed (attempt {attempt}/{MAX_RETRIES}) url={url} error={exc}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF * attempt)
            else:
                return None




def read_league_ids(file_path):
    """Reads league IDs from a CSV file and returns a list of league IDs."""
    league_ids = []
    with open(file_path, mode="r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            league_ids.append(row["id"])  # Assuming the field name is "id"
    return league_ids


# 1. Database Initialization
def init_db():
    """Initialize SQLite database and create the drafts table."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS drafts (
        match_id INTEGER PRIMARY KEY,
        radiant_win BOOLEAN,
        draft_sequence TEXT
    )
    """)
    conn.commit()
    conn.close()
    logger.info("Database initialized.")
    
def is_match_in_db(conn, match_id):
    """Check if a match ID already exists in the database."""
    cursor = conn.cursor()
    cursor.execute("SELECT 1 FROM drafts WHERE match_id = ?", (match_id,))
    return cursor.fetchone() is not None


# 2. Save draft data to SQLite
def save_draft_to_db(conn, match_id, radiant_win=None, draft_sequence=None):
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT OR IGNORE INTO drafts (match_id, radiant_win, draft_sequence)
            VALUES (?, ?, ?)
        """, (match_id, radiant_win, json.dumps(draft_sequence) if draft_sequence else None))
        conn.commit()
        logger.info(f"Saved match {match_id} to SQLite DB.")
    except sqlite3.Error as e:
        logger.error(f"Error saving match {match_id} to DB: {e}")


# 3. Save draft data to JSONL
def save_to_jsonl(data, path):
    """Save the processed draft data to a JSONL file."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(data) + "\n")
    logger.info(f"Saved match {data['match_id']} to {path}")

# 4. Process draft and save to both JSONL and SQLite
def process_draft(match, jsonl_path, db_conn):
    """Process draft data from the match and save it to JSONL and SQLite."""
    match_id = match.get("match_id")

    if match.get("game_mode") != 2:
        logger.info(f"Skipping match {match_id} — not Captains Mode.")
        save_draft_to_db(db_conn, match_id)  # Save only match_id
        return

    radiant_win = match.get("radiant_win")
    picks_bans = match.get("picks_bans")

    if not picks_bans:
        logger.warning(f"No pick/ban data for match {match_id}.")
        save_draft_to_db(db_conn, match_id)  # Save only match_id
        return

    # Build draft sequence
    draft_sequence = sorted([
        {
            "is_pick": pb["is_pick"],
            "hero_id": pb["hero_id"],
            "team": pb["team"],
            "order": pb["order"]
        } for pb in picks_bans
    ], key=lambda x: x["order"])

    # Prepare and save data
    data = {
        "match_id": match_id,
        "radiant_win": radiant_win,
        "draft_sequence": draft_sequence
    }

    save_to_jsonl(data, jsonl_path)
    save_draft_to_db(db_conn, match_id, radiant_win, draft_sequence)



def fetch_matches_from_league(league_id):
    """Fetch match IDs for a specific league ID from OpenDota API."""
    url = f"https://api.opendota.com/api/leagues/{league_id}/matches"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    response = requests.get(url, headers=headers)

    if response.status_code == 429:
        logger.warning(f"Rate limit reached for league {league_id}, sleeping...")
        time.sleep(60)
        return None

    if response.status_code != 200:
        logger.warning(f"Failed to fetch matches for league {league_id}: {response.status_code}")
        return None

    matches = response.json()
    match_ids = [match["match_id"] for match in matches]
    logger.info(f"Fetched {len(match_ids)} matches for league {league_id}")
    return match_ids

def fetch_team_id(team_name):
    """Search OpenDota teams by name and return the best matching ID."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    response = safe_get(OPENDOTA_TEAMS, params={"search": team_name}, headers=headers)
    if response is None:
        logger.warning(f"Failed to search team {team_name}: request error")
        return None

    if response.status_code == 429:
        logger.warning(f"Rate limit reached while searching team {team_name}, sleeping...")
        time.sleep(60)
        return None

    if response.status_code != 200:
        logger.warning(f"Failed to search team {team_name}: {response.status_code}")
        return None

    teams = response.json()
    if not teams:
        return None

    for team in teams:
        if team.get("name", "").strip().lower() == team_name.strip().lower():
            return team.get("team_id")

    return teams[0].get("team_id")


def load_team_id_cache(path=TEAM_IDS_CACHE):
    """Load cached team IDs from disk."""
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
        logger.warning(f"Failed to read team ID cache {path}: {exc}")
        return {}
    return {}


def save_team_id_cache(team_ids, path=TEAM_IDS_CACHE):
    """Save cached team IDs to disk."""
    payload = {"team_ids": team_ids, "total": len(team_ids)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved team ID cache to {path} (total={len(team_ids)})")


def fetch_team_matches(team_id, limit=TEAM_MATCH_LIMIT):
    """Fetch recent matches for a team from OpenDota."""
    url = OPENDOTA_TEAM_MATCHES.format(team_id)
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    response = safe_get(url, params={"limit": limit}, headers=headers)
    if response is None:
        logger.warning(f"Failed to fetch matches for team {team_id}: request error")
        return None

    if response.status_code == 429:
        logger.warning(f"Rate limit reached for team {team_id}, sleeping...")
        time.sleep(60)
        return None

    if response.status_code != 200:
        logger.warning(f"Failed to fetch matches for team {team_id}: {response.status_code}")
        return None

    return response.json()


def collect_matches_from_teams(db_conn, team_names, per_team_limit=TEAM_MATCH_LIMIT):
    """Collect recent matches from target teams (filter by match_id only)."""
    team_ids = load_team_id_cache()
    missing = []

    logger.info("Step 1: Resolving team IDs from OpenDota...")
    for name in team_names:
        if name in team_ids and team_ids[name]:
            logger.info(f"Team cached: {name} -> {team_ids[name]}")
            continue
        team_id = fetch_team_id(name)
        if team_id is None:
            logger.warning(f"Team not found: {name}")
            missing.append(name)
            continue
        team_ids[name] = team_id
        logger.info(f"Team resolved: {name} -> {team_id}")
        time.sleep(0.2)

    save_team_id_cache(team_ids)

    logger.info(f"Resolved {len(team_ids)} teams, missing {len(missing)}.")
    if missing:
        logger.info(f"Missing teams: {', '.join(missing)}")

    logger.info("Step 2: Fetching recent matches per team and filtering by version...")
    all_match_ids = set()
    for name, team_id in team_ids.items():
        matches = fetch_team_matches(team_id, limit=per_team_limit)
        if not matches:
            logger.warning(f"No matches returned for team {name} ({team_id})")
            continue

        total = len(matches)
        filtered_ids = {
            m.get("match_id")
            for m in matches
            if m.get("match_id") and m.get("match_id") >= MIN_MATCH_ID
        }

        before = len(all_match_ids)
        all_match_ids.update(filtered_ids)
        added = len(all_match_ids) - before

        logger.info(
            f"{name} ({team_id}): fetched={total} id>= {MIN_MATCH_ID}={len(filtered_ids)} added_new={added}"
        )
        time.sleep(0.2)

    logger.info(f"Step 3: Total unique matches after de-duplication: {len(all_match_ids)}")

    new_matches = [m for m in all_match_ids if not is_match_in_db(db_conn, m)]
    logger.info(f"Matches not in DB (to process): {len(new_matches)}")

    return new_matches


def save_match_ids_json(path, match_ids):
    """Save match IDs to a JSON file for quick inspection."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"match_ids": sorted(match_ids, reverse=True), "total": len(match_ids)}, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved {len(match_ids)} match IDs to {path}")


def load_jsonl_match_ids(path):
    """Load existing match IDs from a JSONL file to avoid duplicate API calls."""
    match_ids = set()
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                match_id = data.get("match_id")
                if match_id is not None:
                    match_ids.add(match_id)
    except FileNotFoundError:
        return match_ids
    except Exception as exc:
        logger.warning(f"Failed to read {path}: {exc}")
    return match_ids

def fetch_public_matches(less_than_match_id=None):
    """Fetch a page of recent public matches from OpenDota."""
    params = {}
    if less_than_match_id:
        params["less_than_match_id"] = less_than_match_id
    url = OPENDOTA_PUBLIC_MATCHES
    if params:
        url = f"{url}?{urlencode(params)}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    response = safe_get(url, headers=headers)
    if response is None:
        logger.warning("Failed to fetch public matches: request error")
        return None

    if response.status_code == 429:
        logger.warning("Rate limit reached for publicMatches, sleeping...")
        time.sleep(60)
        return None

    if response.status_code != 200:
        logger.warning(f"Failed to fetch public matches: {response.status_code}")
        return None

    return response.json()

def fetch_recent_match_ids(db_conn, target_count=200):
    """Fetch recent match IDs from OpenDota public matches, skipping existing DB entries."""
    match_ids = []
    less_than = None

    while len(match_ids) < target_count:
        matches = fetch_public_matches(less_than_match_id=less_than)
        if not matches:
            break

        for match in matches:
            match_id = match.get("match_id")
            if not match_id:
                continue
            if is_match_in_db(db_conn, match_id):
                continue
            match_ids.append(match_id)
            if len(match_ids) >= target_count:
                break

        # Use the last match_id as a cursor to go further back in time
        last_match_id = matches[-1].get("match_id")
        if not last_match_id:
            break
        less_than = last_match_id

        time.sleep(1)

    return match_ids


# 6. Fetch match details from OpenDota API
def fetch_match_details(match_id):
    """Fetch match details from the OpenDota API."""
    url = f"https://api.opendota.com/api/matches/{match_id}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    response = safe_get(url, headers=headers)
    if response is None:
        logger.warning(f"Failed to fetch match {match_id}: request error")
        return None

    if response.status_code == 429:
        logger.warning(f"Rate limit reached for match {match_id}, sleeping...")
        time.sleep(60)
        return None

    if response.status_code != 200:
        logger.warning(f"Failed to fetch match {match_id}: {response.status_code}")
        return None

    return response.json()

# 7. Main function to run the whole process
def main():
    # Initialize database
    init_db()
    db_conn = sqlite3.connect(DB_FILE)

    logger.info("Collecting matches from target teams (OpenDota only, no Dotabuff).")
    match_ids = collect_matches_from_teams(db_conn, TARGET_TEAMS)
    processed_match_ids = []
    jsonl_match_ids = load_jsonl_match_ids(JSONL_FILE)
    logger.info(f"Loaded {len(jsonl_match_ids)} match IDs from {JSONL_FILE}.")

    for match_id in match_ids:
        if match_id in jsonl_match_ids:
            logger.info(f"Skipping match {match_id}, already in JSONL.")
            continue
        if is_match_in_db(db_conn, match_id):
            logger.info(f"Skipping match {match_id}, already in DB.")
            continue

        logger.info(f"Processing match {match_id}")
        match_data = fetch_match_details(match_id)

        if not match_data:
            logger.warning(f"Skipping match {match_id} — no match details.")
            continue

        patch = match_data.get("patch") or 0
        game_mode = match_data.get("game_mode")
        if patch != MIN_PATCH:
            logger.info(f"Skipping match {match_id} — patch {patch} != {MIN_PATCH}.")
            continue
        if game_mode != 2:
            logger.info(f"Skipping match {match_id} — not Captains Mode (game_mode={game_mode}).")
            continue

        processed_match_ids.append(match_id)
        process_draft(match_data, JSONL_FILE, db_conn)

    save_match_ids_json(MATCH_IDS_JSON, processed_match_ids)
    db_conn.close()
    logger.info("Finished processing all matches.")

if __name__ == "__main__":
    main()
