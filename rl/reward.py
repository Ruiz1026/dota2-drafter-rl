import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import requests

MATCHUPS_API = "https://api.opendota.com/api/heroes/{}/matchups"

REQUEST_TIMEOUT = 10
MAX_RETRIES = 3
RETRY_BACKOFF = 2
API_SLEEP = 0.2


class MatchupCache:
    def __init__(self, cache_path: Optional[Path] = None, fallback_api: bool = True):
        self.cache_path = cache_path
        self.fallback_api = fallback_api
        self.matchups: Dict[int, List[dict]] = {}
        self.matchup_map: Dict[int, Dict[int, float]] = {}
        self.hero_index: Dict[int, int] = {}
        self.matchup_matrix: Optional[List[List[Optional[float]]]] = None
        if cache_path:
            self._load_cache(cache_path)

    def _index_matchups(self, hero_id: int, matchups: List[dict]) -> None:
        indexed: Dict[int, float] = {}
        for item in matchups:
            opponent_id = item.get("hero_id")
            if opponent_id is None:
                continue
            games = item.get("games_played") or 0
            wins = item.get("wins") or 0
            if not games:
                continue
            indexed[opponent_id] = wins / games
        self.matchup_map[hero_id] = indexed
        if self.matchup_matrix is not None and hero_id in self.hero_index:
            row = self.matchup_matrix[self.hero_index[hero_id]]
            for opponent_id, rate in indexed.items():
                idx = self.hero_index.get(opponent_id)
                if idx is not None:
                    row[idx] = rate

    def _load_cache(self, path: Path) -> None:
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        heroes = data.get("heroes", {})
        for hero_id_str, entry in heroes.items():
            matchups = entry.get("matchups")
            if matchups is not None:
                self.matchups[int(hero_id_str)] = matchups
                self._index_matchups(int(hero_id_str), matchups)

    def _fetch_matchups(self, hero_id: int) -> Optional[List[dict]]:
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = requests.get(
                    MATCHUPS_API.format(hero_id), timeout=REQUEST_TIMEOUT
                )
            except requests.RequestException:
                resp = None
            if resp is None:
                time.sleep(RETRY_BACKOFF * attempt)
                continue
            if resp.status_code != 200:
                return None
            time.sleep(API_SLEEP)
            return resp.json()
        return None

    def get_matchups(self, hero_id: int) -> Optional[List[dict]]:
        if hero_id in self.matchups:
            return self.matchups[hero_id]
        if not self.fallback_api:
            return None
        matchups = self._fetch_matchups(hero_id)
        if matchups is not None:
            self.matchups[hero_id] = matchups
            self._index_matchups(hero_id, matchups)
        return matchups

    def hero_vs(self, hero_id: int, opponent_id: int) -> Optional[float]:
        if self.matchup_matrix is not None:
            row_idx = self.hero_index.get(hero_id)
            col_idx = self.hero_index.get(opponent_id)
            if row_idx is not None and col_idx is not None:
                return self.matchup_matrix[row_idx][col_idx]
        matchup_map = self.matchup_map.get(hero_id)
        if matchup_map is not None:
            return matchup_map.get(opponent_id)
        matchups = self.get_matchups(hero_id)
        if not matchups:
            return None
        self._index_matchups(hero_id, matchups)
        return self.matchup_map.get(hero_id, {}).get(opponent_id)

    def build_matrix(self, hero_pool: Set[int]) -> None:
        hero_ids = sorted(hero_pool)
        self.hero_index = {hero_id: idx for idx, hero_id in enumerate(hero_ids)}
        size = len(hero_ids)
        self.matchup_matrix = [[None] * size for _ in range(size)]
        for hero_id in hero_ids:
            if hero_id in self.matchup_map:
                row = self.matchup_matrix[self.hero_index[hero_id]]
                for opponent_id, rate in self.matchup_map[hero_id].items():
                    idx = self.hero_index.get(opponent_id)
                    if idx is not None:
                        row[idx] = rate
                continue
            matchups = self.get_matchups(hero_id)
            if matchups:
                self._index_matchups(hero_id, matchups)


def team_winrate(
    cache: MatchupCache, radiant_picks: List[int], dire_picks: List[int]
) -> Optional[float]:
    if not radiant_picks or not dire_picks:
        return None
    rates: List[float] = []
    for r in radiant_picks:
        for d in dire_picks:
            rate = cache.hero_vs(r, d)
            if rate is not None:
                rates.append(rate)
    if not rates:
        return None
    return sum(rates) / len(rates)


def local_pick_reward(
    cache: MatchupCache,
    hero_id: int,
    team: int,
    radiant_picks: List[int],
    dire_picks: List[int],
) -> Optional[float]:
    opponents = dire_picks if team == 0 else radiant_picks
    if not opponents:
        return None
    rates: List[float] = []
    for opp in opponents:
        rate = cache.hero_vs(hero_id, opp)
        if rate is not None:
            rates.append(rate)
    if not rates:
        return None
    return sum(rates) / len(rates)


def select_best_pick(
    cache: MatchupCache,
    team: int,
    available: List[int],
    radiant_picks: List[int],
    dire_picks: List[int],
) -> int:
    opponents = dire_picks if team == 0 else radiant_picks
    if not opponents:
        return min(available)
    best_id = available[0]
    best_score = -1.0
    for hero_id in available:
        rates = []
        for opp in opponents:
            rate = cache.hero_vs(hero_id, opp)
            if rate is not None:
                rates.append(rate)
        if not rates:
            continue
        score = sum(rates) / len(rates)
        if score > best_score:
            best_score = score
            best_id = hero_id
    return best_id


def rollout_fill_picks(
    cache: MatchupCache,
    hero_pool: Set[int],
    radiant_picks: List[int],
    dire_picks: List[int],
    banned: Set[int],
    start_team: int,
) -> Tuple[List[int], List[int]]:
    available = [h for h in hero_pool if h not in banned and h not in radiant_picks and h not in dire_picks]
    team = start_team
    while len(radiant_picks) < 5 or len(dire_picks) < 5:
        if team == 0 and len(radiant_picks) >= 5:
            team = 1
            continue
        if team == 1 and len(dire_picks) >= 5:
            team = 0
            continue
        if not available:
            break
        pick = select_best_pick(cache, team, available, radiant_picks, dire_picks)
        available.remove(pick)
        if team == 0:
            radiant_picks.append(pick)
        else:
            dire_picks.append(pick)
        team = 1 - team
    return radiant_picks, dire_picks
