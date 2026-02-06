import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

HERO_KEY_PATH = Path("hero_key.json")

CM_ORDER = [
    False, False, False, False, False, False, False,  # Bans
    True, True,                                        # Picks
    False, False, False,                               # Bans
    True, True, True, True, True, True,                # Picks
    False, False, False, False,                        # Bans
    True, True                                         # Picks
]


def build_team_order(team1: int) -> List[int]:
    team2 = 1 - team1
    return [
        # First ban phase (7.40)
        team1, team1, team2, team2, team1, team2, team2,
        # First pick phase
        team1, team2,
        # Second ban phase
        team1, team1, team2,
        # Second pick phase
        team2, team1, team1, team2, team2, team1,
        # Third ban phase (7.40)
        team1, team2, team1, team2,
        # Final pick phase
        team1, team2,
    ]


def load_hero_data(path: Path = HERO_KEY_PATH) -> Tuple[Dict[str, str], Set[int]]:
    hero_id_to_name = json.loads(path.read_text(encoding="utf-8"))
    hero_pool = set(map(int, hero_id_to_name.keys()))
    return hero_id_to_name, hero_pool


def hero_name(hero_id: int, hero_id_to_name: Dict[str, str]) -> str:
    return hero_id_to_name.get(str(hero_id), f"Hero {hero_id}")


@dataclass
class DraftState:
    team1: int = 0
    turn: int = 0
    picks: Dict[int, List[int]] = field(default_factory=lambda: {0: [], 1: []})
    bans: Set[int] = field(default_factory=set)
    history: List[dict] = field(default_factory=list)

    @property
    def team2(self) -> int:
        return 1 - self.team1

    def next_action_info(self) -> Tuple[Optional[bool], Optional[int]]:
        if self.turn >= len(CM_ORDER):
            return None, None
        team_order = build_team_order(self.team1)
        return CM_ORDER[self.turn], team_order[self.turn]

    def is_valid(self, hero_id: int, hero_pool: Set[int]) -> bool:
        if hero_id not in hero_pool:
            return False
        if hero_id in self.bans:
            return False
        if hero_id in self.picks[0] or hero_id in self.picks[1]:
            return False
        return True

    def apply_action(
        self,
        hero_id: int,
        hero_pool: Set[int],
        team: Optional[int] = None,
        is_pick: Optional[bool] = None,
    ) -> bool:
        if not self.is_valid(hero_id, hero_pool):
            return False
        if team is None or is_pick is None:
            is_pick, team = self.next_action_info()
        if team is None or is_pick is None:
            return False
        if is_pick:
            self.picks[team].append(hero_id)
        else:
            self.bans.add(hero_id)
        self.history.append(
            {"is_pick": is_pick, "hero_id": hero_id, "team": team, "order": self.turn}
        )
        self.turn += 1
        return True

    def available_heroes(self, hero_pool: Set[int]) -> List[int]:
        unavailable = set(self.bans) | set(self.picks[0]) | set(self.picks[1])
        return [h for h in hero_pool if h not in unavailable]

    def format_history(self, hero_id_to_name: Dict[str, str]) -> str:
        if not self.history:
            return ""
        lines = []
        for action in self.history:
            kind = "Pick" if action["is_pick"] else "Ban"
            team = "Radiant" if action["team"] == 0 else "Dire"
            hero = hero_name(action["hero_id"], hero_id_to_name)
            lines.append(f"{kind} - {team}: {hero} (ID: {action['hero_id']})")
        return "\n".join(lines)

    def build_prompt(self, hero_id_to_name: Dict[str, str]) -> Optional[str]:
        is_pick, team = self.next_action_info()
        if is_pick is None or team is None:
            return None
        draft_text = self.format_history(hero_id_to_name)
        team_name = "Radiant" if team == 0 else "Dire"
        action = "pick" if is_pick else "ban"
        instruction = (
            "Draft so far:\n"
            f"{draft_text}\n"
            f"What hero should {team_name} {action} next?\n"
            "Respond with only the hero ID number (e.g., 23)."
        )
        return f"### Instruction:\n{instruction}\n### Response:\n"

    def clone(self) -> "DraftState":
        return DraftState(
            team1=self.team1,
            turn=self.turn,
            picks={0: list(self.picks[0]), 1: list(self.picks[1])},
            bans=set(self.bans),
            history=list(self.history),
        )


def state_from_history(history: List[dict], team1: Optional[int] = None) -> DraftState:
    if team1 is None:
        team1 = history[0]["team"] if history else 0
    state = DraftState(team1=team1)
    for action in history:
        hero_id = action["hero_id"]
        is_pick = action["is_pick"]
        team = action["team"]
        state.picks[team].append(hero_id) if is_pick else state.bans.add(hero_id)
        state.history.append(action)
        state.turn += 1
    return state


def rollout_to_end(
    state: DraftState,
    hero_pool: Set[int],
    pick_policy,
    ban_policy=None,
) -> DraftState:
    current = state.clone()
    while True:
        is_pick, team = current.next_action_info()
        if is_pick is None:
            break
        available = current.available_heroes(hero_pool)
        if not available:
            break
        if is_pick:
            hero_id = pick_policy(current, available, team)
        else:
            if ban_policy:
                hero_id = ban_policy(current, available, team)
            else:
                hero_id = random.choice(available)
        current.apply_action(hero_id, hero_pool, team=team, is_pick=is_pick)
    return current
