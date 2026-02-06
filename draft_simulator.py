import json
from pathlib import Path
import time
import re
import requests
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from peft import PeftModel
import torch

# === Load hero ID to name mapping ===
with open("hero_key.json", "r") as f:
    hero_id_to_name = json.load(f)
hero_name_to_id = {v.lower(): int(k) for k, v in hero_id_to_name.items()}
HERO_POOL = set(map(int, hero_id_to_name.keys()))
MATCHUPS_API = "https://api.opendota.com/api/heroes/{}/matchups"
MATCHUPS_CACHE = {}
MATCHUPS_CACHE_FILE = Path("hero_matchups.json")

def hero_name(hero_id):
    return hero_id_to_name.get(str(hero_id), f"Hero {hero_id}")

# === Load model and tokenizer ===
base_model_path = "/root/autodl-tmp/models/Qwen2.5-3B-Instruct"
lora_model_path = "./outputs/qwen2_5-3b-grpo/checkpoint-4248"

tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    attn_implementation="sdpa",
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.float16
)
model = PeftModel.from_pretrained(base_model, lora_model_path)
streamer = TextStreamer(tokenizer)

# === Ask user who is AI/team1 ===
print("Welcome to Dota 2 Draft Simulator!")
ai_team = int(input("Should AI play [0] Radiant or [1] Dire? ").strip())
player_team = 1 - ai_team

team1 = int(input("Who is Team 1 (gets first pick)? [0] Radiant or [1] Dire: ").strip())
team2 = 1 - team1

print(f"\nAI is playing {'Radiant' if ai_team == 0 else 'Dire'}")
print(f"Team 1 is {'Radiant' if team1 == 0 else 'Dire'} and picks first.\n")

# === Official Captains Mode pick/ban sequence ===
CM_ORDER = [
    False, False, False, False, False, False, False,  # Bans
    True, True,                                        # Picks
    False, False, False,                               # Bans
    True, True, True, True, True, True,                # Picks
    False, False, False, False,                        # Bans
    True, True                                         # Picks
]

TEAM_ORDER = [
    # First ban phase (7.40): team1, team1, team2, team2, team1, team2, team2
    team1, team1, team2, team2, team1, team2, team2,
    # First pick phase
    team1, team2,
    # Second ban phase
    team1, team1, team2,
    # Second pick phase
    team2, team1, team1, team2, team2, team1,
    # Third ban phase (7.40): team1, team2, team1, team2
    team1, team2, team1, team2,
    # Final pick phase
    team1, team2
]

draft_sequence = []
picked_or_banned = set()

def format_draft_sequence(draft):
    text = ""
    for action in draft:
        kind = "Pick" if action["is_pick"] else "Ban"
        team = "Radiant" if action["team"] == 0 else "Dire"
        hero = hero_name(action["hero_id"])
        text += f"{kind} - {team}: {hero} (ID: {action['hero_id']})\n"
    return text

def get_user_hero_choice(is_pick):
    while True:
        user_input = input(f"Enter hero name or hero ID to {'pick' if is_pick else 'ban'}: ").strip().lower()
        try:
            if user_input.isdigit():
                hero_id = int(user_input)
            else:
                hero_id = hero_name_to_id.get(user_input)
                if hero_id is None:
                    raise ValueError("Hero name not found.")
            if hero_id in picked_or_banned:
                print("Hero already picked or banned. Choose another.")
                continue
            if hero_id not in HERO_POOL:
                print("Invalid hero ID.")
                continue
            return hero_id
        except Exception as e:
            print("Invalid input:", e)

def _normalize_matchups(matchups):
    normalized = {}
    for item in matchups or []:
        opponent_id = item.get("opponent_id")
        if opponent_id is None:
            opponent_id = item.get("hero_id")
        if opponent_id is None:
            continue
        winrate = item.get("winrate")
        if winrate is None:
            games = item.get("games")
            if games is None:
                games = item.get("games_played")
            wins = item.get("wins")
            if games:
                winrate = wins / games
        if winrate is None:
            continue
        normalized[int(opponent_id)] = float(winrate)
    return normalized


def load_matchups_cache_file():
    if not MATCHUPS_CACHE_FILE.exists():
        return
    try:
        data = json.loads(MATCHUPS_CACHE_FILE.read_text(encoding="utf-8"))
        heroes = data.get("heroes", {})
        for hero_id_str, entry in heroes.items():
            matchups = entry.get("matchups")
            if matchups is not None:
                MATCHUPS_CACHE[int(hero_id_str)] = _normalize_matchups(matchups)
    except Exception:
        return


def fetch_matchups(hero_id):
    if hero_id in MATCHUPS_CACHE:
        return MATCHUPS_CACHE[hero_id]
    url = MATCHUPS_API.format(hero_id)
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            return None
        data = resp.json()
        MATCHUPS_CACHE[hero_id] = _normalize_matchups(data)
        time.sleep(0.2)
        return MATCHUPS_CACHE[hero_id]
    except requests.RequestException:
        return None


def matchup_winrate(hero_id, opponent_id):
    matchups = fetch_matchups(hero_id)
    if not matchups:
        return None
    return matchups.get(opponent_id)


def predict_win_probability(draft):
    radiant_picks = [entry["hero_id"] for entry in draft if entry["is_pick"] and entry["team"] == 0]
    dire_picks = [entry["hero_id"] for entry in draft if entry["is_pick"] and entry["team"] == 1]
    if not radiant_picks or not dire_picks:
        return None
    rates = []
    for r in radiant_picks:
        for d in dire_picks:
            rate = matchup_winrate(r, d)
            if rate is not None:
                rates.append(rate)
    if not rates:
        return None
    return sum(rates) / len(rates)


def generate_ai_output(prompt, max_new_tokens=8):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        use_cache=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)


def parse_hero_id(suggestion, unavailable):
    candidates = [int(x) for x in re.findall(r"\d+", suggestion)]
    for candidate in candidates:
        if candidate in HERO_POOL and candidate not in unavailable:
            return candidate
    return None

# === Draft Loop ===
load_matchups_cache_file()
for turn, (is_pick, team) in enumerate(zip(CM_ORDER, TEAM_ORDER)):
    print(f"\n--- Turn {turn + 1} ---")
    print(f"Current Draft:\n{format_draft_sequence(draft_sequence)}")

    if team == player_team:
        print("Your Turn:")
        hero_id = get_user_hero_choice(is_pick)
    else:
        print("AI's Turn...")
        instruction = (
            "Draft so far:\n"
            f"{format_draft_sequence(draft_sequence)}\n"
            f"What hero should {'Radiant' if team == 0 else 'Dire'} "
            f"{'pick' if is_pick else 'ban'} next?\n"
            "Respond with only the hero ID number (e.g., 23)."
        )
        prompt = f"### Instruction:\n{instruction}\n### Response:\n"

        suggestion = generate_ai_output(prompt, max_new_tokens=8)
        print(f"AI raw output: {suggestion}")
        hero_id = parse_hero_id(suggestion, picked_or_banned)

        if hero_id is None:
            stricter_prompt = (
                f"{prompt}"
                "Only output a single integer hero ID. Example: 23\n"
                "### Response:\n"
            )
            suggestion = generate_ai_output(stricter_prompt, max_new_tokens=4)
            print(f"AI retry output: {suggestion}")
            hero_id = parse_hero_id(suggestion, picked_or_banned)

        if hero_id is None:
            hero_id = next(iter(HERO_POOL - picked_or_banned))

        print(f"AI chose to {'pick' if is_pick else 'ban'} {hero_name(hero_id)} (ID: {hero_id})")

    picked_or_banned.add(hero_id)
    draft_sequence.append({
        "is_pick": is_pick,
        "hero_id": hero_id,
        "team": team,
        "order": turn
    })

    # Predict win probability after each step
    prob = predict_win_probability(draft_sequence)
    if prob is not None:
        print(f"🏆 Predicted Radiant Win Probability: {prob:.2f} | Dire: {1 - prob:.2f}")
    else:
        print("⚠️ Could not parse win prediction.")

# === Final Results ===
print("\n=== Final Draft ===")
print(format_draft_sequence(draft_sequence))

radiant_picks = [entry['hero_id'] for entry in draft_sequence if entry['is_pick'] and entry['team'] == 0]
dire_picks = [entry['hero_id'] for entry in draft_sequence if entry['is_pick'] and entry['team'] == 1]

print("\n🏆 Final Draft Summary")
print("Radiant Picks:")
for hero_id in radiant_picks:
    print(f" - {hero_id}: {hero_id_to_name.get(str(hero_id), 'Unknown')}")

print("\nDire Picks:")
for hero_id in dire_picks:
    print(f" - {hero_id}: {hero_id_to_name.get(str(hero_id), 'Unknown')}")


final_prob = predict_win_probability(draft_sequence)
if final_prob is not None:
    print(f"\n🏁 Final Predicted Win Probability:\nRadiant: {final_prob:.2f} | Dire: {1 - final_prob:.2f}")
else:
    print("⚠️ Final win prediction failed.")
