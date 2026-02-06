import argparse
import json
import random
import re
from pathlib import Path
from typing import List, Optional, Tuple


from rl.draft_env import DraftState, load_hero_data, state_from_history
from rl.reward import MatchupCache, local_pick_reward, rollout_fill_picks, team_winrate


def parse_prompt_state(prompt: str) -> Tuple[List[int], List[int], List[int], int, bool]:
    radiant_picks = []
    dire_picks = []
    banned = []
    line_re = re.compile(r"^(Pick|Ban) - (Radiant|Dire): .*\\(ID: (\\d+)\\)$")
    for line in prompt.splitlines():
        match = line_re.match(line.strip())
        if not match:
            continue
        kind, team, hero_id = match.groups()
        hero_id = int(hero_id)
        if kind == "Pick":
            if team == "Radiant":
                radiant_picks.append(hero_id)
            else:
                dire_picks.append(hero_id)
        else:
            banned.append(hero_id)

    act_match = re.search(r"What hero should (Radiant|Dire) (pick|ban) next\\?", prompt)
    if not act_match:
        raise ValueError("Could not parse action from prompt")
    team_name, action = act_match.groups()
    team = 0 if team_name == "Radiant" else 1
    is_pick = action == "pick"
    return radiant_picks, dire_picks, banned, team, is_pick


def parse_hero_id(text: str, hero_pool: set, unavailable: set) -> Optional[int]:
    for token in re.findall(r"\\d+", text):
        hero_id = int(token)
        if hero_id in hero_pool and hero_id not in unavailable:
            return hero_id
    return None


def build_prompts(
    drafts_path: Path,
    hero_id_to_name: dict,
    max_examples: Optional[int] = None,
) -> List[str]:
    prompts = []
    with drafts_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            sequence = data.get("draft_sequence") or []
            if not sequence:
                continue
            actions = sorted(sequence, key=lambda x: x["order"])
            history: List[dict] = []
            for action in actions:
                team1 = history[0]["team"] if history else action["team"]
                state = state_from_history(history, team1=team1)
                expected_is_pick = action["is_pick"]
                expected_team = action["team"]
                current_is_pick, current_team = state.next_action_info()
                if current_is_pick is None:
                    break
                if expected_is_pick != current_is_pick or expected_team != current_team:
                    history.append(action)
                    continue
                prompt = state.build_prompt(hero_id_to_name)
                if prompt:
                    prompts.append(prompt)
                history.append(action)
                if max_examples and len(prompts) >= max_examples:
                    return prompts
    return prompts


def reward_fn_factory(
    hero_pool: set,
    cache: MatchupCache,
    local_weight: float,
    final_weight: float,
):
    cache.build_matrix(hero_pool)
    def reward_fn(prompts: List[str], completions: List[str], **kwargs) -> List[float]:
        rewards = []
        for prompt, completion in zip(prompts, completions):
            try:
                radiant_picks, dire_picks, banned, team, is_pick = parse_prompt_state(
                    prompt
                )
            except Exception:
                rewards.append(-1.0)
                continue

            unavailable = set(banned) | set(radiant_picks) | set(dire_picks)
            hero_id = parse_hero_id(completion, hero_pool, unavailable)
            if hero_id is None:
                rewards.append(-1.0)
                continue

            local_reward = 0.0
            if is_pick:
                local_reward = local_pick_reward(
                    cache, hero_id, team, radiant_picks, dire_picks
                )
                local_reward = local_reward if local_reward is not None else 0.0
                if team == 0:
                    radiant_picks.append(hero_id)
                else:
                    dire_picks.append(hero_id)
            else:
                banned.append(hero_id)

            if final_weight <= 0:
                final_reward = 0.0
            else:
                start_team = team
                final_radiant, final_dire = rollout_fill_picks(
                    cache,
                    hero_pool,
                    list(radiant_picks),
                    list(dire_picks),
                    set(banned),
                    start_team,
                )
                radiant_winrate = team_winrate(cache, final_radiant, final_dire)
                if radiant_winrate is None:
                    final_reward = 0.0
                else:
                    final_reward = (
                        radiant_winrate if team == 0 else (1.0 - radiant_winrate)
                    )

            rewards.append(local_weight * local_reward + final_weight * final_reward)
        return rewards

    return reward_fn


def run_dry_run(prompts: List[str], reward_fn, hero_pool: set) -> None:
    print(f"dry_run prompts={len(prompts)}")
    for idx, prompt in enumerate(prompts[:3], 1):
        dummy_completion = str(min(hero_pool))
        reward = reward_fn([prompt], [dummy_completion])[0]
        print(f"[{idx}] reward={reward:.4f} completion={dummy_completion}")


def main():
    parser = argparse.ArgumentParser(description="GRPO training for draft picks")
    parser.add_argument("--drafts", default="drafts.jsonl", type=Path)
    parser.add_argument("--hero-key", default="hero_key.json", type=Path)
    parser.add_argument("--matchups-cache", default="hero_matchups.json", type=Path)
    parser.add_argument(
        "--base-model", default="/root/autodl-tmp/models/Qwen2.5-3B-Instruct"
    )
    parser.add_argument("--lora-path", default="./outputs/qwen2_5-3b-draft-model")
    parser.add_argument("--output-dir", default="./outputs/qwen2_5-3b-grpo")
    parser.add_argument("--num-generations", type=int, default=2)
    parser.add_argument("--per-device-batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--max-prompt-length", type=int, default=512)
    parser.add_argument("--max-completion-length", type=int, default=8)
    parser.add_argument("--local-weight", type=float, default=1.0)
    parser.add_argument("--final-weight", type=float, default=2.0)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)

    if args.per_device_batch_size < 2:
        raise SystemExit(
            "GRPO requires per_device_batch_size >= 2 in this TRL version. "
            "Try --per-device-batch-size 2 --num-generations 2"
        )
    if args.per_device_batch_size % args.num_generations != 0:
        raise SystemExit(
            "per_device_batch_size must be divisible by num_generations. "
            "Example: --per-device-batch-size 2 --num-generations 2 or "
            "--per-device-batch-size 4 --num-generations 4."
        )

    hero_id_to_name, hero_pool = load_hero_data(args.hero_key)
    cache = MatchupCache(cache_path=args.matchups_cache, fallback_api=False)

    prompts = build_prompts(args.drafts, hero_id_to_name, args.max_examples)
    if not prompts:
        raise SystemExit("No prompts generated. Check drafts.jsonl")

    reward_fn = reward_fn_factory(
        hero_pool, cache, local_weight=args.local_weight, final_weight=args.final_weight
    )

    if args.dry_run:
        run_dry_run(prompts, reward_fn, hero_pool)
        return

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import GRPOConfig, GRPOTrainer
    except Exception as exc:
        raise SystemExit(f"Missing training deps. Install with `pip install trl peft transformers torch`. Error: {exc}")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base_model, args.lora_path, is_trainable=True)

    from datasets import Dataset
    dataset = Dataset.from_dict({"prompt": prompts})

    grpo_config = GRPOConfig(
        output_dir=args.output_dir,
        num_generations=args.num_generations,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.num_epochs,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        learning_rate=2e-5,
        temperature=0.7,
        top_k=0,
        top_p=1.0,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward_fn],
        args=grpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    trainer.train()


if __name__ == "__main__":
    main()
