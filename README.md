# Dota2 Drafter RL

This repo contains a GRPO training script for a Dota 2 drafting assistant and
associated reward logic.

## Recent Optimizations

The following optimizations were added to speed up training:

- Precomputed matchup matrix: `MatchupCache` now builds a hero-vs-hero matrix
  and serves `hero_vs` lookups in O(1), avoiding repeated list scans.
- Reduced rollout cost: when `--final-weight <= 0`, the rollout phase is skipped
  and only local reward is used.
- TF32 enabled: `torch.backends.cuda.matmul.allow_tf32` and
  `torch.backends.cudnn.allow_tf32` are set to `True` to accelerate GPU matmul.
- No API fallback: reward cache uses `fallback_api=False` to avoid slow network
  calls at training time.
- SDPA attention: model loading uses `attn_implementation="sdpa"` to leverage
  PyTorch's fused attention kernels without relying on `flash-attn`.

## GRPO Training Flow (train_grpo.py)

1. **Parse inputs**
   - Command-line args define data paths, model paths, batch sizes, and reward
     weights.

2. **Load hero metadata**
   - `load_hero_data()` loads hero IDs and the hero pool.

3. **Load matchup cache**
   - `MatchupCache` loads local matchup data and builds a matchup matrix for
     fast `hero_vs` lookups. API fallback is disabled to keep training offline.

4. **Build prompts**
   - `build_prompts()` reads draft history JSONL and constructs SFT-style
     prompts for each valid draft state.

5. **Create reward function**
   - `reward_fn_factory()` returns a function that computes:
     - **Local reward**: based on the picked hero vs current opponents.
     - **Final reward**: optional, computed by rolling out remaining picks and
       estimating team winrate. Skipped entirely if `--final-weight <= 0`.

6. **Load model and tokenizer**
   - Loads tokenizer and base model from the specified path.
   - Applies LoRA weights via `PeftModel.from_pretrained(...)`.
   - Uses `attn_implementation="sdpa"` and enables TF32 for speed.

7. **Prepare dataset**
   - Wraps prompts into a `datasets.Dataset` with a single `prompt` column.

8. **Configure GRPO**
   - `GRPOConfig` sets generation counts, batch sizes, and sequence lengths.

9. **Train**
   - `GRPOTrainer` runs the optimization loop and updates the LoRA parameters.

## Example Command

Fast configuration using local reward only:

```
python train_grpo.py \
  --max-examples 5000 \
  --num-epochs 1 \
  --num-generations 2 \
  --max-prompt-length 256 \
  --max-completion-length 4 \
  --per-device-batch-size 4 \
  --grad-accum 2 \
  --final-weight 0
```
