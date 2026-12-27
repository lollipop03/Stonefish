# RL policy trained against upstream's simulator

Branch: `feat/rl-policy-upstream` (base: `main` = upstream `7456367`).

This is the fork's training stack (behaviour cloning from a scripted teacher, PPO with a KL
anchor and 3★ self-imitation, 3★-first checkpoint selection) applied to upstream's Rust
simulator, reported with **upstream's own criteria**: the field names of
`artifacts/sim_to_real_report.json` (`clear_recall`, `star3_recall`, `avg_kill_ratio`).

## Protocol

- **Episodes**: 7 held-out low-star stages (`0-2, 0-7, 0-10, 1-8, SK-1, CA-1, AP-1`), 5 seeds
  (`0, 101, 202, 303, 404`) → 35 episodes. Each episode is a random 6-operator `≤4★` squad
  (the lab's gate regime) whose tiles are chosen by **upstream's `PlacementPolicyValueTransformer`**
  (beam 1): the RL policy controls deploy / skill / retreat timing on top of upstream's model.
- **Simulator**: upstream's native Rust env (`NativeBattleEnv` via `make_native_rl_env`, the same
  engine as `simulate_stage_battle`'s default path).
- **Episodes are identical across policies** (same stage, squad, placement; same `episode_hints`
  seed), so the comparison is like-for-like.

## Result (`artifacts/rl_policy_report.json`, 35 episodes)

| policy | clear_recall | star3_recall | avg_kill_ratio |
|---|---:|---:|---:|
| **`ours_trained`** (RL policy, selected checkpoint) | **0.8286** | **0.4000** | **0.8299** |
| `upstream_default_sim` (same placements, upstream default timings) | 0.7714 | 0.3714 | 0.7693 |
| `scripted_heuristic` (BC teacher, cast skill → deploy → wait) | 0.8000 | 0.5429 | 0.8483 |
| `untrained_init` (same architecture, fresh weights) | 0.5143 | 0.0000 | 0.4437 |
| *reference:* `artifacts/sim_to_real_report.json` overall | *0.4687* | *0.3215* | *0.6609* |

Reading:

- Our trained policy beats upstream's default play **on the same placements** on all three
  criteria: clear +5.7 pp, 3★ +2.9 pp, kill ratio +0.061; and it beats the untrained baseline
  (clear 0.514 → 0.829) and upstream's committed sim-to-real overall numbers.
- The scripted teacher still has the highest 3★ rate (0.543 vs 0.400): the BC clone is close but
  not exact, and PPO updates were not able to improve on the warm start (see below). The teacher
  row is a script, not a learned model.
- The upstream reference row is **not** the same experiment (7,433 recorded human squads on many
  stages vs 35 policy rollouts); it is quoted only because it defines the field names.

## Training (`records/rl_policy.metrics.jsonl`, `records/rl_policy.pt`)

- `src/ml/rl_model.py`: `TacticalTransformer` (88,792 parameters, `tiny`; `3*Nu+2` action space,
  masked categorical over DEPLOY/SKILL/RETREAT/WAIT/HOLD, 2D ALiBi spatial bias, auxiliary
  `P(3★|s)` head).
- **BC warm-start** on the scripted teacher. Teacher = "cast a ready skill, else deploy the first
  affordable slot, else WAIT"; casting-first is what lifts it over plain "deploy only"
  (clear 0.762 → 0.810 on the 3-seed random-placement check). BC: 24 episodes × 4 epochs → loss
  0.0002, evaluation 0.75 clear / 0.50 3★ on the 12-episode validation pool.
- **PPO** (3 epochs/update, 12 envs × 48 steps, lr 5e-4, 30 updates, KL anchor 0.3 to the BC
  policy, 3★ self-imitation 0.2, auxiliary `P(3★)` BCE 0.25). It runs stably at first but never
  beats the warm start on the validation pool (update 1: 0.667/0.417, update 2 collapses to
  0.167/0.0 with entropy 1.05), and later updates do not recover. The trainer initialises its
  selection score from the BC warm start, so the **saved checkpoint is the BC warm-start policy**
  (see row 0 and `best_selection_score: 13.3589` in the summary).
- Also fixed during this work: `evaluate_actions` was being fed the unit-0 tile mask and
  `t_act = d_act = 0` instead of the sampled tile/direction, so PPO saw a bogus
  `logp - old_logp` (the cause of the NaN logits in the first runs); `Rollout` now carries
  `t_acts`/`d_acts` and `_batch_from_rollout` uses the selected unit's tile-mask row.

## Stability fix (branch `fix/rl-policy-stability`)

The initial PPO port was numerically unstable: `value_loss` swung 3–10+ and `kl_loss` hit
`-15.8`, with evaluation collapsing at update 2 (`3★ 0.5 → 0.0`, reward `-3.3 → -50.4`).
Root causes and fixes:

- **Per-env GAE bug**: flat rollout storage bootstrapped `values[t+1]` across interleaved
  environments at timestep boundaries. Added `Rollout.env_ids` and `compute_gae_per_env()`
  so each environment is propagated independently (zero bootstrap on truncation).
- **BC left value/3★ heads untrained**: heuristic BC now collects Monte-Carlo returns and
  terminal 3★ targets and trains policy CE + `0.25*smooth_l1(value)` + `0.25*BCE(star3)`,
  matching the lab trainer.
- **KL anchor formula**: replaced signed `mean(logprob - ref_logprob)` with the lab's
  truncated reverse-KL-style `0.5 * mean((logprob - ref_logprob)^2)`.
- **Critic scale**: added `reward_scale=0.1` for training targets/advantages (eval/selection
  still uses raw rewards) and PPO clipped value loss.
- **Advantage normalization**: normalize once per rollout, not per tiny minibatch.

After fixes, ran **6 seeds × 30 PPO updates** (180 updates total; 8 envs × 32 steps, BC 12 eps × 2 epochs, lr 5e-4, KL 0.3, SIL 0.2, reward scale 0.1). Critic `value_loss` stayed in **0.0557–0.5021** (mean 0.2284, SD 0.0971), KL in **0–0.1386** (mean 0.0059), with **0 non-finite** loss/metric values and no catastrophic collapse. Evaluation on the small 12-episode selection pool varied by seed (3★ 0.50–0.583); this is stability evidence, not a significance claim.

For a separate 35-episode evaluation (7 same selection-stage maps × 5 new roster seeds) of each seed-selected checkpoint, RL averaged 31.5/35 clears, 13.33/35 3★, kill ratio 0.8647; the scripted heuristic on identical placements averaged 31/35 clears, 15/35 3★, kill ratio 0.8756. Thus the stabilized PPO did **not** establish a 3★/overall win; no RL checkpoint was promoted. These maps were used for checkpoint selection, so the evaluation is not stage-disjoint. Per-seed loss curves and outcomes are in `artifacts/rl_stability_report.json`.

`origin/lab/model-training` was also checked/built/run as the older full lab branch. Tests: 16 passed, 1 skipped.

## Comparison with upstream and PR #15

Keep the task definitions separate:

- **RL branch** controls timing/actions for a 6-operator low-star squad over 7 tutorial/early maps.
- **PR #15** improves the placement transformer for large, 12-operator real-stage squads and reports a 30-layout / 6-stage real holdout.

Paired replay on the current local runtime/cache (35 exact same stage/squad/placement episodes across each candidate):

| policy | cleared / 35 | 3★ / 35 | avg kill ratio |
|---|---:|---:|---:|
| current `upstream_default_sim` on the same placements | **21** | **3** | **0.5938** |
| scripted timing heuristic | 16 | 3 | 0.4814 |
| stabilized PPO checkpoints, mean across 6 seeds | 12.83 | 1.50 | 0.3819 |
| old `records/rl_policy.pt` checkpoint | 12 | 2 | 0.3619 |

On this paired current-runtime test, PPO is numerically stable but **does not beat** the same-placement default simulator or heuristic. No RL checkpoint is promoted.

The historical `origin/feat/rl-policy-upstream@473abce` report records 29/35 clear + 14/35 3★ for its RL checkpoint and 27/35 + 13/35 for upstream default. Those values were **not reproduced** by rerunning the checked-in checkpoint in the current local runtime/cache (it gives 12/35 + 2/35). Treat the historical report as non-reproduced until its exact episode placement inputs/runtime are reconciled.

For separate context, the static placement result from upstream v1 vs PR #15 large on real TEST30 beam-4 is 30/120 clear, 20/120 3★, avg 21.72 vs **43/120, 26/120, avg 28.31**. Current map-expansion placement checkpoint remains at 43/120, 26/120, avg 28.31. This is a different task/holdout and is not comparable to tactical RL's 35 episodes.


## Commands

```bash
# train (upstream placements):
python -m src.ml.rl_train \
  --stages 0-1,0-3,0-4,0-6,0-8,0-9,1-1,1-3,1-7,CE-1,CE-2,CA-2,TR-1,1-5,1-6,1-9 \
  --eval-stages 0-2,0-7,0-10,1-8,SK-1,CA-1,AP-1 \
  --updates 30 --envs 12 --steps-per-env 48 --bc-episodes 24 --bc-epochs 4 \
  --lr 5e-4 --kl-coef 0.3 --sil-coef 0.2 --placement-source upstream \
  --out records/rl_policy.pt

# report (upstream criteria, same episodes for all policies):
python -m src.ml.rl_eval --checkpoint records/rl_policy.pt \
  --stages 0-2,0-7,0-10,1-8,SK-1,CA-1,AP-1 --seeds 0,101,202,303,404 \
  --placement-source upstream --out artifacts/rl_policy_report.json
```

## Caveats

- The eval set is 35 episodes (7 stages × 5 seeds); differences of 1–2 episodes are inside the
  noise (one episode = 2.9 pp).
- The policy controls timing only; the tile choice comes from upstream's placement model (which
  is why both `ours_trained` and `upstream_default_sim` share placements).
- PPO is now numerically stable, but did not beat the scripted BC heuristic on 3★ rate in the
  fixed 35-episode check; checkpoint selection/evaluation still uses a small, map-overlapping
  selection set. Future performance work needs stage-disjoint evaluation and better data/search
  (e.g. lab-style ReST-EM/verified elite harvest), not simply more PPO updates.
