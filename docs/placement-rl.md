# Placement RL design notes (map-expansion branch)

## 1. What already exists — and what it is not

The Rust extension `stonefish_sim` already exposes a step-based RL environment:

- `src/sim/native_bridge.py::make_native_rl_env` / `make_native_vec_env`
- `rust/stonefish_sim/src/rl_env.rs` (`NativeBattleEnv`, `NativeVecEnv`)
- observation: global 8 scalars + K×10 ally scalars + 12×7 nearest-enemy scalars
- action mask: `1 + 3K` = NOOP / deploy ally / cast manual skill / retreat
- default 30 Hz (`dt=1/30`, `ticks_per_step=15`), GIL-free rayon vectorization

This is **in-battle micro-control** (deploy timing, skill casts, retreat), not placement
optimization. The placement transformer chooses a complete sequential `(tile, direction)` layout
before/around battle; its natural action space is a **variable-size legal candidate set per
operator**. Existing training is teacher-forced / calibrated imitative learning plus simulator
distillation, beam search, and stochastic self-play, not policy-gradient RL.

Native batch evaluation is already available for placement reward computation:
`compile_stage_native`, `compile_episode_json`, and
`src/sim/native_bridge.py::simulate_batch_native` (`run_batch_episodes` in Rust). Legality must be
checked on the Python side because the kernel does not check tile type (upstream #9).

## 2. Two separate RL problems

### A. Placement-policy RL (recommended first RL target)

**MDP**

- Episode: `(stage, ordered squad)` sampled from the map-expanded corpus with stage-disjoint
  splits and the same legality/unsupported-gimmick screen used for training data.
- State `s_t`: stage map features + operator tokens + board state after steps `0..t-1`
  (exactly what `train_from_examples` prepares).
- Action `a_t`: one legal `(tile, direction)` candidate for the next operator `k` from
  `enumerate_operator_candidates` (variable number of actions; mask is the candidate list).
- Transition: deterministic `update_board_state_inplace` + next operator.
- Terminal reward from native Rust `simulate_stage_battle` / `compute_sim_total_score`:
  e.g. `R = 4 * stars + 2 * cleared + 0.5 * (total_score / 130) - 0.25 * leaks - 0.01 * deaths`
  (weights are a starting point; record reward ablations).

**Policy parameterization**

`PlacementPolicyValueTransformer.score_step_candidates(...)` already returns
`logits[C] = physics_prior[C] + tanh_residual[C]`. Treat `softmax(logits / temperature)` as
`πθ(a_t | s_t)` and sample; store `log πθ` for every step. Candidate enumeration gives legal
actions by construction; fallback hints must be excluded from gradient steps or tagged.

**Algorithm**

1. Sample `G` (8–16) complete layouts per `(stage, squad)` group from the current policy
   (temperature ~0.8–1.2) with `torch.no_grad()`, storing `(s_t, a_t, logprob_t)`.
2. Evaluate all layouts in a native Rust batch with `simulate_batch_native`; also run a small
   dt audit (0.2 vs 1/30) on a sample to avoid reward hacking a dt artifact.
3. Compute group-relative advantages `A_i = (R_i - mean_group(R)) / (std_group(R) + eps)`
   (GRPO style) or use the existing value head as a learned baseline.
4. Update only hidden adapters (or adapters + value head) with
   `L = -mean_i [A_i * sum_t log πθ(a_it | s_it)] + β * KL(πθ || π_BC)
        + λ_v * (Vθ(final_state) - R_i)^2 - λ_ent * entropy(πθ)`
   anchored to the shipped BC checkpoint (`β` small, trust-region/KL control). Keep legacy
   92 I/O keys and layer names untouched; optionally `freeze_v1_backbone=True`.
5. Evaluate on stage/hash-disjoint holdouts and real TEST30 beam/teacher metrics. Reject
   updates where simulator reward rises but holdout beam/teacher ranking regresses.

**Why GRPO / REINFORCE first instead of PPO from scratch?** Placement actions are variable-size
candidate sets, episode horizons are short (≤12 actions), reward is terminal and deterministic
(up to dt), and the BC checkpoint is a strong prior. A KL-anchored on-policy method or even
iterative **expert iteration / best-of-N rejection sampling** is simpler and less prone to
catastrophic forgetting than a large PPO loop. PPO can be added once a stable roll-out and
advantage pipeline exists.

### B. In-battle tactical RL (phase 2, complementary)

Use `make_native_vec_env` directly for deploy/skill/retreat control after a placement is fixed.
A compact controller could optimize skill timing and redeploy decisions; the placement model
stays as the layout prior. This is a different reward/credit-assignment problem and should be
evaluated separately (sim-to-real dt and unsupported mechanics are the main risks). It should
not replace the placement transformer's I/O contract.

## 3. Near-term implementation plan

1. **Logprob-returning sampler** (small hidden-only addition):
   `sample_operator_placements_with_logprobs(...)` using `score_step_candidates` logits and
   recording step logprobs/legal masks. Keep existing `sample_operator_placements` behavior
   unchanged for compatibility.
2. **Batch reward evaluator**: compile a batch of layouts on a stage and call
   `simulate_batch_native`; return `cleared`, `stars`, `leaks`, `deaths`, `total_score`, plus
   dt-flag. Cache stage map/schedule data.
3. **Offline warm-up**: generate rollouts on the 138-grid map corpus, keep top/bottom groups as
   `source="rl_rollout"` examples using existing calibrated sim-grounded loss; verify no
   illegal/duplicate placements and dt stability.
4. **On-policy pilot**: 8–16 rollouts/group, small hidden-adapter updates, KL anchor to BC,
   holdout validation; compare against the shipped map-expansion checkpoint on real TEST30
   teacher/beam metrics and unseen map grids.
5. **Scale / tactical phase**: only after placement RL passes holdout gates, consider the
   existing `NativeVecEnv` for tactical timing RL or a joint placement+timing proposal.

## 3.1 Implemented prototype (map-expansion branch)

The first RL primitives are now implemented and tested:

- `PlacementModelManager.sample_operator_placements_with_logprobs(...)` samples from
  `softmax(score_step_candidates logits / temperature)` and stores per-step log-probs.
- `PlacementModelManager.policy_logprobs_for_layout(...)` recomputes differentiable
  `sum_t log pi(a_t|s_t)` with autograd through hidden adapters only.
- `tools/rl_finetune_placement.py` runs group-relative REINFORCE/GRPO-style updates with
  `simulate_batch_native` reward, legality/duplicate/no-fallback validation, AdamW and an L2
  anchor to the BC checkpoint; legacy 92 keys and I/O modules are frozen.
- `tests/test_placement_rl.py` covers deterministic sampling/logprob consistency, gradient
  flow into hidden adapters, and native batch reward evaluation.

Small pilots on map-expanded groups (8–12 groups, 6–8 rollouts/group, 2–3 epochs): reward
variance appears on harder maps (group means from ~-0.8 to ~14.5), but conservative
hidden-only updates moved real TEST30 metrics by <0.001 and kept beam-4 at 43/26/28.31.
No RL checkpoint is shipped. The pilot data are in `artifacts/placement_rl_pilot.json`.
Next steps: add value-head baseline + step entropy/KL monitoring, larger rollout budget or
harder curriculum, dt audit of reward, and only then consider promoting an RL checkpoint.

## 4. Risks and guards

- **Simulator mismatch / dt sensitivity**: upstream #13 remains; audit reward and labels at
  `dt=0.2` vs `1/30` (new data already drops dt-flip rows).
- **Legality / occupancy**: kernel does not validate tile type (#9); candidate enumeration and
  dataset contract checks must stay in the loop; reject duplicate cells/chars.
- **Reward hacking**: shaped score/leak terms can game simulator quirks; use stage-disjoint
  holdout beam outcomes as the primary acceptance gate, not training reward alone.
- **Collapse / forgetting**: KL to BC reference, small lr on hidden adapters only, gradient
  clipping, entropy/KL monitoring, and baseline rollback.
- **D4 / symmetry labels**: D4 augmentation remains training-only unless transformed
  `level_json` labels are re-simulated; do not mix synthetic D4 labels into RL reward without
  verification.
- **Holdout leakage**: split by unique tile-grid hash and zone; keep existing tutorial overlap
  caveats documented rather than hiding them.
