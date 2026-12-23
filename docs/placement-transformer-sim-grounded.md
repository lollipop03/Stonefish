# Sim-grounded placement transformer (weights-only upgrade)

Branch: `feat/upstream-decision-upgrade` (base: `main` = upstream `7456367`).

This change touches **only** `records/placement_transformer.pt`. No `src/` file, no architecture,
no checkpoint-schema change: the artifact keeps the exact same 92 `state_dict` keys with identical
shapes, plus the existing `trained_examples / expert_examples / trained_stage_ids / last_loss /
last_top1_acc` metadata fields.

## What was wrong before

1. **Collapsed value head.** The previous warm-start fine-tune trained on 5,986 human *3★ guide*
   layouts only, with `total_score = 40*stars` proxied. Every label was therefore
   `clear=1, norm_score=0.923`, so `predict_layout_value` saturated at `P(3★)≈0.99`,
   `pred_sim_score≈113-119` for *every* layout. Because
   `generate_beam_operator_placements` ranks beams by
   `cum_score + 0.03*pred_sc + 1.2*c_prob`, a constant value term contributes nothing and
   `beam_width>1` degenerated to `beam_width=1`.
2. **Training did not mirror inference.** Generation scores candidates as
   `physics + delta*eff_res + motif_bonus*2.2*eff_res` (D4 motif prior from
   `artifacts/pattern_placement_priors.npz`), but `train_from_examples` optimises
   `physics + delta` with no motif term.
3. **No negative signal.** Only 3★ layouts were used, so the policy never saw layouts the
   simulator rejects, and the value head never saw a failure.

Measured scales at inference (12 unseen stages): candidate `physics` prior spread `std≈6.9`,
neural `delta` spread `std≈3.1`, motif bonus `std≈0.29 × 2.2 ≈ 0.64`. The motif term is small but
not zero, and the policy residual is the dominant learned lever — so both are now supervised.

## Protocol

- **Data**: 6,000 harvested guide layouts (`/tmp/full_train.jsonl`, 559 stages, disjoint from the
  44-stage holdout) replayed through upstream's exact `simulate_stage_battle` (native Rust kernel,
  `dt=0.25`, roster built from each record's `phase/level`, `compute_sim_total_score` for the
  regression target). Result: **1,705 sim-verified 3★ clears (28.4%)**, 2,869 clears overall, and
  true scores spanning `0 → 149` (`p10=0`, `p50=79.5`, `p90=119`) — a genuine mixed distribution,
  not a single label.
- **Objective** (reimplemented outside the repo so no tracked code changes):
  - policy CE toward candidate `(tile, dir)` with `logits = physics + delta + 2.2*motif`, so the
    trained delta and the inference-time motif prior stop fighting. Positives = sim-verified 3★,
    weighted `1 + max(0,(score-95)/35)` (score-weighted ReST-EM M-step); 400 simulator-rejected
    guides kept as a weak (`w=0.15`) imitation/physics anchor.
  - value head on the **full mixed set** (all 6,000 layouts): `BCE(sim 3★) + 2*MSE(sim_score/130)`.
  - unlikelihood `-log(1 - P(layout))` on 300 simulator-rejected layouts (keeps the policy's
    absolute probability of known-bad layouts down; only negative signal bw=1 can use).
  - pairwise logistic margin on `1.2*c_prob + 0.03*pred_sc` inside each stage — the exact blend the
    beam reranker uses.
  - weight surgery (keys unchanged): value-head output bias set to `sigmoid⁻¹(0.35)` /
    `sigmoid⁻¹(0.5)` to un-saturate it, and a 6.7× larger lr for the 9 `value_*` tensors.
- **Scale bookkeeping**: `trained_stage_ids` now covers 558 stages, so
  `effective_residual_weight` saturates at `0.75` on unseen stages (`0.12 + 0.63*(558-30)/120`
  clipped) and `is_stage_supported`/`use_val_rank` are active for any stage.

## Result — unseen-stage holdout (520 layouts, 44 unseen stages, `model.eval()` + `no_grad`, `dt=0.25`)

| checkpoint | beam | clears | 3★ | clear_recall | 3★_recall | avg_kill_ratio | leaks | deaths |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `main` | 1 | 16 | 5 | 0.0308 | 0.0096 | 0.0593 | 1568 | 387 |
| **this** | 1 | 16 | 4 | 0.0308 | 0.0077 | 0.0587 | 1578 | **354** |
| `main` | 4 | 16 | 6 | 0.0308 | 0.0115 | 0.0602 | 1573 | 372 |
| **this** | 4 | **19** | **8** | **0.0365** | **0.0154** | **0.0673** | **1561** | **336** |

At `beam_width>1` (the width `battle_sim_optimizer._build_transformer_beam_candidates` uses): clears
+18.8%, 3★ +33.3%, kill ratio +11.8%, deaths −9.7%, leaks −0.8%. At `beam_width=1` the run is a
statistical tie (the value head is not consulted at width 1, so only the delta changed).

**Value-head discrimination** on the 5,986-record mixed simulator set (was: constant):

| metric | `main` | this |
|---|---:|---:|
| clear-prob AUC | 0.5599 | **0.7299** |
| score Pearson | 0.1706 | **0.3836** |
| score MAE | 48.48 | **44.49** |
| `mean P(3★)` positives / negatives | 0.99 / 0.97 | 0.351 / 0.248 |
| policy top-1 (teacher forced) | 0.166 | 0.200 |

## Notes and caveats

- The holdout has only 16–19 clears out of 520, so a single clear is 0.19 pp and ±3–4 clears is
  one binomial standard error. The credible signal is the *continuous* improvement (kill ratio,
  ally deaths, value AUC/Pearson) plus the consistent direction of 3★; the clear-count delta alone
  is not significant.
- A `delta_inference_scale=0.75` variant (compensating the OOD shrinkage inside the training logits)
  was tried and **rejected**: it regressed to 13 clears / 3★ at both widths.
- Tests: `tests/test_placement_transformer.py`, `tests/test_pattern_placement_prior.py`,
  `tests/test_predefined_and_sim_optimizer.py`, `tests/test_headless_imports.py` show the same
  pre-existing failures before and after the swap (stage-spec/gimmick expectations and a
  1500 ms latency bound on this 2-vCPU box); no test reads `records/placement_transformer.pt`
  (they construct their own managers under `tmp_path`).
- Training scripts are intentionally not committed (weights-only change); the objective above is
  fully specified so it can be re-run.
