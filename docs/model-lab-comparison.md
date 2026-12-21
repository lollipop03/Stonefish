# Model-lab comparison: upstream vs fork — published *and* unpushed

Written 2026-12-21. Three (four) states were inspected, not one:

| label | ref | what it is |
|---|---|---|
| **UP** | `upstream/main@b1f61f8` (RedLios) | upstream published head |
| **FORK-pub** | `origin/main@9438a75` | fork published head (what the remote shows) |
| **FORK-lab** | local `main@5470581` — **54 commits ahead of `origin/main`, never pushed** | the real model lab: Phase 1–4 campaign, 279 files, +61,222 / −1,125 |
| **FORK-wip** | uncommitted tree on `feat/cpp-fast-sim@32d20bd` (based on UP `aff447a`) | C++ simulator port only, **no model changes** |

Correction to the first pass of this document: it compared UP against FORK-pub and therefore
under-reported the fork by a wide margin. FORK-pub's checkpoint numbers (3★ 0.167–0.178 at `K=1`)
are superseded by FORK-lab's held-out gates (§3.5). Everything below labels which stream a number
comes from. **[artifact]** = inherited from a committed artifact, **[derived]** = recomputed here.

---

## 1. Inventory — what each side calls "the model"

### 1.1 UP `src/ml/` (supervised static-plan recommenders)

| model | file | params **[derived]** | objective | data |
|---|---|---|---|---|
| Placement policy+value transformer | `placement_transformer.py` | 135,967 | imitation CE over human deploy steps + 0.55·(BCE clear + 2·MSE score) + physics-prior L2 | 1,209 examples **[artifact]** |
| Simplex squad transformer | `squad_transformer.py` | 48,713 | BCE(clear) + 0.45·gate hinge + physics anchor | 8,982 records **[artifact]** |
| Directional synergy transformer | `synergy_transformer.py` | 63,862 | next-operator CE + physics/talent prior | 1,325 samples **[artifact]** |
| Active learner / experiment mutator | `active_learner.py`, `experiment_mutator.py` | — | info-gain queue, no learned params | records |
| Scoreboard | `evaluation.py` | — | leave-one-stage-out Brier / log-loss / acc + recall@k | 1,497 records, 40 stages, 5 folds **[artifact]** |

UP also ships a **complete RL environment with no trainer** (`rust/stonefish_sim/src/rl_env.rs`,
`src/sim/native_bridge.py:make_native_rl_env` / `make_native_vec_env`): action `1+3K`
(NOOP / deploy-to-pre-chosen-tile / skill / retreat), flat `8+10K+84` observation.
`git grep -i ppo` over UP returns nothing.

### 1.2 FORK-lab `src/` (decision-quality lab)

One policy family with a backbone seam, plus search, verification and statistics:

| piece | file | params **[derived]** | role |
|---|---|---|---|
| `TacticalTransformer`, `arch ∈ {transformer, mlp_fast, deepsets, gnn, gnn_spatial, hybrid_gnn_attn, spatial_joint}` | `rl_model.py` | 87,876 (tiny) / 155,240 (small xfmr) / 187,789 (small sj) / 192,224 (hyb_gnn) / 287,004 (med) | factorized `3Nu+2` actions + `GridConvEncoder` (14×12×16 map tensor) + lane tokens + joint (Unit×Tile) scoring |
| `SquadSelectorTransformer` | `squad_selector.py` | 75,936 | autoregressive P1 squad picker (REINFORCE) |
| Tabular baselines | `tabular_models.py` | — | flat-array CART: RF / ExtraTrees / GBDT / ridge (np only, seconds on 1–5k samples) |
| Trainers | `rl_train.py` | — | PPO + BC warm-start + `EliteStar3Buffer` SIL + ReST-EM + KL-GRPO, `arch`-agnostic |
| Failure-driven search | `targeted_search.py`, `p1_portfolio.py`, `p2_sampler.py`, `click_pruner.py` | — | `FailDiag` first-failure rollback, C1–C7 counter-actions, M=4/M=5 arms, P2 role-template sampler, certificate writer |
| Investment policy | `level_policy.py` | — | per-map `dangerLevel` → E0/E1/SL7, E2→M3/SL10; never max an operator |
| Roguelike | `roguelike.py`, `roguelike_planner.py` | — | IS DAG + backward-induction DP with pluggable risk surrogates |

FORK-wip (uncommitted, this branch) is **not** a model change: +3,093 lines `fast_sim.cpp`,
+1,194 `fast_sim.py`, retreat-refund DP, tactical-retreat finalization, DP regen, frame recording,
lane-finish and blocked-eid pruning, plus 169 lines of parity tests. It is the landing zone for UP
integration (§5.2), not a competing lab.

---

## 2. Objectives, side by side

| axis | UP | FORK-lab (SPEC.md) |
|---|---|---|
| optimise | fit human records (behaviour cloning) | clear at **3★**, then **fewest Stonefish clicks** (`DEPLOY+REDEPLOY+SKILL+RETREAT`; `WAIT`/`HOLD` are not clicks) |
| truth | the record itself | exact Python `battle_sim`, `dt=0.25`, `guard_premature_hold=True` |
| published metric | Brier / log-loss / acc / recall@10 on 1,497 records | held-out P1 `3★` rate (target 100% easy / 75% hard), P2 `W=(n₃+0.5n₂)/N` (80% / 60%) |
| splits | 40 stages, leave-one-stage-out | 295 codes: train 65, **frozen val-12 (selection only)**, `easy-holdout` 44 (E0=30,E1=14), `hard-val` 20 (E1=8,E2=12) |
| contamination | none modelled | `validate_no_frozen_holdout_codes`, frozen zoot guides (9/12, 13/44, 4/20 never tuned on), `policy_mode` audit |
| significance | none | exact two-sided McNemar + CI + `2×2` human-intersection partition |
| claim form | a predicted probability | a **replayed certificate** (93/93 verified) |

FORK-pub sits between these: reward-selected on `20·star3+2·clear+reward` with an HP-margin
tie-break and C++→Python top-m replay, but with self-referential eval (12-stage val, `K=1`).

---

## 3. Measured performance

### 3.1 UP on its own objective **[artifact: artifacts/scoreboard.json]**

| entry | task | metric | value |
|---|---|---|---|
| `base_rate` | outcome | Brier / logloss / acc | **0.0060 / 0.0377 / 0.9940** |
| `simplex` | outcome | Brier / logloss / acc | 0.1733 / 0.5008 / 0.7361 |
| `popularity` | ranking | recall@10 | 0.2858 |
| `stage_recommender` | ranking | recall@10 | 0.3033 |

1. **The outcome task is degenerate**: ≈99.4% of the 1,497 records are clears, so a constant
   predictor wins. The learned model is **28.9× worse in Brier** and **25.8 pp worse in accuracy**
   than that constant. Optimising `cleared` trains a model to predict a near-constant.
2. **Ranking is the only live task**, and the learned gain over pure popularity is **+1.75 pp**.

### 3.2 UP sim fidelity **[artifact: artifacts/sim_to_real_report.json]**

7,433 human-clear replays through the Rust engine: `clear_recall 0.3885`, `star3_recall 0.2728`,
and **2,874/7,433 failures are `unsupported_gimmick`** (39%). Clean-static-normal subset:
0.5878 / 0.4274. Full-action variant: 0.3867 / 0.2745 over 8,453 runs. This is the ceiling any
UP model, and any UP recommendation, inherits.

### 3.3 UP other committed metrics **[artifact]**

placement `top1_acc 0.2273` / `loss 5.3267` on 1,209 examples; simplex `accuracy 0.9581` in-sample
against the same 99.4%-clear corpus; synergy `d_model=48`, 1,325 samples.

### 3.4 FORK-pub (self-referential, keeps for the record)

`artifacts/ref/train_K1.json` 3★ 0.178 (`n=45`), `val_K1_r3.json` 0.167 (`n=12`), best in-training
val 0.700 (`v3_j3a`), best clear 0.889 (`v3_d2c`). **[derived]** 119,087 episodes across 39 metrics
logs; 1–6 interactive eps/s single-thread.

### 3.5 FORK-lab — held-out gates (the numbers that matter)

`easy-holdout` = 44 uncontaminated maps, `≤4★` inclusive, per-map `dangerLevel`, Python oracle.

| gate | phase 1 | phase 2 | phase 3 | **phase 4** | SPEC target |
|---|---|---|---|---|---|
| P1 `3★`, `M=4`, `K=48` | 13/44 (29.5%) | 15/44 (34.1%) | 19–21/44 | **22/44 (50.0%, M=5)** | 100% |
| P1 `3★`, `K=96` 3-policy ceiling | — | — | — | **24/44 (54.5%)**, `W=58.0%`, clear **37/44 (84.1%)** | 100% |
| P1 clicks (median, pruned) | — | 18.0 → 8.0 | 18.0 → 7.5 | **18.0 → 7.0–8.0** | min clicks |
| P2 `3★`, 3 draws (`n=132`), `K=32` | 12/132 (9.1%) | 13/132 (9.8%) | 18/132 (13.6%) | **25/132 (18.9%)**, `W=21.2%`, clear 42.4% | 80% |
| `hard-val` P1 (`n=20`) | 2/20 | 2/20 | 2/20 | **2/20 (10.0%)** | 75% |
| `hard-val` P2 (`n=20`) | 0/20 | 0/20 | 0/20 | 0/20 | 60% |

Statistics: P2 `13/132 → 25/132` exact McNemar `p = 0.004181`; P1 `15/44 → 24/44`
`p = 0.022461`; several other arms `p = 0.065…0.63` and are reported as **not** significant.
Human `≤4★` intersection on `easy-holdout`: strict human-solved 13/44, model recall of those
**8/13 (61.5%)**, solver-only **16 maps**, campaign union 29/44 (63.6%). Certificates: **93/93**
independent Python replays passed. Compute: Colab CPU/T4, ReST-EM rounds 1.2k–2.9k s each.

### 3.6 Ablations that answer "what actually earns the gains" **[derived from `checkpoints/ablations/`]**

Matched budget (24 updates / 576 episodes, in-training val 3★):

| arm | val 3★ | train 3★ | clear |
|---|---|---|---|
| A1 pure PPO | 0.278 | 0.458 | 0.750 |
| A2 PPO + SIL | 0.333 | 0.500 | 0.667 |
| A3 BC + SIL (nano) | **0.444** | 0.583 | 0.750 |
| A6 BC + SIL (swiglu) | **0.444** | 0.542 | 0.792 |
| A7 BC + SIL + ExIt | 0.361 | **0.667** | 0.875 |
| A8 BC + SIL (small) | 0.278 | 0.583 | 0.708 |

BC warm-start + SIL is worth **+60% relative 3★ over pure PPO** at equal budget; scaling the
backbone up (A8) does not help without more data. Phase 2 is equally blunt: `spatial_joint`
(187,789 params) vs matched `transformer` control (155,240) tied at 15/44, 2/20 and 13 vs 12/132
(`p = 1.0000`) — the held-out jump came from **targeted harvest + ReST-EM + `d=64` capacity**, not
from the architecture. Phase 4 likewise records `v7_squad_xfmr` (REINFORCE squad picker) as a
**negative result** (2/12 vs 3/12 on frozen val-12) and retained `v4_squad_xfmr`.

---

## 4. Where UP is genuinely ahead (do not regress)

1. **A published, external scoreboard with baselines.** FORK-lab has gates but they are unpublished,
   self-run, and its own oracle; UP's `eval` runs from a clean checkout.
2. **Physics-anchored cold start** — zero-initialised `policy_out`, so the learned residual *is* the
   physics prior at step 0 (`placement_transformer.py:869+`).
3. **Explicit uncertainty** — MC-dropout with order-independent reseeding in `SimplexOutcomeModel`.
4. **Human-prior data + interchange** — 1,497 verified records, contributor trust/rollback, MAA
   copilot round-trip. This is what keeps a recommendation *executable by a person*.
5. **Breadth of the engine's gimmick coverage** (6,738-line `engine.rs`) even while 39% of replays
   still fail on gimmicks — the reported failure taxonomy is itself useful.
6. **It is pushed.** FORK-lab's 54 commits are invisible to UP today; nothing in §5 can be adopted
   before they are published as a branch/PR.

---

## 5. Exploitable advantages transferable UP ← FORK

Ranked by value/effort for UP. Each marked **[exists in FORK-lab]** with the file, and **[evidence]**
with the number that justifies it.

### A1 — Replace the degenerate outcome objective with a click-minimal 3★ gate. *[day 1]*
**[exists]** `artifacts/ref/SPEC.md`, `scripts/gate_eval.py`, `click_pruner.py`.
**[evidence]** §3.1: a constant beats the learned model 28.9× in Brier because `cleared` is 99.4%
true; §3.2: the informative margin is 3★ (`0.2728` vs `0.3885`).
**Do:** add `star3` + `clicks` + `hp_margin` tasks to `evaluation.py:run_scoreboard`, make
`PlacementModelManager` select checkpoints on 3★-first (then fewest actions), and report against
`base_rate` on every run. This alone converts UP's scoreboard from decorative to decisive.

### A2 — Adopt the contamination-proof held-out protocol verbatim. *[2–3 days]*
**[exists]** `SPEC.md` §3–4, `validate_no_frozen_holdout_codes`, frozen zoot guides (9/12, 13/44,
4/20), `policy_mode` audit, exact McNemar + CI, `2×2` human-intersection partition, "never quote
in-training `val 3★` as a gate".
**[evidence]** FORK-lab's own Phase 3→4 comparisons that are *not* significant are reported as such
(`p = 0.065…1.0`); UP currently reports one number per model with no interval.
**Do:** freeze UP's 40-stage pool into selection vs held-out halves and gate on held-out only.
FORK-lab's `artifacts/ref/map_manifest.tsv` already carries the 295-code partition (easy 135 / hard
160) and a per-stage level-fallback provenance table; reuse it rather than re-deriving splits.

### A3 — Verified certificates instead of predicted probabilities. *[1 week]*
**[exists]** `click_pruner.py` (exact-Python replay, click counting, backward click pruning, cert
persistence), 93/93 pass rate.
**[evidence]** UP's own §3.2 says 39% of replayed clears fail on unmodelled gimmicks; a certificate
that must replay in the oracle turns that from an invisible error into a refused recommendation.
**Do:** attach the replay timeline to `recommend`/`copilot-export` output; reject any recommendation
whose certificate fails. This is the single change that makes UP's advice trustworthy.

### A4 — Failure-driven near-miss repair (C1–C7). *[1–2 weeks]*
**[exists]** `targeted_search.py` (`FailDiag`: exact kind + `fail_time` + leaking `route_idx`/
enemy DEF-RES-FLY-STEALTH, or dying `ally_u` + `(row,col)`), rollback snapshots, C1 anti-air,
C2 armor/RES-matched DPS, C4 healer-on-death, C5 tank bait, C6 off-route drop, C7 save-retreat.
**[evidence]** FORK-lab's own remaining `easy-holdout` headroom is 13/20 maps at 1★/2★ with
≤2 leaks or ≤3 deaths — i.e. the exact class these repairs fix; P1 13→24/44 across phases.
UP's `sim_to_real_report` failure tags (`early_dp_or_rush 474`, `frontline_collapse 495`,
`dps_or_block_leak 312`) are the same taxonomy from the other side.
**Do:** map UP's failure tags onto C1–C7 and run repair passes on near-misses only.

### A5 — Portfolio/ensemble decoding instead of a single beam. *[few days]*
**[exists]** `p1_portfolio.py` (fixed a-priori `M=4` arms `p1_auto, p1_aoe_phys, p1_arts_heavy,
squad_xfmr_greedy`, plus `M=5` `p1_anti_air`), 3-policy `K` splits.
**[evidence]** 3-policy `K=96` beat the best single policy 22→24/44; P2 `13→25/132` (+92% relative,
`p=0.004`); `p1_anti_air` alone added +5 exclusive 3★ solves. Map complementarity is high (only 8
of 22 maps shared between two backbones), so ensembling is cheap upside for UP's `ScoredPlacementBeam`.

### A6 — Training recipe: BC warm-start + SIL + ReST-EM on a 3★ elite buffer. *[needs A1]*
**[exists]** `rl_train.py` (`EliteStar3Buffer` per-stage capped, float16, `<12 MB`; ReST-EM rounds;
optional KL-GRPO), measured in §3.6.
**[evidence]** BC+SIL gives **+60% relative** 3★ at matched budget over pure PPO; Phase 4 grew the
verified elite buffer 109→201 episodes and used it as the selection-training set.
**Do:** retarget UP's `value_head` `clear_3star_logit` from `cleared` to `stars`, keep a per-stage
elite buffer of verified 3★ layouts, and add ReST-EM rounds on top of the imitation loss.

### A7 — Per-map investment policy (`dangerLevel`). *[afternoon]*
**[exists]** `level_policy.py`. **Do:** if UP's `stage.py` surfaces the map's own `dangerLevel`
(E0/E1→SL7, E2→M3), feeding it instead of max-level assumptions makes `P(clear)` comparable across
stages; FORK-lab treats it as a spec requirement, not a free parameter.

### A8 — Backbone seam + tabular baselines. *[few days]*
**[exists]** `arch ∈ {transformer, mlp_fast, deepsets, gnn, gnn_spatial, hybrid_gnn_attn,
spatial_joint}` behind one config; `tabular_models.py` (RF/ET/GBDT/ridge, numpy only).
**[evidence]** §3.6 — the flashy architectures were *neutral* (`p=1.0000`) while data + recipe moved
everything. UP cannot attribute any of its gains without the cheap baselines.

### A9 — Turn on UP's dead Rust RL env. *[2–4 weeks]*
**[exists]** FORK-pub/lab `rl_train.py` is a ready template; UP's `NativeVecEnv` is the substrate.
**Do:** port the loop, keep UP's placement model as the layout prior, learn only timing/skill/retreat
(the `1+3K` space the env already implements), use FORK's event-driven `WAIT` (jump to the next
tactical event; ~12 decisions/episode vs ~32).

### A10 — Engineering discipline to copy: parity gate, negative results, provenance.
**[exists]** `fast_sim` parity harness (85% 60-guide parity at `0d70992`, and the honest note that
**~24% `K=1` star divergence** remains between C++ rollouts and Python truth), documented negative
results (§3.6), backend identity hashes (`battle_sim.py`/`fast_sim.cpp`/`gamedata.lock.json`) stamped
into every report, `map_manifest.tsv` fallback provenance (median-filled stage levels flagged).
**Do:** stamp the same backend hashes into UP's `scoreboard.json`; refuse to publish a gain measured
across differing sim builds.

---

## 6. What *not* to copy

- **FORK-lab's absolute percentages as if they were product truth.** Its own gates are 54.5% / 18.9%
  / 10% against 100% / 80% / 75% targets, and every number comes from an oracle with a known ~24%
  C++↔Python star divergence. Copy the *protocol*, not the headline.
- **Its compute bill.** Phase 4 alone is Colab-CPU ReST-EM rounds of 1.2–2.9k s each plus K=96
  portfolios (750–1,025 s per 48-map pass). UP is a desktop CLI.
- **`spatial_joint` / REINFORCE squad picker as upgrades** — measured neutral or worse (§3.6).
- **The 3★ reward cliff (6.5 vs 1.2) inside a probability head.** It is right for policy selection,
  wrong for calibration; UP's scoreboard punishes exactly that.
- **FORK-wip's simulator** as a model — the uncommitted work is C++ mechanics (retreat refunds, DP
  regen, frame recording) and changes no model; do not read it as lab progress.

---

## 7. Suggested sequencing for UP

1. **A1 + A2** (days): make the objective informative and the split honest. Nothing downstream is
   judgeable while a constant predictor wins.
2. **A3** (week): certificates on every recommendation — the trust payoff, and it subsumes A4's
   detections once `FailDiag` is emitted by `engine.rs`.
3. **A5 + A3** together: portfolio decode, verify each arm, rank by (stars, hp margin, clicks).
4. **A6 + A7** (weeks): 3★-targeted value head, elite buffer, ReST-EM, per-map levels.
5. **A9**: only after 1–4, and only with FORK-wip's C++/Rust parity harness as the gate.

**Blocker to state plainly:** FORK-lab is 54 unpushed commits. Until it is published (a branch or PR
against `origin/main`), UP has no way to even run these — the first "transfer" is `git push`.
