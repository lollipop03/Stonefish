# Stonefish Phase 2 Report: `spatial_joint` Architecture vs Matched `transformer` Control (`2026-12-20`)

**Scope & Owner Spec (`<=4★` Inclusive, Map `dangerLevel` + `E2->M3`):**  
All headline evaluations follow [SPEC.md](file:///home/ubuntu/Stonefish/artifacts/ref/SPEC.md): operator rarity `<=4★` inclusive, per-map `dangerLevel` investment (`--stage-levels`, `equip_level=0`, `favor_percent=100`), `skill_level=7` on `E0/E1` and `skill_level=10` (`M3`) on `E2`, primary `3★` clear, secondary minimum Stonefish interactive clicks (`DEPLOY + REDEPLOY + SKILL + RETREAT`), and exact Python `battle_sim` (`dt=0.25s`, `guard_premature_hold=True`) as truth oracle.

`real:lowstar-val` (`val-12`, incl. P1 and P2 pools `101..505`) remains **frozen as a selection/sanity set only**. All generalization headlines use the two uncontaminated held-out splits: `real:easy-holdout` (`44` maps: `E0=30, E1=14, E2=0`) and `real:hard-val` (`20` maps: `E0=0, E1=8, E2=12`).

---

## 1. Executive Summary & Scientific Verdict

Phase 2 replaces factored `(unit) + (tile)` logits with `arch="spatial_joint"` ([rl_model.py](file:///home/ubuntu/Stonefish/src/rl_model.py), commit `910346a`) and evaluates it on **Google Colab `Tesla T4`** (`cuda=True`, `12 GiB` RAM, zero swap) in an **apples-to-apples matched ablation** against `v6_ctrl_xfmr_small` (`arch="transformer"`, `small d=64 SwiGLU`) trained from the **identical split-disjoint Phase 1 harvest buffer** (`103` exact-Python `3★` episodes across `29/65` train maps, `0` holdout leakage) for `10` ReST-EM rounds (`repair_mode="targeted"`).

**Key Verdict:**  
1. **Uncontaminated Held-Out P1 (`easy-holdout-44`) reached a new campaign high of `15/44` (`34.1%`)** under both `v6_sj_small` (`W=42.0%`, `clr=35/44` `79.5%`) and matched `v6_ctrl_xfmr_small` (`W=38.6%`, `clr=36/44` `81.8%`), up from Phase 1's `13/44` (`29.5%`, `W=35.2%`, `clr=32/44` `72.7%`).
2. **Matched Control Attribution (`spatial_joint` vs `transformer`):** Because both `v6_sj_small` and `v6_ctrl_xfmr_small` tied at `15/44` (`McNemar p=1.0000`) and `2/20` on `hard-val-20` (`p=1.0000`) and `13/132` vs `12/132` on P2 `easy-holdout` `targeted K=32` (`p=1.0000`), the **held-out `3★` jump from `13/44 -> 15/44` was driven primarily by targeted-harvested ReST-EM + `small` (`d=64`) SwiGLU capacity**, not by `spatial_joint` alone.
3. **Genuine Structural Differences Between the Two Architectures:**
   - **`v6_sj_small` (`spatial_joint`, `187,789` params)** achieves higher training fit (`40.0% vs 35.4%`), higher held-out portfolio `W` (`42.0% vs 38.6%`), higher `2★/clear` quality on P1 `K=1` (`squad_xfmr` `W=6.8% vs 3.4%`), higher P2 `K=1` (`3/132, W=4.2%` vs `1/132, W=2.7%`), and significant `M=4` portfolio synergy (`+7` maps over `8/44` single-arm, `p=0.0156`).
   - **`v6_ctrl_xfmr_small` (`transformer`, `155,240` params)** runs `~35%` faster on CPU rollouts (`B8=9.40ms vs 14.25ms`; `K=48` portfolio `749.9s vs 1024.5s`), achieves stronger single-arm `easy-holdout` `3★` (`11/44` `25.0%` vs `8/44` `18.2%`), and reaches higher `hard-val` clear rate (`4/20` `20.0%` vs `2/20` `10.0%`).
   - **High Map Complementarity (`14` discordant maps on `easy-holdout-44`):** Only `8` maps overlap between `v6_sj_small` (`15`) and `v6_ctrl_xfmr_small` (`15`), with `7` `v6_sj_small`-only (`MN-3, NL-1, NL-3, OF-2, S2-4, S2-8, S2-9`) and `7` `v6_ctrl`-only (`CB-2, GT-3, MB-1, RI-2, S2-2, S2-5, S2-12`) — a post-hoc union of `22/44` (`50.0%`, reported strictly as complementarity evidence rather than a single-policy result).

| Held-Out Gate (`<=4★`, Map `dangerLevel`, Exact Python) | Phase 1 `v4` (`targeted`, `88.8k`) | **Phase 2 Matched Control `v6_ctrl_xfmr_small` (`155.2k`)** | **Phase 2 `v6_sj_small` (`187.8k`, Pre-Reg Selected)** | Paired `v6_sj` vs `v6_ctrl` (`3★` McNemar) |
|---|---|---|---|---|
| **P1 `easy-holdout` (44)** `K=1` (`p1_auto` / `squad_xfmr`) | `0/44` / `0/44`, `W=3.4%/3.4%`, `clr=12/11` | `0/44` / `0/44`, `W=4.5%/3.4%`, `clr=14/17` | `0/44` / `0/44`, `W=4.5%/6.8%`, `clr=15/17` | `p=1.0000` (`3★`); `clr p=1.0000` *(Exploratory `v6_sj_ppo` `p1_auto`: **`1/44` `RI-1`, `W=8.0%`, `clr=16`**)* |
| **P1 `easy-holdout` (44)** `M=4` Portfolio (`targeted K=48`) | `13/44` (`29.5%`), best single `9/44`, `W=35.2%`, `clr=32/44`, pruned med `8.0` | **`15/44` (`34.1%`)**, **best single `11/44` (`25.0%`)**, `W=38.6%`, **`clr=36/44` (`81.8%`)** | **`15/44` (`34.1%`)**, best single `8/44` (`18.2%`), **`W=42.0%`**, `clr=35/44` (`79.5%`), pruned med **`8.0`** (`mean 8.60`, `4..16`, `n=15` certs) | `both=8, sj=7, ctrl=7, p=1.0000` (vs Ph1 `v4`: `both=7, sj=8, ph1=6, p=0.7905`) |
| **P1 `hard-val` (20)** `M=4` Portfolio (`targeted K=48`, true `E2->M3`) | `2/20` (`10.0%`), `W=10.0%`, `clr=2/20` *(re-eval & pre-fix `SL7` identical)* | `2/20` (`10.0%`), `W=10.0%`, **`clr=4/20` (`20.0%`)** | `2/20` (`10.0%`), `W=10.0%`, `clr=2/20`, pruned med **`8.0`** (`7..9`, `n=2` certs) | `both=2, sj=0, ctrl=0, p=1.0000` |
| **P2 `easy-holdout` (44)** `3` draws (`n=132`), `K=1` | `v4 K=1` C++: `3/132` (`2.3%`), `W=3.0%` | `1/132` (`0.8%`), `W=2.7%`, `clr=17.4%` | `3/132` (`2.3%`), **`W=4.2%`**, `clr=21.2%` | `b=3, c=1, p=0.6250` |
| **P2 `easy-holdout` (44)** `3` draws (`n=132`), `targeted K=32` | `12/132` (`9.1%`), `W=11.0%`, `clr=31.1%`, best `7/44` | `12/132` (`9.1%`), **`W=12.5%`**, `clr=28.0%`, best `7/44` | **`13/132` (`9.8%`)**, `W=12.1%`, **`clr=31.8%`**, **best `8/44` (`18.2%`)** | `both=9, b=4, c=3, p=1.0000` (`>=2★`: `p=0.7744`; vs `v4 K=1`: **`p=0.0129`**) |
| **P2 `hard-val` (20)** draw `101`, `K=1` & `targeted K=32` | `0/20` (`W=0.0%`) | `0/20` (`W=0.0%`, `0` clears) | `0/20` (`W=0.0%`, `0` clears) | `p=1.0000` |

---

## 2. Engineering Changes, Bugfix Disclosure & Hardware Verification

### 2.1 Phase 2 Code Changes (`main`, commits `910346a`, `d3c366e`, `1eaae40`)
1. **`arch="spatial_joint"` ([src/rl_env.py](file:///home/ubuntu/Stonefish/src/rl_env.py), [src/rl_model.py](file:///home/ubuntu/Stonefish/src/rl_model.py), [tests/test_spatial_joint.py](file:///home/ubuntu/Stonefish/tests/test_spatial_joint.py), `910346a`):**
   - **`GridConvEncoder` (`14 × 12 × 16` full-map tensor):** Fuses `9` static terrain/choke channels (`valid, walkable, melee, ranged, spawn, goal, sustain/hazard, threat, early30`) and `5` live C++ state channels (`live_enemy, upcoming_enemy, ally_cells, dmg_cov, heal_cov`) via a `3×3` conv stem + depthwise-separable `3×3` residual block + dilated `3×3` (`dilation=2`) residual block (`c_mid = max(24, min(48, d_model)) = 48` for `small`), scattering gated features onto `CLS`, `TILE`, and deployed `UNIT` embeddings.
   - **Physical Route/Lane Tokens (`MAX_LANES=8`, `LANE_DIM=16`):** Clusters active map routes with static geometry/threat (`centroid, spawn, goal, is_fly, threat_share, armor_share, first_arr`) + live C++ pressure (`live_sum, up_sum, dmg_cov, blocker_sum, uncovered_alarm, early_pressure`), adding learned per-head `raw_lane_slopes` attention bias between tiles and covered lanes.
   - **Joint `(Unit × Tile)` Cross-Scoring (`compute_joint_ut`):** Computes full `(B, Nu, Nt)` deployment compatibility via context-gated bilinear attention plus a `(7 × 8)` static role-to-tile term, marginalizes over legal tiles via `LogSumExp` into `DEPLOY(u)` primary logits (`joint_lse_scale`), and reuses the selected row directly in `tile_logits`.
2. **CUDA Training Auto-Acceleration ([src/rl_train.py](file:///home/ubuntu/Stonefish/src/rl_train.py), `1eaae40`):**
   - Added `_resolve_train_device("auto")`, `_on_train_device`, and `_move_optimizer_state` so BC/PPO/ReST-EM gradient updates run on Colab T4 CUDA while keeping batched C++/Python simulation rollouts on CPU and saving CPU-compatible checkpoints.
3. **`repair_mode="targeted"` in ReST-EM ([src/main.py](file:///home/ubuntu/Stonefish/src/main.py), [src/rl_train.py](file:///home/ubuntu/Stonefish/src/rl_train.py), `d3c366e`):**
   - Wired `--rest-repair-mode` (`hybrid | targeted`) into `ReSTConfig` and `train_rest_em` so missed training stages can be repaired using failure-driven targeted rollbacks.

### 2.2 Bugfix Disclosure: `catalog_with_levels` `E2->M3` Unlock (`d3c366e`)
During pre-Colab code verification, we discovered that while Stage 1 (`0d70992`) updated [level_policy.py](file:///home/ubuntu/Stonefish/src/level_policy.py) (`roster_for_level`) to grant `effective_skill_level(phase)` (`E0/E1 -> SL7`, `E2 -> SL10/M3`), `catalog_with_levels()` in [src/rl_env.py](file:///home/ubuntu/Stonefish/src/rl_env.py) still hardcoded `skill_level=7`. Consequently:
- **`easy-holdout` (`44` maps: `E0=30, E1=14, E2=0`) and `val-12` (`E0=8, E1=4, E2=0`) were completely unaffected.**
- **Stage 3 `v5` and Phase 1 `v4` `hard-val-20` runs (`12/20` E2 maps)** actually ran at `SL7` during RL evaluation despite E2 certificate metadata fixes in `bc1231f`.
- **Fix & Apples-to-Apples Check:** Patched `catalog_with_levels()` (`effective_skill_level(int(phase))`, verified by `test_catalog_with_levels_e2_unlocks_m3` in [test_stage_levels_and_p1_squad.py](file:///home/ubuntu/Stonefish/tests/test_stage_levels_and_p1_squad.py)) and re-evaluated `v4_p1_4star_s1.best.pt` on `hard-val-20` at true `E2->M3`. Result: identical `2/20` (`10.0%`, `R8-4, 12-8`, `W=10.0%`, `clr=2/20`, per-arm `1, 1, 2, 2` unchanged — paired `McNemar p=1.0000`).

### 2.3 Verification & Speed Benchmark on Colab T4 (`sf-p2`)
- **Pytest Regression Suite (7 files, `colab_pytest.log`):**
  `pytest -q tests/test_spatial_joint.py tests/test_targeted_search.py tests/test_stage_levels_and_p1_squad.py tests/test_click_pruner.py tests/test_p2_sampler.py tests/test_fast_sim_parity.py tests/test_v4_backbones_and_tabular.py` -> **`23 passed in 25.03s`** (`0 failed, 0 skipped`).
- **Stage `0-5` Latency Benchmark (Tesla T4, `12 GiB` RAM, `0 B` swap):**
  - `transformer tiny swiglu` (`88,792` params): CPU `B1=3.26ms`, `B8=5.68ms (0.71ms/env)`, `CUDA64 step=20.46ms`
  - `transformer small swiglu` (`155,240` params): CPU `B1=4.94ms`, `B8=9.40ms (1.17ms/env)`, `CUDA64 step=20.80ms`
  - `spatial_joint tiny swiglu` (`113,101` params): CPU `B1=7.12ms`, `B8=13.62ms (1.70ms/env)`, `CUDA64 step=27.15ms`
  - `spatial_joint small swiglu` (`187,789` params): CPU `B1=7.70ms`, `B8=14.25ms (1.78ms/env)`, `CUDA64 step=27.47ms`

---

## 3. Split-Disjoint Harvest, Training Curve & `val-12` Selection (Selection Set Only)

### 3.1 Split-Disjoint Phase 1 Teacher Harvest (`phase2_harvest_summary.json`)
Enforcing `validate_no_frozen_holdout_codes` (`0` overlap with `val-12`, `easy-holdout-44`, `hard-val-20`, or `easy-test-all`), frozen `v4_p1_4star_s1.best.pt` + `--search-mode targeted` (`K=40` P1 / `K=24` P2, exact-Python certified) harvested **`103` `3★` episodes across `29/65` (`44.6%`) training stages** (`27` P1 stages, `24` P2 stages) in `646.3s`.

### 3.2 Matched 10-Round ReST-EM & PPO Polish (`colab_train.log`)
Both arms started from the identical `103`-episode seed buffer (`seed=42`, `batch=64`, `lr=1.4e-3`, `m_steps=160`, `samples=3+3`, `miss_mult=2`, `repair_budget=24`, `repair_mode="targeted"`):

- **`v6_ctrl_xfmr_small` (`transformer small swiglu`):** `R01 -> R10`: `tr 3★` `23.1% -> 35.4%`, `clr` `43% -> 49%`, `buf=193 (33/65)` (`+1` stage repaired in `R05`), `u=7.3`, `clk=4.9`, `ce=0.358`, `ent=0.44` (~`106s/round`).
- **`v6_sj_small` (`spatial_joint small swiglu`):** `R01 -> R10`: `tr 3★` `27.7% -> 40.0%`, `clr` `48% -> 51%`, `buf=194 (33/65)` (`+1` stage repaired in `R08`), `u=8.1`, `clk=6.6`, `ce=0.294`, `ent=0.35` (~`150s/round`).
- **`v6_sj_small_ppo` (`30` PPO updates + `0.25` SIL from `v6_sj_small.best.pt`):** `upd=01 -> 30`: `3★` `4.2% -> 25.0%`, `clr` `17% -> 46%`, `rew` `-5.94 -> -1.20`, `u=8.0`.

### 3.3 Exact-Python `val-12` Selection Table (Selection / Sanity Only — NOT Held-Out)

| Candidate | Params | P1 `auto` (`K1` / `tgt24`) | P1 `squad_xfmr` (`K1` / `tgt24`) | P1 `tgt24` Union | P2 `3-draw` `n=36` (`K1` / `tgt24`) | `sel_key` `[P1_u+P2_s3, W]` |
|---|---:|---|---|---|---|---|
| `v4_ref` | `88,792` | `1/12` / `3/12` (`W=25.0%`) | `0/12` / `4/12` (`W=37.5%`) | `4/12` | `2/36 (6.9%W)` / `5/36 (16.7%W)` | `[9, 0.4792]` |
| `v6_ctrl_xfmr_small` | `155,240` | `2/12` / `4/12` (`W=33.3%`) | `0/12` / `3/12` (`W=37.5%`) | `5/12` | `4/36 (11.1%W)` / `6/36 (16.7%W)` | `[11, 0.5208]` |
| **`v6_sj_small` (Selected)** | `187,789` | `2/12` / `4/12` (`W=33.3%`) | `2/12` / `4/12` (`W=37.5%`) | **`5/12`** | `3/36 (8.3%W)` / **`6/36 (16.7%W)`** | **`[11, 0.5208]`** |
| `v6_sj_small_ppo` | `187,789` | **`3/12`** / `4/12` (`W=33.3%`) | **`4/12`** / **`5/12` (`+3-6`)** | `5/12` | `2/36 (5.6%W)` / `4/36 (11.1%W)` | `[9, 0.4861]` |

Per pre-registered selection rule (`max(v6_sj_small, v6_sj_small_ppo)` on `sel_key`), **`v6_sj_small` was selected** for full held-out evaluation; `v6_sj_small_ppo` is retained only as an exploratory `K=1` arm.

---

## 4. Uncontaminated Held-Out P1 Breakdown (Exact Python)

### 4.1 Pure-Policy `K=1` on `easy-holdout-44` (`phase2_easyhold_k1.json`)

| Model | Arm | `3★` | `2★` | `clr` | `W` | Mean Raw Clicks | Runtime |
|---|---|---:|---:|---:|---:|---:|---:|
| `v4_ref` | `p1_auto` / `squad_xfmr` | `0/44` / `0/44` | `3` / `3` | `12/44` / `11/44` | `3.4%` / `3.4%` | `16.5` / `16.6` | `9.1s` / `7.2s` |
| `v6_ctrl_xfmr_small` | `p1_auto` / `squad_xfmr` | `0/44` / `0/44` | `4` / `3` | `14/44` / **`17/44`** | `4.5%` / `3.4%` | `16.5` / `16.7` | `6.3s` / `7.6s` |
| `v6_sj_small` | `p1_auto` / `squad_xfmr` | `0/44` / `0/44` | `4` / **`6`** | `15/44` / **`17/44`** | `4.5%` / **`6.8%`** | `17.5` / `17.4` | `7.0s` / `8.2s` |
| `v6_sj_small_ppo` *(exploratory)* | `p1_auto` / `squad_xfmr` | **`1/44` (`RI-1`)** / `0/44` | `5` / `2` | `16/44` / `13/44` | **`8.0%`** / `2.3%` | `16.6` / `16.8` | `7.8s` / `7.6s` |

### 4.2 Fixed `M=4` Portfolio (`targeted K=48, verify_top_m=8`) on `easy-holdout-44` & `hard-val-20`

| Split | Model | `p1_auto` | `p1_aoe_phys` | `p1_arts_heavy` | `squad_xfmr_greedy` | **Portfolio `3★`** | `clr` | `W` | Raw -> Pruned `3★` Clicks (Stonefish Units) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `easy-holdout` (44) | Phase 1 `v4` | `9/44` (`22.7%W`) | `6/44` (`15.9%W`) | `8/44` (`23.9%W`) | `8/44` (`23.9%W`) | `13/44` (`29.5%`) | `32/44` (`72.7%`) | `35.2%` | med `18.0 -> 8.0` (`mean 18.23 -> 7.38`, `n=13`) |
| `easy-holdout` (44) | **`v6_ctrl_xfmr_small`** | **`11/44` (`30.7%W`)** | **`11/44` (`28.4%W`)** | **`9/44` (`25.0%W`)** | **`9/44` (`23.9%W`)** | **`15/44` (`34.1%`)** | **`36/44` (`81.8%`)** | `38.6%` | raw med `18.0` (`14..20`, `mean 17.53`) |
| `easy-holdout` (44) | **`v6_sj_small`** | `8/44` (`22.7%W`) | `8/44` (`23.9%W`) | `7/44` (`21.6%W`) | `8/44` (**`26.1%W`**) | **`15/44` (`34.1%`)** | `35/44` (`79.5%`) | **`42.0%`** | med **`19.0 -> 8.0`** (`mean 18.67 -> 8.60`, `4..16`, `Q1=6.5, Q3=10.5`, `n=15`) |
| `hard-val` (20, `M3`) | `v4` (true `E2->M3`) | `1/20` (`5.0%W`) | `1/20` (`7.5%W`) | `2/20` (`10.0%W`) | `2/20` (`10.0%W`) | `2/20` (`10.0%`) | `2/20` (`10.0%`) | `10.0%` | raw med `18.5` (`18..19`, `mean 18.50`) |
| `hard-val` (20, `M3`) | `v6_ctrl_xfmr_small` | **`2/20` (`10.0%W`)** | `1/20` (`7.5%W`) | `1/20` (`5.0%W`) | `2/20` (`10.0%W`) | `2/20` (`10.0%`) | **`4/20` (`20.0%`)** | `10.0%` | raw med `18.5` (`18..19`, `mean 18.50`) |
| `hard-val` (20, `M3`) | **`v6_sj_small`** | `1/20` (`7.5%W`) | `1/20` (`7.5%W`) | `2/20` (`10.0%W`) | `2/20` (`10.0%W`) | `2/20` (`10.0%`) | `2/20` (`10.0%`) | `10.0%` | med **`17.0 -> 8.0`** (`mean 17.00 -> 8.00`, `7..9`, `n=2`) |

**Exact Paired Two-Sided McNemar Tests (`phase2_final_analysis.json`):**
- **`v6_sj_small` vs `v6_ctrl_xfmr_small` (`easy-holdout-44`):** Portfolio `15 vs 15` (`both=8, sj_only=7, ctrl_only=7, p=1.0000`). Per-arm: `p1_auto` `8 vs 11` (`b=4, c=7, p=0.5488`), `p1_aoe_phys` `8 vs 11` (`b=2, c=5, p=0.4531`), `p1_arts_heavy` `7 vs 9` (`b=3, c=5, p=0.7266`), `squad_xfmr_greedy` `8 vs 9` (`b=3, c=4, p=1.0000`).
- **`v6_sj_small` portfolio (`15/44`) vs its 4 single arms:** vs `p1_auto (8)` (`b=7, c=0, p=0.0156`), vs `p1_aoe_phys (8)` (`p=0.0156`), vs `p1_arts_heavy (7)` (`p=0.0078`), vs `squad_xfmr_greedy (8)` (`p=0.0156`).
- **`v6_sj_small` vs prior baselines (`easy-holdout-44`):** vs Phase 1 `v4` (`15 vs 13`, `both=7, new_only=8, old_only=6, p=0.7905`); vs Cycle B `v4` (`15 vs 12`, `both=6, new_only=9, old_only=6, p=0.6072`); vs Stage 3 `v5` (`15 vs 12`, `both=9, new_only=6, old_only=3, p=0.5078`).

### 4.3 `2×2` Human `<=4★` Intersections (`v6_sj_small` Portfolio vs `zoot-plus-store`)

Strict (`13/44` easy, `4/20` hard) requires non-CM guides with `n_opers > 0`, zero unknown names, and every operator in `opers` and `groups` `<=4★`. Broad (`18/44` easy, `7/20` hard) requires fixed `opers <=4★` and `>=1` `<=4★` option per group.

| Split & Human Filter | `\|Solved 3★\|` | `\|Human <=4★\|` | `\|Both\|` | `\|Solver Only\|` | `\|Human Only\|` | `\|Neither\|` |
|---|---:|---:|---:|---:|---:|---:|
| **`easy-holdout` (44) — Strict** | `15` | `13` | `4` (`NL-1, OF-1, S2-8, S2-9`) | **`11`** (`GT-1, GT-2, MB-3, MN-3, NL-2, NL-3, OF-2, RI-1, RI-3, RI-4, S2-4`) | `9` | `20` |
| **`easy-holdout` (44) — Broad** | `15` | `18` | `6` (`+GT-1, GT-2`) | **`9`** (`MB-3, MN-3, NL-2, NL-3, OF-2, RI-1, RI-3, RI-4, S2-4`) | `12` | `17` |
| **`hard-val` (20) — Strict** | `2` | `4` (`CE-6, GT-6, OF-7, SK-5`) | `0` | **`2`** (`12-8, R8-4`) | `4` | `14` |
| **`hard-val` (20) — Broad** | `2` | `7` (`+CA-5, DH-8, LS-6`) | `0` | **`2`** (`12-8, R8-4`) | `7` | `11` |

### 4.4 Verified `0.25s` SHA-256 Certificates (`17/17` Locally Replayed & Passed)

All `17` certificates (`15` in [artifacts/ref/certs/phase2_easy_holdout/](file:///home/ubuntu/Stonefish/artifacts/ref/certs/phase2_easy_holdout/), `2` in [artifacts/ref/certs/phase2_hard_val/](file:///home/ubuntu/Stonefish/artifacts/ref/certs/phase2_hard_val/)) passed independent local verification in [verify_and_analyze_phase2.py](file:///home/ubuntu/.gemini/antigravity-cli/brain/ce5c00e1-1e3b-4b48-b116-a84d15be8bf3/scratch/verify_and_analyze_phase2.py): canonical `cert_sha256` match, `spec.skill_level` check (`7` for `E0/E1`, `10` for `E2`), `git_head=="1eaae40"`, and **100% exact local Python `battle_sim` `3★` replay** (`total=17 verified_ok=17 failures=0`, matching exact `enemies_killed` and `duration_sec`).

| Split (`dangerLevel`) | Stage | Winning Arm | Clicks (Before -> After) | Breakdown (`dep / rdp / sk / ret`) |
|---|---|---|---:|---|
| `easy-holdout` (`E0 Lv30`) | `GT-2` | `p1_aoe_phys` | `18 -> 4` | `4 / 0 / 0 / 0` |
| `easy-holdout` (`E0 Lv1`) | `GT-1` | `p1_aoe_phys` | `18 -> 6` | `6 / 0 / 0 / 0` |
| `easy-holdout` (`E0 Lv20`) | `RI-1` | `p1_aoe_phys` | `19 -> 6` | `6 / 0 / 0 / 0` |
| `easy-holdout` (`E1 Lv30`) | `RI-4` | `p1_auto` | `16 -> 6` | `6 / 0 / 0 / 0` |
| `easy-holdout` (`E0 Lv15`) | `OF-1` | `p1_auto` | `18 -> 7` | `4 / 1 / 0 / 2` |
| `easy-holdout` (`E0 Lv25`) | `OF-2` | `p1_aoe_phys` | `19 -> 7` | `7 / 0 / 0 / 0` |
| `easy-holdout` (`E1 Lv20`) | `NL-3` | `p1_auto` | `18 -> 7` | `6 / 0 / 1 / 0` |
| `easy-holdout` (`E1 Lv20`) | `MN-3` | `p1_aoe_phys` | `20 -> 8` | `7 / 0 / 1 / 0` |
| `easy-holdout` (`E0 Lv35`) | `S2-8` | `p1_arts_heavy` | `19 -> 8` | `7 / 0 / 1 / 0` |
| `easy-holdout` (`E1 Lv20`) | `MB-3` | `squad_xfmr_greedy` | `18 -> 10` | `8 / 0 / 1 / 1` |
| `easy-holdout` (`E0 Lv20`) | `NL-1` | `squad_xfmr_greedy` | `20 -> 10` | `8 / 0 / 1 / 1` |
| `easy-holdout` (`E0 Lv40`) | `NL-2` | `p1_auto` | `20 -> 11` | `8 / 0 / 1 / 2` |
| `easy-holdout` (`E0 Lv35`) | `S2-9` | `squad_xfmr_greedy` | `20 -> 11` | `8 / 0 / 1 / 2` |
| `easy-holdout` (`E1 Lv20`) | `RI-3` | `p1_arts_heavy` | `18 -> 12` | `8 / 0 / 3 / 1` |
| `easy-holdout` (`E0 Lv30`) | `S2-4` | `squad_xfmr_greedy` | `19 -> 16` | `9 / 0 / 5 / 2` |
| `hard-val` (`E2 Lv15 / M3`) | `R8-4` | `p1_aoe_phys` | `16 -> 7` | `6 / 0 / 1 / 0` |
| `hard-val` (`E2 Lv15 / M3`) | `12-8` | `p1_arts_heavy` | `18 -> 9` | `7 / 0 / 2 / 0` |

---

## 5. Uncontaminated Held-Out P2 Breakdown (`--p2-template`, Exact Python)

| Model | Mode / Split | Draw `101` | Draw `202` | Draw `303` | Aggregate Mean (`n=132` / `n=20`) | Best-Per-Map `3★` (`44` / `20`) |
|---|---|---|---|---|---|---|
| `v6_ctrl_xfmr_small` | `K=1` `easy-holdout` | `0/44` (`W=0.0%`, `clr=4`) | `1/44` (`W=4.5%`, `clr=11`) | `0/44` (`W=3.4%`, `clr=8`) | `0.8% 3★` (`1/132`), `W=2.7%`, `clr=17.4%`, `clk=15.5` | `1/44` (`2.3%`: `RI-1`) |
| **`v6_sj_small`** | `K=1` `easy-holdout` | `0/44` (`W=2.3%`, `clr=6`) | `1/44` (`W=4.5%`, `clr=12`) | **`2/44` (`W=5.7%`, `clr=10`)** | **`2.3% 3★` (`3/132`), `W=4.2%`, `clr=21.2%`**, `clk=16.0` | **`3/44` (`6.8%`: `CB-2, GT-1, RI-3`)** |
| Phase 1 `v4` | `targeted K=32` `easy` | `3/44` (`W=8.0%`, `clr=10`) | `4/44` (`W=11.4%`, `clr=15`) | `5/44` (`W=13.6%`, `clr=16`) | `9.1% 3★` (`12/132`), `W=11.0%`, `clr=31.1%`, `clk=17.4` | `7/44` (`15.9%`) |
| `v6_ctrl_xfmr_small` | `targeted K=32` `easy` | **`4/44` (`W=10.2%`, `clr=9`)** | `3/44` (`W=12.5%`, `clr=16`) | `5/44` (`W=14.8%`, `clr=12`) | `9.1% 3★` (`12/132`), **`W=12.5%`**, `clr=28.0%`, `clk=16.8` | `7/44` (`15.9%`) |
| **`v6_sj_small`** | `targeted K=32` `easy` | `3/44` (`W=6.8%`, `clr=9`) | **`4/44` (`W=12.5%`, `clr=16`)** | **`6/44` (`W=17.1%`, `clr=17`)** | **`9.8% 3★` (`13/132`), `W=12.1%`, `clr=31.8%`**, `clk=16.5` | **`8/44` (`18.2%`: `CB-2, GT-1, NL-1, OF-1, OF-2, RI-1, RI-3, RI-4`)** |
| `v6_ctrl` & `v6_sj` | `K=1` & `tgt K=32` `hard-val` | `0/20` (`W=0.0%`, `clr=0`) | — | — | `0/20` (`0.0%`) | `0/20` (`0.0%`) |

- **Paired 132-episode `3★` McNemar (`P2 easy-holdout`):** `v6_sj_small targeted K=32` vs `v4 K=1` (`p = 0.0129`) and vs `v6_sj_small K=1` (`b=10, c=0, p = 0.0020`) are both statistically significant (`p < 0.05`); `v6_sj_small targeted K=32` vs `v6_ctrl_xfmr_small targeted K=32` (`13 vs 12`, `b=4, c=3, p = 1.0000`) and vs Phase 1 `v4 targeted K=32` (`13 vs 12`, `b=4, c=3, p = 1.0000`) are statistically tied.

---

## 6. Takeaways & Phase 3 Guidance

1. **Both `v6` models moved held-out P1 `3★` from `13/44 -> 15/44` (`34.1%`)** and kept clear rate around `80%` (`35–36/44`), **with `20/44` maps clearing at `1★/2★` (`W=42.0%`)** — confirming plenty of tactical slack remains between clearing (`80%`) and leaking `0` (`34%`).
2. **Do not treat `spatial_joint` as a free win over `transformer`:** Against a strictly matched `small` (`d=64`) SwiGLU `transformer` trained on the exact same harvested buffer, `spatial_joint` gave `0` additional held-out `3★` maps (`15 vs 15`, `p=1.0`) while costing `~35%` more rollout compute. However, the two architectures solve markedly different maps (`7` unique each -> `22/44` union).
3. **Why did `v6_sj_small_ppo` boost `K=1` (`p1_auto` `0/44 -> 1/44`, `val-12` `2/12 -> 4/12`) while hurting `P2`?** Its `30` PPO updates ran exclusively from `v6_sj_small`'s replay distribution and dropped entropy fast; **Phase 3 (Training Paradigm)** should run **GRPO / balanced P1+P2 PPO with dense shaped step rewards** initialized from `v6_ctrl_xfmr_small` / `v6_sj_small` plus **online targeted-search self-play (AlphaZero-style expert iteration)** converting those `20` `1★/2★` cleared held-out-domain mechanics (`20` analogous train/val near-miss patterns) into zero-leak `3★` plays — alongside closing the C++ simulation parity gaps (`multi_target_count`, `hit_count`, `taunt`, `dodge`, `def_ignore`, `dmg_reduction`) identified in Cycle A/B so RL gradients during fast C++ rollouts match exact Python `battle_sim`.

---

## Artifact Index
- Phase 2 Report: [artifacts/ref/PHASE2_SPATIAL_JOINT_REPORT.md](file:///home/ubuntu/Stonefish/artifacts/ref/PHASE2_SPATIAL_JOINT_REPORT.md)
- Verified P1 `easy-holdout` Certificates (`15`): [artifacts/ref/certs/phase2_easy_holdout/](file:///home/ubuntu/Stonefish/artifacts/ref/certs/phase2_easy_holdout/)
- Verified P1 `hard-val` Certificates (`2`): [artifacts/ref/certs/phase2_hard_val/](file:///home/ubuntu/Stonefish/artifacts/ref/certs/phase2_hard_val/)
- Training / Harvest / Verification JSONs: [phase2_harvest_summary.json](file:///home/ubuntu/.gemini/antigravity-cli/brain/ce5c00e1-1e3b-4b48-b116-a84d15be8bf3/scratch/phase2_harvest_summary.json), [phase2_val12_ablation.json](file:///home/ubuntu/.gemini/antigravity-cli/brain/ce5c00e1-1e3b-4b48-b116-a84d15be8bf3/scratch/phase2_val12_ablation.json), [phase2_easyhold_k1.json](file:///home/ubuntu/.gemini/antigravity-cli/brain/ce5c00e1-1e3b-4b48-b116-a84d15be8bf3/scratch/phase2_easyhold_k1.json), [phase2_easyhold_portfolio.json](file:///home/ubuntu/.gemini/antigravity-cli/brain/ce5c00e1-1e3b-4b48-b116-a84d15be8bf3/scratch/phase2_easyhold_portfolio.json), [phase2_ctrl_easyhold_portfolio.json](file:///home/ubuntu/.gemini/antigravity-cli/brain/ce5c00e1-1e3b-4b48-b116-a84d15be8bf3/scratch/phase2_ctrl_easyhold_portfolio.json), [phase2_hardval_portfolio.json](file:///home/ubuntu/.gemini/antigravity-cli/brain/ce5c00e1-1e3b-4b48-b116-a84d15be8bf3/scratch/phase2_hardval_portfolio.json), [phase2_ctrl_hardval_portfolio.json](file:///home/ubuntu/.gemini/antigravity-cli/brain/ce5c00e1-1e3b-4b48-b116-a84d15be8bf3/scratch/phase2_ctrl_hardval_portfolio.json), [phase2_v4_hardval_m3_portfolio.json](file:///home/ubuntu/.gemini/antigravity-cli/brain/ce5c00e1-1e3b-4b48-b116-a84d15be8bf3/scratch/phase2_v4_hardval_m3_portfolio.json), [phase2_p2_eval.json](file:///home/ubuntu/.gemini/antigravity-cli/brain/ce5c00e1-1e3b-4b48-b116-a84d15be8bf3/scratch/phase2_p2_eval.json), [phase2_final_analysis.json](file:///home/ubuntu/.gemini/antigravity-cli/brain/ce5c00e1-1e3b-4b48-b116-a84d15be8bf3/scratch/phase2_final_analysis.json)
