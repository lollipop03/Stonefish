# Stonefish Stage 1–3 Campaign Report (`2026-12-18`)

**Scope & Owner Spec (`<=4★` Inclusive, Map `dangerLevel` + `E2->M3`):**  
All headline solver metrics follow the owner's specification in [SPEC.md](file:///home/ubuntu/Stonefish/artifacts/ref/SPEC.md): operator rarity `<=4★` inclusive, per-map `dangerLevel` investment (`--stage-levels`, `equip_level=0`, `favor_percent=100`), `skill_level=7` on `E0/E1` and **`M3` (`skill_level=10`) unlocked when `dangerLevel >= E2`**, primary `3★` clear, secondary minimum Stonefish interactive clicks (`DEPLOY + REDEPLOY + SKILL + RETREAT`), and exact Python `battle_sim` (`dt=0.25s`, `guard_premature_hold=True`) as truth oracle.

`real:lowstar-val` (`val-12`, incl. P1 and P2 pools `101..505`) remains **frozen as a selection/sanity set only**. All generalisation numbers headline the two uncontaminated held-out sets: `real:easy-holdout` (44 maps) and `real:hard-val` (20 maps).

---

## 1. Executive Comparison: Cycle B (`v4`) vs Post-Stage-1/2 (`v5`)

> *Note:* Comparing `v5` against `v4` reflects the combined effect of Stage 1 (C++ parity fixes, `META_DIM=32` phase/level features, `E2->M3` on E2 maps) and Stage 2 (clean hygiene MAA seeding + 2 outer rounds of P1/P2 ReST-EM and `SquadSelectorTransformer` REINFORCE co-training).

| Held-Out Gate | Cycle B `v4` Baseline (Exact Py `hyb24_m6` / P2) | Stage 1–3 `v5` (`v5_cotrain_policy.last` + `v5_squad_xfmr_rl.best`) | `v5` vs `v4` Paired / Notes |
|---|---|---|---|
| **P1 `easy-holdout` (44)** (`E0=30, E1=14, E2=0`) | Portfolio **`12/44` (`27.3%`)**, best single `9/44` (`20.4%`), `W=31.8%`, `clr=30/44` (`68.2%`), pruned med `7.0` (`mean 7.50`, `n=12` certs) | Portfolio **`12/44` (`27.3%`)**, best single `6/44` (`13.6%`), `W=30.7%`, `clr=29/44` (`65.9%`), pruned med **`7.0`** (`mean 7.75`, `n=12` certs) | Paired `3★`: `both=6, v5_only=6, v4_only=6`, **McNemar `p=1.0000`** (`0/44` E2 maps) |
| **P1 `hard-val` (20)** (`E0=0, E1=8, E2=12`) | Portfolio **`2/20` (`10.0%`)**, best single `2/20`, `W=10.0%`, `clr=2/20`, pruned med `9.0` (`n=2` certs), `SL7` across all maps | Portfolio **`0/20` (`0.0%`)**, best single `0/20`, `W=5.0%`, `clr=2/20` (`10.0%`, `R8-4` `2★`, `12-8` `2★`), `M3 (SL10)` on `12/20` E2 maps | Paired `3★`: `both=0, v5_only=0, v4_only=2`, **McNemar `p=0.5000`**; `v5` had `SL10` power on `12/20` maps (incl. `R8-4, 12-8`) yet scored `0/20` |
| **P2 `easy-holdout` `K=1`** (`gate_eval` C++, 3 draws `101,202,303`) | Mean `3★=2.3%`, best-per-map `4.5%`, **`W=3.0%`** | Mean `3★=3.0%`, best-per-map **`6.8%`** (`3/44`), **`W=3.8%`** | `+0.8pp W` (`+0.7pp` mean `3★`) over 3 draws × 44 maps; **not statistically demonstrated** (binomial SE `~±2.5pp` at `n=44`) |
| **P2 `easy-holdout` `hyb16_m6`** (Exact Py, draw `101`) | `1/44` `3★`, `0/44` `2★`, `6/44` `clr`, `W=2.3%` | `1/44` `3★`, `1/44` `2★`, `6/44` `clr`, **`W=3.4%`** | `+1.1pp W` (`+1` `2★` map, draw `101` only; within single-draw noise at `n=44`) |
| **P2 `hard-val` `K=1` & `hyb16_m6`** | `0/20`, `W=0.0%`, `0` clears (`K=1`) | `0/20`, `W=0.0%`, `0` clears (`K=1` & `hyb16_m6`) | Unchanged (`0%`) |

### 1.1 `2×2` Human `<=4★` Guide Corpus Intersections (`v5` vs `v4`)

Filter definitions (all exclude Challenge-Mode `difficulty == 2`): **Broad (`18/44` on `easy-holdout`)** requires all fixed `opers` `<=4★` and every optional `group` to contain at least one `<=4★` operator (allowing `>4★` alternatives in the same `group`); **Strict (`13/44` on `easy-holdout`, `4/20` on `hard-val`)** requires `n_opers > 0`, zero unknown operator names, and every operator in both `opers` and `groups` `<=4★`.

| Split | `\|Solved 3★\|` (`v5` / `v4`) | `\|Human <=4★\|` | `\|Both\|` (`v5` / `v4`) | `\|Solver Only\|` (`v5` / `v4`) | `\|Human Only\|` (`v5`) | `\|Neither\|` (`v5`) |
|---|---|---|---|---|---|---|
| **`easy-holdout` (44)** (broad scan) | `12` / `12` | `18` | `6` (`GT-1, GT-4, NL-1, OF-1, S2-1, S2-8`) / `4` | **`6`** (`CB-2, MB-3, NL-2, NL-3, RI-1, RI-4`) / `8` | `12` | `20` |
| **`hard-val` (20)** (strict `<=4★`) | `0` / `2` | `4` (`CE-6, GT-6, OF-7, SK-5`) | `0` / `0` | `0` / `2` (`R8-4, 12-8`) | `4` | `16` |

---

## 2. Stage 1 Summary (`0d70992` — Spec, `E2->M3`, C++ Parity, Certificates)

1. **Owner Decisions `Q1–Q3` & `E2->M3` Unlock ([SPEC.md](file:///home/ubuntu/Stonefish/artifacts/ref/SPEC.md), [level_policy.py](file:///home/ubuntu/Stonefish/src/level_policy.py)):**
   - Added `SKILL_LEVEL_E2 = 10` and `effective_skill_level(phase)` (`10` when `phase >= 2`, `7` on `E0/E1`).
   - Exact `dangerLevel` split breakdown:
     - `real:easy-holdout` (44): `E0=30, E1=14, E2=0` (`0` maps reach `E2`, so `E2->M3` does not change `easy-holdout`).
     - `real:lowstar-val` (12): `E0=8, E1=4, E2=0`.
     - `real:hard-val` (20): `E0=0, E1=8, E2=12` (`7-6, 7-14, R8-4, R8-9, 10-8, 11-8, 12-8, LS-6, CE-6, SK-5, RI-8, MB-EX-6`).
2. **C++/Python Rollout Parity Port ([fast_sim.cpp](file:///home/ubuntu/Stonefish/src/fast_sim.cpp), [fast_sim.py](file:///home/ubuntu/Stonefish/src/fast_sim.py)):**
   - Ported dynamic wave gating (`WaveMeta`, snapshot save/restore), `+0.35` ranged & `+0.08` splash range tolerances, `(taunt_level, deploy_seq)` aggro + `multi_target_count`, enemy `hit_count`, `def_ignore_pct`, `res_ignore_flat`, `dmg_reduction`, `skill_dmg_reduction`, `dodge_prob`, `innate_stealth`, `skill_stealth`, `global_regen_hps`, and fixed ally splash loop.
   - **60-guide exact-star parity re-probe:** jumped from **`47/60 (78.3%)` -> `51/60 (85.0%)`** (`lowstar-train 28/34`, `lowstar-val 10/12`, **`hard-val 13/14 = 92.9%`**; fixed `0-2, 0-8, CA-1, CA-2`). True-`dangerLevel` `3★` guide reproduction stayed `15/60 (25.0%)` because only `CE-6` and `SK-5` in that 60-guide probe are `E2`.
3. **Explicit `(phase, level)` Features & Certificate Backend Identity ([rl_model.py](file:///home/ubuntu/Stonefish/src/rl_model.py), [rl_env.py](file:///home/ubuntu/Stonefish/src/rl_env.py), [click_pruner.py](file:///home/ubuntu/Stonefish/src/click_pruner.py)):**
   - Extended `META_DIM` `30 -> 32` (`meta[30]=phase/2.0`, `meta[31]=level/90.0`).
   - Every `.cert.json` now records `backend_identity`: `battle_sim_sha256: "c46206d18ca4"`, `fast_sim_cpp_sha256: "beae892bf330"`, `gamedata_commit: "50489b289cc4"`.

---

## 3. Stage 2 Summary (`9e027ec` — Joint Policy + Squad-Selector RL Co-Training)

Trained on **77 split-disjoint train maps** (`65` from `real:lowstar-train` + `real:easy-ch56`, plus `12` non-frozen `real:hard-train` maps; zero overlap with frozen holdouts):

- **Stage 2A (Clean Hygiene MAA Import):** `max_steps <= 32, max_wait <= 50%` admitted **`4` eps (`3/65` stages)** and rejected **`19`** WAIT-heavy guides (eliminating the prior passivity collapse).
- **Stage 2B (Outer R1 Policy ReST-EM `v5_cotrain_r1`, 5 rounds, P1 `SquadSelector` + P2 `--p2-template` mix):**
  - `resume-K1`: `13/77 (16.9%)` -> `R1`: `18.2%` (`buf=63, 24/77`) -> **`R5`: `20.8%` (`16/77`), `buf=120 (27/77)`, `clk=3.3`**.
- **Stage 2C (Outer R1 `SquadSelectorTransformer` REINFORCE RL `v5_squad_xfmr_rl_r1`, 3 rounds):**
  - Lifted greedy train `3★`: **`15/77 -> 22/77` (`clr=27/77`, `rew=0.9581`)**.
- **Stage 2D (Outer R2 Policy ReST-EM `v5_cotrain_policy`, 4 rounds):**
  - `resume-K1`: `22/77 (28.6%)` -> `R1`: `28.6%` (`buf=60, 26/77`) -> **`R2` peak: `31.2%` (`24/77`)**, `buf=81` -> `R4`: `28.6%` (`22/77`), `buf=107 (27/77)`, `clk=3.8`.
- **Stage 2E (Outer R2 `SquadSelectorTransformer` REINFORCE RL `v5_squad_xfmr_rl`, 3 rounds):**
  - Greedy train `3★`: `22/77 -> R2 18/77 -> peak R3 23/77 (29.9%, clr=27/77, rew=1.0275)` (final eval: `22/77, clr=29/77, rew=1.033`).

### 3.1 `val-12` Selection-Set Comparison (NOT Held-Out, Exact-Py `hyb16_m6`)

Deterministic selection key `(p1_s3 + p2_s3, p1_W + p2_W, -p1_mean_clicks_3star)`:

| Candidate `(Policy + Squad)` | `p1_squad_xfmr` (`n=12`, pool `0`) | `p2_template_3draw` (`n=36`, pools `101,202,303`) | Selected? |
|---|---|---|---|
| Cycle B `v4` Baseline (`v4_p1_4star_s1` + `v4_squad_xfmr`) | `3/12` (`25.0%`), `s2=1`, `clr=5`, `W=29.2%`, `clk=18.00` | `7/36` (`19.4%`), `s2=0`, `clr=14`, `W=19.4%`, `clk=18.57` | Reference |
| `v5_r1` (`v5_cotrain_r1.best` + `v5_squad_xfmr_rl_r1.best`) | `2/12` (`16.7%`), `s2=1`, `clr=5`, `W=20.8%`, `clk=18.00` | `3/36` (`8.3%`), `s2=2`, `clr=11`, `W=11.1%`, `clk=16.67` | — |
| `v5_r2_best` (`v5_cotrain_policy.best` + `v5_squad_xfmr_rl.best`) | `3/12` (`25.0%`), `s2=1`, `clr=5`, `W=29.2%`, `clk=17.67` | `3/36` (`8.3%`), `s2=0`, `clr=10`, `W=8.3%`, `clk=18.67` | — |
| **`v5_r2_last` (`v5_cotrain_policy.last` + `v5_squad_xfmr_rl.best`)** | **`3/12` (`25.0%`), `s2=0`, `clr=7`, `W=25.0%`, `clk=17.33`** | **`4/36` (`11.1%`), `s2=2`, `clr=13`, `W=13.9%`, `clk=18.50`** | **Winner** |

---

## 4. Stage 3 Uncontaminated Held-Out Breakdown (`v5_r2_last`)

### 4.1 P1 Fixed `M=4` Portfolio (`hyb24_m6`, Exact Python, `guard_premature_hold=True`)

| Split | Arm | `3★` | `clr` | `W` | Raw `3★` Clicks (Med / Range) | Pruned `3★` Clicks |
|---|---|---:|---:|---:|---|---|
| `easy-holdout` (44) | `p1_auto` | `5/44` (`11.4%`) | `21/44` | `14.8%` | med `18.0` (`14..21`, `mean 17.80`) | — |
| `easy-holdout` (44) | `p1_aoe_phys` | `6/44` (`13.6%`) | `21/44` | `15.9%` | med `17.5` (`9..21`, `mean 16.17`) | — |
| `easy-holdout` (44) | `p1_arts_heavy` | `4/44` (`9.1%`) | `16/44` | `11.4%` | med `18.0` (`18..19`, `mean 18.25`) | — |
| `easy-holdout` (44) | `squad_xfmr_greedy` | `6/44` (`13.6%`) | `24/44` | `15.9%` | med `17.0` (`14..21`, `mean 17.33`) | — |
| **`easy-holdout` (44)** | **Fixed `M=4` Portfolio** | **`12/44` (`27.3%`, `+6`)** | **`29/44` (`65.9%`)** | **`30.7%`** | **med `17.5` (`9..19`, `mean 16.67`)** | **med `7.0` (`-60.0%`), `mean 7.75` (`-53.5%`), `3..14`, `Q1=6, Q3=9.25` (`n=12`)** |
| `hard-val` (20) | `p1_auto` | `0/20` | `1/20` (`R8-4` `2★`) | `2.5%` | — | — |
| `hard-val` (20) | `p1_aoe_phys` | `0/20` | `0/20` | `0.0%` | — | — |
| `hard-val` (20) | `p1_arts_heavy` | `0/20` | `1/20` (`R8-4` `1★`) | `0.0%` | — | — |
| `hard-val` (20) | `squad_xfmr_greedy` | `0/20` | `2/20` (`12-8` `2★`, `R8-4` `1★`) | `2.5%` | — | — |
| **`hard-val` (20)** | **Fixed `M=4` Portfolio** | **`0/20` (`0.0%`)** | `2/20` (`10.0%`) | `5.0%` | — | `0` certs (`d=1` on `R8-4` & `12-8`) |

- **`12` verified `0.25s` SHA-256 certificates** saved to `artifacts/ref/certs/v5_easy_holdout/` (`CB-2, GT-1, GT-4, MB-3, NL-1, NL-2, NL-3, OF-1, RI-1, RI-4, S2-1, S2-8`).
- **Exact paired two-sided McNemar tests for `v5` portfolio gain (`easy-holdout-44`, `n=44`):** fixed `M=4` portfolio (`12/44`) vs `squad_xfmr_greedy (6)` (`b=6, c=0, p=0.0312`), vs `p1_aoe_phys (6)` (`b=6, c=0, p=0.0312`), vs `p1_auto (5)` (`b=7, c=0, p=0.0156`), vs `p1_arts_heavy (4)` (`b=8, c=0, p=0.0078`).
- Click reductions are measured in identical Stonefish interactive-click units (`DEPLOY + REDEPLOY + SKILL + RETREAT`).

### 4.2 Held-Out P2 (`--p2-template`) Results

- **`easy-holdout` (44), `gate_eval` `K=1` C++ (3 draws `101, 202, 303`):** `101`: `2.3%` `3★` / `W=2.3%`; `202`: `4.5%` `3★` / `W=5.7%`; `303`: `2.3%` `3★` / `W=3.4%`; **mean `3★=3.0%`, mean `W=3.8%`, best-per-map `3/44 = 6.8%` (`DH-2, OF-1, RI-1`)** ([gate_p2_easyhold_v5.json](file:///home/ubuntu/Stonefish/artifacts/ref/gate_p2_easyhold_v5.json)).
- **`easy-holdout` (44), `hyb16_m6` exact Python (draw `101`):** `1/44` `3★`, `1/44` `2★`, `6/44` clear (`13.6%`), **`W=3.4%`**, `mean_clicks=15.18`.
- **`hard-val` (20), `gate_eval` `K=1` C++ (3 draws) & `hyb16_m6` exact Python:** `0/20` clears, `0.0%` `3★`, `W=0.0%` ([gate_p2_hardval_v5.json](file:///home/ubuntu/Stonefish/artifacts/ref/gate_p2_hardval_v5.json)).

---

## 5. Verification & Scientific Takeaways

- **Regression Suite (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`):** `tests/test_fast_sim_parity.py`, `tests/test_squad_selector_rl.py`, `tests/test_click_pruner.py`, `tests/test_p2_sampler.py`, `tests/test_stage_levels_and_p1_squad.py` -> **`11 passed in 464.49s (0:07:44)`** (`0 failed, 0 skipped`).
- **Why `E2->M3` didn't move held-out `3★` (and why the `v4`/`v5` `hard-val` comparison is asymmetric):** `0/44` `easy-holdout` maps reach `E2`, so `E2->M3` could not help `easy-holdout`. Conversely, `v5` had **strictly higher operator skill power** (`SL10 / M3`) than Cycle B `v4` (`SL7`) on `12/20` `hard-val` maps (including `R8-4` and `12-8`), yet still scored `0/20` `3★` (`2/20` `2★`), reinforcing that `M3` alone does not overcome early tactical leaks or DPS/healing deficits without stronger RL generalization.
- **Unablated hypothesis on the `9/44 -> 6/44` single-arm dip:** Co-training pushed train `3★` from `13/77` to peak `24/77 (31.2%)` (`23/77` under greedy Squad RL) without collapsing clicks (`clk=3.3–3.8`), and P2 `easy-holdout` ticked upward slightly (`K=1`: `W 3.0% -> 3.8%`; `hyb16`: `2.3% -> 3.4%`, not statistically demonstrated at `n=44`, binomial SE `~±2.5pp`), **while** held-out P1 `squad_xfmr_greedy` moved `9/44 -> 6/44` (`easy-holdout`) and `2/20 -> 0/20` (`hard-val`). Leading **unablated hypothesis**: `SquadSelectorTransformer` REINFORCE overfit to the `77` train maps — however, Stage 1 also changed `META_DIM` (`30 -> 32`) and C++ rollout mechanics, and no single-factor ablation isolates which change caused the `3`-map shift.
- **Untested next hypotheses (pending true-level validation):** Now that C++/Python parity is `85.0%` (`92.9%` on `hard-val` guides) and REINFORCE closed-loop squad training is operational, test KL-to-prior / entropy regularization + broader split-disjoint map coverage to curb train-map overfitting, and separately evaluate whether scaling policy width (`small` / `hybrid_gnn_attn` — untested at true map levels, as earlier capacity runs used pre-fix `E2-max`) improves held-out `W` and `3★`.
