# Stonefish Phase 1 Report: Failure-Driven Targeted Offline Search (`2026-12-18`)

**Scope & Owner Spec (`<=4★` Inclusive, Map `dangerLevel` + `E2->M3`):**  
All headline solver metrics follow [SPEC.md](file:///home/ubuntu/Stonefish/artifacts/ref/SPEC.md): operator rarity `<=4★` inclusive, per-map `dangerLevel` investment (`--stage-levels`, `equip_level=0`, `favor_percent=100`), `skill_level=7` on `E0/E1` and `skill_level=10` (`M3`) when `dangerLevel >= E2`, primary `3★` clear, secondary minimum Stonefish interactive clicks (`DEPLOY + REDEPLOY + SKILL + RETREAT`), and exact Python `battle_sim` (`dt=0.25s`, `guard_premature_hold=True`) as truth oracle.

`real:lowstar-val` (`val-12`, incl. P1 and P2 pools `101..505`) remains **frozen as a selection/sanity set only**. All generalization metrics headline the two uncontaminated held-out sets: `real:easy-holdout` (`44` maps: `E0=30, E1=14, E2=0`) and `real:hard-val` (`20` maps: `E0=0, E1=8, E2=12`).

---

## 1. Executive Summary: Phase 1 Targeted Search vs Prior Baselines

Phase 1 adds **zero-retraining failure-driven targeted offline search** (`--search-mode targeted`, commits `1391b28` and `5413270`) on top of the existing frozen `v4` policy + squad checkpoints (`v4_p1_4star_s1.best.pt` + `v4_squad_xfmr.best.pt`, selected deterministically on `val-12`).

| Held-Out Gate | Cycle B `v4` Baseline (`hyb24_m6` / P2) | Stage 1–3 `v5` (`hyb24_m6` / P2) | **Phase 1 `v4` Targeted (`K=48` P1 / `K=32` P2, Exact Py)** | Paired Test / Key Delta |
|---|---|---|---|---|
| **P1 `easy-holdout` (44)** (`E0=30, E1=14, E2=0`) | Portfolio `12/44` (`27.3%`), best single `9/44` (`20.5%`), `W=31.8%`, `clr=30/44` (`68.2%`), pruned med `7.0` (`mean 7.50`, `n=12`) | Portfolio `12/44` (`27.3%`), best single `6/44` (`13.6%`), `W=30.7%`, `clr=29/44` (`65.9%`), pruned med `7.0` (`mean 7.75`, `n=12`) | **Portfolio `13/44` (`29.5%`)**, best single `9/44` (`20.5%`, `p1_auto`), **`W=35.2%`**, **`clr=32/44` (`72.7%`)**, pruned med `8.0` (**`mean 7.38`**, `2..12`, `n=13` certs) | New highs on `3★`, `W`, `clr`, mean pruned clicks; solves brand-new `S2-5`. Paired `3★` McNemar vs `v4`: `b=3, c=2, p=1.0000`; vs `v5`: `b=5, c=4, p=1.0000`. |
| **P1 `hard-val` (20)** (`E0=0, E1=8, E2=12`) | Portfolio `2/20` (`10.0%`), best single `2/20`, `W=10.0%`, `clr=2/20`, pruned med `9.0` (`n=2`, `SL7` pre-M3) | Portfolio `0/20` (`0.0%`), `W=5.0%`, `clr=2/20` (`M3` on 12 E2 maps) | **Portfolio `2/20` (`10.0%`, `R8-4, 12-8`)**, `W=10.0%`, `clr=2/20`, pruned med/mean **`8.5`** (`8..9`, `n=2` certs, `M3` on 12 E2 maps) | Matches `v4` (`p=1.0000`), lifts `p1_arts_heavy` `1/20 -> 2/20`, cuts pruned clicks `9.0 -> 8.5`. Paired vs `v5`: `b=2, c=0, p=0.5000`. |
| **P2 `easy-holdout` (44, 3 draws `101,202,303` = 132 runs)** | `K=1` C++: mean `3★=2.3%` (`3/132`), best `4.5%`, `W=3.0%` | `K=1` C++: mean `3★=3.0%` (`4/132`), best `6.8%`, `W=3.8%` | **`targeted K=32` Exact Py: mean `3★=9.1%` (`12/132`), best `15.9%` (`7/44`), `W=11.0%`, `clr=31.1%` (`41/132`)** | **`3.6×` `W` over `v4 K=1` (`2.9×` over `v5 K=1`)**. Paired 132-pair `3★` McNemar: **`p=0.0225` vs `v4 K=1`** (`b=11, c=2`), **`p=0.0386` vs `v5 K=1`** (`b=10, c=2`) — statistically significant (`p < 0.05`). |
| **P2 `easy-holdout` (draw `101`, Exact Py search)** | `hyb16_m6`: `1/44` `3★` (`OF-1`), `0` `2★`, `6/44` `clr`, `W=2.3%` | `hyb16_m6`: `1/44` `3★`, `1` `2★`, `6/44` `clr`, `W=3.4%` | **`targeted K=32`: `3/44` `3★` (`OF-1, RI-1, RI-4`), `1` `2★` (`GT-2`), `10/44` `clr` (`22.7%`), `W=8.0%`** | **`3.5×` `W`** over `v4 hyb16` (`2.3×` over `v5 hyb16`); draw `101` paired `3★` McNemar vs `v4 hyb16`: `b=2, c=0, p=0.5000`. |
| **P2 `hard-val` (20, draw `101`)** | `0/20`, `W=0.0%` (`K=1`) | `0/20`, `W=0.0%` (`K=1` & `hyb16`) | `0/20`, `W=0.0%`, `0` clears (`targeted K=32`, Exact Py) | Unchanged (`0%`); random `<=4★` squads remain stat-blocked on hard maps. |

> *Note on `hard-val` skill power:* Cycle B `v4` ran before Stage 1's `E2->M3` unlock (`SL7` on all maps), whereas Stage 3 `v5` and Phase 1 `v4` run on the current `SPEC.md` (`SL10 / M3` on the `12/20` E2 `hard-val` maps). `0/44` `easy-holdout` maps are `E2`, so all `easy-holdout` comparisons have identical operator investment.

---

## 2. Phase 1 Implementation Overview

1. **Zero-Physics-Change C++ First-Failure Diagnostics (`1391b28`):**
   - Added `struct CFailDiag` and `rt_get_fail_diag` to [fast_sim.cpp](file:///home/ubuntu/Stonefish/src/fast_sim.cpp) (saved/restored inside `SimSnapshot` so rollbacks never leak stale diagnostics). Captures the exact first leak or first non-helper ally death: `(kind, route_idx, ally_u, row, col, enemy_fly, enemy_stealth, fail_time, enemy_def, enemy_res, enemy_hp_rem, enemy_max_hp)`.
   - Bound through [fast_sim.py](file:///home/ubuntu/Stonefish/src/fast_sim.py) (`InteractiveSimSession.get_fail_diag()`) and [rl_env.py](file:///home/ubuntu/Stonefish/src/rl_env.py) (`TacticalDeploymentEnv.get_fail_diag()`).
2. **Failure-Driven Targeted Offline Search (`1391b28`, tuned `5413270`):**
   - Implemented [targeted_search.py](file:///home/ubuntu/Stonefish/src/targeted_search.py) and wired `--search-mode targeted` into [rl_train.py](file:///home/ubuntu/Stonefish/src/rl_train.py) and [main.py](file:///home/ubuntu/Stonefish/src/main.py):
     - **Phase A (Diverse Opening Portfolio):** Allocates `~35%` of budget (`max(6, min(14, round(0.35 * K)))` in `v1.1`) across greedy + temperature-varied prefix openings with `frontier_size = 4` priority frontier.
     - **Phase B (Iterative Multi-Failure Rollback Repair):** Rewinds to the decision step immediately preceding `fail_time` (`fail_time - 2.0s` / `4.0s`) and proposes targeted interventions informed by `FailDiag` + route geometry + policy log-probs (blocking/anti-air/anti-stealth/arts/physical/medic/skill/DP-wait escapes). Chains fixes across successive failure waves.
     - **Phase C (`1★/2★` Micro-Repair):** On cleared near-misses (`leaks <= 2` or `ally_deaths <= 2`), tests timed save-retreat (`fail_time - 1.5s`), facing flips, and timed early skill casts before inline exact-Python `battle_sim` certification (early-exiting on the first verified `3★`).
3. **E2 Certificate Metadata Fix ([click_pruner.py](file:///home/ubuntu/Stonefish/src/click_pruner.py), [test_click_pruner.py](file:///home/ubuntu/Stonefish/tests/test_click_pruner.py)):**
   - Replaced hardcoded `"skill_level": 7` in `write_verified_certificate()` with `effective_skill_level(danger_level[0])`, so `E2` stage certificates (`R8-4.cert.json`, `12-8.cert.json`) accurately record `"skill_level": 10` (`M3`) alongside the simulation's true investment.

---

## 3. `val-12` Selection-Set Ablation (Selection / Sanity Only — NOT Held-Out)

All `val-12` runs are exact-Python verified (`guard_premature_hold=True`, `--stage-levels`). Initial `v1.0` (`open_target = max(3, K // 6)`) starved opening diversity at `K=24` (`p1_auto` `1/12`); tuning `v1.1` (`open_target = 35%`, `frontier_size = 4`, commit `5413270`) beat `hybrid K=24` at equal budget (`4/12` vs `3/12` 2-arm union; `W=37.5%` vs `25.0%` on `squad_xfmr`).

| Budget / Variant | Checkpoint | Arm / Mode | `3★` | `2★` | `clr` | `W` | Elapsed | `3★` Codes |
|---|---|---|---:|---:|---:|---:|---:|---|
| `K=24` (`hybrid`) | `v4` | `p1_auto` | `3/12` (`25.0%`) | `0` | `7/12` | `25.0%` | `289.8s` | `0-5, 2-4, LS-3` |
| `K=24` (`hybrid`) | `v4` | `squad_xfmr` | `3/12` (`25.0%`) | `0` | `5/12` | `25.0%` | `207.2s` | `0-5, 2-4, LS-3` |
| `K=24` (`hybrid`) | `v4` | `p2_tpl (101)` | `1/12` (`8.3%`) | `1` | `4/12` | `12.5%` | `92.0s` | `0-5` |
| `K=24` (`targeted v1.0`) | `v4` | `p1_auto` | `1/12` (`8.3%`) | `1` | `6/12` | `12.5%` | `123.6s` | `0-5` |
| `K=24` (`targeted v1.0`) | `v4` | `squad_xfmr` | `3/12` (`25.0%`) | `2` | `6/12` | `33.3%` | `127.2s` | `0-5, 0-11, 1-4` |
| `K=24` (`targeted v1.0`) | `v4` | `p2_tpl (101)` | `1/12` (`8.3%`) | `0` | `4/12` | `8.3%` | `255.6s` | `0-5` |
| **`K=24` (`targeted v1.1`)** | **`v4`** | **`p1_auto`** | **`3/12` (`25.0%`)** | `0` | `5/12` | `25.0%` | `574.2s` | `0-5, 1-4, 2-4` |
| **`K=24` (`targeted v1.1`)** | **`v4`** | **`squad_xfmr`** | **`4/12` (`33.3%`)** | **`1`** | `6/12` | **`37.5%`** | `810.5s` | **`0-5, 0-11, 1-4, 2-4`** |
| `K=48` (`targeted v1.0`) | `v4` | `p1_auto` / `squad_xfmr` | `3/12` / `4/12` (**union `5/12`**) | `2` / `1` | `6` / `6` | `33.3%` / `37.5%` | `223.6s` / `257.9s` | `0-5, 0-11, 1-4, 2-4, LS-3` |
| `K=32` (`targeted v1.0`) | `v4` | `p2_3draw` (`101,202,303`) | `4/36` (`11.1%`) | `1` | `13/36` | `12.5%` | `562.2s` | `0-5 (×3), 2-4` |
| `K=48` (`targeted v1.0`) | `v5` | `p1_auto` / `squad_xfmr` | `3/12` / `2/12` (union `4/12`) | `1` / `1` | `7` / `5` | `29.2%` / `20.8%` | `211.2s` / `251.4s` | `0-5, 0-11, 1-4, 2-4` |
| `K=32` (`targeted v1.0`) | `v5` | `p2_3draw` (`101,202,303`) | `5/36` (`13.9%`) | `1` | `11/36` | `15.3%` | `396.6s` | `0-5 (×3), 1-4 (×2)` |

**Deterministic `val-12` selection for held-out evaluation:** `v4` (`p1_union=5/12` vs `v5`'s `4/12`) with `targeted v1.1` (`K=48, verify_top_m=8` for P1; `K=32, verify_top_m=6` for P2).

---

## 4. Uncontaminated Held-Out P1 Breakdown (`v4`, `targeted v1.1`, `K=48`, Exact Python)

### 4.1 Arm-by-Arm & Portfolio Results

| Split | Arm | `3★` (vs `v4 hyb24`) | `2★` | `clr` | `W` | Raw `3★` Clicks (Med / Range) | Pruned `3★` Clicks (Stonefish Units) |
|---|---|---:|---:|---:|---:|---|---|
| `easy-holdout` (44) | `p1_auto` | **`9/44` (`20.5%`)** *(was `5/44`, `b=4, c=0, p=0.1250`)* | `2` | `25/44` (`56.8%`) | `22.7%` | med `19.0` (`16..21`, `mean 18.89`) | — |
| `easy-holdout` (44) | `p1_aoe_phys` | `6/44` (`13.6%`) *(was `7/44`, `b=0, c=1, p=1.0000`)* | `2` | `26/44` (`59.1%`) | `15.9%` | med `19.5` (`18..20`, `mean 19.33`) | — |
| `easy-holdout` (44) | `p1_arts_heavy` | **`8/44` (`18.2%`)** *(was `6/44`, `b=3, c=1, p=0.6250`)* | `5` | `26/44` (`59.1%`) | `23.9%` | med `18.0` (`16..21`, `mean 18.50`) | — |
| `easy-holdout` (44) | `squad_xfmr_greedy` | `8/44` (`18.2%`) *(was `9/44`, `b=1, c=2, p=1.0000`)* | `5` | `26/44` (`59.1%`) | `23.9%` | med `19.0` (`14..21`, `mean 18.62`) | — |
| **`easy-holdout` (44)** | **Fixed `M=4` Portfolio** | **`13/44` (`29.5%`, `+4` over best single)** | — | **`32/44` (`72.7%`)** | **`35.2%`** | **med `18.0` (`14..21`, `mean 18.23`)** | **med `8.0` (`-55.6%`), `mean 7.38` (`-59.5%`), `2..12`, `Q1=5, Q3=10` (`n=13`)** |
| `hard-val` (20) | `p1_auto` | `1/20` (`5.0%`) *(was `1/20`)* | `0` | `2/20` | `5.0%` | `20` (`n=1`) | — |
| `hard-val` (20) | `p1_aoe_phys` | `1/20` (`5.0%`) *(was `1/20`)* | `0` | `2/20` | `5.0%` | `20` (`n=1`) | — |
| `hard-val` (20) | `p1_arts_heavy` | **`2/20` (`10.0%`)** *(was `1/20`)* | `0` | `2/20` | `10.0%` | med `18.5` (`18..19`, `n=2`) | — |
| `hard-val` (20) | `squad_xfmr_greedy` | `2/20` (`10.0%`) *(was `2/20`)* | `0` | `2/20` | `10.0%` | med `20.0` (`20..20`, `n=2`) | — |
| **`hard-val` (20)** | **Fixed `M=4` Portfolio** | **`2/20` (`10.0%`, `+0` over best single)** | — | `2/20` (`10.0%`) | `10.0%` | **med `18.5` (`18..19`, `mean 18.50`)** | **med/mean `8.5` (`-54.1%`), `8..9` (`n=2`)** |

- **Exact paired two-sided McNemar tests (`easy-holdout` portfolio `13/44` vs single arms):** vs `p1_auto (9)` (`b=4, c=0, p=0.1250`), vs `p1_aoe_phys (6)` (`b=7, c=0, p=0.0156`), vs `p1_arts_heavy (8)` (`b=5, c=0, p=0.0625`), vs `squad_xfmr_greedy (8)` (`b=5, c=0, p=0.0625`).
- **Paired `easy-holdout` portfolio vs prior campaigns:**
  - vs `v4 hyb24` (`13` vs `12`): `both=10`, `new_only=3` (`S2-1, S2-5, NL-2`), `old_only=2` (`CB-3, MB-1`), exact McNemar `p=1.0000`.
  - vs `v5 hyb24` (`13` vs `12`): `both=8`, `new_only=5` (`S2-2, S2-5, S2-12, GT-2, MN-2`), `old_only=4` (`S2-8, GT-4, NL-1, NL-3`), exact McNemar `p=1.0000`.
  - **`S2-5`** is a brand-new `3★` solve that neither `v4` nor `v5` hybrid search ever solved (solved via `p1_arts_heavy` and pruned `18 -> 12` clicks: `8` deploys, `1` skill, `3` retreats).

### 4.2 `2×2` Human `<=4★` Corpus Intersections (Strict & Broad Definitions)

Filter definitions (all exclude Challenge-Mode `difficulty == 2`): **Strict (`13/44` easy, `4/20` hard)** requires `n_opers > 0`, zero unknown operator names, and every operator in both `opers` and `groups` `<=4★`. **Broad (`18/44` easy, `7/20` hard)** requires all fixed `opers` `<=4★` and every optional `group` to contain at least one `<=4★` operator.

| Split & Human Filter | `\|Solved 3★\|` | `\|Human <=4★\|` | `\|Both\|` | `\|Solver Only\|` (Beating Corpus) | `\|Human Only\|` | `\|Neither\|` |
|---|---:|---:|---:|---:|---:|---:|
| **`easy-holdout` (44) — Strict** | `13` | `13` | `4` (`OF-1, S2-1, S2-5, S2-12`) | **`9`** (`CB-2, GT-1, GT-2, MB-3, MN-2, NL-2, RI-1, RI-4, S2-2`) | `9` | `22` |
| **`easy-holdout` (44) — Broad** | `13` | `18` | `6` (`GT-1, GT-2, OF-1, S2-1, S2-5, S2-12`) | **`7`** (`CB-2, MB-3, MN-2, NL-2, RI-1, RI-4, S2-2`) | `12` | `19` |
| **`hard-val` (20) — Strict** | `2` | `4` (`CE-6, GT-6, OF-7, SK-5`) | `0` | **`2`** (`12-8, R8-4`) | `4` | `14` |
| **`hard-val` (20) — Broad** | `2` | `7` (`+CA-5, DH-8, LS-6`) | `0` | **`2`** (`12-8, R8-4`) | `7` | `11` |

### 4.3 Verified `0.25s` SHA-256 Certificates (`15` Total)

All `15` certificates (`13` in [artifacts/ref/certs/phase1_easy_holdout/](file:///home/ubuntu/Stonefish/artifacts/ref/certs/phase1_easy_holdout/), `2` in [artifacts/ref/certs/phase1_hard_val/](file:///home/ubuntu/Stonefish/artifacts/ref/certs/phase1_hard_val/)) passed exact-Python replay verification and canonical SHA-256 validation, recording `backend_identity`: `battle_sim_sha256: "c46206d18ca4"`, `fast_sim_cpp_sha256: "dabd9c738bb3"`, `gamedata_commit: "50489b289cc4"`, `git_head: "5413270"`.

| Split | Stage | Winning Arm | Clicks (Before -> After) | Breakdown (`dep / rdp / sk / ret`) |
|---|---|---|---:|---|
| `easy-holdout` | `OF-1` | `p1_aoe_phys` | `18 -> 2` | `2 / 0 / 0 / 0` |
| `easy-holdout` | `GT-2` | `p1_auto` | `18 -> 4` | `4 / 0 / 0 / 0` |
| `easy-holdout` | `GT-1` | `p1_auto` | `16 -> 5` | `5 / 0 / 0 / 0` |
| `easy-holdout` | `RI-4` | `squad_xfmr_greedy` | `14 -> 5` | `5 / 0 / 0 / 0` |
| `easy-holdout` | `RI-1` | `p1_arts_heavy` | `19 -> 6` | `6 / 0 / 0 / 0` |
| `easy-holdout` | `NL-2` | `p1_auto` | `18 -> 7` | `6 / 0 / 1 / 0` |
| `easy-holdout` | `S2-2` | `p1_auto` | `20 -> 8` | `6 / 0 / 2 / 0` |
| `easy-holdout` | `CB-2` | `p1_arts_heavy` | `18 -> 8` | `6 / 0 / 2 / 0` |
| `easy-holdout` | `MB-3` | `p1_auto` | `19 -> 8` | `7 / 0 / 1 / 0` |
| `easy-holdout` | `S2-1` | `p1_arts_heavy` | `21 -> 10` | `6 / 0 / 4 / 0` |
| `easy-holdout` | `MN-2` | `p1_arts_heavy` | `17 -> 10` | `8 / 0 / 2 / 0` |
| `easy-holdout` | `S2-12` | `p1_auto` | `21 -> 11` | `8 / 0 / 2 / 1` |
| `easy-holdout` | `S2-5` | `p1_arts_heavy` | `18 -> 12` | `8 / 0 / 1 / 3` |
| `hard-val` (`E2/M3`) | `R8-4` | `p1_arts_heavy` | `19 -> 8` | `7 / 0 / 1 / 0` |
| `hard-val` (`E2/M3`) | `12-8` | `p1_arts_heavy` | `18 -> 9` | `7 / 0 / 1 / 1` |

---

## 5. Uncontaminated Held-Out P2 Breakdown (`v4`, `--p2-template`, `targeted v1.1`, `K=32`, Exact Python)

P2 draws a fresh random 12-operator squad from the role template (`2 VG + 2 G + 1 pure D + 1 heal D + 2 S + 2 C + 2 M`, with `k ~ U{0..4}` random Sup/Spec replacing slots 1:1) per seed. Offline search per drawn squad is explicitly permitted by `SPEC.md`.

| Split | Pool Seed | `3★` | `2★` | `clr` | `W` | Mean Raw Clicks | Elapsed | `3★` Codes (`2★` Codes) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `easy-holdout` (44) | `101` | `3/44` (`6.8%`) | `1` | `10/44` (`22.7%`) | `8.0%` | `17.18` | `561.5s` | `OF-1, RI-1, RI-4` (`GT-2`) |
| `easy-holdout` (44) | `202` | `4/44` (`9.1%`) | `2` | `15/44` (`34.1%`) | `11.4%` | `18.41` | `445.7s` | `GT-1, CB-2, RI-1, RI-4` (`GT-2, OF-1`) |
| `easy-holdout` (44) | `303` | `5/44` (`11.4%`) | `2` | `16/44` (`36.4%`) | `13.6%` | `16.50` | `625.7s` | `S2-2, GT-1, GT-2, RI-1, RI-4` (`S2-6, OF-1`) |
| **`easy-holdout` (44)** | **3-Draw Mean (`n=132`)** | **`9.1%` (`12/132`)** | `3.8%` (`5/132`) | **`31.1%` (`41/132`)** | **`11.0%`** | `17.36` | `1632.9s` | **Best-per-map `3★`: `7/44` (`15.9%`: `CB-2, GT-1, GT-2, OF-1, RI-1, RI-4, S2-2`)** |
| `hard-val` (20) | `101` | `0/20` (`0.0%`) | `0` | `0/20` (`0.0%`) | `0.0%` | `15.60` | `304.4s` | — |

- **Statistical significance on P2 `easy-holdout` (132 paired `(map, draw)` episodes, exact two-sided McNemar on `3★`):**
  - vs `v4 K=1` (`gate_p2_easyhold_s1.json`, `3/132` `3★`, `mean W=3.0%`): `both=1, new_only=11, old_only=2`, **`p = 0.0225` (`p < 0.05`)**.
  - vs `v5 K=1` (`gate_p2_easyhold_v5.json`, `4/132` `3★`, `mean W=3.8%`): `both=2, new_only=10, old_only=2`, **`p = 0.0386` (`p < 0.05`)**.
  - vs `v4 hyb16` exact Python on draw `101` (`1/44` `3★`, `W=2.3%` -> `3/44` `3★`, `W=8.0%`): `both=1, new_only=2, old_only=0`, `p = 0.5000` (`3.5×` `W` gain).

---

## 6. Verification & Takeaways for Phase 2

- **Final Regression Suite (`hc` pane `p1-pytest`, `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`):**  
  `.venv/bin/pytest -q tests/test_targeted_search.py tests/test_fast_sim_parity.py tests/test_click_pruner.py tests/test_p2_sampler.py tests/test_stage_levels_and_p1_squad.py` -> **`12 passed in 358.19s (0:05:58)`** (`0 failed, 0 skipped`).
- **Why Phase 1 moved P2 by `3.6×` (`p = 0.0225`) while P1 moved `+1` map (`12 -> 13/44`, `W 31.8% -> 35.2%`):**
  1. On random P2 squads, the policy's prior is out-of-distribution and leaks/dies early on solvable lanes; rolling back to `fail_time` with route/role-guided proposals repairs exactly those out-of-distribution mistakes (`3.0% -> 11.0% W`, `31.1%` clear rate across 3 draws).
  2. On P1, `p1_auto` (`5 -> 9/44`) and `p1_arts_heavy` (`6 -> 8/44`) gained strongly, pushing portfolio clear rate to **`72.7%` (`32/44`)** and solving `S2-5` for the first time — yet **19 cleared maps remain at `1★/2★`** and **12 maps still fail early (`0★`)** because the policy's factored `(unit) + (tile)` heads lack spatial lane awareness (`2D` grid topology, route choke geometry, and unit-to-tile cross-scoring).
- **Direct Motivation for Phase 2 & Phase 3:**
  - **Phase 2 (Model Architecture Upgrade):** Replace factored `unit` + `tile` logits with **Joint `(Unit × Tile)` cross-attention / bilinear scoring**, a **2D Grid CNN** encoding tile elevation/choke/range coverage, and explicit **Route/Lane tokens** so the policy directly sees which operator covers which enemy path.
  - **Phase 3 (Training Paradigm):** Pair Phase 2's spatial policy with **dense-reward PPO / GRPO + Expert Iteration** using Phase 1's `targeted` search as the offline teacher to convert the `19` cleared `1★/2★` maps into `3★` solves and lift P2 toward `25–50%+ W`.
