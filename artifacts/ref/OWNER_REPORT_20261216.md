# Stonefish Optimal-Play Research Report & Owner Decision Memo (2026-12-16)

**Scope & Protocol:** All headline evaluation metrics below follow the owner's `<=4★` inclusive, per-map `dangerLevel` (`--stage-levels`, fixed `skill_level=7`, `equip_level=0`, `favor_percent=100`) specification, verified end-to-end in exact Python `battle_sim` (`0.25s` ticks, `dt=0.25`, `guard_premature_hold=True`).

Following peer review discipline, `real:lowstar-val` (`val-12`) was frozen as a **selection/sanity set only** because checkpoints and squad heuristics were chosen using it. All generalisation claims headline the **two uncontaminated held-out gates**: `real:easy-holdout` (44 maps: S2 + side stories) and `real:hard-val` (20 maps).

---

## 1. Executive Summary & Headline Uncontaminated Gates

| Gate / Policy Mode | Single-Arm `K=1` | Single-Arm `hyb24_m6` (Exact Py) | Fixed `M=4` Portfolio `hyb24_m6` (Exact Py) | Portfolio `W` | Clear Rate | Pruned `3★` Clicks (Med / Mean) | Human `<=4★` Corpus | Owner Target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **P1 `easy-holdout` (44 maps)** | `2/44` (`4.5%`, `zoot+p1_auto` C++) | `9/44` (`20.4%`, `squad_xfmr_greedy`) | **`12/44` (`27.3%`)** | **`31.8%`** | `30/44` (`68.2%`) | **`7.0`** / `7.50` (`3..13`) | `13/44` (`29.5%`) | `100%` `3★` |
| **P1 `hard-val` (20 maps)** | `<=1/20` (`<=5.0%`) | `2/20` (`10.0%`, `squad_xfmr_greedy`) | **`2/20` (`10.0%`)** | **`10.0%`** | `2/20` (`10.0%`) | **`9.0`** / `9.00` (`8..10`) | `4/20` (`20.0%`) | `75%` `3★` |
| **P2 `easy-holdout` (44 maps)** | `W=3.0%` (`s1`, 3 draws) | `W=2.3%` (`1/44 3★, 6/44 clr`, draw `101`) | N/A (random squad) | `2.3%–3.0%` | `13.6%` (`6/44`) | — | — | `80%` `W` |
| **P2 `hard-val` (20 maps)** | `W=0.0%` (`0/20 clr`, 3 draws) | — | N/A (random squad) | `0.0%` | `0.0%` (`0/20`) | — | — | `60%` `W` |

**Three headline takeaways:**
1. **Search + Learned Squad Selection + Fixed Portfolio work together:** On untouched `easy-holdout-44`, the 75k-param `SquadSelectorTransformer` (`checkpoints/v4_squad_xfmr.best.pt`) scored `9/44 (20.4%)` under `hyb24_m6`, outperforming all three hand-authored `p1_squad` archetypes (`5/44` to `7/44`). Combining all 4 fixed a-priori squad arms (`p1_auto`, `p1_aoe_phys`, `p1_arts_heavy`, `squad_xfmr_greedy`) reached **`12/44 (27.3%)` exact-Python `3★`** (`+3` maps over best single arm, `+7` maps / `2.4×` over `p1_auto`) and **`30/44 (68.2%)` clear**, nearly matching the `13/44 (29.5%)` human `<=4★` corpus count (`12` verified `0.25s` JSON certificates written).
2. **Backward Click Pruning cuts clicks by ~61%, matching human click economy:** Raw RL+search solutions averaged `17.67` interactive clicks (`median 18.0`, vs MAA human median `6–7`). Exact-Python backward pruning (`src/click_pruner.py`: `REDEPLOY -> leaf RETREAT -> whole-op drop -> SKILL last`) reduced certified `3★` clicks to **median `7.0` (`mean 7.50`, `Q1=5.75`, `Q3=9.25`, `min=3`, `max=13`)** on `easy-holdout-44` (`val-12`: `18.0 -> 6.0`; `hard-val-20`: `17.5 -> 9.0`), with zero loss of `3★`.
3. **Stat caps & C++ rollout fidelity are the binding constraints:** Human `<=4★` guide replay dropped from `36/60 (60.0%)` at `E2 max` to `15/60 (25.0%)` at true map levels + `SL7` (`0/14` on `hard-val`). Under these caps, `P1-hard` (`2/20` solver vs `4/20` human vs `75%` target) and `P2` (`W=2.3–3.0%` on holdout vs `80%` target) cannot be closed by search alone.

---

## 2. Clean Decomposition: Search vs Learned Squad vs Portfolio (`C1–C3`)

All exact-Python runs below use policy `checkpoints/v4_p1_4star_s1.best.pt`, `SquadSelectorTransformer` `checkpoints/v4_squad_xfmr.best.pt`, `search_k=24`, `search_mode="hybrid"`, `verify_top_m=6`, `guard_premature_hold=True`:

### 2.1 Uncontaminated Held-Out Gates (`easy-holdout-44` and `hard-val-20`)

| Split | Arm | Exact-Py `3★` | `clear` | `W` | Clicks Before Prune | Clicks After Prune |
|---|---|---:|---:|---:|---|---|
| `easy-holdout` (44) | `p1_auto` | `5/44` (`11.4%`) | `26/44` (`59.1%`) | `19.3%` | med `20.0` (`12..21`) | — |
| `easy-holdout` (44) | `p1_aoe_phys` | `7/44` (`15.9%`) | `24/44` (`54.5%`) | `18.2%` | med `19.0` (`17..20`) | — |
| `easy-holdout` (44) | `p1_arts_heavy` | `6/44` (`13.6%`) | `24/44` (`54.5%`) | `20.4%` | med `17.5` (`13..19`) | — |
| `easy-holdout` (44) | `squad_xfmr_greedy` | **`9/44` (`20.4%`)** | `25/44` (`56.8%`) | **`21.6%`** | med `19.0` (`12..21`) | — |
| **`easy-holdout` (44)** | **Fixed `M=4` Portfolio** | **`12/44` (`27.3%`, `+3`)** | **`30/44` (`68.2%`)** | **`31.8%`** | **med `18.0`** (`mean 17.67`) | **med `7.0` (`3..13`, `mean 7.50`)** |
| `hard-val` (20) | `p1_auto` | `1/20` (`5.0%`) [`R8-4`] | `2/20` | `7.5%` | `19` | — |
| `hard-val` (20) | `p1_aoe_phys` | `1/20` (`5.0%`) [`R8-4`] | `1/20` | `5.0%` | `17` | — |
| `hard-val` (20) | `p1_arts_heavy` | `1/20` (`5.0%`) [`12-8`] | `2/20` | `7.5%` | `18` | — |
| `hard-val` (20) | `squad_xfmr_greedy` | **`2/20` (`10.0%`)** [`R8-4, 12-8`] | `2/20` | **`10.0%`** | `19, 20` | — |
| **`hard-val` (20)** | **Fixed `M=4` Portfolio** | **`2/20` (`10.0%`, `+0`)** | `2/20` (`10.0%`) | `10.0%` | med `17.5` (`17..18`) | **med `9.0` (`8..10`, `mean 9.00`)** |

*Solved `3★` maps on `easy-holdout-44`:* `S2-2, S2-12, GT-1, GT-2, OF-1, CB-2, CB-3, MB-1, MB-3, MN-2, RI-1, RI-4` (`12` verified `.cert.json` files in `artifacts/ref/certs/easy_holdout/`). Notice `squad_xfmr_greedy` wins on both `easy-holdout-44` (`9/44`) and `hard-val-20` (`2/20`), and on `hard-val` the portfolio adds `+0` maps over `squad_xfmr_greedy` alone.

### 2.2 Selection / Sanity Set Only (`val-12`, NOT Held-Out)
- **Paired `K=1` exact-Python (15 runs: `{d2b, s1, zoot} × {p1_auto, squad_xfmr_greedy, p2_tpl_101, p2_tpl_202, p2_tpl_303}`):** every arm scored `0/12` or `1/12` `3★` (`W = 0.0%–12.5%`). Greedy `K=1` rollouts cannot separate checkpoints or squad selectors.
- **`hyb24_m6` decomposition (`s1`):** single-arm search jumps `p1_auto` `1/12 -> 3/12` (`25.0%`, `W=33.3%`, `8/12` clr) and `squad_xfmr_greedy` `0/12 -> 3/12` (`25.0%`, `W=29.2%`); fixed `M=4` portfolio adds `+2` maps (`1-4, 2-4` -> `5/12 = 41.7%` `3★`, `8/12` clr, `W=50.0%`), with clicks pruned `18.0 -> 6.0` median (`min=2, Q1=5.0, Q3=9.0, max=9`, `5` certs in `artifacts/ref/certs/val12/`).

---

## 3. First Real P2 Role-Template `W` Baselines

Implemented exact owner P2 sampler in `src/p2_sampler.py` (`--p2-template` wired into `rl_env.py`, `rl_train.py`, `main.py`, `gate_eval.py`; `2 VG + 2 G + 1 pure D [protector/non-guardian, excl. Cuora from heal] + 1 heal D [guardian: Gummy/Spot] + 2 S + 2 C + 2 M` + `k ~ U{0..4}` Support/Specialist swaps displacing preset slots `1:1`; verified across `100/100` random seeds):

- **`K=1` C++ `gate_eval` (`--stage-levels --p2-template --guard-hold`):**
  - `val-12` (5 draws `101..505`): `s1` mean `3★=10.0%`, **`W=13.3%`** (`best-per-map=4/12`, `per-pool W: 8.3%, 4.2%, 0.0%, 29.2%, 25.0%`); `d2b` mean `3★=3.3%`, **`W=8.3%`**.
  - `easy-holdout` (44 maps, 3 draws `101..303`, `s1`): mean `3★=2.3%`, **`W=3.0%`** (`2/44` `3★` [`MB-3, OF-1`], `15/44` any clear).
  - `hard-val` (20 maps, 3 draws `101..303`, `s1`): mean `3★=0.0%`, **`W=0.0%`** (`0/20` clears).
- **`hyb16_m6` exact-Python offline search (`s1`, `--p2-template --guard-hold`):**
  - `val-12` (`pools 101, 202, 303`): **`W=13.9%`** (`3★=11.1% [4/36]`, `clr=33.3%`, `best-per-map=3/12=25.0%`), doubling exact-Python `K=1` on the same 3 draws (`W=6.9%`, `3★=5.6% [2/36]`).
  - `easy-holdout` (`pool 101`): **`W=2.3%`** (`1/44` `3★`, `6/44` clr, `mean_clicks=15.25`) — offline search alone does not rescue unadapted P2 random squads on held-out stages because the policy was trained on fixed/P1 pools without role-template variation.

---

## 4. Failure & Parity Diagnosis (Why Remaining Maps Fail)

### 4.1 First-25s Inspection of `val-12` `0★`/`2★` Maps (`hyb8` exact-Python, `s1`, `p1_auto`)
All 4 `0★` early-leak maps (`2-8, 3-2, S3-2, SK-3`) suffer **`0` ally deaths** before leaking, proving the root cause is **early spatial lane assignment & enemy-type routing**, not late-game stat death:

| Stage | Level | Spawns (Air / Rng / Heavy) | `hyb8` Outcome | First Leak (`t`, Enemy, Gate Pos) | Primary Root Cause |
|---|---|---:|---|---|---|
| `2-8` | E0 Lv40 | `54` (`15 / 3 / 2`) | `0★` (`6/54`, `lk=3`, `d=0`) | `t=24.8s` Soldier `[8,0]` | Deploys Scavenger `[1,3]` upper lane + snipers facing `DOWN/LEFT`, leaving bottom `[8,0]` gate completely unblocked. |
| `3-2` | E1 Lv1 | `67` (`0 / 11 / 0`) | `0★` (`35/67`, `lk=3`, `d=1`) | `t=21.5s` Hound Pro `[10,2]` | Deploys Myrtle `[2,9]` + Ranged (`Caper/Vermeil`) first; bottom path `[10,2]` has zero ground block at `t=21.5s`. |
| `S3-2` | E1 Lv15 | `70` (`10 / 18 / 0`) | `0★` (`11/70`, `lk=3`, `d=0`) | `t=46.8s` Lurker `[0,6]` | Stealth Lurkers (`stealth`) walk past `[0,6]` unblocked while ground units sit off-lane (`[3,3], [4,9]`). |
| `SK-3` | E1 Lv1 | `27` (`0 / 0 / 8`) | `0★` (`4/27`, `lk=3`, `d=0`) | `t=56.8s` Heavy Defender `[3,3]` | Opens Myrtle -> Scavenger -> physical `Caper` -> `Perfumer`; zero Arts DPS against `8` high-DEF (`>=350`) Shielders. |
| `3-6` | E1 Lv25 | `39` (`0 / 10 / 0`) | `0★` (`5/39` `hyb8` / `2★` `hyb24`) | `d=1` Vermeil `t=33.5s` | Ranged enemy focus-fires ranged carry Vermeil (`[7,4]`) before tank/medic sustain stabilizes; `hyb24` clears `39/39` (`2★`, `d=1`). |
| `CE-3` | E0 Lv40 | `48` (`0 / 12 / 0`) | `0★` (`35/48` `hyb8` / `2★` `hyb24`) | `t=94.8s` Shielder `[0,2]` (`hyb8`) | Slow DP regen (`cost_increase_time=3.0s`, `dp0=30`) + ranged-first open stalls lane cover; `hyb24` clears `48/48` (`2★`, `d=1`). |

### 4.2 C++/Python Parity Triage (`#1` Post-Deadline Engineering Blocker)
- Replay of identical timelines (`scratch/parity_triage_summary.json`) confirmed **100% stat/level scaling agreement** (`templates` vs `resolve_operator_spec`).
- The `13/60` (`21.7%`) C++/Python replay divergence on human MAA guides comes from two structural gaps in `src/fast_sim.cpp` (used as the RL training rollout engine):
  1. **Missing dynamic wave gating:** Python `battle_sim.py:4571-4624` gates wave `w+1` until wave `w` clears (`0-2`: C++ `1★ dur=127.25s` vs Python `3★ dur=160.0s`).
  2. **Simplified enemy attack loop (`fast_sim.cpp:1010-1055` vs `battle_sim.py:7040-7225`):** C++ omits `+0.35` ranged range tolerance, `+0.08` splash tolerance, `(taunt, deploy_order)` targeting & `multi_target_count`, `_is_ally_untargetable_ranged`, enemy `hit_count` loops, and `def_ignore`/`dmg_reduction`/`dodge` (`CA-1`: C++ `d=0, lk=0` vs Python `d=3, lk=2`; `0-9`: C++ `d=0, lk=0` vs Python `d=2, lk=1`).
- **Priority post-deadline fix:** Port those mechanics into `fast_sim.cpp` so RL gradients match exact Python `battle_sim`, add explicit `(phase, level)` scalar inputs to the policy, and re-run hygiene-filtered P1+P2 RL/ReST training. *(Note: MAA importer hygiene filter `max_steps_admit=32, max_wait_frac=0.50` is already implemented in `src/maa_importer.py`.)*

---

## 5. Three Owner Decisions Needed

1. **`Q1` — Is `skill_level = 7` a hard product rule or a convenience default?**
   - On human `<=4★` MAA guides (`60`-guide probe), shifting from higher stats to `dangerLevel + SL7` cut `3★` reproduction from `36/60 (60.0%)` to `15/60 (25.0%)` (`21/60` leak `1–2` enemies solely from stat/SP threshold deficits). Allowing `M3` skills where `dangerLevel >= E2` would unlock substantially more clearable maps without changing rarity (`<=4★`).
2. **`Q2` — `P1-hard` target (`75%`) vs `4/20 (20%)` human demonstrated feasibility:**
   - Even pure human `<=4★` clears exist for only `4/20 (20%)` maps in `hard-val`, and our portfolio already solves `2/20 (10.0%)` (`50%` of demonstrated human coverage). Should `P1-hard` narrow its map set (or move to clear/weighted `W` metrics) if `<=4★ + dangerLevel` stays fixed?
3. **`Q3` — Adopt a feasibility-relative metric (`pass@K / human_feasible`)?**
   - Measuring `solved / demonstrated_human_<=4★_feasible` (`12/13 = 92.3%` on `easy-holdout`, `2/4 = 50.0%` on `hard-val`) keeps `P1` benchmarks meaningful while impossible `<=4★` stages remain in the preset lists.
