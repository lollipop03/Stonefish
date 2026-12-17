# Stonefish Optimal-Play Research Report & Owner Decision Memo (2026-12-16)

**Scope & Protocol:** All headline solver metrics below follow the owner's `<=4★` inclusive, per-map `dangerLevel` (`--stage-levels`, fixed `skill_level=7`, `equip_level=0`, `favor_percent=100`) specification, verified end-to-end in exact Python `battle_sim` (`0.25s` ticks, `dt=0.25`, `guard_premature_hold=True`).

Following peer review discipline, `real:lowstar-val` (`val-12`, incl. P1 and P2 pools `101..505`) was frozen as a **selection/sanity set only** because checkpoints and squad heuristics were selected using it. All generalisation claims headline the **two uncontaminated held-out gates**: `real:easy-holdout` (44 maps: S2 + side stories) and `real:hard-val` (20 maps).

---

## 1. Executive Summary & Headline Uncontaminated Gates

| Gate / Policy Mode | `K=1` Diag. (C++ `gate_eval`) | Best Single Arm `hyb24_m6` (Exact Py) | Fixed `M=4` Portfolio `hyb24_m6` (Exact Py) | Portfolio `W` (Exact Py) | Clear Rate (Exact Py) | Pruned `3★` Clicks (Med / Mean) | Human `<=4★` Corpus (Strict / Broad) | Owner Target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **P1 `easy-holdout` (44)** | `2/44` (`4.5%` `p1`), `3/44` (`6.8%` `xfmr`) [`zoot`] | `9/44` (`20.4%`, `squad_xfmr_greedy`) | **`12/44` (`27.3%`)** | **`31.8%`** | `30/44` (`68.2%`) | **`7.0`** / `7.50` (`3..13`, `n=12`) | `13/44` / `18/44` (see §1.1) | `100%` `3★` |
| **P1 `hard-val` (20)** | — | `2/20` (`10.0%`, `squad_xfmr_greedy`) | **`2/20` (`10.0%`)** | **`10.0%`** | `2/20` (`10.0%`) | **`9.0`** / `9.00` (`8..10`, `n=2`) | `4/20` (see §1.1) | `75%` `3★` |
| **P2 `easy-holdout` (44)** | `W=3.0%` (`2.3%` `3★`, `s1`, 3 draws) | — | N/A (random squad; `hyb16_m6`: `W=2.3%`, `1/44` `3★`) | `2.3%` (`hyb16_m6`, draw `101`) | `6/44` (`13.6%`, `hyb16_m6`) | — | — | `80%` `W` |
| **P2 `hard-val` (20)** | `W=0.0%` (`0/20` clr, `s1`, 3 draws) | — | N/A (random squad) | — | — | — | — | `60%` `W` |

### 1.1 Solver Coverage vs Human `<=4★` Guide Corpus (Exact Set Intersections)
Because solver wins and human guide availability cover **mostly different maps**, raw count ratios are invalid without set intersections:

| Split | `|Solver 3★|` | `|Human <=4★|` | `|Both|` | `|Solver Only|` (Beat Corpus) | `|Human Only|` | `|Neither|` |
|---|---:|---:|---:|---:|---:|---:|
| **`easy-holdout` (44, broad `<=4★` scan)** | `12` | `18` (`13` strict) | `4` (`GT-1, GT-2, OF-1, S2-12`) | **`8`** (`CB-2, CB-3, MB-1, MB-3, MN-2, RI-1, RI-4, S2-2`) | `14` | `18` |
| **`hard-val` (20, strict `<=4★`)** | `2` | `4` (`CE-6, SK-5, GT-6, OF-7`) | **`0`** | **`2`** (`R8-4, 12-8`) | `4` (`CE-6, SK-5, GT-6, OF-7`) | `14` |
| `val-12` (12, sanity set, broad scan) | `5` | `11` (`9` strict) | `4` (`0-5, 1-4, 2-4, LS-3`) | **`1`** (`0-11`) | `7` | `0` |

*Note:* Against strict `13/44` on `easy-holdout`, `|Both| <= 4` and `|Solver Only| >= 8`.

### 1.2 Four Headline Takeaways
1. **Search + Learned Squad Selection + Fixed Portfolio:** On untouched `easy-holdout-44`, the 75k-param `SquadSelectorTransformer` (`checkpoints/v4_squad_xfmr.best.pt`) scored `9/44 (20.4%)` under `hyb24_m6`, ahead of all three hand-authored heuristics (`5/44, 6/44, 7/44`; paired McNemar tests at `n=44` are not yet statistically significant — see §2.1). Combining the 4 fixed a-priori squad arms reached **`12/44 (27.3%)` exact-Python `3★`** (`+3` maps over best single arm, inside one binomial SE) and **`30/44 (68.2%)` clear**, including `8` maps with no `<=4★` human guide (`12` verified `0.25s` JSON certificates written).
2. **Backward Click Pruning cuts clicks to match human Stonefish click counts:** Using identical units (`total Stonefish interactive clicks = DEPLOY + REDEPLOY + SKILL + RETREAT`), raw `hyb24_m6` `3★` solutions on `easy-holdout-44` (`n=12`) used `median 18.0` (`mean 17.67`, `12..21`). Exact-Python backward pruning (`src/click_pruner.py`: `REDEPLOY -> leaf RETREAT -> whole-op drop -> SKILL last`) reduced certified `3★` clicks to **median `7.0` (`-61.1%` median reduction) / mean `7.50` (`-57.6%` mean reduction)**, `n=12` (`min=3`, `Q1=6` [exact `5.75`], `Q3=9` [exact `9.25`], `max=13`) — matching the `zoot` train `3★` human baseline (`7` Stonefish replay median / `6` raw MAA guide clicks). On `val-12` (`n=5`): `18.0 -> 6.0` median; on `hard-val-20` (`n=2`): `17.5 -> 9.0` median.
3. **Stat caps (`dangerLevel + SL7`) & C++ rollout fidelity limit coverage:** In the `60`-guide probe, true `<=4★` guide `3★` reproduction dropped from `36/60 (60.0%)` at `E2 max` to `15/60 (25.0%)` at true map levels + `SL7` (`0/14` on `hard-val`) due to `21/60` stat/SP-deficit leaks. Under these caps, `P1-hard` (`2/20` solver, `4/20` human, `0/4` overlap vs `75%` target) and `P2` (`W=2.3–3.0%` on holdout vs `80%` target) cannot be solved by search alone.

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

*Exact paired McNemar tests on `easy-holdout-44` (`n=44`, two-sided):* `squad_xfmr_greedy (9)` vs `p1_auto (5)` (`5 vs 1` discordant, `p=0.2188`); vs `p1_aoe_phys (7)` (`2 vs 0`, `p=0.5000`); vs `p1_arts_heavy (6)` (`5 vs 2`, `p=0.4531`). Portfolio (`12`) vs `squad_xfmr_greedy (9)` adds `3` maps (`S2-12, CB-3, MN-2`, `p=0.2500`, inside one binomial SE). `12` verified certificates saved in `artifacts/ref/certs/easy_holdout/`, and `2` in `artifacts/ref/certs/hard_val/`.

### 2.2 Selection / Sanity Set Only (`val-12`, NOT Held-Out)
- **Paired `K=1` exact-Python (15 runs: `{d2b, s1, zoot} × {p1_auto, squad_xfmr_greedy, p2_tpl_101, p2_tpl_202, p2_tpl_303}`):** every arm scored `0/12` or `1/12` `3★` (`W = 0.0%–12.5%`). Greedy `K=1` rollouts cannot separate checkpoints or squad selectors.
- **`hyb24_m6` decomposition (`s1`):** single-arm search lifts `p1_auto` `1/12 -> 3/12` (`25.0%`, `W=33.3%`, `8/12` clr) and `squad_xfmr_greedy` `0/12 -> 3/12` (`25.0%`, `W=29.2%`). Fixed `M=4` portfolio reaches `5/12` (`41.7%`, `W=50.0%`): `+2` maps over each single arm (`3 -> 5`), **`+1` map (`2-4`) over the 2-arm union `{0-5, 0-11, 1-4, LS-3}`**. (Cycle A's `M=6` portfolio with `+squad_xfmr_t08_s1, +p2_tpl_101` also solved the same `5/12`, adding `0` maps beyond `M=4`.) Clicks pruned `18.0 -> 6.0` median (`2..9`, `mean 6.20`, `5` certs in `artifacts/ref/certs/val12/`).

---

## 3. First Real P2 Role-Template `W` Baselines

Implemented exact owner P2 sampler in `src/p2_sampler.py` (`--p2-template` wired into `rl_env.py`, `rl_train.py`, `main.py`, `gate_eval.py`; `2 VG + 2 G + 1 pure D [protector/non-guardian, excl. Cuora from heal] + 1 heal D [guardian: Gummy/Spot] + 2 S + 2 C + 2 M` + `k ~ U{0..4}` Support/Specialist swaps displacing preset slots `1:1`; verified `100/100` random seeds):

- **Uncontaminated Held-Out P2 Gates:**
  - `easy-holdout` (44 maps), `K=1` C++ (`s1`, 3 draws `101..303`): mean `3★=2.3%`, **`W=3.0%`** (`2/44` `3★` [`MB-3, OF-1`], `15/44` any clear).
  - `easy-holdout` (44 maps), `hyb16_m6` exact-Python (`s1`, draw `101`): **`W=2.3%`** (`1/44` `3★`, `6/44` clr, `mean_clicks=15.25`) — offline search alone does not rescue unadapted P2 squads on held-out stages.
  - `hard-val` (20 maps), `K=1` C++ (`s1`, 3 draws `101..303`): mean `3★=0.0%`, **`W=0.0%`** (`0/20` clears).
- **Selection / Sanity Set P2 Only (`val-12`, NOT Held-Out — pools `101..505` used in Cycle A):**
  - `K=1` C++ (`5 draws 101..505`): `s1` mean `3★=10.0%`, `W=13.3%` (`best-per-map=4/12`); `d2b` mean `3★=3.3%`, `W=8.3%`.
  - `hyb16_m6` exact-Python (`s1`, draws `101, 202, 303`): `W=13.9%` (`3★=11.1% [4/36]`, `clr=33.3%`, `best-per-map=3/12=25.0%`), vs `K=1` exact-Python on those same 3 draws (`W=6.9%`, `3★=5.6% [2/36]`).

---

## 4. Failure & Parity Diagnosis (Why Remaining Maps Fail)

### 4.1 First-25s Inspection of `val-12` `0★`/`2★` Maps (`hyb8` exact-Python, `s1`, `p1_auto`)
All 4 `0★` early-leak maps (`2-8, 3-2, S3-2, SK-3`) suffer **`0` ally deaths** before leaking, showing **early spatial lane assignment & enemy-type routing** failures rather than late-game stat death:

| Stage | Level | Spawns (Air / Rng / Heavy) | `hyb8` Outcome | First Leak (`t`, Enemy, Gate Pos) | Primary Root Cause |
|---|---|---:|---|---|---|
| `2-8` | E0 Lv40 | `54` (`15 / 3 / 2`) | `0★` (`6/54`, `lk=3`, `d=0`) | `t=24.8s` Soldier `[8,0]` | Deploys Scavenger `[1,3]` upper lane + snipers facing `DOWN/LEFT`, leaving bottom `[8,0]` gate unblocked. |
| `3-2` | E1 Lv1 | `67` (`0 / 11 / 0`) | `0★` (`35/67`, `lk=3`, `d=1`) | `t=21.5s` Hound Pro `[10,2]` | Deploys Myrtle `[2,9]` + Ranged (`Caper/Vermeil`) first; bottom path `[10,2]` lacks a ground blocker at `t=21.5s`. |
| `S3-2` | E1 Lv15 | `70` (`10 / 18 / 0`) | `0★` (`11/70`, `lk=3`, `d=0`) | `t=46.8s` Lurker `[0,6]` | Stealth Lurkers walk past `[0,6]` unblocked while ground units sit off-lane (`[3,3], [4,9]`). |
| `SK-3` | E1 Lv1 | `27` (`0 / 0 / 8`) | `0★` (`4/27`, `lk=3`, `d=0`) | `t=56.8s` Shielder `[3,3]` | Opens Myrtle -> Scavenger -> physical `Caper` -> `Perfumer`; zero Arts DPS against `8` high-DEF (`>=350`) Shielders. |
| `3-6` | E1 Lv25 | `39` (`0 / 10 / 0`) | `0★` (`5/39` `hyb8` / `2★` `hyb24`) | `d=1` Vermeil `t=33.5s` | Ranged enemy focus-fires Vermeil (`[7,4]`) before tank/medic sustain stabilizes; `hyb24` clears `39/39` (`2★`, `d=1`). |
| `CE-3` | E0 Lv40 | `48` (`0 / 12 / 0`) | `0★` (`35/48` `hyb8` / `2★` `hyb24`) | `t=94.8s` Shielder `[0,2]` (`hyb8`) | Slow DP regen (`3.0s/DP`, `dp0=30`) + ranged-first open stalls lane cover; `hyb24` clears `48/48` (`2★`, `d=1`). |

### 4.2 C++/Python Parity Triage & Backend Stamp (`#1` Post-Deadline Priority)
- **Backend & Gamedata Identity (at certificate generation):** `src/battle_sim.py` SHA-256 `c46206d18ca4`, `src/fast_sim.cpp` SHA-256 `98b8213a095b`, `gamedata.lock.json` commit `50489b289cc4` (`2026-11-30T15:55:15Z`). Future `.cert.json` exports should embed these hashes directly so certificates remain re-validatable after the C++ port.
- Replay of identical timelines (`scratch/parity_triage_summary.json`) confirmed **100% stat/level scaling agreement** (`templates` vs `resolve_operator_spec`).
- The `13/60` (`21.7%`) C++/Python replay divergence on human MAA guides comes from two structural gaps in `src/fast_sim.cpp` (used as the RL training rollout engine):
  1. **Missing dynamic wave gating:** Python `battle_sim.py:4571-4624` gates wave `w+1` until wave `w` clears (`0-2`: C++ `1★ dur=127.25s` vs Python `3★ dur=160.0s`).
  2. **Simplified enemy attack loop (`fast_sim.cpp:1010-1055` vs `battle_sim.py:7040-7225`):** C++ omits `+0.35` ranged range tolerance, `+0.08` splash tolerance, `(taunt, deploy_order)` targeting & `multi_target_count`, `_is_ally_untargetable_ranged`, enemy `hit_count` loops, and `def_ignore`/`dmg_reduction`/`dodge` (`CA-1`: C++ `d=0, lk=0` vs Python `d=3, lk=2`; `0-9`: C++ `d=0, lk=0` vs Python `d=2, lk=1`).
- **Priority post-deadline fix:** Port those mechanics into `fast_sim.cpp` so RL training gradients match exact Python `battle_sim`, add explicit `(phase, level)` scalar inputs to the policy, and re-run hygiene-filtered P1+P2 RL/ReST training (`src/maa_importer.py` already enforces `max_steps_admit=32, max_wait_frac=0.50`).

---

## 5. Three Owner Decisions Needed

1. **`Q1` — Is `skill_level = 7` a hard product rule or a convenience default?**
   - On human `<=4★` MAA guides (`60`-guide probe), shifting from higher stats to `dangerLevel + SL7` cut `3★` reproduction from `36/60 (60.0%)` to `15/60 (25.0%)` (`21/60` leak `1–2` enemies from stat/SP threshold deficits). Allowing `M3` skills where `dangerLevel >= E2` unlocks substantially more clearable maps without changing rarity (`<=4★`).
2. **`Q2` — `P1-hard` target (`75%`) vs `4/20 (20%)` human demonstrated feasibility:**
   - Pure human `<=4★` clears exist for only `4/20 (20%)` maps in `hard-val` (`CE-6, SK-5, GT-6, OF-7`), and our portfolio solved `2/20 (10.0%)` (`R8-4, 12-8` — disjoint from those 4). Should `P1-hard` narrow its map set or move to clear/weighted `W` targets if `<=4★ + dangerLevel` remains fixed?
3. **`Q3` — Track both intersected coverage (`|Solved ∩ Human| / |Human|`) and novelty (`|Solved \ Human|`)?**
   - Because solver wins and human `<=4★` guides occupy overlapping-but-different map subsets (`|Both|=4`, `|Solver Only|=8`, `|Human Only|=14` on `easy-holdout`), reporting that 2×2 contingency table prevents misleading count ratios while measuring progress on human-proven maps.
