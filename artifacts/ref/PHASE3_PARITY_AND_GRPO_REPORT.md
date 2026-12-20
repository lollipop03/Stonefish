# Phase 3 Report — C++/Python Parity & Repair, Budget-Matched 2-Policy Portfolio, and Balanced P1/P2 KL-GRPO

**Code Revision (`git_head`):** `486aa92` on `main` (local)  
**Backend Identity:** `battle_sim.py` (`c46206d18ca4`), `fast_sim.cpp` (`c1dac6becf81`), `gamedata.lock.json` (`50489b289cc4`)  
**Policy Spec Enforced:** Rarity `<=4★` inclusive, per-map `dangerLevel` (`E0/E1 -> SL7`, `E2 -> M3/SL10`), `equip_level=0`, `favor_percent=100`, `dt=0.25s`, `guard_premature_hold=True`, exact Python `battle_sim` as truth oracle.  
**Click Units:** All reported click counts are **Stonefish clicks** (`initial DEPLOY + REDEPLOY + manual SKILL + RETREAT`).  
**Contamination Discipline:** `real:lowstar-val` (`val-12`) is **frozen as selection/sanity only**. Uncontaminated headline generalization is measured strictly on `real:easy-holdout` (`n=44`) and `real:hard-val` (`n=20`). All 49 JSON/checkpoint/cert runs in this report executed under `exact-Python` verification (`verify_backend="python"`).

---

## 1. Executive Summary & Multi-Phase Progression (Uncontaminated Held-Out Gates)

### 1.1 P1 Held-Out Progression (`<=4★`, Map Levels, `M=4` Fixed A-Priori Portfolio)

| Phase / Arm | Policy Checkpoint(s) | Eval Set (`n`) | Best Single Arm `3★` (`%`) | Portfolio `3★` (`%`) | Clear (`%`) | Weighted `W` | Clicks Pre → Pruned Median [Mean] |
|---|---|---:|---:|---:|---:|---:|---|
| Phase 1 Baseline (`K=48`) | `v4_p1_4star_s1` | `easy-holdout` (`44`) | `9/44` (`20.5%`, `p1_auto`) | `13/44` (`29.5%`) | `32/44` (`72.7%`) | `35.2%` | — → `8.0` [`7.38`] (`n=13`) |
| Phase 2 Baseline (`K=48`) | `v6_ctrl_xfmr_small` (`prune=False`) | `easy-holdout` (`44`) | `11/44` (`25.0%`, `p1_auto`) | `15/44` (`34.1%`) | `36/44` (`81.8%`) | `38.6%` | `18.0` [`17.53`] → unpruned |
| Phase 2 Baseline (`K=48`) | `v6_sj_small` (`spatial_joint`) | `easy-holdout` (`44`) | `8/44` (`18.2%`, `squad_xfmr`) | `15/44` (`34.1%`) | `35/44` (`79.5%`) | `42.0%` | `19.0` [`18.67`] → `8.0` [`8.60`] (`n=15`) |
| **Phase 3A Isolated (`K=48`)** | `v6_ctrl_xfmr_small` + 3A parity/repair (`prune=False`) | `easy-holdout` (`44`) | **`12/44`** (`27.3%`, `p1_aoe_phys`) | **`19/44`** (`43.2%`) | `33/44` (`75.0%`) | `47.7%` | `18.0` [`17.26`] → unpruned |
| **Quick Win #3 (`K=24+24=48`)** | `[v6_ctrl_xfmr_small, v6_sj_small]` (`prune=False`) | `easy-holdout` (`44`) | `10/44` (`22.7%`, `p1_aoe_phys@sj`) | **`21/44`** (`47.7%`) | `33/44` (`75.0%`) | **`55.7%`** | `17.0` [`17.10`] → unpruned |
| **Phase 3B Primary (`K=48`)** | `v7_sj_small_rest` (`spatial_joint` ReST) | `easy-holdout` (`44`) | **`15/44`** (`34.1%`, `p1_aoe_phys`) | **`20/44`** (`45.5%`) | `33/44` (`75.0%`) | `47.7%` | `18.0` [`17.90`] → **`7.5`** [`8.20`] (`n=20`) |
| Phase 3B 2-Pol (`K=24+24=48`) | `[v7_xfmr_med_rest, v7_sj_small_rest]` | `easy-holdout` (`44`) | `8/44` (`18.2%`, `v7_sj` auto/aoe) | `16/44` (`36.4%`) | **`35/44`** (`79.5%`) | `44.3%` | `18.0` [`17.69`] → `8.0` [`7.81`] (`n=16`) |
| Diagnostic Union (`easy-44`, oracle across P3 arms) | `p3a_ctrl ∪ q3_2pol ∪ v7_sj_rest ∪ p3b_2pol` | `easy-holdout` (`44`) | — | `25/44` (`56.8%`, oracle upper bound) | — | — | — |
| Phase 1 / Phase 2 (`K=48`) | `v4_s1` / `v6_sj_small` | `hard-val` (`20`) | `2/20` (`10.0%`) | `2/20` (`10.0%`) | `2/20` (`10.0%`) | `10.0%` | `8.5` (P1) |
| Quick Win #3 / Phase 3B (`K=48`) | `q3_2pol` / `v7_sj_small_rest` / `3B_2pol` | `hard-val` (`20`) | `2/20` (`10.0%`) | `2/20` (`10.0%`) | `2/20` (`10.0%`) | `10.0%` | `18.5 → 8.5` (`n=2`, pri) / `17.5 → 7.0` (`n=2`, 2pol) |

### 1.2 P2 Random Role-Template Progression (3 Draws `[101, 202, 303]` on `easy-holdout-44`, `n=132`; 1 Draw `[101]` on `hard-val-20`, `n=20`)

| Phase / Policy | Eval Set (`n`) | Budget | `3★` (`%`) | `2★` | Clears (`%`) | `W = (n3 + 0.5*n2)/N` | Mean Clicks (`all` / `3★`) | Draw Spread (`s3` per seed `101 / 202 / 303`) |
|---|---|---|---:|---:|---:|---:|---:|---|
| Phase 1 `v4_p1_4star_s1` | `easy-holdout` (`132`) | `K=32` | `12/132` (`9.1%`) | — | `41/132` (`31.1%`) | `11.0%` | — | — |
| Phase 2 `v6_ctrl_xfmr_small` | `easy-holdout` (`132`) | `K=32` | `12/132` (`9.1%`) | `9` | `37/132` (`28.0%`) | `12.5%` | — | — |
| Phase 2 `v6_sj_small` | `easy-holdout` (`132`) | `K=32` | `13/132` (`9.8%`) | `6` | `42/132` (`31.8%`) | `12.1%` | — | — |
| Phase 3B `v7_sj_small_rest` | `easy-holdout` (`132`) | `K=1` | `1/132` (`0.8%`) | `3` | `15/132` (`11.4%`) | `1.9%` | `15.74` / `15.0` | `0 / 0 / 1` |
| Phase 3B `v7_xfmr_med_rest` | `easy-holdout` (`132`) | `K=1` | `2/132` (`1.5%`) | `8` | `28/132` (`21.2%`) | `4.5%` | `17.30` / `19.0` | `1 / 0 / 1` |
| **Quick Win #3 (`v6_ctrl+v6_sj`)** | `easy-holdout` (`132`) | `K=16+16=32` | `17/132` (`12.9%`) | `7` | **`48/132`** (`36.4%`) | **`15.5%`** | `17.40` / `18.59` | `2 / 6 / 9` |
| **Phase 3B `v7_sj_small_rest`** | `easy-holdout` (`132`) | **`K=32`** | **`18/132`** (`13.6%`) | `5` | `40/132` (`30.3%`) | **`15.5%`** | `16.99` / `18.61` | `4 / 4 / 10` |
| Phase 3B `v7_xfmr_med_rest` | `easy-holdout` (`132`) | `K=32` | `15/132` (`11.4%`) | `8` | **`49/132`** (`37.1%`) | `14.4%` | `17.81` / `19.0` | `5 / 5 / 5` |
| Phase 3B `2pol` (`v7_xfmr_med+v7_sj`) | `easy-holdout` (`132`) | `K=16+16=32` | `14/132` (`10.6%`) | `8` | **`49/132`** (`37.1%`) | `13.6%` | `17.22` / `18.14` | `3 / 5 / 6` |
| Phase 3B (all arms: `K=1, K=32, 2pol`) | `hard-val` (`20`) | `K=1..32` | `0/20` (`0.0%`) | `0` | `0/20` (`0.0%`) | `0.0%` | `11.25–14.30` / — | `0` |

### 1.3 Paired McNemar Tests (Exact Two-Sided Binomial)

All single-policy/2-policy improvements move strongly in the positive direction (`+4` to `+7` net `3★` maps on P1 `n=44`, `+5` net `3★` draws on P2 `n=132`), while remaining above the `p < 0.05` threshold due to sample size (`n=44` maps):
- **Isolated Phase 3A parity/repair** (`v6_ctrl`: `15/44 → 19/44`): `+7` gained (`DH-1, DH-2, MN-2, NL-1, NL-3, OF-2, S2-8`), `-3` lost (`CB-2, GT-3, MB-1`), `p = 0.34375`.
- **Phase 2 `v6_sj_small` vs Quick Win #3 2-Policy** (`15/44 → 21/44`): `+8` gained (`CB-3, DH-1, DH-2, MB-1, MN-2, RI-2, S2-2, S2-5`), `-2` lost (`NL-3, S2-4`), `p = 0.109375`.
- **Phase 2 `v6_ctrl` vs Quick Win #3 2-Policy** (`15/44 → 21/44`): `+9 / -3`, `p = 0.145996`.
- **Phase 2 `v6_sj_small` vs Phase 3B Primary `v7_sj_small_rest`** (`15/44 → 20/44`): `+8` gained (`CB-3, DH-2, MB-1, MN-2, RI-2, S2-3, S2-5, S2-7`), `-3` lost (`MN-3, S2-4, S2-9`), `p = 0.226562`.
- **Single-arm best (`p1_aoe_phys`: `v6_sj` `8/44` → `v7_sj_small_rest` `15/44`)**: `+10 / -3`, `p = 0.092285`.
- **Quick Win #3 (`v6_ctrl+v6_sj`, `21/44`) vs Phase 3B 2-Pol (`v7_xfmr_med+v7_sj`, `16/44`)**: `+2` gained (`NL-3, S2-3`), `-7` lost (`DH-1, DH-2, MB-1, MN-2, MN-3, S2-8, S2-9`), `p = 0.179688` (see §5 for why).
- **P2 `easy-holdout` (`n=132`): `v6_sj K32` (`13/132`) vs `v7_sj_small_rest K32` (`18/132`)**: `+9 / -4`, `p = 0.266846`; vs Quick Win #3 `2pol K=16+16` (`17/132`): `+8 / -4`, `p = 0.387695`.

---

## 2. Phase 3A Implementation & Parity Audit (Honest Accounting)

Three targeted engine/search upgrades landed in `486aa92` and passed all 28 unit/regression tests on Colab T4 (`28 passed in 45.55s`):
1. **Exact Phase/Level/Skill-Level Packing (`pack_loadout_template` in `src/fast_sim.py`):** Applies `op.stats_at(spec.phase, spec.level, spec.favor_percent)` with Unity rounding, potential/module attribute bonuses, unconditional phase-unlocked talent passives, exact `sk_blk` scaling (`0` when `active_block==0`), and exact `skill_level` overrides (`SL7` vs `M3`) for `spCost`, `initSp`, `skillType`, `duration`, `atk_scale`/`heal_scale`, `def`, `magic_resistance`, `attack_speed`, `base_attack_time`, `max_target`, `times`, `dp_gen`, and HP recovery.
2. **C++17 Sim Mechanics (`src/fast_sim.cpp`):** Added dynamic block-cap release in `tick_one()` (so Flagbearer S1 `block 1 → 0` immediately un-blocks held enemies) and `stops_attacking` guard (`atk <= 0.0f` skip so Flagbearers do not attack or proc on-hit during S1). Verified by `test_pack_loadout_template_phase_and_skill_level_parity` and `test_cpp_flagbearer_skill_releases_block`.
3. **Python-Demoted Repair & Late Insertion (`src/targeted_search.py`):** When C++ reports `3★` and inline Python verification returns `<3★`, `_register` now demotes the frontier slot using the Python outcome + synthetic `FailDiag` (`kind=2` if ally deaths else `1`) so Phase B/C keeps searching and repairs it instead of falsely stopping; Phase C now inspects top-2 frontier candidates, adds a threatened-ally fallback when `ally_u < 0`, and adds `C4` (`fail_time - 4.0s` late targeted insertion). Verified by `test_targeted_search_python_demoted_3star_triggers_repair`.

### Direct C++ vs Python K=1 Parity Measurement (`phase3a_parity_check.json`, `n=112` identical timelines)
- **Total (`56` maps × `2` models = `112` pairs):** `star_eq = 85/112` (`75.9%`), `exact (stars, cleared, leaks, deaths) = 37/112` (`33.0%`), **`cpp_false_3star = 2/112` (`1.8%`)**, `py_gain_3star = 2/112` (`1.8%`).
  - `v6_ctrl`: `val-12` `star_eq = 9/12` (`exact = 3/12`, `false3 = 0`), `easy-holdout` `star_eq = 34/44` (`exact = 14/44`, `false3 = 1`, `gain3 = 1`).
  - `v6_sj`: `val-12` `star_eq = 8/12` (`exact = 5/12`, `false3 = 0`, `gain3 = 1`), `easy-holdout` `star_eq = 34/44` (`exact = 15/44`, `false3 = 1`, `gain3 = 0`).
- **Interpretation:** Pre-Phase 3A `val-12` had `19/24` `star_eq`; post-Phase 3A measured `17/24` (`CE-3` and `v6_ctrl 0-11` converged, while exact E0/SL7 SP/stat alignment shifted `2-4` on `v6_sj` to a C++ `25/26, t=349s` timeout vs Python `26/26, t=285.8s`, and `1-12` on `v6_ctrl` to `2★` C++ vs `0★` Python). Thus **Phase 3A did not solve full C++/Python combat parity** (~`24%` star divergence remains on `K=1`), and the `+4`-map isolated jump on `v6_ctrl` (`15/44 → 19/44`, `p=0.344`) came primarily from Phase 3A's Python-demoted frontier repair + `C4` late insertion working alongside exact SL7 C++ templates.

---

## 3. Split-Disjoint Training, KL-GRPO Negative Finding & Selection (`val-12` Selection-Only)

- **Multi-Model 65-Stage Harvest (`phase3_harvest_summary.json`):** Verified split-disjoint via `validate_no_frozen_holdout_codes` (`real:lowstar-train` + `real:easy-ch56`). Seeded from `phase2_train_seed.elite_buf.pt` (`103` eps, `29/65` stages); harvesting with `v6_ctrl` (`+14` updates/adds) and `v6_sj` (`+12`) raised the elite buffer to **`109` episodes covering `31/65` stages** in `851.9s`.
- **Frozen `val-12` Model Selection (`phase3_val12_selection.json` — SELECTION-ONLY, NOT HELD-OUT HEADLINE):**

| Candidate Model | P1 `K=16` `val-12` `3★` | P1 `W` | P1 `3★` Clicks | P2 `K=8` (3 draws, `n=36`) `3★` | P2 `W` | Selection Role |
|---|---:|---:|---:|---:|---:|---|
| `v6_ctrl_xfmr_small` (baseline) | `3/12` (`25.0%`) | `25.0%` | `18.67` | `5/36` (`13.9%`) | `18.1%` | Reference |
| `v6_sj_small` (baseline) | `4/12` (`33.3%`) | `37.5%` | `18.25` | `7/36` (`19.4%`) | `19.4%` | Reference |
| `v7_xfmr_med_rest` (`10` ReST rds, `d=80, L=3, SwiGLU`) | `4/12` (`33.3%`) | `41.7%` | `18.00` | `5/36` (`13.9%`) | `18.1%` | **Selected `xfmr` (`partner`)** |
| `v7_xfmr_med_grpo` (`50` KL-GRPO upds, `p2=0.5, kl=0.04`) | `4/12` (`33.3%`) | `41.7%` | `18.25` | `5/36` (`13.9%`) | `13.9%` | Rejected vs `rest` (`-4.2pp` P2 `W`) |
| **`v7_sj_small_rest`** (`6` ReST rds from `v6_sj`) | **`6/12`** (`50.0%`) | **`54.2%`** | `18.67` | `4/36` (`11.1%`) | `12.5%` | **Selected `sj` (`primary`)** |
| `v7_sj_small_grpo` (`40` KL-GRPO upds, `p2=0.5, kl=0.04`) | `4/12` (`33.3%`) | `37.5%` | `16.75` | `4/36` (`11.1%`) | `12.5%` | Rejected vs `rest` (`-2` P1 maps) |

### Why KL-GRPO (`v7_*_grpo`) Regressed vs ReST-EM (`v7_*_rest`) — Negative Result
1. **Un-anchored negative advantage pressure from unsolved P2 rollouts:** `50%` of each GRPO group (`p2_ratio=0.50`) sampled random P2 template squads where the initial policy clears `<5%` at `K=1` (most steps yield leak/death penalties), while `phase3_train_multi.elite_buf.pt` contained almost exclusively P1 canonical trajectories (`31/65` stages). Subtracting group mean rewards + taking policy-gradient steps on noisy `0★` rollouts pushed action logits away from hard P1 timings (`v7_sj_small_rest` → `grpo` lost `3-6` and `CE-3` on `val-12`) even with `kl_coef=0.04` and `sil_coef=0.30`.
2. **Takeaway for Phase 4:** P2 requires its own **dedicated search-harvested P2 elite buffer** (bootstrapped with `K=16..24` targeted search across random role-template squads) and **positive-filtered / click-weighted ReST distillation** (or positive-advantage-only RL with much lower P2 failure weight) rather than raw zero-mean GRPO over `0★` P2 rollouts.

### `K=1` Greedy Python Evaluation (`phase3_easyhold_k1.json`, `easy-holdout-44`)
- `v6_ctrl_xfmr_small`: `p1_auto` `2/44` (`W=10.2%`, `clr=18/44`), `squad_xfmr_greedy` `2/44` (`W=11.4%`, `clr=19/44`)
- `v6_sj_small`: `p1_auto` `4/44` (`W=13.6%`, `clr=16/44`), `squad_xfmr_greedy` `1/44` (`W=6.8%`, `clr=15/44`)
- `v7_xfmr_med_rest`: `p1_auto` `2/44` (`W=10.2%`, `clr=15/44`), `squad_xfmr_greedy` `1/44` (`W=8.0%`, `clr=18/44`)
- `v7_sj_small_rest`: `p1_auto` `2/44` (`W=8.0%`, `clr=9/44`), `squad_xfmr_greedy` `1/44` (`W=4.5%`, `clr=13/44`)
- *(Note: `v7_sj_small_rest`'s `p1_aoe_phys` arm jumped to `15/44` under `K=48` targeted search despite low `K=1` `p1_auto` — search diversity + `aoe_phys` pairing drove the `K=48` gain, whereas `K=1` greedy remains dominated by opening timing variance.)*

---

## 4. Human `2×2` Intersections & Certificate Replay Verification (`40/40` Passed)

### 4.1 Exact Human `<=4★` Intersections (Strict `13/44` & `4/20`; Broad `18/44` & `7/20`)

| Run / Split | Solved | Human Covered | Both | Solver-Only (Beats Corpus) | Human-Only | Neither | Recall on Human (`Both / Human`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Quick Win #3 `2-pol` (`easy-44`, strict) | `21` | `13` | `5` (`NL-1, OF-1, S2-5, S2-8, S2-9`) | **`16`** | `8` (`DH-3, S2-1,3,6,7,10,11,12`) | `15` | `5/13` (`38.5%`) |
| Quick Win #3 `2-pol` (`easy-44`, broad) | `21` | `18` | `7` (`+GT-1, GT-2`) | **`14`** | `11` (`+DH-4, GT-3, GT-4`) | `12` | `7/18` (`38.9%`) |
| `v7_sj_small_rest` (`easy-44`, strict) | `20` | `13` | **`6`** (`NL-1, OF-1, S2-3, S2-5, S2-7, S2-8`) | `14` | `7` (`DH-3, S2-1,6,9,10,11,12`) | `17` | **`6/13` (`46.2%`)** |
| `v7_sj_small_rest` (`easy-44`, broad) | `20` | `18` | **`8`** (`+GT-1, GT-2`) | `12` | `10` (`+DH-4, GT-3, GT-4`) | `14` | **`8/18` (`44.4%`)** |
| `v7_xfmr_med+v7_sj` (`easy-44`, strict) | `16` | `13` | `4` (`NL-1, OF-1, S2-3, S2-5`) | `12` | `9` | `19` | `4/13` (`30.8%`) |
| `v7_sj_small_rest` (`hard-val`, strict / broad) | `2` | `4` / `7` | `0` / `0` | `2` (`12-8, R8-4`) | `4` / `7` | `14` / `11` | `0.0%` / `0.0%` |

### 4.2 Local Certificate Verification (`verify_and_analyze_phase3.py`)
- **Result:** **`40 / 40` Phase 3 certificates verified (`failures = []`)** across [`phase3_easy_holdout/`](file:///home/ubuntu/Stonefish/artifacts/ref/certs/phase3_easy_holdout) (`20`), [`phase3_hard_val/`](file:///home/ubuntu/Stonefish/artifacts/ref/certs/phase3_hard_val) (`2`), [`phase3_2pol_easy_holdout/`](file:///home/ubuntu/Stonefish/artifacts/ref/certs/phase3_2pol_easy_holdout) (`16`), and [`phase3_2pol_hard_val/`](file:///home/ubuntu/Stonefish/artifacts/ref/certs/phase3_2pol_hard_val) (`2`).
- Every certificate passed: exact `cert_sha256` hash, `git_head == "486aa92"`, consistent `backend_identity`, exact per-map `danger_level` + `spec.skill_level` (`7` on E0/E1, `10` on E2, `equip_level=0`, `favor_percent=100`), and full local `replay_timeline_python()` `3★` replay matching `enemies_killed` and `clicks_after` (`(char_id, skill_slot)` disambiguated).
- **Click Compression (`v7_sj_small_rest`, `easy-holdout` `n=20`):** `11–22` (median `18.0`, mean `17.90`) → **`4–21` (median `7.5`, Q1 `5.0`, Q3 `8.25`, mean `8.20`, `-58.3%` median / `-54.2%` mean)**. Zero-skill clears appear on `GT-1` (`5`), `GT-2` (`4`), `DH-2` (`5`), `NL-3` (`5`), `RI-1` (`5`), `RI-4` (`5`), `OF-1` (`7`, 1 redeploy). On `hard-val` (`n=2`): `18.5 → 8.5` (`12-8` `11` clicks, `R8-4` `6` clicks) and `17.5 → 7.0` (`2pol`: `9` / `5` clicks).

---

## 5. Failure Anatomy & Key Engineering Findings for Phase 4

1. **Why `Quick Win #3` (`v6_ctrl + v6_sj`: `21/44`) beat `Phase 3B 2-pol` (`v7_xfmr_med + v7_sj`: `16/44`):**  
   `v7_xfmr_med_rest` (`d_model=80, n_layers=3`) was trained from random initialization for 10 rounds on only `109` buffer episodes (`31/65` maps), reaching only `4–7/44` per arm (`K=24`), whereas the mature `v6_ctrl_xfmr_small` solved `8–9/44` per arm at `K=24` and had complementary solved maps with `v6_sj` (`p=0.109` gain over Phase 2 `v6_sj`). Note that warm-started `v7_sj_small_rest` WAS genuinely stronger on `K=48` single-arm (`15/44` vs `12/44` `p3a_ctrl` and `8/44` `p2_sj`, `p=0.092`), and solved `S2-3, S2-7, CB-3` cleanly.
2. **Unsolved `easy-holdout-44` Failure Anatomy (huge near-miss headroom!):**
   - **`v7_sj_small_rest` (`24` unsolved):** **`2` `2★`** (`S2-10` [strict human, 1 death], `CB-2` [1 death]) + **`11` `1★`** clears with 1–5 leaks (`S2-1, S2-2, S2-4, S2-6, S2-12, GT-3, GT-4, OF-3, CB-1, MN-3, DH-1`, where `S2-2/S2-6/S2-12/GT-3/GT-4/OF-3/MN-3/DH-1` are `95.8%–98.6%` kill ratio — literally **1–2 enemies leaking**!) + `1` high-kill `0★` (`CB-4`, `25/31` = `80.6%`) + `10` `<70%` `0★` collapses (`S2-9, S2-11, OF-4, MB-2, MB-4, MN-1, MN-4, DH-3, DH-4, NL-4`).
   - **`Quick Win #3` (`23` unsolved):** **`7` `2★`** (`S2-1, S2-3, S2-7, S2-12, GT-3, CB-2, NL-3` — **every single one is 100% kill ratio with 0 leaks and only 1–2 ally deaths!**) + **`5` `1★`** (`S2-4, S2-6, S2-10, OF-3, CB-1`) + `11` `0★` (`<70%`).
   - **Actionable Phase 4 insight:** Over **half of all remaining unsolved `easy-holdout` maps (`12–13 / 23–24`) are already clearing at `1★/2★`** (either 100%-kill single ally deaths or single-enemy leaks)! Specifically targeting ally-death emergency-retreat / healer-timing repair (`2★ → 3★`) and anti-leak final-wave patching (`1★ → 3★`), plus including the missing `anti_air` arm (`easy-holdout` contains `CB-1..4`, `MN-4`, `OF-3/4` drone-heavy maps) and ensembling mature diverse policies (`v6_ctrl` + `v7_sj` + a 3rd architecture), attacks the exact bottleneck revealed here.
3. **`hard-val-20` Bottleneck (`2/20` solved across all arms):**  
   `17/18` unsolved maps collapse below `70%` kills (`12/20` E2 maps with zero human `<=4★` corpus evidence on `13/20` broad / `16/20` strict), with only **`7-6` (`40/44 = 90.9%` kills, `1` leak, `0` deaths)** within immediate repair reach.
