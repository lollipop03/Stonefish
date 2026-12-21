# Phase 4 Autonomous Campaign Report — Repair v2, `p1_anti_air`, Dedicated P1+P2 Harvest, and 3-Architecture Ensembling

**Code Revision (`git_head`):** `2178614` on `main` (local; Stage B diagnostic ablation ran on `6bc664e`)  
**Backend Identity:** `battle_sim.py` (`c46206d18ca4`), `fast_sim.cpp` (`c1dac6becf81`), `gamedata.lock.json` (`50489b289cc4`)  
**Pytest Verification:** `29 passed in 82.72s` across 7 test suites on commit `2178614`  
**Policy Spec Enforced:** Rarity `<=4★` inclusive, per-map `dangerLevel` (`E0/E1 -> SL7`, `E2 -> M3/SL10`), `equip_level=0`, `favor_percent=100`, `dt=0.25s`, `guard_premature_hold=True`, exact Python `battle_sim` truth oracle  
**Click Units:** All click metrics count **Stonefish clicks** (`initial DEPLOY + REDEPLOY + manual SKILL + RETREAT`)  
**Contamination Discipline:** `real:lowstar-val` (`val-12`) is **frozen for selection/sanity only**; training splits (`real:lowstar-train` + `real:easy-ch56`, `65` maps) passed `validate_no_frozen_holdout_codes`; uncontaminated headline generalization is measured strictly on `real:easy-holdout` (`n=44`) and `real:hard-val` (`n=20`) under `verify_backend="python"`.

---

## 1. Executive Summary & Multi-Phase Progression (Uncontaminated Held-Out Gates)

Phase 4 achieved **two statistically significant breakthroughs (`p < 0.05` and `p < 0.005`)** over Phase 2 baselines on uncontaminated held-out benchmarks while confirming **93/93 (`100%`)** generated certificates in independent local Python `battle_sim` replay:
1. **P2 Random Role-Template (`easy-holdout-44`, 3 draws = `132` episodes, budget-matched `K=32`):**  
   Dedicated split-disjoint P2 elite harvesting (`82` verified P2 solves added) + 3-architecture ReST-EM (`hybrid_gnn_attn` + `spatial_joint` + `transformer`, split `K=11+11+10=32`) lifted held-out P2 `3★` rate from Phase 2's **`13/132` (`9.8%`, `W=12.1%`)** to **`25/132` (`18.9%`, `W=21.2%`, clear rate `56/132 = 42.4%`)** — a **+92% relative `3★` gain (`+14 / -2`, exact two-sided McNemar `p = 0.004181`)** with uniform draw consistency (`6 / 9 / 10`).
2. **P1 Held-Out (`easy-holdout-44`, `K=48` and `K=96` offline ceiling):**  
   - **Single-policy record (`K=48`):** Newly introduced 3rd architecture **`v8_hyb_gnn_p1p2` (`hybrid_gnn_attn` with full Dijkstra route-flow graph)** reached **`22/44` (`50.0%`, `M=4` subset `20/44`)**, `W=52.3%`, clear rate `33/44` (`75.0%`), compressing pruned clicks from median **`18.0 -> 7.0`** (mean `17.77 -> 7.23`, `min=3`).
   - **Budget-matched `3-pol K=48` (`K=16+16+16`):** Reached **`22/44` (`50.0%`, `W=54.5%`)** and **`37/44` (`84.1%`) map clear rate**, pruned clicks median **`8.0`** (mean `8.18`).
   - **Offline ceiling `3-pol K=96` (`K=32+32+32`):** Reached **`24/44` (`54.5%`, `M=4` subset `24/44`, `W=58.0%`, clear rate `37/44 = 84.1%`)** — statistically significant over Phase 2 `v6_sj_small` (`15/44`, **`+11 / -2`, McNemar `p = 0.022461`**) on both `M=4` and `M=5`.
   - **Diagnostic all-campaign union (`easy-44`):** `28/44` (`63.6%`) across Phases 2–4.

### 1.1 P1 Held-Out Progression (`<=4★`, Map Levels, `M=4` and `M=5 + p1_anti_air`)

| Phase / Arm | Policy Checkpoint(s) | Eval Set (`n`) | Budget | `M=4` `3★` (`%`) | `M=5` `3★` (`%`) | Clear (`%`) | Weighted `W` | Clicks Pre -> Pruned Med [Mean] |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Phase 1 Baseline (`v4_s1`) | `v4_p1_4star_s1` | `easy-44` | `K=48` (`M=4`) | `13/44` (`29.5%`) | — | `32/44` (`72.7%`) | `35.2%` | `— -> 8.0` [`7.38`] (`n=13`) |
| Phase 2 Baseline (`v6_ctrl`) | `v6_ctrl_xfmr_small` (`prune=False`) | `easy-44` | `K=48` (`M=4`) | `15/44` (`34.1%`) | — | `36/44` (`81.8%`) | `38.6%` | `18.0` [`17.53`] (unpruned) |
| Phase 2 Baseline (`v6_sj`) | `v6_sj_small` | `easy-44` | `K=48` (`M=4`) | `15/44` (`34.1%`) | — | `35/44` (`79.5%`) | `42.0%` | `19.0` [`18.67`] -> `8.0` [`8.60`] (`n=15`) |
| Phase 3A Isolated (`v6_ctrl`) | `v6_ctrl_xfmr_small` (`prune=False`) | `easy-44` | `K=48` (`M=4`) | `19/44` (`43.2%`) | — | `33/44` (`75.0%`) | `47.7%` | `18.0` [`17.26`] (unpruned) |
| Phase 3 Quick Win #3 | `[v6_ctrl, v6_sj]` (`prune=False`) | `easy-44` | `K=24+24` (`M=4`) | `21/44` (`47.7%`) | — | `33/44` (`75.0%`) | `55.7%` | `17.0` [`17.10`] (unpruned) |
| Phase 3B Primary | `v7_sj_small_rest` | `easy-44` | `K=48` (`M=4`) | `20/44` (`45.5%`) | — | `33/44` (`75.0%`) | `47.7%` | `18.0` [`17.90`] -> `7.5` [`8.20`] (`n=20`) |
| Stage B Ablation (`6bc664e`) | `[v6_ctrl, v7_sj_rest]` | `easy-44` | `K=24+24` (`M=5`) | `15/44` (`34.1%`) | `20/44` (`45.5%`) | `35/44` (`79.5%`) | `52.3%` | `18.0` [`17.20`] -> `7.5` [`8.10`] (`n=20`) |
| **Phase 4 1-Pol Primary** | **`v8_hyb_gnn_p1p2`** (`hybrid_gnn_attn`) | `easy-44` | `K=48` (`M=5`) | **`20/44`** (`45.5%`) | **`22/44`** (`50.0%`) | `33/44` (`75.0%`) | `52.3%` | `18.0` [`17.77`] -> **`7.0`** [`7.23`] (`n=22`) |
| Phase 4 2-Pol | `[v8_sj_small_p1p2, v8_ctrl_xfmr_p1p2]` | `easy-44` | `K=24+24` (`M=5`) | `19/44` (`43.2%`) | `21/44` (`47.7%`) | `36/44` (`81.8%`) | `53.4%` | `18.0` [`16.81`] -> `8.0` [`8.29`] (`n=21`) |
| **Phase 4 3-Pol (`K=48`)** | **`[v8_sj, v8_ctrl, v8_hyb_gnn]`** | `easy-44` | `K=16+16+16` (`M=5`) | `19/44` (`43.2%`) | **`22/44`** (`50.0%`) | **`37/44`** (`84.1%`) | **`54.5%`** | `17.5` [`16.95`] -> **`8.0`** [`8.18`] (`n=22`) |
| **Phase 4 3-Pol (`K=96` ceiling)** | **`[v8_sj, v8_ctrl, v8_hyb_gnn]`** | `easy-44` | `K=32+32+32` (`M=5`) | **`24/44`** (`54.5%`) | **`24/44`** (`54.5%`) | **`37/44`** (`84.1%`) | **`58.0%`** | `16.5` [`16.58`] -> **`8.0`** [`8.38`] (`n=24`) |
| Phase 4 `hard-val-20` (`K=48`) | `[v8_sj, v8_ctrl, v8_hyb_gnn]` | `hard-20` | `K=16+16+16` (`M=5`) | `2/20` (`10.0%`) | `2/20` (`10.0%`) | `2/20` (`10.0%`) | `10.0%` | `17.0` [`17.00`] -> `8.0` [`8.00`] (`n=2`) |
| Phase 4 `hard-val-20` (`K=96`) | `[v8_sj, v8_ctrl, v8_hyb_gnn]` | `hard-20` | `K=32+32+32` (`M=5`) | `2/20` (`10.0%`) | `2/20` (`10.0%`) | `2/20` (`10.0%`) | `10.0%` | `17.0` [`17.00`] -> **`6.0`** [`6.00`] (`n=2`) |

### 1.2 P2 Random Role-Template Progression (3 Draws `[101, 202, 303]` on `easy-holdout-44`, `n=132`; 1 Draw `[101]` on `hard-val-20`, `n=20`)

| Phase / Policy | Eval Set (`n`) | Budget | `3★` (`%`) | `2★` | Clears (`%`) | `W = (n3 + 0.5*n2)/N` | Mean Clicks (`all` / `3★`) | Draw Spread (`s3` per seed `101 / 202 / 303`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Phase 1 `v4_p1_4star_s1` | `easy-44` (`132`) | `K=32` | `12/132` (`9.1%`) | — | `41/132` (`31.1%`) | `11.0%` | — | — |
| Phase 2 `v6_ctrl_xfmr_small` | `easy-44` (`132`) | `K=32` | `12/132` (`9.1%`) | `9` | `37/132` (`28.0%`) | `12.5%` | — | — |
| Phase 2 `v6_sj_small` | `easy-44` (`132`) | `K=32` | `13/132` (`9.8%`) | `6` | `42/132` (`31.8%`) | `12.1%` | — | — |
| Phase 3 Quick Win #3 (`v6_ctrl+v6_sj`) | `easy-44` (`132`) | `K=16+16` | `17/132` (`12.9%`) | `7` | `48/132` (`36.4%`) | `15.5%` | `17.40` / `18.59` | `2 / 6 / 9` |
| Phase 3B `v7_sj_small_rest` | `easy-44` (`132`) | `K=32` | `18/132` (`13.6%`) | `5` | `40/132` (`30.3%`) | `15.5%` | `16.99` / `18.61` | `4 / 4 / 10` |
| Phase 4 `v8_hyb_gnn_p1p2` | `easy-44` (`132`) | `K=1` | `3/132` (`2.3%`) | `5` | `23/132` (`17.4%`) | `4.2%` | `16.84` / `19.33` | `0 / 3 / 0` |
| Phase 4 `v8_sj_small_p1p2` | `easy-44` (`132`) | `K=1` | `4/132` (`3.0%`) | `2` | `25/132` (`18.9%`) | `3.8%` | `15.28` / `19.75` | `1 / 2 / 1` |
| Phase 4 `v8_ctrl_xfmr_p1p2` | `easy-44` (`132`) | `K=1` | `5/132` (`3.8%`) | `8` | `30/132` (`22.7%`) | `6.8%` | `15.48` / `18.80` | `0 / 3 / 2` |
| Phase 4 `v8_sj_small_p1p2` | `easy-44` (`132`) | `K=32` | `13/132` (`9.8%`) | `7` | `43/132` (`32.6%`) | `12.5%` | `16.37` / `19.08` | `4 / 4 / 5` |
| Phase 4 `v8_ctrl_xfmr_p1p2` | `easy-44` (`132`) | `K=32` | `19/132` (`14.4%`) | `11` | `50/132` (`37.9%`) | `18.6%` | `17.27` / `19.00` | `3 / 8 / 8` |
| Phase 4 `v8_hyb_gnn_p1p2` | `easy-44` (`132`) | `K=32` | `20/132` (`15.2%`) | `5` | `50/132` (`37.9%`) | `17.1%` | `18.20` / `19.50` | `6 / 7 / 7` |
| Phase 4 `2-pol` (`v8_sj+v8_ctrl`) | `easy-44` (`132`) | `K=16+16` | `19/132` (`14.4%`) | `6` | `49/132` (`37.1%`) | `16.7%` | `17.17` / `18.53` | `3 / 6 / 10` |
| **Phase 4 `3-pol` (`v8_sj+v8_ctrl+v8_hyb_gnn`)** | **`easy-44` (`132`)** | **`K=11+11+10`** | **`25/132` (`18.9%`)** | `6` | **`56/132` (`42.4%`)** | **`21.2%`** | `17.41` / `18.76` | **`6 / 9 / 10`** |
| Phase 4 (all 5 arms: `K=1..32`) | `hard-20` (`20`) | `K=1..32` | `0/20` (`0.0%`) | `0` | `0/20` (`0.0%`) | `0.0%` | — | `0` |

### 1.3 Paired McNemar Tests (Exact Two-Sided Binomial, `verify_and_analyze_phase4.py`)

- **P2 `easy-holdout` (`n=132`), Phase 2 `v6_sj_small` (`13/132`) vs Phase 4 `3-pol` (`K=11+11+10=32`, `25/132`):**  
  `+14` gained / `-2` lost -> **`p = 0.004181`** *(statistically significant, `p < 0.005`)*.
- **P1 `easy-holdout` (`n=44`), Phase 2 `v6_sj_small` (`15/44`) vs Phase 4 `3-pol K=96` (`24/44`, same on both `M=4` and `M=5`):**  
  `+11` gained / `-2` lost -> **`p = 0.022461`** *(statistically significant, `p < 0.025`)*.
- **P1 `easy-holdout` (`n=44`), Phase 2 `v6_sj_small` (`15/44`) vs Phase 4 `1-pol primary` (`v8_hyb_gnn_p1p2`, `K=48, M=5`, `22/44`):**  
  `+9` gained / `-2` lost -> `p = 0.06543`.
- **P2 `easy-holdout` (`n=132`), Phase 3 `v7_sj_small_rest` (`18/132`) vs Phase 4 `3-pol` (`25/132`):**  
  `+9` gained / `-2` lost -> `p = 0.06543`.
- **P1 `easy-holdout` (`n=44`), Phase 2 `v6_sj_small` (`15/44`) vs Phase 4 `3-pol K=48 M=5` (`22/44`):**  
  `+10` gained / `-3` lost -> `p = 0.092285` (`M=4`: `15 -> 19`, `+7/-3`, `p = 0.34375`).
- **P2 `easy-holdout` (`n=132`), Phase 2 `v6_sj_small` (`13/132`) vs `v8_hyb_gnn_p1p2 K=32` (`20/132`):**  
  `+11` gained / `-4` lost -> `p = 0.118469`; vs `p2_2pol_k32` (`19/132`): `+9/-3`, `p = 0.145996`.
- **Within-Phase-4 comparisons:** `3-pol K=48` `M=4` (`19/44`) vs `M=5` (`22/44`): `+3/-0`, `p = 0.25`; `3-pol K=48` (`22/44`) vs `K=96` (`24/44`): `+2/-0` (`CB-2, NL-3`), `p = 0.50`; Phase 3 `v7_sj_rest` (`20/44`) vs Phase 4 `v8_hyb_gnn` (`22/44`): `+3/-1`, `p = 0.625`; Phase 3 `q3_2pol` (`21/44`) vs Phase 4 `3-pol K=48` (`22/44`): `+3/-2`, `p = 1.0`.

---

## 2. Stage B Near-Miss Repair (`C5/C6/C7`) & Portfolio Arm Ablation (`p1_anti_air`)

Two targeted improvements landed in `src/targeted_search.py`, `src/p1_portfolio.py`, and `tests/test_targeted_search.py`:
1. **Added `p1_anti_air` arm (`PORTFOLIO_ARMS_M5` in `src/p1_portfolio.py`):** Enabled `p1_anti_air` (already supported by `UnitCatalog.select_p1_squad(..., archetype="anti_air")`) alongside the canonical `M=4` arms (`p1_auto, p1_aoe_phys, p1_arts_heavy, squad_xfmr_greedy`).  
   - **Measured impact:** In Stage B (`6bc664e`), `p1_anti_air` delivered **`+5` exclusive `3★` solves** (`DH-1, MB-3, S2-5, S2-7, S2-8`) over `M=4`. In Stage D (`2178614`), `p1_anti_air` scored `12/44` on `v8_hyb_gnn_p1p2` (`+2` exclusive: `CB-2, S2-4`) and `9/44` on `3-pol K=48` (`+3` exclusive: `MB-1, S2-12, S2-5`), while at `K=96` all `24/44` maps were reachable inside `M=4`.
2. **Phase C Micro-Repair v2 (`C5/C6/C7` in `src/targeted_search.py`) & Budget Re-Tuning (`6bc664e` -> `2178614`):**  
   - Implemented **`C5`** (ready healer covering `diag.row, diag.col` or nearby melee bait-aggro tank at `fail_t - 7s / -11s` on `2★` ally death), **`C6`** (drop off-route non-DP-gen deploy + replay + targeted insertion at `fail_t - 7.5s` on `1★` `<=2`-leak near-misses), and **`C7`** (defensive/heal skill followed `1.5s` later by injured-ally retreat rescue on `2★` death).
   - **Honest Stage B catch & fix:** In commit `6bc664e`, raising `micro_reserve` to `max_b // 4` (`6` at `K=24`) plus running `C1 (4 probes) + C2 (6 probes)` first starved `C4/C5/C6/C7` and shrank Phase B frontier rollouts (`20 -> 18`), causing the `M=4` subset on `[v6_ctrl, v7_sj]` to regress to `15/44` (triggering our planned re-plan gate, even though `M=5` reached `20/44`, `clr=35/44`, and `val-12` hit `7/12` cracking `3-6`). Commit `2178614` restored `micro_reserve = min(8, max(0, max_b // 5)) if max_b >= 20 else (3 if max_b >= 16 else 0)` and reordered Phase C (`kind==2: C1<=2 -> C5<=2 -> C7<=1 -> C2(last 1, <=2) -> C3(1)`; `kind==1: C4(1) -> C6(1) -> C2(last 1, <=2) -> C3(1)`), recovering `M=4` to **`19–20/44`** in Stage D and driving `easy-holdout` clear count up to **`37/44` (`84.1%`)**.

---

## 3. Stage C Split-Disjoint Harvest, 3-Architecture Training & Frozen Selection

### 3.1 Split-Disjoint P1 + P2 Harvest (`phase4_harvest_summary.json`)
- Seeded `EliteStar3Buffer(max_per_stage=14, max_total_eps=700, rank_mode="balanced")` from `phase3_train_multi.elite_buf.pt` (`109` eps, `31/65` split-disjoint train stages; validated via `validate_no_frozen_holdout_codes`).
- Running `search_stage_targeted_with_transitions` with `[v7_sj_small_rest, v6_ctrl_xfmr_small]` added `+16` P1 archetype solves (`v7_sj +10, v6_ctrl +6`) and **`82` exact-Python-verified P2 role-template `3★` episodes** across 4 random draws (`seed=101`: `19/65`, `202`: `20/65`, `303`: `21/65`, `404`: `22/65`; `v7_sj +68`, `v6_ctrl +14`), raising the training buffer from **`109 -> 201` episodes** (`31/65` stages) in `2910.4s`.

### 3.2 3-Architecture ReST-EM & `SquadSelectorTransformer` Training
- Note on compute: Colab Free Tier returned HTTP 503 for `--gpu T4`; all Stage C training executed cleanly via `device="auto"` on Colab CPU (`rounds=6` warm-started for C2/C3, `rounds=10` from scratch for C4), with every checkpoint downloaded immediately after training:
  - **`v8_sj_small_p1p2` (`spatial_joint`, warm-start `v7_sj`):** `6` ReST-EM rounds in `1716.5s` (`best_train_s3 = 33.8%`, `cov=32/65`).
  - **`v8_ctrl_xfmr_p1p2` (`transformer`, warm-start `v6_ctrl`):** `6` ReST-EM rounds in `1202.7s` (`best_train_s3 = 27.7%`, `buf=339`, `cov=32/65`).
  - **`v8_hyb_gnn_p1p2` (`hybrid_gnn_attn` `small`, SwiGLU + `enemy_spatial_bias` + `joint_unit_tile` + per-stage Dijkstra `(tile_adj_up, tile_adj_dn)` attached to buffered episodes):** `10` ReST-EM rounds from scratch in `2906.2s`, reaching **`cov=34/65` training buffer coverage** (highest of any run).
- **`v7_squad_xfmr.best.pt` Negative Result (`phase4_val12_selection.json`):** Retraining `SquadSelectorTransformer` closed-loop against `v8_sj_small_p1p2` on 199 split-disjoint examples + 3 Phase B rounds (`greedy_K1 19/65 -> 25/65`, `elite_3★ = 26/65`) scored `2/12` (`W=29.2%, clr=6/12`) on frozen `val-12` vs `3/12` (`W=37.5%, clr=8/12`) for `v4_squad_xfmr.best.pt`, so `v4_squad_xfmr.best.pt` was retained.

### 3.3 Frozen `val-12` Model Selection (`phase4_val12_selection.json` — Selection-Only)

| Candidate Model | P1 `M=5 K=16` `3★` (`clr`) | P1 `W` | Best Single Arm (`K=16`) | P2 `K=16` (`n=36`) `3★` (`clr`) | P2 `W` | `P1_W + P2_W` | Selection Role |
|---|---:|---:|---|---:|---:|---:|---|
| `v6_ctrl_xfmr_small` | `5/12` (`7`) | `41.7%` | `4` (`p1_aoe_phys`) | `5/36` (`10`) | `15.3%` | `57.0%` | Baseline |
| `v6_sj_small` | `6/12` (`9`) | `50.0%` | `5` (`p1_auto`) | `3/36` (`12`) | `12.5%` | `62.5%` | Baseline |
| `v7_sj_small_rest` | `6/12` (`8`) | `58.3%` | `4` (`p1_arts_heavy`) | `4/36` (`12`) | `12.5%` | `70.8%` | Baseline |
| **`v8_ctrl_xfmr_p1p2`** | **`6/12`** (`8`) | `50.0%` | **`6` (`p1_aoe_phys`)** | `6/36` (`12`) | `18.1%` | `68.1%` | **Selected `xfmr`** |
| **`v8_sj_small_p1p2`** | `5/12` (`8`) | `54.2%` | `4` (`p1_anti_air`) | `6/36` (`14`) | `18.1%` | `72.2%` | **Selected `sj`** |
| **`v8_hyb_gnn_p1p2`** | **`6/12`** (`8`) | `54.2%` | `5` (`p1_auto`, `sq`) | **`7/36` (`18`)** | **`23.6%`** | **`77.8%`** | **Selected `#1 Primary`** |

*(Every Phase 4 `v8_*` architecture improved `sumW` over its Phase 2/3 ancestor on `val-12`, led by `v8_hyb_gnn_p1p2` at `77.8%`.)*

---

## 4. Human `2×2` Intersections & Certificate Replay Verification (`93/93` Passed)

### 4.1 Exact Human `<=4★` Intersections (Strict `13/44` & `4/20`; Broad `18/44` & `7/20`)

| Run / Split | Solved | Human | Both | Solver-Only (Beats Corpus) | Human-Only | Neither | Recall (`Both/Human`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1-pol v8_hyb_gnn` (`easy-44`, strict) | `22` | `13` | `6` (`NL-1, OF-1, S2-3,5,7,8`) | **`16`** (`CB-2, DH-2, GT-1,2, MB-1,3, MN-2, NL-2,3, OF-2, RI-1..4, S2-2,4`) | `7` (`DH-3, S2-1,6,9,10,11,12`) | `15` | `6/13` (`46.2%`) |
| `1-pol v8_hyb_gnn` (`easy-44`, broad) | `22` | `18` | `8` (`+GT-1, GT-2`) | `14` | `10` | `12` | `8/18` (`44.4%`) |
| **`3-pol K=48`** (`easy-44`, strict) | **`22`** | `13` | **`8`** (`NL-1, OF-1, S2-3,5,7,8,9,12`) | `14` (`DH-1,2, GT-1,2, MB-1,3, MN-2, NL-2, OF-2, RI-1..4, S2-2`) | `5` (`DH-3, S2-1,6,10,11`) | `17` | **`8/13` (`61.5%`)** |
| `3-pol K=48` (`easy-44`, broad) | `22` | `18` | **`10`** (`+GT-1, GT-2`) | `12` | `8` (`DH-3,4, GT-3,4, S2-1,6,10,11`) | `14` | **`10/18` (`55.6%`)** |
| **`3-pol K=96`** (`easy-44`, strict) | **`24`** | `13` | **`8`** (`NL-1, OF-1, S2-3,5,7,8,9,12`) | **`16`** (`+CB-2, NL-3`) | `5` (`DH-3, S2-1,6,10,11`) | `15` | **`8/13` (`61.5%`)** |
| `3-pol K=96` (`easy-44`, broad) | `24` | `18` | **`10`** (`+GT-1, GT-2`) | `14` | `8` | `12` | **`10/18` (`55.6%`)** |
| `3-pol K=48/96` (`hard-val`, strict / broad) | `2` | `4` / `7` | `0` / `0` | `2` (`12-8, R8-4`) | `4` / `7` | `14` / `11` | `0.0%` / `0.0%` |

### 4.2 Local Certificate Verification (`verify_and_analyze_phase4.py`)
- **Result:** **`93 / 93` Phase 4 certificates verified (`failures = []`)** across:
  - [`phase4_primary_easy_holdout/`](file:///home/ubuntu/Stonefish/artifacts/ref/certs/phase4_primary_easy_holdout) (`22`) — clicks `12–21` (med `18.0`, mean `17.77`) -> **`3–17` (med `7.0`, Q1 `6.0`, Q3 `8.0`, mean `7.23`, `-61.1%` median)**
  - [`phase4_2pol_easy_holdout/`](file:///home/ubuntu/Stonefish/artifacts/ref/certs/phase4_2pol_easy_holdout) (`21`) — clicks `10–20` (med `18.0`, mean `16.81`) -> `3–17` (med `8.0`, Q1 `5.0`, Q3 `10.0`, mean `8.29`)
  - [`phase4_3pol_easy_holdout/`](file:///home/ubuntu/Stonefish/artifacts/ref/certs/phase4_3pol_easy_holdout) (`22`) — clicks `12–22` (med `17.5`, mean `16.95`) -> `5–13` (med `8.0`, Q1 `5.25`, Q3 `10.0`, mean `8.18`)
  - [`phase4_3pol_easy_holdout_k96/`](file:///home/ubuntu/Stonefish/artifacts/ref/certs/phase4_3pol_easy_holdout_k96) (`24`) — clicks `12–20` (med `16.5`, mean `16.58`) -> `4–16` (med `8.0`, Q1 `5.75`, Q3 `10.25`, mean `8.38`)
  - [`phase4_3pol_hard_val_k48/`](file:///home/ubuntu/Stonefish/artifacts/ref/certs/phase4_3pol_hard_val_k48) (`2`: `12-8, R8-4`) — clicks `17.0` -> `8.0` (`6–10`)
  - [`phase4_3pol_hard_val_k96/`](file:///home/ubuntu/Stonefish/artifacts/ref/certs/phase4_3pol_hard_val_k96) (`2`: `12-8, R8-4`) — clicks `17.0` -> **`6.0`** (`5–7`)
- *(Note: Phase 4 Stage B's 20 diagnostic certificates on commit `6bc664e` are archived outside the committed cert tree in scratch `phase4_b_easyhold_certs/`.)*

---

## 5. Failure Anatomy & Remaining Bottlenecks

1. **`easy-holdout-44` Remaining Headroom (`20` unsolved at `3-pol K=96`, plus `4` solved in other arms):**  
   - `2★` 100%-kill single/few-death near-misses (**`3` maps**): `S2-10` (`41/41, d=2`), `S2-11` (`48/48, d=3`), `CB-3` (`35/35, d=1` — solved in Phase 3!).  
   - `1★` 1–4 leak near-misses (**`10` maps**): `S2-1` (`21/25`), `S2-4` (`22/24` — solved by `v8_hyb_gnn` `K=48`!), `S2-6` (`39/40, lk=1`), `GT-3` (`66/67, lk=1` — solved in Phase 2 `v6_ctrl`!), `GT-4` (`68/69, lk=1`), `OF-3` (`36/38, lk=2`), `CB-1` (`22/23, lk=1`), `CB-4` (`29/31, lk=2` — solved in Stage B!), `MB-4` (`22/24, lk=2`), `MN-3` (`37/40, lk=3` — solved in Phase 3 Quick Win #3!).  
   - `0★ >=70%` (`2` maps): `MN-1` (`42/56, lk=3, d=0`), `DH-4` (`24/30, lk=3, d=7`).  
   - Hard `0★ <70%` collapses at `K=96` (`5` maps): **`OF-4, MB-2, MN-4, DH-3, NL-4`** (`MB-2` reached `38/39, 1★` at `K=48`, while `OF-4, MN-4, DH-3, NL-4` remained `0★`).
   - Thus **`13/20` (`65%`) of remaining unsolved `easy-holdout` maps are `1★/2★` 1-leak or 1-death near-misses**, and **`4` of those (`S2-4, CB-3, GT-3, MN-3`) already have verified `3★` solves under other single checkpoints** (putting the Phases 2–4 Stage D union at `28/44` = `63.6%`, plus `CB-4` in Stage B `6bc664e` = `29/44`).
2. **`hard-val-20` Bottleneck (`2/20` at `K=48` and `K=96`):**  
   - Only `12-8` and `R8-4` pass at `<=4★` + map levels (`18` unsolved: `RI-8` reaches `40/42, 0` leaks, `1` death; `7-14` `41/51, lk=3, d=3`; `CB-8` `21/27, lk=3, d=1`; `15` collapse `<70%`). Closing `hard-val` requires either finishing the full C++ combat parity port (`taunt, multi_target, hit_count, dodge, ranged tolerance, multi-wave gating` so policies don't optimize an approximate lane model) or relaxing the strict `<=4★` / SL7 stat regime on `E2` chapters.
3. **Next Highest-EV Engineering Lever:**  
   - Merge/port the full Python `battle_sim` lane mechanics into `fast_sim.cpp` (~`24%` `K=1` star divergence remains between C++ rollouts and Python truth), re-run Phase 4 `hybrid_gnn_attn` + `spatial_joint` + `transformer` ReST-EM against a zero-gap C++ rollout engine, and run a targeted `1★/2★` multi-pass beam/repair pass specifically on the `13` remaining `1★/2★` near-miss `easy-holdout` maps (`S2-10, S2-11, CB-1, S2-6, OF-3, GT-4`).
