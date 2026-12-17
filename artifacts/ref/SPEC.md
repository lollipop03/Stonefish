# Stonefish Gate & Optimal-Play Specification (Updated 2026-12-15)

## 1. Objective & Truth Definition
- **Goal:** Given a full structured map description (`30 meta / 26 tile / 44 unit / 22 enemy`; no prose/text channel), output optimal play offline (`5-6 s/map` search acceptable).
- **Optimal Play Ordering:**
  1. **Primary:** Clear at **`3★`** (`cleared=True`, `leaked_count=0`, `ally_deaths=0`).
  2. **Secondary:** **Fewest interactive actions (clicks)** = `DEPLOY / REDEPLOY + SKILL (manual) + RETREAT`. `WAIT` and `HOLD` are **not** clicks.
- **Truth Oracle:** `0.25 s`-resolution timeline replaying exact `battle_sim` (Python replay Parity is the release gate).

## 2. Investment & Rarity Policy
- **Rarity:** `1..4★` (`<=4★` inclusive).
- **Levels (`--stage-levels`):** Exact `stage_table.json` `dangerLevel` string per map (`LV.N` -> E0 LvN, `1차 정예화 Lv.N` -> E1 LvN, `2차 정예화 Lv.N` -> E2 LvN), clamped per operator phase cap (`3★` E1 <= 55, `4★` E1 <= 60).
- **Missing Recommendation Fallback:** `(a)` another stage sharing the same code -> `(b)` chapter/series median -> global median (provenance tracked in `artifacts/ref/map_manifest.tsv`; gate summaries must flag median-filled guesses).
- **Fixed Investment:** `skill_level = 7` for `E0`/`E1` (`skill_level = 10` / M3 unlocked when map `dangerLevel >= E2` per owner decision 2026-12-17), `equip_level = 0` (no modules), `favor_percent = 100`.

## 3. Splits & Targets
- **Official Split Partition (`295` non-overlapping stage codes in `artifacts/ref/map_manifest.tsv`):**
  - **Easy (`135` codes, `real:lowstar-*`):** story `chap <= 6`, first half of sorted non-story series numbers.
  - **Hard (`160` codes, `real:hard-*`):** story `chap >= 7`, second half of sorted non-story series numbers.
  - **Held-out Benchmarks:** `real:lowstar-val` (`12`), `real:easy-holdout` (`44`, S2 + sidestory, disjoint from `lowstar-train`/`val`), `real:hard-val` (`20`).

| Gate | Squad Selection Policy | Metric | Easy Target | Hard Target |
|---|---|---|---|---|
| **P1** | Model-chosen / favorable `12`-op squad (`<=4★`), pass = `>=1` attempt reaches `3★` | `3★` rate | **`100%`** | **`75%`** *(lowered from `85%` on 2026-12-15)* |
| **P2** | Random `12`-op squad from role template (`2 VG + 2 G + 2 D [1 pure + 1 heal] + 2 S + 2 C + 2 M`, `0-4` Sup/Spec 1:1 swaps) | `W = (n_3★ + 0.5 * n_2★) / N` | **`80%`** | **`60%`** |

## 4. Measurement & Contamination Discipline
- Evaluate strictly via standalone `scripts/gate_eval.py` (which enforces `--stage-levels`, post-`d2b8ca3`).
- `real:lowstar-val` (`val-12`) is frozen as a **selection/sanity set only**; headline uncontaminated `real:easy-holdout` (`44`) and `real:hard-val` (`20`) with the `2×2` human-intersection partition (`|Solved ∩ Human| / |Human|` + `|Solved \ Human|`).
- Never compare `fixed-pool` draws (`--extra=""`) against `--p1-squad` rows as if they were the same policy; check `policy_mode` in each `gate_*.json`.
- Never quote in-training `val 3★=` lines as authoritative gate metrics.
- Held-out `zoot-plus-store` guides matching `lowstar-val` (`9/12`), `easy-holdout` (`13/44`), or `hard-val` (`4/20`) are **frozen** against training/tuning to avoid gate contamination.
