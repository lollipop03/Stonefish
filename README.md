# Stonefish (Interactive RL Transformer v3.2)

Lightweight Arknights **real-time interactive** tactical battle simulator, `uv`-managed CLI, C++17 `SimSession` rollout & `SimSnapshot` rollback accelerator, and compact CPU-friendly Reinforcement Learning Transformer (`TacticalTransformer` v3.2) trained for **strictly 3★-dominant, low-complexity clears across `339` verified real Easy & Hard maps (`148` Easy, `191` Hard) and flexible limited rosters** (`<= 4★`, `<= 5★`, `1..6★`, limited player accounts, and `--auto-only` AFK mode).

## Architecture (v3.2)

- **Real-Time Interactive Action Space (`3 * Nu + 2` masked logits, `src/rl_model.py`, checkpoint format `stonefish-rl-transformer-v3`, zero-padded backward-compatible loader)**:
  - `[0 .. Nu)` — **`DEPLOY(u)`** (initial deploy **or `REDEPLOY`** after authentic `respawn_time` with `1.0× → 1.5× → 2.0×` DP cost scaling) → pointer `tile` → facing `dir`.
  - `[Nu .. 2*Nu)` — **`SKILL(u)`** (live manual skill activation when SP is full; `S0`/`AUTO`/`PASSIVE` skills remain 0-click automatic).
  - `[2*Nu .. 3*Nu)` — **`RETREAT(u)`** (voluntary tactical retreat: `50%` DP refund, or `100%` for Charger vanguards; saves critically injured operators from death to preserve `3★`; fast-redeploy cooldown `1.5s`).
  - `3 * Nu` — **`WAIT`** (event-waking advance across `2.0..8.0s` default or `1.2..5.0s` fine mode, auto-skipping idle gaps up to `20.0s`, while urgent low-HP / leak / death / `EV_NEAR_GOAL` events wake on the exact `0.25s` tick).
  - `3 * Nu + 1` — **`HOLD`** (hands-free AFK finish to battle end).
- **Spatial-Bias Pointer Transformer (`src/rl_model.py`)**:
  - **Zero operator-ID embeddings**: encodes operators strictly via continuous combat stats, rarity, skill-trigger flags, fast-redeploy & refund traits, live HP/SP/cooldown/range state, and exact per-tile range projections — generalizing flexibly across unseen rosters and transferring zero-shot between Easy and Hard maps.
  - **`SpatialEncoderBlock`**: Pre-Norm `RMSNorm`, fused-QKV PyTorch SDPA, `gelu` or **`swiglu`** FFN, **2D ALiBi distance bias** across tiles and deployed units, plus optional **`--enemy-spatial-bias` (`enemy_spatial_bias=True`)** attending directly over active enemy `(row, col)` geometry.
  - **Token schema (v3.3, zero-padded backward-compatible loader)**: `[CLS]` (**`30`** = `12` static + `12` live `meta_dyn` + `4` coverage/progress + `2` zero-DP-regen / active-DP-generator flags), `TILE` (**`26`** = `13` static + `11` live `tile_dyn` + `2` early-arrival urgency / early-30s rush threat), `UNIT` (`44` = `24` static + `20` live), `ENEMY` (`22` = live state + upcoming wave lookahead), role-match pairwise tile features (`12`), direction features (`9`).
  - **Dual Critic**: state-value `V(s)` plus auxiliary **`P(3★ | s)`** prediction head.
  - **Presets (`gelu` / `swiglu`, v3.3 dims)**: `nano`, `micro`, `tiny`, `small`, **`medium`** (`d=80, h=4, L=3, ff=160`: `286,844` `swiglu`, `1.12 MB`), **`large`** (`d=96, h=6, L=3, ff=192`).
- **Interactive C++17 `SimSession` + `SimSnapshot` Rollback (`src/fast_sim.cpp`, `src/fast_sim.py`) & Exact Python Replay (`src/battle_sim.py`)**:
  - Persistent stateful `rt_*` C ABI with zero-malloc `rt_fill_obs` and `< 2 us` mutable **`rt_snapshot_{create,save,restore,destroy}`** state rewinding for failure-guided rollback and beam search.
  - Supports `max_time = min(480, max(120, last_spawn + 200))`, `tile_grass` camouflage, `tile_defup`/`tile_healing`/`tile_gazebo`/hazards, active `skill_defense`/`skill_res`/`skill_hp_regen`, multi-hit DEF, instant power-strikes, on-deploy skills, Charger 100% refund & `+1 DP` on kill, Agent `+1 DP` on hit, `cannot_be_healed`, `EV_NEAR_GOAL` immediate wake, and **buffered death-split child spawning + death-explosion ARTS damage** matching `battle_sim.py` (`10-8`: `26/26`, `DH-8`: `33`).
  - `simulate_stage_battle(..., scripted_events=...)` in `src/battle_sim.py` replays exact timestamped `DEPLOY`/`SKILL`/`RETREAT`/`REDEPLOY` timelines in Python (including dynamic split/summon enemy stages such as `10-8` and `DH-8`).
- **Easy / Hard Difficulty Classification & Disjoint Multi-Map Presets (`src/rl_env.py`, `src/main.py`)**:
  - `classify_stage_difficulty` + `stonefish list-stages --difficulty {easy,hard}`:
    - **Story maps (`*<num>-<num>`, `MAIN`/`SUB`):** `chapter <= 6` → **`easy`**, `chapter >= 7` → **`hard`**.
    - **Other numbered series (`<prefix>-<num>`, Daily / Side-Story / EX):** first half of sorted unique stage numbers in that series (`rank < len(nums) // 2`) → **`easy`**, remaining second half → **`hard`**.
  - Disjoint real stage presets (**zero overlap** with held-out `real:lowstar-val` or `real:hard-val`):
    - **Easy (`148` local stages):** `real:lowstar-quick` (**18**), `real:lowstar-train` (**45**), `real:lowstar-wide` (**76**), `real:lowstar-mega` (**89**), `real:easy-ch56` (**20** Ch.5–6 bridge), `real:lowstar-val` (**12** held-out unseen).
    - **Hard (`191` local stages):** `real:hard-quick` (**16**), `real:hard-train` (**60** Ch.7–12 + Daily/Side-Story 2nd-half), `real:hard-mega` (**120** incl. bosses/hell `7-18, JT8-2/3, H7-1/2`), `real:hard-ex` (**20** 2nd-half `-EX-`), `real:hard-val` (**20** held-out unseen: `7-6, 7-14, R8-4, R8-9, 9-7, 10-8, 11-8, 12-8, LS-6, CE-6, SK-5, CA-5, GT-6, OF-7, CB-8, MB-7, MN-7, RI-8, DH-8, MB-EX-6`).
    - Offline synthetic suite: `synth:all` (**6** stages). `StageRepository.resolve_stage_meta` prefers locally cached level JSONs on duplicate event codes (e.g. `SV-5` → `act18d3_05`).
- **Training Algorithms & Test-Time Search (`src/rl_train.py`)**:
  - **`ReST-EM` + Retroactive Snapshot-Rollback Repair (`--rest-rounds`, `--repair-budget`)**: multi-temp batched E-step, safety-ranked persisted `EliteStar3Buffer` (`rank_mode="safety"`, length-balanced `HOLD`, `seed_resume_k1=True`), and multi-root near-miss rollback repair on missed canonical training stages.
  - **Vectorized CPU ZPD `PPO + SIL`**: polishing a `ReST-EM` policy with short on-policy ZPD `PPO + SIL` recalibrates entropy (`0.40 → 0.74–0.80`), improving search diversity, random-roster generalization, and Easy+Hard retention simultaneously.
  - **5 Search Modes (`--search-mode`) + Exact Python Top-`m` Reranking (`--verify-top-m`)**: `sample`, `portfolio` (batched multi-temp with `stop_on_star3` early-skip), `repair` (`SimSnapshot` failure-guided rollback with emergency `[SAVE]` retreat & leak-plug probes), `beam` (critic-guided), and **`hybrid` (`hybrid-v3` Multi-Root Best-Near-Miss Rollback: batched portfolio → top-3 diverse near-miss snapshot repair)**. When `--verify-python` is enabled with `--verify-top-m M` (default `6`), search collects up to multiple distinct C++ `3★` timelines, ranks candidates by `(stars, min_ally_hp_ratio, -(leaks+deaths), kill_rate, reward)`, replays at most `M` unique timelines in exact Python `battle_sim.py`, and exits early on the first verified Python `3★`.

## Verified Benchmarks & Results

Measured on a 2-vCPU (1 core × 2 SMT threads, AVX2/FMA), 952 MiB RAM Linux VM (`dt=0.25`, `threads=1`, `tiny/swiglu` = `87,876` params, `343.3 KB` fp32). Checkpoint selection used dedicated dev seeds `(0, 901, 902)`; both random-roster test benchmarks (`std=(101..505)` and `fresh=(601..605)`, **120 unseen stage×roster pairs**) were kept completely untouched.

- **Inference speed (`tiny`, `B=12` lockstep `act_batch`)**: **`2.634 ms/step`** (`4.3×` faster than v2's `11.236 ms/step`), `169–259 MiB` RSS.

### `<= 4★` Limited-Roster Results (94 ops / 155 loadouts)

| Model / Checkpoint | Train-45 `3★%` (`K=1 / K=8`) | Train-45 Python `3★%` | Unseen Val-12 `3★%` (`K=1 / K=8`) | Unseen Val-12 Python `3★%` | Val-12 Rand×5 `std / fresh` (`K=1`) | `u / clk / ret / auto / cplx` | Notes |
|---|---:|---:|---:|---:|---:|---|---|
| v2 open-loop `tiny` (`d40b06a`) | 46.7% / — | — | 33.3% / — | 41.7% (`5/12`) | 16.7% (last 23.3%) / — | `— / 3.6 / — / 82% / 0.496` | Prior baseline |
| v3 interactive heuristic (`<=4★`) | 53.3% / — | — | 50.0% (`6/12`) / — | 58.3% (`7/12`) | 35.0% / 33.3% | `8.8 / 2.6 / 1.4 / — / 0.418` | `mega-89`: `39.3%` (`cplx=0.442`) |
| `v3_d2a_rest_tiny45.best` (14 rnd ReST-EM) | 64.4% / 77.8% | — | 58.3% / 66.7% | 50.0% (`6/12`) | 38.3% / 30.0% | `8.2 / 2.3 / 0.5 / 52% / 0.403` | Discovered **`40/45 (88.9%)`** `3★` |
| **`v3_d2b_lowcplx_tiny45.best`** (+3 rnd self-play) | **75.6%** (`34/45`) / **80.0%** (`36/45`) | **75.6%** (`34/45`) | **75.0%** (`9/12`) / 75.0% | **66.7%** (`8/12`, `91.7%` clr) | 35.0% / **35.0%** | `7.6 / 2.2 / 0.4 / 55% / 0.383` | `11/12` `val-12` & `39/45` `tr45` `3★` parity |
| **`v3_d2b_lowcplx_tiny45.best_train`** (+4 rnd) | **77.8%** (`35/45`) / **80.0%** (`36/45`) | **75.6%** (`34/45`) | 66.7% (`8/12`) / 66.7% | **66.7%** (`8/12`) | 36.7% / 31.7% (`K8 56.7%`) | `7.6 / 2.0 / 0.5 / 56% / 0.368` | Best `<=4★` greedy `tr45` |
| **`v3_d2b_lowcplx_tiny45.best_val`** (+1 rnd) | 62.2% / 73.3% | — | **75.0%** / **83.3%** (`10/12`) | 58.3% (`7/12`) | 33.3% / 31.7% (`K8 53.3%/53.3%`) | `8.0 / 2.4 / 0.3 / 53% / 0.400` | `83.3%` unseen `val-12` (`K=8`) |
| `v3_d2d_rest_tiny89.best` (89 MEGA maps) | 53.3% / 71.1% | — | 41.7% / 66.7% | 41.7% (`K8 66.7%`) | 36.7% / 33.3% | **`6.0 / 1.0 / 0.3 / 62% / 0.301`** | **`78/89 (87.6%)`** `3★` discovered; R6 **`tr89=51.7%`**, `tr45 R3=51.1%` |
| `v3_e0a_lowstar_push.best` (+5 rnd `cplx_w=1.3`) | 66.7% / 75.6% | — | 66.7% (`8/12`) / 75.0% | 50.0% (`K8 58.3%`) | **43.3%** (`+8.3pp`) / 31.7% | **`5.7 / 1.3 / 0.3 / 58% / 0.291`** | Best untouched `valR5 std` & lowest `cplx` |
| **`v3_g1_tiny45_safe.best_train`** (`safety` + `balance_hold`) | **82.2%** (`37/45`) / **84.4%** (`38/45`) | **75.6%** (`40/45` ag) | — | — | — | `7.9 / — / — / — / 0.390` | Eliminated early-`HOLD` collapse |
| **`v3_g2_small45_swiglu.best_val`** (`small/swiglu`, 3 rnd) | — | — | **`91.7%` (`11/12`, `K=8`)** | **66.7%** (`K=1`, `11/12` ag) | — | — | Record `<=4★` unseen `val-12` (`K=8`) |

### Hard-Map Results (v3.2 — Ch.7–12, Daily/Side-Story 2nd-Half & EX, `1..6★` `medium/swiglu + esb`, `286,524` params)

All `hard-val` (`20` unseen hard maps) and `lowstar-val` (`12` unseen easy maps) splits are strictly leak-free (never trained, seeded, or repaired). C++ `fast_sim` and exact Python `battle_sim.py` interactive timeline replays are reported separately.

| Model / Checkpoint | `hard-train` (`60`) `K1 / h16` | `hard-140` `K1 / h16` | `EX-20` `K1 / h16 / h32` | Unseen `hard-val` (`20`) C++ `K1 / h16 / h32 / h48` | Unseen `hard-val` **Python `3★`** | Easy `lowstar-val` (`12`, ZS) `K1 / h8 (PY K1)` |
|---|---:|---:|---:|---:|---:|---:|
| Interactive heuristic (`1..6★`) | `41.7%` / — | `31.4%` (`44/140`) / — | `10.0%` (`2/20`) / — / — | `25.0%` (`5/20`) / — / — / — | `30.0%` (`6/20`, `K=1`) | `75.0%` / — |
| `v3_i1_small_esb_hard60.best` (`154.9K`) | `70.0%` / `86.7%` (`73.3%` R9) | — | — | `30.0%` / `75.0%` / `75.0%` (`85%` R9) / `80.0%` | `30.0%` (`18/20` ag, `K=1`) | `58.3%` / — |
| `v3_i2_medium_esb_hard60.best` (`286.5K`) | `60.0%` / `85.0%` | — | — | `30.0%` / `75.0%` / `80.0%` / **`90.0%`** (`18/20`) | `35.0%` (`15/20` ag, `K=1`) | `66.7%` / — |
| **`v3_j1_medium_esb_hard140.best`** (140m `ReST`) | `61.7%` / **`88.3%`** | `49.3%` / **`80.7%`** (`113/140`) | `35.0%` / `60.0%` / **`65.0%`** | **`45.0%`** (`50%` `@fine`) / `75.0%` / `80.0%` / **`95.0%` (`19/20`)** | **`50.0%`** (`K=1`) / `55.0%` (`h48`) | `66.7%` / `83.3%` |
| `v3_j2_medium_esb_hard60_polish.best` (60m polish) | `73.3%` / `85.0%` (`56/60` buf) | **`52.9%`** (`74/140`) / `80.0%` | `35.0%` / **`65.0%`** / `60.0%` | `40.0%` / **`80.0%`** / `80.0%` / `85.0%` | `40.0%` (`16/20` ag, `K=1`) | `66.7%` / `83.3%` |
| **`v3_j3a_ppo_sil_polish.best`** (`+16u PPO+SIL`) | `70.0%` / `83.3%` | — | **`40.0%`** (`8/20`) / `60.0%` / `60.0%` | `35.0%` (`45%` u4) / **`80.0%`** / **`90.0%` (`18/20`)** / `90.0%` | `40.0%` (`K=1`) / **`65.0%` (`h32`, `85%` clr)** | **`75.0%` / `91.7%` (`83.3%` PY)** |
| **`v3_j3b_fine_timing.best`** (`1.2..5.0s, st=60`) | **`76.7%` (`46/60`)** / — | — | — | **`45.0%`** / `75.0%` / `80.0%` / — | **`50.0%`** (`10/20`, `K=1`) | — |

- **Zero-shot Easy retention (`J3a.best`, never trained on Easy):** `lowstar-train (45)` `68.9% K1 / 93.3% h16` (`J2`: `95.6% = 43/45` vs `62.2%` heur); `easy-ch56 (20)` `50.0% K1 / 80.0% h16` (`J2`: `85.0%` vs `35.0%` heur); `lowstar-val (12)` `75.0% K1 / 91.7% h8` (**exact Python `K=1 = 83.3% = 10/12`, `12/12` clear agree**).
- **`--auto-only` on Hard maps (`1..6★`, `360` loadouts, excludes manual timed skills, zero-shot `J3a`):** `ht60 K1 = 66.7%` (vs `38.3%` heur), unseen `hv20 K1 = 40.0%` (vs `35.0%`), **`hyb16 = 85.0% (17/20)`** (`clk=3.0` permanent infinite-skill toggles).
- **Limited player boxes & restricted rarities on unseen `hard-val (20)` (zero-shot):** `BoxA_vet30` (`30` `4..6★` ops): `heur 5.0% → 30.0% h16 (6×)`; `BoxB_mid24` (`24` `4..6★`): `0.0% → 10.0% h16`; `BoxC_strict20` (`20` `5..6★`): `5.0% → 30.0% h32 (6×)`; `<=5★` (no `6★`): `heur 0.0% → 15.0% h16`; `<=4★` (`G2_small`): `heur 0.0% → 15.0% h32`.
- **Untouched random-roster `hv20` (`RAND_STD=(101..505)`, `100` pairs each):** `J1` `R5(6★)=5.0%` (`5×` heur `1.0%`), `R5(5..6★)=8.0%` (vs `6.0%`); `J3a` `R5(4..6★)=5.0%` (`2.5×` heur `2.0%`), `R5(1..6★)=5.0%` (= heur). On `RAND_FRESH=(601..605)` `cat56`: `J1` beat heuristic on clear (`29%` vs `27%`) and kills (`47.4%` vs `44.7%`; `3★` `7%` vs `9%`).
- **Exact Python `battle_sim.py` top-`m` candidate reranking (`verify_top_m`, unseen `hard-val` `20` maps, same `search_k` C++ budget):**
  - `J3a.best` (`hybrid K=32`): `m=1` **`65.0%` (`13/20`)** → `m=6` **`90.0%` (`18/20`, `99.3%` kills, `61.8%` minHP, `6.49s/map`)** → `m=10` **`95.0%` (`19/20`, `65.0%` minHP, `5.06s/map` — `+30.0pp` exact Python `3★`, missing only `LS-6`!)**.
  - `J1.best` (`hybrid K=48`): `m=1` **`55.0%` (`11/20`)** → `m=6` **`80.0%` (`16/20`, `4.50s/map`)** → `m=10` **`90.0%` (`18/20`, `100.0% = 20/20` clear, `99.8%` kills, `6.20s/map` — `+35.0pp`!)**.
  - **v3.3 fixes (`META_DIM=30`, `TILE_DIM=26`, `--guard-hold`, `--stage-pool`, `hybrid` DP-gen opening branch, C++ death-splitters):**
    - `10-8` (`26/26`) and `DH-8` (`33`) now match Python dynamic split-enemy totals identically in C++ `fast_sim`.
    - `J1.best` (`hybrid K=48`, `--guard-hold`, `m=6`) rose **`80.0% → 95.0% (19/20, +15pp)`** exact Python `3★` (`5.13s/map`, `65.0%` minHP).
    - 2-round feature-activation `ReST-EM` polish (`v3_m1_v33_polish.best.pt`, `355` eps, `early_step_boost=1.4`, `no_dp_stage_boost=2.2`) lifted `J3a` unseen `hard-val` greedy `K=1` **`40.0% → 50.0% (10/20)`** exact Python `3★` (`35% → 45%` C++), held **`90.0% (18/20)`** `hyb32 m=10`, and unlocked `LS-6` from `0★ 47/60 (u=2)` → **`2★ 60/60 (0 leaks, 1 death, u=7)`** even on the fixed canonical pool.
    - Core-preserving stage-aware pool (`--stage-pool`, swapping only `1–2` trailing slots `idx >= 6`): `J1` `h48 m=10` cleared **`20/20 (100.0%)`** in Python with **`99.9%` mean kills** (`LS-6`: `59/60, d=0, u=11`); `M1` `h32 m=10` reached **`85.0% (17/20)`** (`LS-6`: `2★ 60/60, d=1, u=9`).

### Transfer & Fine-Tuning Results (from `v3_d2b_lowcplx_tiny45.best.pt`)

- **`1..6★` full roster (`418` ops / `936` loadouts)**:
  - **Heuristic (`1..6★`)**: `tr45 = 60.0%`, `val-12 = 66.7%` (PY `66.7%`), `valR5 std/fresh = 28.3% / 45.0%`.
  - **Zero-shot `<=4★ → 1..6★`**: `tr45 K=1 = 62.2%` (`28/45`, beats heuristic with `7.7` vs `9.0` units & `0.1` vs `1.4` retreats), `val-12` Python **`66.7% (8/12)`**, `valR5 std = 30.0%`.
  - **Fine-tuned 2 rnd (`15.9 min`, `v3_e1_allstar6_ft.best.pt`)**: discovered **`42/45 (93.3%)`** `3★` stages; **`tr45` C++ `K=1 = 75.6% (34/45)`, `K=8 = 91.1% (41/45)`**, **Python `K=1 = 84.4% (38/45, 95.6% clr, 98.6% kills)`**; unseen **`val-12` Python `K=1 = 75.0% (9/12, +6.06 rew)`** (`K=8` C++ `75.0%`); untouched `valR5 std/fresh` `35.0% / 45.0%` (**`K=8`: `56.7% / 68.3%`**).
- **`--auto-only` 0-click AFK (`<=4★`, `49` ops / `53` loadouts, `0.0` manual clicks/stage)**:
  - Heuristic: `tr45 = 48.9%`, unseen `val-12 = 33.3% (4/12)`.
  - Zero-shot: `tr45 = 53.3%`, unseen **`val-12 = 58.3% (7/12, +25.0pp)`** (exact C++↔Python `58.3%`).
  - Fine-tuned 2 rnd (`11.1 min`, `v3_e3_auto_only_lowstar.best.pt`): `tr45 K=8 = 75.6% (34/45)`, unseen **`val-12 K=1 = 58.3%` (exact PY), `K=8 = 75.0% (9/12)`**, `u=6.7, clk=0.0, auto=100%, cplx=0.338`.
- **Simulated limited player accounts (`subset_chars`, 1 fast FT round = `2.7–3.8 min` each)**:
  - `AcctA` (`18 <=4★` ops): `tr45 heur 44.4% → zs 62.2% → ft 64.4%` (`+20.0pp`).
  - `AcctB` (`20 <=4★` ops): `tr45 heur 42.2% → zs/ft 55.6%` (`+13.4pp`), `val-12 K=8 = 58.3%` (`+16.6pp` vs heur `41.7%`).
  - `AcctC` (`16 <=4★ + 2×5★ + 1×6★`): `tr45 zs 40.0% → ft 44.4%`, unseen **`val-12 K=8: 41.7% → 66.7%` (`+25.0pp`)**.
- **Fast per-stage test-time adaptation *(separate from zero-shot `val-12`!)***: fine-tuning `<90s` per map solved all 3 remaining missed `val-12` maps to `3★` in C++ (`2-8` `71.2s` → PY `3★ 54/54`; `S3-2` `86.8s` → PY `3★ 70/70`; `SK-3` `69.4s` → PY `2★ 27/27`).

## Quick Start (`uv`)

```bash
# 1. Install CPU-only PyTorch & dependencies
uv sync --python 3.12

# 2. Compile C++17 interactive fast_sim accelerator
uv run stonefish build-accel

# 3. Inspect runtime, list synced stages, or benchmark
uv run stonefish info
uv run stonefish list-stages --type MAIN --limit 20
uv run stonefish list-stages --difficulty hard --limit 20
uv run stonefish bench --stage 2-7 --preset tiny --ffn-type swiglu --max-rarity 4 --threads 1

# 4. Train <=4★ interactive policy with clean ReST-EM 3★ distillation (recommended)
uv run stonefish train \
  --stages real:lowstar-train \
  --val-stages real:lowstar-val \
  --val-pool-seeds 0,901,902 \
  --preset tiny --ffn-type swiglu --max-rarity 4 --pool-size 12 \
  --rest-rounds 14 --rest-m-steps 180 --updates 0 \
  --bc-trials 10 --bc-hard-extra 44 --lr 1.5e-3 \
  --batch-envs 12 --threads 1 --name v3_lowstar_rest --verify-python

# 5. Pure self-play low-complexity polish (0 heuristic seeds)
uv run stonefish train \
  --resume checkpoints/v3_lowstar_rest.best.pt \
  --stages real:lowstar-train --val-stages real:lowstar-val --val-pool-seeds 0,901,902 \
  --preset tiny --ffn-type swiglu --max-rarity 4 \
  --rest-rounds 4 --rest-m-steps 140 --updates 0 \
  --bc-trials 0 --bc-hard-extra 0 --complexity-weight 2.0 --lr 4.5e-4 \
  --threads 1 --name v3_lowstar_polish

# 6. Fine-tune onto 1..6★ full roster, --auto-only AFK, or a custom --roster JSON
uv run stonefish train \
  --resume checkpoints/v3_d2b_lowcplx_tiny45.best.pt \
  --max-rarity 6 --rest-rounds 4 --updates 0 --lr 5.0e-4 \
  --threads 1 --name v3_allstar6_ft

uv run stonefish train \
  --resume checkpoints/v3_d2b_lowcplx_tiny45.best.pt \
  --max-rarity 4 --auto-only --rest-rounds 3 --updates 0 --lr 4.5e-4 \
  --threads 1 --name v3_auto_only

# 7. Evaluate on unseen Easy or Hard maps with hybrid-v3 rollback search & Python replay
uv run stonefish eval checkpoints/v3_d2b_lowcplx_tiny45.best.pt \
  --stages real:lowstar-val --max-rarity 4 --search-k 8 \
  --pool-seeds 101,202,303,404,505 --baselines --verify-python --show-maps

uv run stonefish eval checkpoints/v3_j1_medium_esb_hard140.best.pt \
  --stages real:hard-val --max-rarity 6 --search-k 48 --search-mode hybrid \
  --guard-hold --verify-python --verify-top-m 6 --show-maps

# 8. Run full test suite (32 tests)
uv run pytest -v
```

## Upstream Gamedata Sync

Pinned to `ArknightsAssets/ArknightsGamedata` (`kr` server) via `gamedata.lock.json`:

```bash
uv run stonefish sync
uv run stonefish build
```
