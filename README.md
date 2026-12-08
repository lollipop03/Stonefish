# Stonefish (Interactive RL Transformer v3)

Lightweight Arknights **real-time interactive** tactical battle simulator, `uv`-managed CLI, C++17 `SimSession` rollout accelerator, and compact CPU-friendly Reinforcement Learning Transformer (`TacticalTransformer` v3) trained for **strictly 3★-dominant, low-complexity clears across diverse real maps and flexible limited rosters** (`<= 4★` focus, with zero-shot & fine-tuning transfer to `1..6★`, limited player accounts, and `--auto-only` hands-free mode).

## Architecture (v3)

- **Real-Time Interactive Action Space (`3 * Nu + 2` masked logits, `src/rl_model.py`, checkpoint format `stonefish-rl-transformer-v3`)**:
  - `[0 .. Nu)` — **`DEPLOY(u)`** (initial deploy **or `REDEPLOY`** after authentic `respawn_time` with `1.0× → 1.5× → 2.0×` DP cost scaling) → pointer `tile` → facing `dir`.
  - `[Nu .. 2*Nu)` — **`SKILL(u)`** (live manual skill activation when SP is full; `S0`/`AUTO`/`PASSIVE` skills remain 0-click automatic).
  - `[2*Nu .. 3*Nu)` — **`RETREAT(u)`** (voluntary tactical retreat: `50%` DP refund, or `100%` for Charger vanguards; saves critically injured operators from death to preserve `3★`!).
  - `3 * Nu` — **`WAIT`** (event-waking advance across `2.0..8.0s`, auto-skipping idle gaps up to `20.0s`, while urgent low-HP / leak / death events wake on the exact `0.25s` tick).
  - `3 * Nu + 1` — **`HOLD`** (hands-free AFK finish to battle end).
- **Spatial-Bias Pointer Transformer (`src/rl_model.py`)**:
  - **Zero operator-ID embeddings**: encodes operators strictly via continuous combat stats, rarity, skill-trigger flags, fast-redeploy & refund traits, live HP/SP/cooldown/range state, and exact per-tile range projections — generalizing flexibly to unseen limited rosters and transferring zero-shot from `<= 4★` (`94` ops) to `1..6★` (`418` ops).
  - **`SpatialEncoderBlock`**: Pre-Norm `RMSNorm`, fused-QKV PyTorch SDPA, `gelu` or **`swiglu`** FFN, and **2D ALiBi distance bias** (`torch.cdist` over normalized `(row, col)` coordinates of tiles and deployed units).
  - **Token schema**: `[CLS]` (`28`), `TILE` (`24`), `UNIT` (`44` = `24` static + `20` live), `ENEMY` (`16`), pairwise tile features (`8`), direction features (`6`).
  - **Dual Critic**: state-value `V(s)` plus auxiliary **`P(3★ | s)`** prediction head.
  - **Presets**: `nano` (`32,414` params, `126.6 KB`), `micro` (`62,036` `gelu` / `62,676` `swiglu`), `tiny` (`87,876` params, `343.3 KB`, default), `small` (`152,996` `gelu` / `154,020` `swiglu`).
- **Interactive C++17 `SimSession` (`src/fast_sim.cpp`, `src/fast_sim.py`) & Exact Python Replay (`src/battle_sim.py`)**:
  - Persistent stateful `rt_*` C ABI with zero-malloc `rt_fill_obs`, `max_time = min(480, max(120, last_spawn + 200))` matching `battle_sim.py`, `tile_grass` bush camouflage, `tile_defup`/`tile_healing`/`tile_gazebo`/hazards, active `skill_defense`/`skill_res`/`skill_hp_regen`, multi-hit DEF, instant power-strikes, on-deploy skills, Charger 100% refund & `+1 DP` on kill, Agent `+1 DP` on hit, and `cannot_be_healed`.
  - `simulate_stage_battle(..., scripted_events=...)` in `src/battle_sim.py` replays the exact timestamped `DEPLOY`/`SKILL`/`RETREAT`/`REDEPLOY` timeline in Python for cross-verification.
- **Catalog, Multi-Map Splits & 3★-Dominant Low-Complexity Reward (`src/rl_env.py`)**:
  - `UnitCatalog`: default `1..4★` (`94` unique ops / `155` loadouts; `--auto-only`: `49` ops / `53` loadouts); full `1..6★` (`418` ops / `936` loadouts); custom limited player accounts via `--roster` / `subset_chars()`.
  - Disjoint real stage presets (**zero overlap** with held-out `real:lowstar-val`):
    - `real:lowstar-quick` (**18** stages), `real:lowstar-train` (**45** core Ch.0–Ch.3, S3, LS/CE/SK/CA/AP/PR), `real:lowstar-wide` (**76** = 45 + 31 extra Ch.2–Ch.4 / S2–S4 / Daily), `real:lowstar-mega` (**89** = 45 core + 12 S2 + 32 Side-Story `GT/OF/CB/MB/MN/RI/DH/NL 1..4`).
    - `real:lowstar-val` (**12** held-out unseen stages: `0-5, 0-11, 1-4, 1-12, 2-4, 2-8, 3-2, 3-6, S3-2, LS-3, CE-3, SK-3`).
    - Offline synthetic suite: `synth:all` (**6** stages).
  - `compute_rl_reward` enforces strict `fail < 1★ < 2★ << complex 3★ < low-complexity 3★` ordering (`+6.50` terminal bonus for `3★`, vs `+1.20` for `2★` and `+0.50` for `1★`, plus complexity bonus strictly inside `3★` clears and `-1.80` per ally death / `-1.50` first leak).
- **Training Algorithms (`src/rl_train.py`)**:
  - **`ReST-EM` iterative 3★ distillation (`--rest-rounds`)**: multi-temperature batched E-step search with miss-focused oversampling, pure-`3★` `EliteStar3Buffer`, stage-balanced miss-boosted reward-weighted CE M-step, and balanced non-`3★` critic/`P(3★)` calibration (`unlik_coef=0.0` default; masks out `WAIT`/`HOLD`). Saves `.best.pt`, `.best_train.pt`, `.best_val.pt`, `.last.pt`.
  - **Vectorized CPU PPO + BC + SIL + ExIt**: Zone-of-Proximal-Development (ZPD) curriculum, balanced BC warm-start critic calibration, Elite `3★` Self-Imitation Learning, and optional hard-stage Expert Iteration.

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

# 7. Evaluate on unseen maps with optional K-rollout search, custom roster & Python replay
uv run stonefish eval checkpoints/v3_d2b_lowcplx_tiny45.best.pt \
  --stages real:lowstar-val --max-rarity 4 --search-k 8 \
  --pool-seeds 101,202,303,404,505 --baselines --verify-python --show-maps

# 8. Run full test suite (25 tests)
uv run pytest -v
```

## Upstream Gamedata Sync

Pinned to `ArknightsAssets/ArknightsGamedata` (`kr` server) via `gamedata.lock.json`:

```bash
uv run stonefish sync
uv run stonefish build
```
