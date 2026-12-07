# Stonefish (Minimal RL Transformer v2)

Lightweight Arknights tactical deployment simulator, `uv`-managed CLI, C++17 rollout accelerator, and compact CPU-friendly Reinforcement Learning Transformer (`TacticalTransformer` v2) trained for **flexible limited-roster (`<= 4★`), low-complexity 3★ clears** across diverse real Arknights maps.

## Architecture (v2)

- **Spatial-Bias Pointer Transformer (`src/rl_model.py`, checkpoint format `stonefish-rl-transformer-v2`)**:
  - **Zero operator-ID embeddings**: encodes operators solely via continuous stats, rarity, skill-trigger flags (`S0`/`AUTO`/`PASSIVE`, `MANUAL_INFINITE`, `MANUAL_TIMED`), fast-redeploy flag, dynamic DP affordability, and exact per-tile range projections — so a single policy adapts flexibly to arbitrary limited rosters and supports future `--max-rarity 6 --resume` fine-tuning.
  - **`SpatialEncoderBlock`**: Pre-Norm `RMSNorm`, fused-QKV PyTorch SDPA, and **2D ALiBi distance bias** (`-softplus(slope_h) * dist(i, j)` over normalized `(row, col)` coordinates of tiles and deployed units; `n_heads` scalar params per layer for zero-shot grid-size transfer).
  - **Token schema**: `[CLS]` (`16`), `TILE` (`17`, with chokepoint & dynamic coverage channels), `UNIT` (`28`), `ENEMY` (`12`).
  - **Autoregressive factorized pointer heads**: `unit` (+ learned `STOP` gated by `[h_cls, mean(h_enemy)]`) -> `tile` (pointer attention + unit-conditioned residual over vectorized exact 6-dim pairwise range coverage) -> `dir` (4 facing directions + exact 4-dim coverage).
  - **Multi-pool Value head**: `[h_cls, mean(h_tile), mean(h_unit), mean(h_enemy)]`.
  - **Presets**: `nano` (`24,779` params, `96.8 KB` fp32), `tiny` (`71,825` params, `280.6 KB` fp32, default), `small` (`125,457` params, `490.1 KB` fp32).
- **C++17 Rollout Accelerator (`src/fast_sim.cpp`, `src/fast_sim.py`)**:
  - Zero-dependency `ctypes` bridge (`g++ -std=c++17 -O3 -march=native -shared -fPIC`), auto-rebuilding on stale `.so` mtime.
  - Supports power-strike / instant skills (`duration == 0`), instant & over-time DP skills, infinite skills, and tracks complexity telemetry (`manual_skill_casts`, `deployed_count`, `min_ally_hp_ratio`, `peak_dp_wait_sec`).
- **Low-Rarity Catalog, Multi-Map Splits & Low-Complexity 3★ Reward (`src/rl_env.py`)**:
  - `UnitCatalog`: pre-packs all operators in `[min_rarity, max_rarity]` (default `1..4★`: **94 unique operators / 155 loadouts**, including 50 zero-click `S0`/`AUTO`/`PASSIVE` and 3 one-click infinite loadouts) with role-stratified per-episode randomized pool sampling (`<= 1` loadout per `char_id`).
  - `PreparedStage`: pool-independent stage context caching exact range projections by unique offset shape with padded `(Nt, 4, K_max)` index arrays for vectorized feature extraction.
  - Stage presets: `real:lowstar-train` (**45** real stages across Ch.0–Ch.3, S3, LS/CE/SK/CA/AP/PR), `real:lowstar-val` (**12** held-out unseen real stages: `0-5, 0-11, 1-4, 1-12, 2-4, 2-8, 3-2, 3-6, S3-2, LS-3, CE-3, SK-3`), `real:lowstar-quick` (18), `real:lowstar-all` (57), `real:auto:<N>`, and offline `synth:all` (6).
  - `compute_rl_reward` enforces strict `fail < 1★ < 2★ < complex 3★ < low-complexity 3★` ordering (`+3.4` for 3★ plus up to `+2.20 * complexity_weight` for saved slots, 0-click auto/passive ratio & low manual clicks, avoiding fast-redeploy micro, ally HP margin, lower rarity, and clear speed).
- **Vectorized CPU PPO (`src/rl_train.py`)**:
  - Defaults to `threads=1` (avoids OpenMP barrier thrashing on 1-core/2-SMT VMs) and `batch_envs=12` lockstep `act_batch` rollouts with adaptive non-3★ curriculum weighting, train/val checkpoint selection, and optional Python `src/battle_sim.py` cross-verification.

## Verified Benchmarks & `<= 4★` Results

Measured on a 2-vCPU (1 core × 2 SMT threads, AVX2/FMA), 952 MiB RAM Linux VM (`preset=tiny`, `71,825` params, `dt=0.25`, `threads=1`):

- **Simulator (`2-7`, 8 deployed `<= 4★`)**: C++17 `fast_sim` **`0.892 ms/ep` (`1,120.8 ep/s`)** vs Python `battle_sim` `320.34 ms/ep` (**`359.0×` speedup**).
- **Policy inference (`tiny`)**: `act_batch(B=12)` **`11.236 ms/step`** vs `B=1` `46.082 ms/step` (**`4.1×` batch speedup**), `155–240 MiB` RSS.
- **60-update `<= 4★` multi-map training** (`2,160` randomized-pool episodes across 45 real train maps, 94 `<= 4★` ops):
  - **Train (45 maps, canonical pool, C++)**: `v2p2.best` **`3★=46.7%`** (peak `53%`), **`clr=71.1%`**, **`kills=83.5%`**, **`auto=82%`**, **`clicks=3.6`** (`-44%` vs greedy `6.4`), `cplx=0.496`, `rew=+3.359` (greedy: `44.4%` / `68.9%` / `80.2%` / `50%` / `6.4` / `0.533` / `+3.105`).
  - **Unseen Val (12 held-out maps, canonical pool)**:
    - C++ `fast_sim`: `3★=33.3%`, **`clr=83.3%`** (vs greedy `50.0%`), **`kills=91.8%`** (vs `65.5%`), **`auto=86%`**, `clicks=4.1`, `rew=+3.047` (vs greedy `+2.267`).
    - Python `battle_sim` verify: **`3★=41.7%` (`5/12`: `0-5, 0-11, 1-4, 1-12, LS-3`)**, **`clr=75.0%` (`9/12`)**, `stars=1.83/3`, `kills=87.5%`, **`auto=86%`**, `clicks=5.2`, `rew=+3.075`.
  - **Unseen Val × 5 Random Limited `<= 4★` Rosters (60 pairs, avg `3.32–3.39★`, C++)**:
    - `random`: `3★=3.3%`, `clr=26.7%`, `stars=0.37/3`, `rew=+0.034`
    - `greedy`: `3★=18.3%`, `clr=48.3%`, `stars=0.93/3`, `kills=65.8%`, `clicks=6.5`, `rew=+1.534`
    - `v2p2.best`: `3★=16.7%`, **`clr=58.3%`**, `stars=1.08/3`, **`kills=81.4%`**, **`rew=+1.757`**
    - `v2p2.last`: **`3★=23.3%`**, `clr=50.0%`, **`stars=1.10/3`**, `kills=67.3%`, **`clicks=6.4`**, `rew=+1.677`

## Quick Start (`uv`)

```bash
# 1. Install CPU-only PyTorch & dependencies
uv sync --python 3.12

# 2. Compile C++17 fast rollout simulator
uv run stonefish build-accel

# 3. Inspect runtime, list synced stages, or benchmark
uv run stonefish info
uv run stonefish list-stages --type MAIN --limit 20
uv run stonefish bench --stage 2-7 --preset tiny --max-rarity 4 --threads 1

# 4. Train on 45 real maps with randomized <=4★ pools & held-out validation
uv run stonefish train \
  --stages real:lowstar-train \
  --val-stages real:lowstar-val \
  --preset tiny --max-rarity 4 --pool-size 12 \
  --updates 35 --episodes 36 --batch-envs 12 --threads 1 \
  --name tactical_lowstar_v2 --verify-python

# 5. Later fine-tune (e.g. more updates or unlocking 5-6★ operators)
uv run stonefish train \
  --resume checkpoints/tactical_lowstar_v2p2.last.pt \
  --max-rarity 6 --updates 25 --lr 1.5e-3 --name tactical_allstar

# 6. Evaluate on unseen maps across multiple random <=4★ rosters
uv run stonefish eval checkpoints/tactical_lowstar_v2p2.best.pt \
  --stages real:lowstar-val --max-rarity 4 \
  --pool-seeds 101,202,303,404,505 --baselines --verify-python

# 7. Run test suite (23 tests)
uv run pytest -v
```

## Upstream Gamedata Sync

Pinned to `ArknightsAssets/ArknightsGamedata` (`kr` server) via `gamedata.lock.json`:

```bash
uv run stonefish sync
uv run stonefish build
```
