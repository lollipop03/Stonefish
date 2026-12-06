# Stonefish (Minimal RL Transformer Edition)

Lightweight Arknights tactical deployment simulator, `uv`-managed CLI, C++17 rollout accelerator, and compact CPU-friendly Reinforcement Learning Transformer (`TacticalTransformer`).

## Architecture

- **Transformer Policy/Value (`src/rl_model.py`)**: Pre-Norm RMSNorm bidirectional encoder with fused-QKV PyTorch SDPA (`[CLS] + TILE + UNIT + ENEMY` tokens) and an autoregressive masked pointer policy (`unit -> tile -> dir`) + scalar value head.
  - Presets: `nano` (~13K params), `tiny` (~61.7K params, default), `small` (~107.9K params).
- **C++17 Rollout Accelerator (`src/fast_sim.cpp`, `src/fast_sim.py`)**: Zero-dependency `ctypes` bridge (`g++ -O3 -march=native -shared -fPIC`) pre-packing stage routes, enemy waves, and O(1) range masks (`311.7x` speedup over Python `battle_sim` on `SYN-6`: `0.108 ms/ep`, `~9,232 ep/s`).
- **Sequential MDP & Synthetic Suite (`src/rl_env.py`)**: Works offline with 6 built-in synthetic tactical stages (`synth:corridor`, `synth:split`, `synth:armor`, `synth:air`, `synth:crossfire`, `synth:boss`) using real operators from `artifacts/operators.json`, or with real pinned Arknights stages via `src/stage.py`.
- **PPO Trainer & Baselines (`src/rl_train.py`)**: Clipped PPO + GAE with random & DP-aware greedy-danger baselines and optional cross-verification in the full Python `src/battle_sim.py`.

## Quick Start (`uv`)

```bash
# 1. Install CPU-only PyTorch & dependencies
uv sync --python 3.12

# 2. Compile C++17 fast rollout simulator
uv run stonefish build-accel

# 3. Inspect runtime & benchmark C++ vs Python simulator
uv run stonefish info
uv run stonefish bench --stage synth:boss --preset tiny

# 4. Train TacticalTransformer with PPO (cross-verifying in Python battle_sim)
uv run stonefish train --stages synth:all --preset tiny --updates 25 --episodes 24 --show-maps --verify-python

# 5. Evaluate a saved checkpoint
uv run stonefish eval checkpoints/tactical_tiny.best.pt --stages synth:all --baselines --show-maps

# 6. Run test suite
uv run pytest -v
```

## Upstream Gamedata Sync

Pinned to `ArknightsAssets/ArknightsGamedata` (`kr` server) via `gamedata.lock.json`:

```bash
uv run stonefish sync
uv run stonefish build
```
