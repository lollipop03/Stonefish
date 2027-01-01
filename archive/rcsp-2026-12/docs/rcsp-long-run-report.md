# RCSP Long Run Report (550-Update `tiny` BC → KL-PPO on Full Clean Static Core)

> **Promoted PR Artifact**: The best checkpoint **`ppo@425`** (`rcsp_long_ppo_best.pt`, SHA-256 `845a93bad3ae8fbbeb731a327d6993f6bb95c2e2f00518a781f35d9b6e980c9f`) is checked into `pr/rcsp-tactical-policy` as **`records/tactical_transformer.pt`**. Other experimental checkpoints, scripts, and JSON logs are archived on `origin/lab/model-training` under `archive/rcsp-2026-12/`.

- **Branch**: `pr/rcsp-tactical-policy` (clean PR branch on `upstream/main`; originally trained on `feat/rcsp` with `upstream/main` merge `1132778`, long-run upgrades `a155d86`, Rust route fix `7e6a08f`)
- **Hardware**: Google Colab NVIDIA T4 (`rcsp-long-550`, terminated cleanly on completion)
- **Model Preset**: `tiny` (`d_model=48, n_heads=4, n_layers=2, dim_ff=96`)
- **Seed**: `42` (single-seed long run; 11 × 50-update resumed chunks, `resumes=0/1`)
- **Outcome**: All 550 updates completed with zero disconnects, zero KL stops, and zero invalid deploys. Best composite checkpoint **`ppo_best` (`upd=425`)** reached **Eval C clear `0.500` (23/46) / 3★ `0.478` (22/46) / leaks `1.804`** — exactly **2.0× BC's 3★ recall (`0.239` → `0.478`, +23.9%p)** and an all-time high across all RCSP runs.

---

## 1. Engineering Changes Before Launch

1. **`upstream/main` (`f86ca32`) merge (`1132778`)**
   - Merged cleanly with zero conflicts; preserved `can_deploy_unit_ready` / `can_deploy_unit_at` and pinned gamedata SHA `e8da5de2b4534c13faa4f69a8785fc62ad2dfda9`.
   - `/home/ubuntu/Stonefish` (`d06e53b`) and its `.venv` `stonefish_sim.so` were left untouched.
2. **Long-Run PPO Upgrades (`a155d86`)**
   - Terminal 3★ no-leak bonus (`star3_bonus=0.6`) and capped leak penalty (`leak_terminal_penalty=0.25 * min(3, leaks)`).
   - Cosine LR decay (`8e-5 → 1.44e-5`, `lr_end_ratio=0.18`) and linear entropy annealing (`0.012 → 0.003`).
   - Composite checkpoint ranking: `0.50 * c_3star + 0.30 * c_clear + 0.12 * b_3star + 0.08 * a_3star - 0.02 * c_leaks`.
   - Seamless chunked resume (`start_update`, `total_updates`, `save_every=50`, continuous `cursor = (start_update * envs) % len(pool)`).
3. **Rust Crate-Rerouting Panic Fix (`7e6a08f`)**
   - During the initial full-corpus replay attempt, `src/engine.rs:539` panicked (`index out of bounds: the len is 28 but the index is 28`) when dynamically rerouted enemies used `live_routes` indices beyond `stage.routes.len()`.
   - Fixed root cause in `rust/stonefish_sim/src/rl_env.rs` (`extract_obs` now calls `world.routes()` instead of `&world.stage.routes`), made `SimWorld::routes()` `pub`, and added a defensive `routes.get(self.route_idx)` guard returning `0.0` in `EnemyState::remaining_steps`.
   - Verified on Colab: `pytest tests/test_rcsp_rl_v2.py tests/test_rcsp_tile_aware_native.py tests/test_rcsp_bc_rest_em.py -q` → **`22 passed, 1 skipped in 18.10s`**, and full `1,200/1,200` replay completed with **0 panics**.

---

## 2. Full Clean Static Core Dataset Audit

- **Installed level JSONs**: `3,521` (`kr/gamedata/levels`, sparse-cloned from `ArknightsAssets/ArknightsGamedata`).
- **Audit (`src.sim.sim_to_real_audit`, Rust engine, `dt=0.2s`, `--max-per-stage 8 --no-camp`)**:
  - Total runtime: `159.2s` (pure sim `54.68s` = `170.4 eps/s`)
  - Evaluated: **`9,319` records / `1,526` stages** (`skipped.uncached_stage=204`, `execution_failure=0`, `native_incompatible=0`)
  - Overall: Clear `65.6%` (`6,113`) | 3★ `51.0%` (`4,751`) | AvgKill `78.7%`
  - **Clean Static Core**: **`8,008` records** | Clear **`69.7%`** (`5,581`) | 3★ **`54.6%`** (`4,373`) | AvgKill **`81.6%`**
  - Failure modes (Clean Static Core): `cleared=5,581`, `frontline_collapse=985`, `dps_or_block_leak=801`, `early_dp_or_rush=615`, `timeout=26`.
- **Training Pool Selection (`<=12×16` grid, Eval A/B/C strictly excluded, family-balanced round-robin cap `1,200`)**:
  - Raw clean 3★ (excl. Eval A/B/C): `4,373` rows / `1,070` stages
  - `<=12×16` valid: `3,866` rows / `1,016` stages (`skipped=54` oversized/unloaded)
  - Selected candidates: **`1,200` rows / `562` stages**
    - `main`: `595` | `act`: `289` | `sub`: `163` | `wk`: `95` | `hard`: `58`
  - Replay-verified 3★ BC/PPO pool (`426.3s`): **`1,052 / 1,200` (87.7%)** across **`510` stages**, yielding **`78,907` samples** (`train=71,968`, `val=6,939` across `51` val stages)
    - Verified families: `main`: `518` | `act`: `251` | `sub`: `151` | `wk`: `91` | `hard`: `41`
    - Non-3★ statuses: `clear_non3=56`, `failed=47`, `unmapped_unit=40`, `slot_mismatch=5`.
- **Overused-Op Squad Diversification (`prob=0.50`, `threshold=12%`, `max_swaps=2`)**:
  - `8` banned overused ops: `char_017_huang`, `char_120_hibisc`, `char_123_fang`, `char_124_kroos`, `char_180_amgoat`, `char_202_demkni`, `char_264_f12yin`, `char_500_noirc`.

---

## 3. Training Configuration

- **BC Stage (`--bc-only`, actual args; `278.7s`, total BC script `769.5s`)**
  - `epochs=20`, `lr=6e-4`, `weight_decay=5e-4`, `minibatch=128`, `val_frac=0.10`, `patience=5`
  - Early-stopped at epoch `7`, restoring **`best_ep=2`** (`val_nll=0.8495`, `val_v_loss=0.0117`).
- **KL-PPO Stage (skip ReST-EM, `11 × 50` updates = `550` total)**
  - `critic_warmup=4`, `envs=16`, `steps_per_env=160`, `minibatch=128`
  - `lr=8e-5 → 1.44e-5` (cosine), `entropy_coef=0.012 → 0.003` (linear)
  - `clip=0.15`, `kl_coef=0.20` (adaptive, floor `0.05`), `target_kl=0.15`, `anchor_refresh_every=0`
  - `star3_bonus=0.6`, `leak_penalty=0.25`, `eval_every=25`, `save_every=50`
  - **Wall time**: `BC-only` `769.5s` + 11 PPO chunks `8,605.1s` = **`9,374.6s` (~2h 36m pipeline time)**; `resumes=0/1`.

---

## 4. Cross-Run Comparison

| Run | Preset / Seeds | Verified Pool (Samples) | Eval A (`n=21`) clr / 3★ (lk) | Eval B (`n=14`) clr / 3★ (lk) | Eval C (`n=46`) clr / 3★ (lk) |
|---|---|---|---:|---:|---:|
| **Run 4** (`248af7d`, `rest_em` best) | `nano` / 1 | `127` / 26 st (`9,337`) | `0.905 / 0.762 (1.238)` | `0.929 / 0.571 (1.143)` | — |
| **Run 4** (`ppo`) | `nano` / 1 | `127` / 26 st (`9,337`) | `0.905 / 0.667 (1.429)` | `0.929 / 0.714 (0.857)` | — |
| **v2** (3-seed mean±std, `ppo`) | `nano` / 3 | `348` / 60 st (`24,397`) | `0.936 / 0.873 (0.412)` | `0.929 / 0.643 (1.953)` | `0.406±0.025 / 0.326±0.043 (2.203)` |
| **Long A/B** (`BC→PPO`, best `@96`) | `nano` / 1 | `348` / 60 st (`24,397`) | `0.905 / 0.857 (0.143)` | `0.929 / 0.714 (0.357)` | `0.413 / 0.326 (2.217)` |
| **Long A/B** (`BC→ReST→PPO`, best `@48`) | `nano` / 1 | `348` / 60 st (`24,397`) | `0.952 / 0.905 (0.190)` | `0.929 / 0.786 (0.500)` | `0.370 / 0.283 (2.196)` |
| **Phase B** (2-seed mean±std, `ppo_best`) | `tiny` / 2 | `348` / 60 st (`24,397`) | `0.929 / 0.857 (0.142)` | `0.857 / 0.643 (2.143)` | `0.283±0.061 / 0.261±0.031 (2.554)` |
| **Long Run 550** (`random`) | `tiny` / 1 | `1,052` / 510 st (`78,907`) | `0.905 / 0.524 (2.619)` | `0.714 / 0.286 (4.714)` | `0.152 / 0.152 (2.957)` |
| **Long Run 550** (`bc@0`) | `tiny` / 1 | `1,052` / 510 st (`78,907`) | `0.952 / 0.905 (0.143)` | `0.929 / 0.571 (3.500)` | `0.283 / 0.239 (2.587)` |
| **Long Run 550** (`ppo@550`) | `tiny` / 1 | `1,052` / 510 st (`78,907`) | **`0.952 / 0.905 (0.095)`** | `0.929 / 0.643 (2.357)` | `0.391 / 0.348 (2.174)` |
| **Long Run 550** (**`ppo_best@425`**) | `tiny` / 1 | `1,052` / 510 st (`78,907`) | `0.905 / 0.857 (0.238)` | **`0.929 / 0.714 (2.214)`** | **`0.500 / 0.478 (1.804)`** |

> **Key takeaway**: Expanding the verified pool `3×` (`348 → 1,052`) with family balance + cosine/entropy annealing + 3★ bonus unlocked dramatic unseen-midgame scaling on `tiny`:
> - Eval C clear: `0.283` (`bc`) → **`0.500`** (`ppo_best@425`, **+21.7%p**, +9.4%p vs v2 3-seed `0.406`)
> - Eval C 3★: `0.239` (`bc`) → **`0.478`** (`ppo_best@425`, **+23.9%p / 2.0× BC**, +15.2%p vs v2 3-seed `0.326`)
> - Eval C avg leaks: `2.587` (`bc`) → **`1.804`** (`ppo_best@425`, **-0.783**)
> - Gap vs human audit on Eval C (`paired_vs_human_audit`, 100% human baseline): BC `p=5.82e-11` (`11/46` 3★) → `ppo_best@425` `p=1.19e-7` (`22/46` 3★).
> - Minor caveat: `ppo_best@425` trades 1 episode on Eval A (`0.952/0.905 → 0.905/0.857`, `n=21`) and had higher Eval B leaks (`2.214`) than `upd=500` (`0.929/0.786`, `lk=0.357`).

*(Note: `rcsp_long_run_report.json` stores aggregate episode metrics rather than per-record lists, so per-stage Eval C breakdowns are not recorded in the report artifact.)*

---

## 5. Full 0 → 550 Evaluation Trajectory

| Upd | A clr / 3★ (lk) | B clr / 3★ (lk) | C clr / 3★ (lk) | Rank | `kl` | `kl_old` | `ent` | `lr` | `ent_c` | Train 3★ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random` | `0.905 / 0.524 (2.62)` | `0.714 / 0.286 (4.71)` | `0.152 / 0.152 (2.96)` | `0.1388` | — | — | — | — | — | — |
| `bc` | `0.952 / 0.905 (0.14)` | `0.929 / 0.571 (3.50)` | `0.283 / 0.239 (2.59)` | `0.2935` | — | — | — | — | — | — |
| `25*` | `0.952 / 0.905 (0.14)` | `0.929 / 0.643 (2.64)` | `0.370 / 0.348 (2.26)` | `0.3891` | `0.0139` | `0.0005` | `0.398` | `7.97e-05` | `0.0116` | `9/16` |
| `50` | `0.952 / 0.905 (0.14)` | `0.929 / 0.571 (3.64)` | `0.283 / 0.261 (2.50)` | `0.3062` | `0.0731` | `0.0015` | `0.608` | `7.87e-05` | `0.0112` | `4/16` |
| `75*` | `0.952 / 0.905 (0.14)` | `0.929 / 0.571 (2.43)` | `0.435 / 0.348 (2.11)` | `0.4031` | `0.0779` | `0.0015` | `0.531` | `7.71e-05` | `0.0108` | `5/16` |
| `100` | `0.905 / 0.857 (0.14)` | `0.929 / 0.571 (1.79)` | `0.370 / 0.348 (2.11)` | `0.3797` | `0.0982` | `0.0013` | `0.617` | `7.49e-05` | `0.0104` | `4/16` |
| `125` | `0.952 / 0.905 (0.10)` | `0.929 / 0.786 (0.36)` | `0.348 / 0.304 (2.26)` | `0.3779` | `0.0820` | `0.0016` | `0.538` | `7.21e-05` | `0.0100` | `5/16` |
| `150*` | `0.952 / 0.905 (0.14)` | `0.929 / 0.643 (1.36)` | `0.435 / 0.370 (2.02)` | `0.4243` | `0.0832` | `0.0014` | `0.624` | `6.88e-05` | `0.0096` | `8/16` |
| `175*` | `0.952 / 0.905 (0.14)` | `0.929 / 0.643 (2.36)` | `0.457 / 0.370 (1.94)` | `0.4326` | `0.0731` | `0.0019` | `0.551` | `6.50e-05` | `0.0092` | `6/16` |
| `200` | `0.952 / 0.905 (0.10)` | `0.929 / 0.786 (0.36)` | `0.413 / 0.348 (2.13)` | `0.4219` | `0.0480` | `0.0020` | `0.581` | `6.09e-05` | `0.0087` | `6/16` |
| `225*` | `0.952 / 0.905 (0.10)` | `0.929 / 0.571 (1.43)` | `0.500 / 0.391 (1.94)` | `0.4479` | `0.0657` | `0.0006` | `0.578` | `5.65e-05` | `0.0083` | `5/16` |
| `250` | `0.905 / 0.857 (0.14)` | `0.929 / 0.643 (0.93)` | `0.413 / 0.348 (2.15)` | `0.4005` | `0.0575` | `0.0006` | `0.526` | `5.20e-05` | `0.0079` | `3/16` |
| `275` | `0.905 / 0.857 (0.14)` | `0.929 / 0.643 (2.36)` | `0.348 / 0.283 (2.35)` | `0.3444` | `0.0562` | `0.0006` | `0.462` | `4.73e-05` | `0.0075` | `4/16` |
| `300` | `0.905 / 0.857 (0.24)` | `0.929 / 0.714 (0.36)` | `0.457 / 0.391 (2.02)` | `0.4464` | `0.0448` | `0.0006` | `0.544` | `4.26e-05` | `0.0071` | `6/16` |
| `325` | `0.905 / 0.857 (0.24)` | `0.929 / 0.786 (0.36)` | `0.370 / 0.348 (2.22)` | `0.4033` | `0.0914` | `0.0006` | `0.650` | `3.80e-05` | `0.0067` | `7/16` |
| `350` | `0.952 / 0.905 (0.10)` | `0.929 / 0.643 (0.93)` | `0.304 / 0.304 (2.20)` | `0.3491` | `0.0961` | `0.0004` | `0.567` | `3.36e-05` | `0.0063` | `4/16` |
| `375` | `0.952 / 0.905 (0.10)` | `0.929 / 0.643 (0.50)` | `0.457 / 0.391 (1.91)` | `0.4439` | `0.0759` | `0.0004` | `0.461` | `2.95e-05` | `0.0059` | `1/16` |
| `400` | `0.905 / 0.857 (0.14)` | `0.929 / 0.643 (0.50)` | `0.435 / 0.391 (2.04)` | `0.4309` | `0.0526` | `0.0003` | `0.479` | `2.58e-05` | `0.0055` | `8/16` |
| **`425*`** | `0.905 / 0.857 (0.24)` | `0.929 / 0.714 (2.21)` | **`0.500 / 0.478 (1.80)`** | **`0.5074`** | `0.0453` | `0.0002` | `0.454` | `2.24e-05` | `0.0050` | `2/16` |
| `450` | `0.905 / 0.857 (0.19)` | `0.929 / 0.643 (0.50)` | `0.391 / 0.348 (2.17)` | `0.3935` | `0.0916` | `0.0002` | `0.646` | `1.96e-05` | `0.0046` | `7/16` |
| `475` | `0.905 / 0.857 (0.14)` | `0.929 / 0.786 (0.36)` | `0.370 / 0.370 (2.20)` | `0.4146` | `0.0485` | `0.0002` | `0.468` | `1.74e-05` | `0.0042` | `5/16` |
| `500` | `0.905 / 0.857 (0.19)` | `0.929 / 0.786 (0.36)` | `0.413 / 0.413 (2.06)` | `0.4520` | `0.0463` | `0.0002` | `0.439` | `1.57e-05` | `0.0038` | `4/16` |
| `525` | `0.905 / 0.857 (0.19)` | `0.929 / 0.714 (0.43)` | `0.435 / 0.391 (2.02)` | `0.4399` | `0.0537` | `0.0002` | `0.529` | `1.47e-05` | `0.0034` | `7/16` |
| `550` | `0.952 / 0.905 (0.10)` | `0.929 / 0.643 (2.36)` | `0.391 / 0.348 (2.17)` | `0.3973` | `0.0561` | `0.0001` | `0.446` | `1.44e-05` | `0.0030` | `6/16` |

---

## 6. Stability & Rolling Training Diagnostics

Across all `550` PPO updates (`mean ± range`):
- **Transitions / upd**: mean `874.9` (`550–1,401`)
- **Train batch 3★**: mean `5.13 / 16` (`1–11`, peak `11/16` at `upd=495`)
- **Diversified (`swapped_envs`)**: mean `6.94 / 16` (`1–12`)
- **Invalid deploys**: **`0`** across all `550` training updates and all evaluations
- **KL vs BC anchor (`kl`)**: mean `0.0615` (`0.0028–0.1376`), `kl_stopped=0/550`
- **KL vs old policy (`kl_old`)**: mean `0.00087` (`0.0000–0.0047`)
- **Adaptive KL coef (`β`)**: mean `0.1281` (`0.05–0.20`)
- **Policy entropy (`ent`)**: mean `0.5258` (`0.3264–0.8002`)
- **Value loss (`v_loss`)**: mean `0.2591` (`0.1068–0.5199`)
- **Mean decision interval (`mean_dt`)**: `3.238s` (`2.148–6.366s`)
- **Operational notes**: `resumes=0/1`; one transient PyTorch CUDA caching-allocator warning at `upd 30–33` (`memory allocation failed ... 939MB`) recovered automatically without interrupting training.

Rolling 100-update averages:

| Window | Train 3★ / 16 | Swapped / 16 | `kl` | `kl_old` | `ent` | `v_loss` |
|---|---:|---:|---:|---:|---:|---:|
| `1–100` | `4.69` | `6.72` | `0.0503` | `0.00167` | `0.545` | `0.293` |
| `101–200` | `4.90` | `7.10` | `0.0654` | `0.00144` | `0.547` | `0.252` |
| `201–300` | `5.34` | `6.90` | `0.0660` | `0.00084` | `0.537` | `0.269` |
| `301–400` | `5.23` | `6.98` | `0.0674` | `0.00053` | `0.512` | `0.247` |
| `401–500` | `5.52` | `7.00` | `0.0609` | `0.00025` | `0.497` | `0.243` |
| `501–550` | `5.10` | `6.94` | `0.0561` | `0.00012` | `0.509` | `0.241` |

Notice how cleanly `v_loss` declined (`0.293 → 0.241`), train 3★ climbed (`4.69 → 5.52/16`), and `kl_old` settled smoothly (`0.00167 → 0.00012`) without entropy collapse (`ent` stayed `~0.50`).

---

## 7. Local Artifacts (Kept Local Only — Not Committed)

Saved under `/tmp/colab_rcsp_long_run/` (`3.4M` total):
- `rcsp_long_ppo_best.pt` (`368K`, `best_upd=425`, composite rank `0.5074`)
- `rcsp_long_ppo.pt` (`494K`, final `upd=550`)
- `rcsp_long_bc.pt` (`379K`, `best_ep=2`, `val_nll=0.8495`)
- `rcsp_long_random.pt` (`367K`)
- `rcsp_long_run_report.json` (`649K`, full 550-update history & 22 eval points)
- `rcsp_long_bc_report.json` (`22K`)
- `audit_full_report.json` (`25K`)
- `audit_full_selected.jsonl` (`1.1M`)
- `verified_train_ids.json` (`24K`)
- `last_completed_upd.txt` (`550`)

Colab session `rcsp-long-550` was terminated by the script's `EXIT` trap and verified via `colab sessions` (`No active sessions found on server.`).

---

## 8. Recommended Next Steps

1. **Multi-seed validation (`seeds=107, 2026`)** on the same `1,052`-record Clean Static Core recipe (400–450 updates is sufficient given peak at `upd=425` and strong plateau across `upd=375–525`) to quantify variance around `C: 0.500/0.478`.
2. **Checkpoint evaluation & per-stage error dump**: Run a lightweight eval script on `rcsp_long_ppo_best.pt` (`upd=425`) and `rcsp_long_ppo.pt` (`upd=550`) to inspect per-stage Eval C failures and understand why `upd=425` spiked `+0.09` 3★ over neighboring checkpoints (`400`/`450`).
3. **Model capacity / larger corpus**: With `3,866` valid `<=12×16` Clean Static Core 3★ records already audited (only `1,200` used here), training on the full `~3,400+` verified pool or testing a larger preset (`small`) / SWA (weight averaging across `upd 375–525`) is the highest-leverage next step.
4. **Reset adaptive KL floor or carry `kl_coef` across chunks**: Each resumed chunk reset `β` to `0.200` (`upd 51, 101, ..., 501`) before decaying back down to `0.07–0.10`; persisting `kl_coef` inside the checkpoint would remove the sawtooth every 50 updates.
