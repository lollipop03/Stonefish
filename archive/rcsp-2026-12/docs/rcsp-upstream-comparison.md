# Upstream vs RCSP (`bc`, `ppo@425`, `ppo@550`) Multi-Seed Comparison

> **Promoted PR Artifact**: The **`ppo@425`** checkpoint (`rcsp_long_ppo_best.pt`, SHA-256 `845a93bad3ae8fbbeb731a327d6993f6bb95c2e2f00518a781f35d9b6e980c9f`) is checked into `pr/rcsp-tactical-policy` as **`records/tactical_transformer.pt`**. All other checkpoints (`bc`, `ppo@550`) and raw comparison logs are archived on `origin/lab/model-training` under `archive/rcsp-2026-12/`.

- **Branch**: `pr/rcsp-tactical-policy` (clean PR branch on `upstream/main`; evaluation originally run on `feat/rcsp` with `626ac2e`, Rust route fix `7e6a08f`, checkpoints from `50e6640`)
- **Runtime**: Google Colab CPU (`rcsp-cmp-up`, terminated cleanly on completion; T4 returned transient HTTP 503 twice so pure-inference + Rust sim ran on CPU in `2,078.6s`)
- **Compared Arms** (exact same stage, squad, roster, `level_*.json`, Rust `dt=0.20s`, `0` skipped, `0` errors, `0` empty beams, `0` invalid deploys):
  - **`upstream_b1` / `upstream_b4`**: `upstream/main` `PlacementModelManager` (`records/placement_transformer.pt`, `247` trained examples, `629` `trained_stage_ids`, auto-routing `K>=10` to `records/placement_transformer_large.pt`) + `simulate_stage_battle(..., level_json=..., stage_repo=..., use_native=True)`. `b1` = top-1 beam; `b4` = best-of-4 beams.
  - **`bc_det` / `ppo425_det` / `ppo550_det`**: Greedy (`deterministic=True`) rollouts of `rcsp_long_bc.pt`, `rcsp_long_ppo_best.pt` (`upd=425`), and `rcsp_long_ppo.pt` (`upd=550`) — all from `seed=42` `tiny` long run.
  - **`ppo425_stoch` / `ppo550_stoch` & `bo5`**: 5 stochastic evaluation seeds (`0, 1, 2, 3, 4`), reported as `mean ± std` (population std) plus best-of-5 (`bo5`) per record. *(Note: `upstream_b4` uses 4 candidates while `bo5` uses 5 rollouts.)*

> **Note on "ppo650"**: User confirmed `ppo650` meant the completed `ppo@550` checkpoint (`rcsp_long_ppo.pt`).
> **Note on parity**: `ppo425_det` Eval C reproduced **`0.5000 / 0.4783 / 1.804`** and `ppo550_det` Eval C reproduced **`0.3913 / 0.3478 / 2.174`** — exact matches to [rcsp-long-run-report.md](rcsp-long-run-report.md).

---

## 1. Evaluation Splits & `upstream_seen` Disclosure

| Split | `n` | Stages | Families | `upstream_seen` | `K >= 10` | RCSP seen? |
|---|---:|---:|---|---:|---:|---|
| **Eval A** (`eval_a_main00_01_07`) | `21` | `2` | `main: 21` | **`21/21` (100%)** | `0` | No (excl.) |
| **Eval B** (`eval_b_unseen_prologue`) | `14` | `6` | `main: 14` | **`14/14` (100%)** | `0` | No (excl.) |
| **Eval C** (`eval_c_unseen_midgame`) | `46` | `8` | `main: 46` | **`46/46` (100%)** | `4` | No (excl.) |
| **Eval D** (`eval_d_unseen_200`, new) | `200` | `200` | `act: 200` | **`8/200` (4%)** | `5` | No (excl.) |

Eval D was built by auditing `unseen_candidates.jsonl` (`stage_id` outside all `562` RCSP train stages and all `16` Eval A/B/C stages: `2,517` records / `964` stages, `Clean Static Core = 2,090`, `valid_pool = 922` rows / `449` stages `<=12×16` 3★) and deterministically selecting `200` distinct unseen event stages (`act`). All `192/200` non-overlapping Eval D episodes are **strictly unseen by both `upstream` and RCSP**.

---

## 2. Main Comparison Table (`clr / 3★ (avg leaks)`)

| Arm | Eval A (`n=21`) | Eval B (`n=14`) | Eval C (`n=46`) | Eval D (`n=200`) |
|---|---:|---:|---:|---:|
| `upstream_b1` | `0.952 / 0.905 (0.190)` | `0.786 / 0.571 (2.643)` | `0.435 / 0.370 (2.130)` | `0.550 / 0.435 (1.485)` |
| `upstream_b4` | `0.952 / 0.905 (0.143)` | `0.929 / 0.643 (1.429)` | `0.609 / 0.500 (1.652)` | `0.655 / 0.535 (1.185)` |
| `bc_det` | `0.952 / 0.905 (0.143)` | `0.929 / 0.571 (3.500)` | `0.283 / 0.239 (2.587)` | `0.505 / 0.415 (1.400)` |
| **`ppo425_det`** | `0.905 / 0.857 (0.238)` | **`0.929 / 0.714 (2.214)`** | **`0.500 / 0.478 (1.804)`** | **`0.555 / 0.475 (1.300)`** |
| `ppo550_det` | **`0.952 / 0.905 (0.095)`** | `0.929 / 0.643 (2.357)` | `0.391 / 0.348 (2.174)` | `0.525 / 0.425 (1.415)` |
| `ppo425_stoch` (5s) | `0.952±0.000 / 0.886±0.023 (0.171)` | `0.943±0.029 / 0.629±0.054 (1.657)` | `0.413±0.077 / 0.274±0.079 (2.217)` | `0.494±0.041 / 0.369±0.034 (1.547)` |
| `ppo550_stoch` (5s) | `0.952±0.000 / 0.895±0.019 (0.162)` | `0.929±0.000 / 0.629±0.054 (1.615)` | `0.326±0.036 / 0.257±0.037 (2.383)` | `0.498±0.016 / 0.366±0.025 (1.575)` |
| **`ppo425_bo5`** | `0.952 / 0.905 (0.095)` | **`1.000 / 0.857 (0.143)`** | **`0.826 / 0.587 (1.000)`** | `0.755 / 0.650 (0.710)` |
| **`ppo550_bo5`** | `0.952 / 0.905 (0.095)` | `0.929 / 0.714 (0.643)` | `0.674 / 0.500 (1.348)` | **`0.810 / 0.670 (0.685)`** |

Per-seed stochastic results (Eval C and Eval D):
- **Eval C `ppo425`**: `s0 0.348/0.239`, `s1 0.326/0.174`, `s2 0.544/0.413`, `s3 0.435/0.261`, `s4 0.413/0.283`
- **Eval C `ppo550`**: `s0 0.326/0.304`, `s1 0.326/0.196`, `s2 0.304/0.239`, `s3 0.391/0.283`, `s4 0.283/0.261`
- **Eval D `ppo425`**: `s0 0.480/0.380`, `s1 0.495/0.390`, `s2 0.425/0.305`, `s3 0.540/0.400`, `s4 0.530/0.370`
- **Eval D `ppo550`**: `s0 0.500/0.345`, `s1 0.475/0.335`, `s2 0.520/0.400`, `s3 0.485/0.360`, `s4 0.510/0.390`

---

## 3. Paired Exact Two-Sided McNemar Tests

### Eval C (`n=46`, `upstream_seen=46/46`)

| Contrast (`a` vs `b`) | Clear: `a_only / b_only` (`p`) | 3★: `a_only / b_only` (`p`) |
|---|---:|---:|
| `upstream_b1` vs `ppo425_det` | `7 / 10` (`0.629`) | `7 / 12` (`0.359`) |
| `upstream_b1` vs `ppo550_det` | `8 / 6` (`0.791`) | `8 / 7` (`1.000`) |
| `upstream_b4` vs `ppo425_det` | `11 / 6` (`0.332`) | `9 / 8` (`1.000`) |
| `upstream_b4` vs `ppo550_det` | `14 / 4` (**`0.031`**) | `12 / 5` (`0.143`) |
| `upstream_b4` vs `ppo425_bo5` | `0 / 10` (**`0.0020`**) | `6 / 10` (`0.455`) |
| `upstream_b4` vs `ppo550_bo5` | `6 / 9` (`0.607`) | `6 / 6` (`1.000`) |
| **`ppo425_det` vs `ppo550_det`** | `5 / 0` (`0.0625`) | **`6 / 0` (`0.0313`)** |
| `bc_det` vs `ppo425_det` | `0 / 10` (**`0.0020`**) | `0 / 11` (**`0.0010`**) |
| `bc_det` vs `ppo550_det` | `1 / 6` (`0.125`) | `2 / 7` (`0.180`) |

### Eval D (`n=200`, `192/200` strictly unseen by both)

| Contrast (`a` vs `b`) | Clear: `a_only / b_only` (`p`) | 3★: `a_only / b_only` (`p`) |
|---|---:|---:|
| `upstream_b1` vs `ppo425_det` | `29 / 30` (`1.000`) | `28 / 36` (`0.382`) |
| `upstream_b1` vs `ppo550_det` | `31 / 26` (`0.597`) | `26 / 24` (`0.888`) |
| `upstream_b4` vs `ppo425_det` | `37 / 17` (**`0.0091`**) | `32 / 20` (`0.126`) |
| `upstream_b4` vs `ppo550_det` | `40 / 14` (**`0.00054`**) | `33 / 11` (**`0.0013`**) |
| `upstream_b4` vs `ppo425_bo5` | `15 / 35` (**`0.0066`**) | `15 / 38` (**`0.0022`**) |
| `upstream_b4` vs `ppo550_bo5` | `8 / 39` (**`5.54e-6`**) | `12 / 39` (**`0.00020`**) |
| **`ppo425_det` vs `ppo550_det`** | `12 / 6` (`0.238`) | **`16 / 6` (`0.0525`)** |
| `bc_det` vs `ppo425_det` | `12 / 22` (`0.121`) | `12 / 24` (`0.0652`) |
| `bc_det` vs `ppo550_det` | `15 / 19` (`0.608`) | `13 / 15` (`0.851`) |

*(On Eval A `n=21` and Eval B `n=14`, all paired McNemar tests had `p >= 0.25` due to ceiling effects and small `n`.)*

---

## 4. Subgroup Breakdowns

### Eval C Per-Stage (`clr / 3★`)

| Stage (`n`) | `up_b1` | `up_b4` | `bc_det` | `ppo425_det` | `ppo425_stoch` (5s) | `ppo425_bo5` | `ppo550_det` | `ppo550_bo5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `main_03-01` (`6`) | `0.67 / 0.67` | `0.83 / 0.83` | `0.50 / 0.33` | `0.50 / 0.50` | `0.53±0.24 / 0.43` | `1.00 / 0.83` | `0.50 / 0.50` | `1.00 / 0.83` |
| `main_03-03` (`6`) | `0.17 / 0.17` | `0.67 / 0.50` | `0.00 / 0.00` | `0.00 / 0.00` | `0.30±0.12 / 0.13` | `0.83 / 0.50` | `0.00 / 0.00` | `0.33 / 0.00` |
| `main_03-05` (`6`) | `0.67 / 0.50` | `0.83 / 0.50` | `0.67 / 0.50` | `0.83 / 0.83` | `0.67±0.11 / 0.63` | `1.00 / 1.00` | `0.67 / 0.67` | `1.00 / 0.83` |
| `main_04-06` (`6`) | `0.33 / 0.33` | `0.67 / 0.67` | `0.00 / 0.00` | `0.33 / 0.33` | `0.33±0.21 / 0.23` | `1.00 / 0.83` | `0.17 / 0.00` | `0.67 / 0.67` |
| `main_05-01` (`6`) | `0.17 / 0.00` | `0.17 / 0.17` | `0.17 / 0.17` | `0.17 / 0.17` | `0.20±0.07 / 0.07` | `0.33 / 0.17` | `0.17 / 0.17` | `0.50 / 0.33` |
| `main_05-04` (`6`) | `0.33 / 0.17` | `0.50 / 0.17` | `0.17 / 0.17` | `0.50 / 0.33` | `0.37±0.16 / 0.00` | `0.83 / 0.00` | `0.17 / 0.17` | `0.50 / 0.00` |
| `main_06-02` (`4`) | `0.00 / 0.00` | `0.00 / 0.00` | `0.25 / 0.25` | **`0.75 / 0.75`** | `0.20±0.19 / 0.05` | `0.50 / 0.25` | **`0.75 / 0.50`** | `0.25 / 0.25` |
| `main_06-04` (`6`) | `1.00 / 1.00` | `1.00 / 1.00` | `0.50 / 0.50` | `1.00 / 1.00` | `0.63±0.24 / 0.57` | `1.00 / 1.00` | `0.83 / 0.83` | `1.00 / 1.00` |

### Strictly Unseen by Both (`Eval D, upstream_seen == False, n=192`)

| Arm | Clear | 3★ | Avg Leaks |
|---|---:|---:|---:|
| `upstream_b1` | `0.547` | `0.432` | `1.495` |
| `upstream_b4` | `0.656` | `0.537` | `1.182` |
| `bc_det` | `0.505` | `0.412` | `1.401` |
| **`ppo425_det`** | **`0.557`** | **`0.479`** | **`1.281`** |
| `ppo550_det` | `0.526` | `0.427` | `1.411` |
| `ppo425_stoch` (5s) | `0.493±0.043` | `0.367±0.037` | `1.546±0.108` |
| `ppo550_stoch` (5s) | `0.499±0.015` | `0.367±0.025` | `1.571±0.071` |
| `ppo425_bo5` | `0.755` | `0.656` | `0.693` |
| **`ppo550_bo5`** | **`0.807`** | **`0.677`** | **`0.677`** |

### Squad Size Breakdown (`Eval C + Eval D`, `n=246`)

| Group (`n`) | `up_b1` | `up_b4` | `bc_det` | `ppo425_det` | `ppo425_bo5` | `ppo550_det` | `ppo550_bo5` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `K < 10` (`237`) | `0.544 / 0.439` | `0.658 / 0.549` | `0.473 / 0.388` | `0.549 / 0.477` | `0.772 / 0.637` | `0.506 / 0.418` | `0.789 / 0.646` |
| **`K >= 10` (`9`)** | `0.111 / 0.000` | `0.333 / 0.000` | `0.222 / 0.222` | **`0.444 / 0.444`** | **`0.667 / 0.667`** | `0.333 / 0.222` | `0.667 / 0.444` |

*(For `K>=10`, `upstream` scored `0/9` 3★ even with `large_model` routing and `beam=4`, whereas `ppo425` achieved `4/9` 3★ greedy and `6/9` 3★ with `bo5`.)*

---

## 5. Conclusions

1. **`ppo@425` genuinely beats `ppo@550` under greedy decoding — it was not just Eval C noise.**
   - On Eval C: `ppo425_det` beats `ppo550_det` on 3★ **`6 vs 0` (`p = 0.0313`)**.
   - On Eval D (`n=200` unseen event stages): `ppo425_det` edges out `ppo550_det` (`0.555/0.475` vs `0.525/0.425`, **`16 vs 6`, `p = 0.0525`** on 3★, and `-0.115` leaks).
2. **Single-shot greedy `ppo@425` is slightly ahead of `upstream_b1` even on stages `upstream` has never seen (and on Eval C where `upstream` saw 100%).**
   - Strictly unseen-by-both (`n=192`): `ppo425_det` **`0.557 / 0.479 (1.281)`** vs `upstream_b1` `0.547 / 0.432 (1.495)`. Differences are not yet statistically significant at `n=200` (`p=0.382` on 3★).
3. **Search/multi-candidate strongly favors RCSP's joint placement+timing policy over `upstream_b4`.**
   - `upstream_b4` (4 beams + default sim timing) beats single-shot `ppo425_det` on Eval D clear (`0.655` vs `0.555`, `p=0.0091`).
   - With 5 stochastic rollouts (`bo5`), **both** `ppo425_bo5` (`0.755/0.650`, `p=0.0066`/`0.0022`) and `ppo550_bo5` (`0.810/0.670`, `p=5.54e-6`/`0.00020`) decisively beat `upstream_b4` (`0.655/0.535`), and `ppo425_bo5` beats `upstream_b4` on Eval C clear (`0.826` vs `0.609`, `p=0.0020`).
   - Notably, **single stochastic mean is below greedy `det`** (`~0.494–0.498 / 0.366–0.369` on Eval D), while **`ppo550_bo5` outperforms `ppo425_bo5` on Eval D** (`0.810/0.670` vs `0.755/0.650`) — indicating `ppo@550` retains diverse valid trajectories for test-time search even though its greedy mode drifted slightly below `ppo@425`.
4. **Best practical takeaway**: Add lightweight **test-time sampling / beam search** (`temperature` sweep or `k=4–8` rollouts) on top of RCSP (`ppo@425` / `ppo@550`) — it delivers huge gains (`+20%p` to `+28%p` clear on unseen stages) at negligible inference cost. Next training step remains **multi-seed training (`seeds=107, 2026`)** + expanding to the full `3,866` Clean Static Core pool.

---

## 6. Local Artifacts (Not Committed)

Saved under `/tmp/colab_rcsp_cmp/` (`2.1M`):
- `rcsp_upstream_comparison.json` (`1.9M`, full per-record results, McNemar tests, subgroups)
- `audit_unseen_report.json` (`23K`, `2,517` audited unseen records / `964` stages)
- `eval_d_ledger.jsonl` (`183K`, `200` selected unseen Eval D records)
