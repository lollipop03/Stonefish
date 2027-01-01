# RCSP 2026-12 Experimental Archive

Historical scripts, reports, intermediate checkpoints, and Colab run outputs moved off the PR branch so `pr/rcsp-tactical-policy` stays clean and focused on the promoted **`ppo@425`** checkpoint (`records/tactical_transformer.pt`).

## Promoted Artifact (on `pr/rcsp-tactical-policy`)

- **Checkpoint**: `records/tactical_transformer.pt` (identical to `colab_runs/long_run_550/rcsp_long_ppo_best.pt`, `tiny` preset, `seed=42`, `upd=425/550`, verified pool `1,052` / `510` stages).
- **Eval C (`n=46`)**: `0.500 / 0.478 (avg leaks 1.804)` greedy; `0.826 / 0.587 (1.000)` best-of-5.
- **Eval D (`n=200`, `192/200` unseen by both)**: `0.555 / 0.475 (1.300)` greedy; `0.755 / 0.650 (0.710)` best-of-5.
- **PR docs**: `docs/rcsp-long-run-report.md`, `docs/rcsp-upstream-comparison.md` on `pr/rcsp-tactical-policy`.

## Archive Contents

| Path | Contents |
|---|---|
| `tools/` | Legacy experiment tools: `head_to_head_eval.py`, `rcsp_demo.py`, `rl_v2_ab.py`, `train_tile_policy.py` |
| `src/ml/rl_eval.py` | Legacy timing-only evaluation helper (superseded by `tools/compare_upstream_rcsp.py` and `tools/benchmark_tile_policy.py`) |
| `tests/test_rl_eval.py` | Unit test for `src/ml/rl_eval.py` |
| `docs/` | Superseded/historical memos: `head-to-head-eval.md`, `rcsp-slice1.md`, `rcsp-tile-aware.md`, `rl-policy-upstream.md`, `rl-v2-result.md` |
| `artifacts/` | JSON reports (`rcsp_demo.json`, `rl_policy_report.json`, `rl_stability_report.json`, `rl_v2_ab.json`, `rl_v2_diag.json`, `head_to_head_report.json`) and 8 `rl_v2_*.pt` ablation checkpoints |
| `records/` | Legacy Dec 27 checkpoint `rl_policy.pt` and `rl_policy.metrics.jsonl` |
| `colab_runs/run4/` | Run 4 (`nano`, 1 seed, 26 stages / 127 verified 3★) |
| `colab_runs/v2_3seed/` | v2 stability run (`nano`, 3 seeds, 60 stages / 348 verified 3★) |
| `colab_runs/long_ab/` | 120-update A/B (`BC→PPO` vs `BC→ReST-EM→PPO`, `nano`) |
| `colab_runs/phase_b_2seed/` | Phase B (`tiny` + wave foreknowledge + diversifier, 2 seeds, 60 stages) |
| `colab_runs/long_run_550/` | Full 550-update long run (`tiny`, `seed=42`, `1,052` verified 3★) including `rcsp_long_ppo_best.pt` (`upd=425`) and `rcsp_long_ppo.pt` (`upd=550`) |
| `colab_runs/upstream_cmp/` | Fair upstream vs `bc` vs `ppo@425` vs `ppo@550` comparison JSON, unseen audit report, and Eval D ledger (`n=200`) |

*(Raw `zoot_*.jsonl` clear records are intentionally excluded.)*
