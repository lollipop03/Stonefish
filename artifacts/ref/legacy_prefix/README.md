# Legacy Pre-`d2b8ca3` Gate Baselines (`E2-Max` Leakage)

The 21 `gate_*.json` files in this directory were recorded in or before commit `1a91652` (derived from `744a166`), **prior to commit `d2b8ca3`**.

Before `d2b8ca3`, `TacticalDeploymentEnv.clone_shared()` dropped `stage_levels` and `level_ladder` and cloned a potentially mutated `self.catalog`, and `evaluate_current("python")` passed `cur.roster` (`None`). Consequently, C++ evaluation workers and Python verification replays evaluated operators at **E2 max level** rather than each map's `stage_table.json` `dangerLevel` (`--stage-levels`).

Do **not** compare these files against post-`d2b8ca3` true `--stage-levels` runs. Authoritative post-`d2b8ca3` baselines live directly in `artifacts/ref/gate_*.json`.
