# Head-to-head: placement × timing on recorded real clears

`tools/head_to_head_eval.py` puts the two open contributions (`feat/placement-transformer-v2`,
PR #15, and `fix/rl-policy-stability`) on **one test set** instead of the two separate protocols
each branch was scored with.

## Design

Every episode is a real clear record from upstream's ingest (`records/zoot_full_actions.jsonl`,
built by `python -m src.main zoot-ingest <zoot-plus-store>`): the same stage, the same squad, the
same roster resolution (`_build_roster_from_squad`). Only two decisions are swapped:

| axis | arms |
|---|---|
| **placement** | `recorded` (human tiles) · `upstream_model` (`main`'s checkpoint) · `v2_routed` (PR #15 checkpoints, auto-routing `K >= 10` to the large specialist) |
| **timing** | `upstream_default` (`simulate_stage_battle`) · `rl_policy` (`records/rl_policy.pt` on the native RL env) |

Scoring reuses upstream's criterion fields (`clear_recall`, `star3_recall`, `avg_kill_ratio`) via
`src.ml.rl_eval.aggregate`, so the numbers are directly comparable with
`artifacts/sim_to_real_report.json`.

Both placement models are loaded side by side (`PlacementModelManager(model_path)`), so the
`upstream_model` arm loads `main`'s 589 KB checkpoint into the v2 class — legacy keys only, hidden
adapters zero-gated — which reproduces upstream's own placement function.

```bash
git show origin/main:records/placement_transformer.pt > /tmp/h2hmodels/placement_transformer.pt
python -m tools.head_to_head_eval \
    --records records/zoot_full_actions.jsonl \
    --beams 1,4 --max-per-stage 5 --limit-records 200 \
    --upstream-checkpoint /tmp/h2hmodels/placement_transformer.pt \
    --out artifacts/head_to_head_report.json
```

## Output

* `cells` — per (arm, beam, timing) aggregate over the recorded layouts.
* `best_of_beam` — same layouts, best beam per placement arm (matches the protocol in
  `docs/placement-transformer-v2.md`).
* `paired` — exact McNemar tests (two-sided) for the contrasts that matter:
  human vs `upstream_model`, `upstream_model` vs `v2_routed` (PR #15), and
  `upstream_default` vs `rl_policy` within each placement arm.

## Known limits

* The `recorded` arm keeps the human **tile set** but replays it with default timings; it is not
  `sim_to_real_audit`'s full-action replay, so its clear rate is lower than the audit's 0.4687.
* Placement arms may deploy a different operator set than the record (the model chooses who goes
  down), so `clean` comparisons are only against the *stage + squad*, not the human tile set.
* One deterministic timing per cell (no seed sweep): RL rollouts are greedy (`deterministic=True`).
* Stages come from the pinned gamedata; level JSONs are fetched lazily on first use.
