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

## Result (300 recorded real clears, `exp/head-to-head`, 5,398 sims, 2027 s)

Records drawn at random from `records/zoot_full_actions.jsonl` (`--sample-seed 7 --scan-limit 1200
--limit-records 300 --max-per-stage 3`), each played with the record's own roster (`phase`, `level`,
potential, module) and `challenge_mode`. Beam arms use `beam_width=4`.

| placement | timing | clear | 3★ | kill |
|---|---|---:|---:|---:|
| recorded (human tiles) | upstream_default | **0.070** | 0.030 | 0.087 |
| recorded | rl_policy | **0.074** | 0.023 | 0.087 |
| upstream_model (`main`) | upstream_default | 0.050 | 0.027 | 0.074 |
| upstream_model | rl_policy | 0.060 | 0.027 | 0.081 |
| v2_routed (PR #15) | upstream_default | 0.050 | 0.027 | 0.074 |
| v2_routed | rl_policy | 0.060 | 0.027 | 0.079 |

Best beam of 4 per layout moves each model arm by ≤1 pp (0.057–0.063 clear).

Paired McNemar (beam 1, n≈300):

| contrast | metric | a_only / b_only | p |
|---|---|---:|---:|
| human tiles vs `upstream_model` | cleared | 7 / 1 | **0.070** |
| `upstream_model` vs `v2_routed` | cleared | 1 / 1 | 1.0 |
| `upstream_model` vs `v2_routed` | 3★ | 0 / 0 | 1.0 |
| default timing vs `rl_policy` (on v2) | cleared | 0 / 3 | 0.25 |
| default timing vs `rl_policy` (on human tiles) | cleared | 1 / 2 | 1.0 |

**Reading.** On this test set neither branch separates from its baseline: PR #15's placement stack
is indistinguishable from `main`'s checkpoint (1 discordant clear each way), and the RL policy is
indistinguishable from upstream's default timing (0–3 discordant clears). The only contrast that
approaches significance is the one both branches were implicitly trying to close: **human tiles
still beat model placement** (7 vs 1 discordant clears, p = 0.070).

The absolute rates (~5–7 %) are far below `sim_to_real_report.overall.clear_recall = 0.4687`
because that report replays each record's **full action timeline** (deploy order, skill casts,
retreats), while this grid keeps only the tile set and lets a timing policy replay it. The grid is
a comparison of placement and timing quality, not a replay of the recorded clear.
