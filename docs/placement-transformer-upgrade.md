# Placement transformer: same-file replacement candidate

`records/placement_transformer.pt` is replaced with a warm-start fine-tune of the shipped
`PlacementPolicyValueTransformer`, same class and same `state_dict` keys (92 tensors), so the
checkpoint is a pure file swap: `PlacementModelManager.load_if_exists()` loads it unchanged.

## What was trained

- **Data**: MAA guides from the local `data/zoot-plus-store` cache, parsed with
  `src.ml.copilot.parse_copilot` (tile verification off) and projected to `PlacementExample`
  (units use the guide's operator / skill / tile / facing). Only stages whose level JSON is
  cached locally are kept. 6,763 unique examples over cached stages were harvested; for the
  fine-tune 5,986 examples over 558 stages (44 unseen hold-out stages excluded).
- **Recipe**: warm start from the shipped checkpoint (`reset_before_train=False`),
  3 epochs, lr 3e-4, batch 32, `PlacementModelManager.train_from_examples` — unchanged
  architecture and loss (`CE on expert 3★ steps + 0.55 * (BCE 3★ + 2*MSE norm_score)`).

## Hold-out (44 stages never seen by the old model, 520 examples / 516 expert)

| metric | old checkpoint | new checkpoint |
|---|---:|---:|
| teacher-forced top-1 accuracy | 0.1005 | **0.1132** |
| teacher-forced loss (lr=0 eval pass) | 9.1934 | **8.6552** |
| beam-1 placements: cleared | 16 / 520 | **17 / 520** |
| beam-1 placements: 3★ | 5 / 520 | 5 / 520 |
| beam-1 placements: avg kill ratio | 0.0593 | **0.0604** |

(`value_mae` 3.12 → 1.57 is **not** a quality claim: the zoot-derived examples use
`total_score = 40*stars`, so every 3★ example has the same score target and the value head
collapses toward a constant. That also removes value-head discrimination from beam ranking.)

## Read this before shipping

- The offline gains (+1.3 pp top-1, -0.54 loss) are small and not tested for significance;
  beam-1 simulation outcomes are essentially tied (cleared 16→17, 3★ 5→5) and within noise.
- All training examples are 3★ clears (MAA guides), no failed layouts. Before trusting the
  value head (used by `generate_beam_operator_placements` ranking as
  `0.03*pred_sc + 1.2*c_prob`), the example set needs realistic `total_score` from
  `simulate_stage_battle`/`compute_sim_total_score` and non-3★ negatives (the upstream
  `records/placement_dataset.jsonl` has 209 such mixed labels; our harvest had none).
- Next lever is data scale/shape (more stages, negatives, real scores), not more epochs:
  fine-tuning more on all-3★ data mostly overfits the value head.

## Reproduce

Harvest (per stage dir under `data/zoot-plus-store`, `parse_copilot` with `verify_tiles=False`),
filter to `StageRepository.is_stage_cached`, build `PlacementExample` with
`unit.role_tag = _classify_unit_role(loadout)`, save via `save_placement_examples`.

Hold-out split: `stage_id` not in the old checkpoint's `trained_stage_ids`, 1/4 of the cached
unseen stages (seed 7) → 44 stages / 520 examples.

Evaluation:

```python
from src.ml.placement_transformer import PlacementModelManager, load_placement_examples
# teacher-forced top1/loss/value_mae on a hold-out set, no weight update:
mgr = PlacementModelManager(model_path="records/placement_transformer.pt")
summary = mgr.train_from_examples(holdout, stage_lookup, loadout_by_id,
                                  epochs=1, lr=0.0, reset_before_train=False, save_checkpoint=False)
print(summary.policy_top1_acc, summary.final_loss, summary.value_mae)
```

Beam-1 simulation: for each hold-out example build `RecommendedSquadMember`s, call
`mgr.generate_beam_operator_placements(stage, members, beam_width=1)`, then
`simulate_stage_battle(stage, beams[0].hints, dt=0.25)` and aggregate `cleared/stars/kill_ratio`.
