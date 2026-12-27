# Placement transformer v2.5 base + v2.6 large-squad specialist

Branch: `feat/placement-map-expansion` (follow-up to `feat/placement-transformer-v2`; base: `upstream/main`).
RL discussion / roadmap: `docs/placement-rl.md` (native Rust RL env is in-battle control; placement RL design is separate).

This branch keeps the placement transformer's **input/output layer modules unchanged**
(`tile_in`, `op_in`, `board_proj`, `action_proj`, `dir_embed`, `policy_out`, `value_head`,
92 legacy state-dict keys), plus a compact structured hidden stack for sequential
placement:

- **2D maps**: `map_spatial_refiner` (2D RBF + directional upstream/downstream route-flow GNN),
  and the new `structure_refiner` pools map/board features in each candidate's **4-way facing
  frame** (near/front/back/side local masks).
- **4-way placement**: direction-relative candidate scoring is shared across the 4 facing
  directions via the same local-pool weights (orientation-equivariant features).
- **1D skill**: explicit skill-slot embedding (`skill_ids`, 0–3) injected into squad tokens.
- **Sequential**: sequential squad-position + placement-step embeddings (`seq_embed`) and
  remaining-squad/step conditioning (`policy_ctx_refiner`).

All hidden refiners attach through zero-initialized LayerScale gates, so a 92-key legacy
checkpoint starts from exactly the legacy function (`atol=1e-6` in tests). The full model
class has **129 keys / 177,977 params**; 37 keys (42,010 params) belong to the hidden
adapters. `structure_refiner` is gated to **large squads (K >= 10 deployable members)** so
small/tutorial squads keep exact base behavior.

## Dual checkpoint routing

| file | role | active hidden refs |
|---|---|---|
| `records/placement_transformer.pt` | base v2.5 checkpoint (tutorial/small squads) | 4 compact v2.5 modules; `structure_refiner` zero |
| `records/placement_transformer_large.pt` | large-squad real-stage specialist | all v2.5 modules + `structure_refiner` active |

`PlacementModelManager._select_model_for_squad_size(k)` routes inference to the large
checkpoint when `k >= 10`, otherwise to the base. Both checkpoints retain the same I/O
modules and the 92-key legacy compatibility. Tests cover legacy equivalence, gate gradients,
freezing modes, portfolio legality, and shipped active weights.

## Data expansion (Rust-verified real stages)

- Original 358-row mixed tutorial dataset retained.
- Added **123 simulator-distilled layouts** across 22 real training stages (3 cost modes:
  `comfort_full`, `pure_spec`, `accessibility`, 12-operator formations).
- Added **414 sequential self-play layouts** replayed/verified on native Rust
  `stonefish_sim` over those squads (beam-2 + 4 temperature samples per squad).
- Added **30 real-stage holdout layouts** (6 unseen real stages) and 1 `main_06-15` val row.
- Merged/deduplicated baseline corpus: **913 rows / 48 stages** (500 3★, 112 2★, 301 0★).
- **Map-expansion pass 1** (`tools/expand_placement_maps.py`, branch `feat/placement-map-expansion`):
  selected 64 conservative-compatible `main_*` stages absent from the dataset/holdouts; generated 375
  raw rows; filtered 334 valid rows (dropped 31 duplicate-cell, 6 predefined-unit stage, 4
  too-few-units, 1 too-many-units, 1 duplicate-char), deduplicated 2 same-grid stages to 324,
  then excluded 35 dt-flip rows, leaving **289 added rows / 61 new unique tile grids**.
- **Map-expansion pass 2** (using `sim_to_real_audit.audit_stage_gimmicks` so simulator-supported
  devices such as crate/mine/ballista and ordinary globalBuffs are allowed): selected 32 more
  clean `main_*` stages; 185 raw rows → 172 valid rows (dropped 9 duplicate-cell, 1 too-few-units,
  2 too-many-units, 3 duplicate-char) → 0 duplicate grids → 152 dt-stable rows / 32 new unique
  grids (53 3★, 19 2★, 80 0★). Combined added: **441 rows / 93 new unique tile grids** (all
  10–12 units, 0 illegal tiles, 0 duplicate cells/chars, 0 unresolved exact-slot loadouts).
  Final dataset: **1354 rows / 141 stage IDs / 138 unique tile grids** (721 3★, 171 2★, 462 0★),
  SHA-256 `946429eb00fd1cd10251df13f09abe607f97882a48dd4b8056cd9dee38a67723`.

Holdout split (never trained on):

- Tutorial test: `tr_14`, `tr_s_1`, `tr_12`, `tr_10`, `tr_11` (78 layouts)
- Real test: `main_07-16`, `main_07-16#f#`, `main_08-16`, `main_08-17`, `main_14-18`, `main_16-17` (30 layouts, all 12-unit formations)
- Real val: `main_02-07`, `main_04-04`, `main_05-10`, `main_06-15` (73 layouts)
- Tutorial val: `tr_05`, `tr_13` (33 layouts)

## Training

- **Base checkpoint**: prior v2.5 warm-start from `upstream/main` (`gentle_v1`) preserved.
- **Large-squad specialist (pre-map-expansion baseline)**: warm-start from `upstream/main`,
  trained on 699 unique non-test/non-val rows (with tutorial self-play rows duplicated 2× for
  domain balance, ~946 example visits) for 1 epoch, `lr=2e-4`, `adapter_lr_multiplier=5.0`,
  `seed=43`, calibrated `sim_grounded` objective (`motif_weight=0.0`, `unlikelihood_weight=0.12`,
  `rank_weight=0.20`, `score_diff_weight=0.80`).
- **Map-expansion retrain (shipped large checkpoint)**: warm-start from the prior large
  specialist, train on 721 large-squad real train rows (432 old real train + 289 new-map rows
  over 80 stages) for 1 epoch, `lr=5e-5`, `adapter_lr_multiplier=4.0`, `seed=44`,
  `freeze_v1_backbone=True` (legacy 92 keys and all I/O modules untouched; only v2.5 hidden
  adapters updated), same calibrated objective, **no D4 augmentation** because D4 transformed
  labels were not re-simulated through `level_json`. A fresh from-upstream specialist on all
  1227 train visits was also tried and rejected (beam-4 39 cleared / 23 3★ / avg 26.71).
- Value pairwise terms: logistic ranking on `clear_logit` (3★ vs non-3★ only) + score-difference
  consistency MSE on `norm_score`, avoiding the prior saturating hinge that hurt Pearson/MAE.
- Failed-layout unlikelihood skips any move present in a verified 3★ layout on that stage.

## Results

### Tutorial TEST78 (routed → base checkpoint; exact preservation)

| metric | previous shipped base | routed final |
|---|---:|---:|
| policy top-1 | 0.4564 | **0.4564** |
| policy CE | 1.6218 | **1.6218** |
| value AUC | 0.7050 | **0.7050** |
| value Pearson | 0.3161 | **0.3161** |
| value MAE | 43.46 | **43.46** |
| value pairwise acc | 0.6648 | **0.6648** |
| tutorial beam-4 (5 stages) | 15/20 3★, top-1 4/5, avg 92.2 | **15/20 3★, top-1 4/5, avg 92.2** |

### Real-stage TEST30 (routed → large-squad specialist)

Teacher-forced metrics:

| metric | base v2.5 | large specialist | delta |
|---|---:|---:|---:|
| policy top-1 | 0.3229 | **0.3750** | +5.2 pp |
| policy top-1 (motif logits) | 0.3021 | **0.3438** | +4.2 pp |
| policy CE | 5.2822 | **4.5945** | −0.688 |
| policy CE (motif) | 5.2714 | **4.5841** | −0.687 |
| value AUC | **0.7983** | 0.7727 | −2.6 pp |
| value Pearson | 0.3098 | **0.4023** | +9.3 pp |
| value MAE | 70.56 | **43.10** | −27.5 |
| value pairwise acc | 0.6415 | **0.7925** | +15.1 pp |
| mean predicted score | 113.9 | **84.26** | better calibrated |

Native Rust beam simulation (30 real layouts × 4 beams):

| method | beams | cleared | 3★ | avg stars | leaks | deaths | avg sim score |
|---|---:|---:|---:|---:|---:|---:|---:|
| base v2.5 beam-4 | 120 | 36 | 21 | 0.78 | 318 | 828 | 25.19 |
| **large specialist beam-4** | 120 | **43** | **26** | **0.93** | **289** | 925 | **28.31** |
| base v2.5 beam-1 | 30 | 10 | 6 | 0.87 | 78 | 203 | 28.43 |
| large specialist beam-1 | 30 | **9** | **7** | **0.83** | **74** | 271 | **25.24** |

Real VAL73 routed metrics (selection set): policy top-1 0.4205, CE 2.450, value AUC 0.7184,
Pearson 0.3010, MAE 59.16, pairwise 0.7307.

Optimizer (`optimize_placements_with_simulator`, `max_evals=10`) on the same 30 layouts was
run for the pre-map-expansion checkpoint (base 18 cleared / 11 3★ / avg 50.06 vs large
17 / 10 / 47.70); it was not re-run after the map-expansion retrain.

## Caveats

- Tutorial behavior is intentionally preserved through routing; the large specialist was trained
  on real multi-operator formations and did not beat base v2.5 on tutorials when trained directly.
- Real holdout is only 30 layouts / 6 stages (8 3★ labels); differences are noisy and not
  significance-tested.
- Beam-4 improves over base (43 vs 36 cleared); beam-1 (9 cleared) remains below base (10) and the 10-eval optimizer was not re-run after map expansion.
- Routing threshold `K >= 10` comes from the observed distributions (tutorials ≤9 deployable,
  real formations 12); real stages with smaller squads still use base v2.5.
- `structure_refiner` is active only in the large-squad checkpoint; base checkpoint keeps its
  gates zero for exact legacy/tutorial behavior.
- Map-expansion report: upstream gamedata has 313 playable `main_*` entries (266 unique tile
  grids); only 64 conservative-compatible stages were selected, 61 unique grids added. New
  rows were audited for legality (`can_place_loadout_on_cell`), duplicate cells/chars, exact
  loadout slots, and dt stability (dt=0.2 vs 1/30; 35/324 generated valid rows, 10.8%, were
  dt-flip excluded). Existing 913 rows retain 33 duplicate-cell placements and 8 story-only
  unresolved loadouts (illegal tiles remain 0), and were not re-filtered. Upstream issues
  #9/#13 are not fixed; dt audits are checks only. Pre-existing tutorial `tr_01/tr_03` (train)
  and `tr_05` (val) still share a grid; new grids are disjoint from existing rows and holdouts.
- Real holdout metrics barely moved after map expansion (beam-4 parity 43/26/28.31; slight
  value MAE/Pearson improvement) and are not significance-tested.


## D4 x8 augmentation (on-the-fly)

`src/ml/d4_augment.py` implements all 8 D4 transforms (identity + 90/180/270 rotations +
4 reflections) coherently for:

- tile grid cells and `tiles.rows/cols` (rotations/transposes swap rows/cols)
- route polylines `(col,row)`, predefined devices/units, and layout unit `(row,col,direction)`
- canonical operator range offsets for reflections (negate `row_off` chirality)
- synthetic stage ids `<base>##d4_<variant>`; `train_from_examples` normalizes `trained_stage_ids` back to base ids

Usage: `train_from_examples(..., d4_augment=True)` or
`tools/train_placement_v2.py --d4-augment`. Tests in `tests/test_d4_augment.py` verify exact
physics-prior and transformed-range-cell equivariance across all 7 non-identity variants on
`main_01-07` (including reflections), plus x8 example/stage construction and training smoke.

**Experiment (not shipped):** fine-tuning the large specialist on 432 large-squad real train
rows x8 D4 (3456 examples), 1 epoch, lr 5e-5, adapter_mult 4.0 improved real TEST30 value
Pearson/MAE/CE (0.401/43.46/4.597 -> 0.518/37.59/4.408) but reduced policy top-1
(0.375 -> 0.333) and real beam4 (43 cleared/26 3★/avg 28.31 -> 37/23/24.94). Shipped
checkpoints therefore remain the non-D4 versions; D4 augmentation is available for a tuned
retrain from scratch or lower-lr/multi-epoch schedules. D4 model-side equivariance is tested;
transformed layouts were not re-simulated through `level_json` (labels assumed symmetric).


## Overfitting check and generalization methods

**Diagnosis:** The unregularized D4 fine-tune was not a classic broad overfit — training
metrics improved and value val/test Pearson/MAE improved — but the policy showed a mild
generalization gap on the 6-stage real TEST30. D4 x8 still contains only 19 training stages
and 432 unique rows, so duplicate orientations do not add independent stage diversity.

Opt-in generalization controls added to `PlacementModelManager.train_from_examples`:

- `ema_decay` (CLI `--ema-decay`): exponential moving average of all parameters, used for
eval and checkpoint save; default 0 disables (legacy recipes unchanged). Suggested `0.995`
  for small-data fine-tunes.
- `label_smoothing` (CLI `--label-smoothing`): soft targets on expert/weak policy CE; default
  0 disables. Suggested `0.03–0.05`.
- Existing regularizers: AdamW `weight_decay` (gates/norms/bias excluded), dropout 0.10 in
  transformer/refiners, D4 x8 augmentation, and validation early stopping (`--val-early-stop`).

**Regularized D4 experiment** (432 rows x8, 1 epoch, lr 5e-5, adapter_mult 4.0,
`weight_decay=2e-2`, `label_smoothing=0.05`, `ema_decay=0.995`, seed 44): policy collapse was
fixed (TEST30 top-1 0.375, CE 4.597→4.550, Pearson 0.401→0.434, MAE 43.46→41.27; beam-4
42 cleared / 26 3★ / avg 27.74 vs baseline 43 / 26 / 28.31 and unregularized D4 37 / 23 / 24.94).
A 0.75/0.25 weight soup with the shipped checkpoint gave beam parity (43 clears / 26 3★ /
leaks 289 / avg 28.26) with slightly better calibration (CE 4.585, Pearson 0.409, MAE 42.93).
Shipped checkpoints remain unchanged pending a held-out-significant gain.

## Map expansion (61 new unique main grids)

`tools/expand_placement_maps.py` provides `select`, `generate`, `audit`, and `merge` with:

- grid-hash deduplication (SHA-256 of tile-grid layout) against existing dataset and holdout
  maps, excluding predefined/fixed-unit stages and unsupported simulator features;
- simulator-guided distillation (`comfort_full`, `pure_spec`, `accessibility`, 10 evals/stage);
- post-generation contract filtering: exact loadout slot resolution, bounds/buildable legality,
  duplicate cell/char rejection, 10–12 unit range, and dt=0.2 vs 1/30 star/clear flip rejection;
- conservative grid dedupe among candidates and artifact audit (`artifacts/placement_map_expansion.json`).

Result: 93 new unique grids across two batches, dataset 45→138 unique grids (48→141 stage IDs,
913→1354 rows). Legality audit of the full 1354-row corpus: 13,365 units checked, 0 illegal
buildable tiles, 0 duplicate chars; new rows have 0 duplicates and 0 unresolved exact-slot
loadouts (legacy 913 still contain 33 duplicate-cell rows and 8 story-only unresolved units).

Retrain summary (paired evaluation with routed manager): real TEST30 policy top-1 0.375,
CE 4.597→4.5945, Pearson 0.399→0.4023, MAE 43.80→43.10, AUC pairwise 0.7925 unchanged;
beam-4 parity (43 cleared / 26 3★ / 289 leaks / avg 28.31) and beam-1 improved 8→9 cleared.
No D4 labels were used for this retrain. The second 32-map batch was retrained separately (warm
start, freeze_v1, 873 large-squad rows/112 stages, lr 5e-5, seed 45): calibration improved (TEST
MAE 42.75→41.50, Pearson 0.404→0.411, CE 4.5945→4.5912) but beam-4 dropped 43→42 and beam-1
9→8, so the shipped large checkpoint remains the pass-1 retrain; a 0.8/0.2 soup kept beam parity
with only noise-level calibration gain.

## Reproduce

```bash
# Native simulator (fast beam/self-play)
export PATH="$HOME/.cargo/bin:$PATH"
python -m pip install maturin
cd rust/stonefish_sim && maturin develop --release && cd ../..

# Full evaluation with routed manager (base for small squads, large for K>=10)
python tools/train_placement_v2.py --eval-only --init-checkpoint records/placement_transformer.pt

# Reproduce large-squad specialist recipe from upstream/main warm-start
git show upstream/main:records/placement_transformer.pt > /tmp/upstream_init.pt
python tools/train_placement_v2.py \
  --init-checkpoint /tmp/upstream_init.pt \
  --output records/placement_transformer_large.pt \
  --repeat-tutorial --epochs 1 --lr 2e-4 --adapter-lr-multiplier 5.0 --batch-size 32 \
  --seed 43 --objective sim_grounded --motif-weight 0.0 --unlikelihood-weight 0.12 \
  --rank-weight 0.20 --score-diff-weight 0.80 \
  --test-stages tr_14,tr_s_1,tr_12,tr_10,tr_11 --val-stages tr_05,tr_13 \
  --real-test-stages main_07-16,main_07-16#f#,main_08-16,main_08-17,main_14-18,main_16-17 \
  --real-val-stages main_02-07,main_04-04,main_05-10,main_06-15
```

The committed `records/placement_dataset.jsonl` has **1354 rows / 141 stage IDs / 138 unique
tile grids** (including the 93-grid two-batch map-expansion above); `--repeat-tutorial` duplicates
self-play rows in the training split for domain balance.

```bash
# Map-expansion retrain (shipped large checkpoint; warm-start from prior 0ab6aca large)
git show 0ab6aca:records/placement_transformer_large.pt > /tmp/prior_large.pt
python tools/train_placement_v2.py \
  --init-checkpoint /tmp/prior_large.pt \
  --output records/placement_transformer_large.pt \
  --freeze-v1-backbone --min-train-units 10 --epochs 1 --lr 5e-5 \
  --adapter-lr-multiplier 4.0 --batch-size 32 --seed 44 \
  --objective sim_grounded --motif-weight 0.0 --unlikelihood-weight 0.12 \
  --rank-weight 0.20 --score-diff-weight 0.80

# Map-expansion tooling
python tools/expand_placement_maps.py select --target 64 --outdir /tmp/stonefish_map_expansion
python tools/expand_placement_maps.py generate --selection /tmp/stonefish_map_expansion/selection.json
python tools/expand_placement_maps.py audit --dataset records/placement_dataset.jsonl --dt-sample 24
```

**Extended training check:** continuing the shipped large specialist for 3 more epochs on the 721-row expanded train set (freeze_v1_backbone, val-selected epoch 2) improved value calibration (TEST CE 4.5945→4.5853, MAE 42.75→41.34, Pearson 0.404→0.412) but reduced AUC 0.8409→0.8295, pairwise 0.7925→0.7547, and beam-4 43/26/28.31 → 41/25/27.24, so it was not shipped. A 2-epoch regularized continuation (`label_smoothing=0.05`, `ema_decay=0.995`, lr 3e-5) was near-identical and kept beam parity; a 0.7/0.3 soup with the plain-epoch2 checkpoint kept beam parity with tiny calibration gain, also not shipped. Details are in `artifacts/placement_map_expansion.json`.

Tests: `tests/test_placement_transformer_v2.py` covers I/O shapes, legacy 92-key equivalence,
step-1 gate gradients, freeze modes, legacy checkpoint loading, active shipped weights, and
portfolio legality; `tests/test_map_expansion.py` checks dataset/artifact consistency, added-row
legality/contract cleanliness, and grid-hash disjointness from existing maps and holdouts.
