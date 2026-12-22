# Upstream Port Plan & Branch Rules

Status: active · Owner: fork maintainer (lollipop03) · Created 2026-12-21

Goal: make the fork's model lab (Phase 1–4, `main@5470581`) land in **upstream
`RedLios/Stonefish`** as reviewable slices, while the fork keeps running its own lab
without being blocked by upstream's pace.

Two code layouts exist and **never merge into each other**:

| layout | repo state | shape |
|---|---|---|
| **lab** | fork `main` (`lollipop03/Stonefish`) | flat `src/*.py` (`rl_model.py`, `rl_env.py`, `battle_sim.py`, …) |
| **upstream** | `RedLios/Stonefish` `main` | packages `src/core`, `src/operators`, `src/sim`, `src/ml`, `src/roguelike`, `src/api` + Rust sim `rust/stonefish_sim` |

---

## 0. Topology update — 2026-12-22

The fork's branch layout was consolidated after the slices were built:

| branch | role | tip |
|---|---|---|
| `main` | **mirrors `upstream/main`** (force-pushed, tracking `origin/main`) | `7456367` |
| `lab/model-training` | the flat-layout lab trunk (RL model + training lab, Phase 1–4) | `f45d43c` |
| `feat/cpp-fast-sim` | the C++ simulator engine work (superseded upstream by Rust, kept for reference) | `f14395f` |
| `port/all` | **single combined port branch** — slices #1–#6 + this memo, 53 tests | `3c6015b` |

What changed from the original plan below:

- `main` is no longer the lab trunk — it is a clean mirror of upstream, so diffs against `main`
  mean "what we add". The lab lives on `lab/model-training`; the lab's tags
  (`lab-2026-12-21`, `co-lab-2026-12-21`) are unchanged.
- the seven `port/*` slice branches (trunk + 6 slices) were merged into **`port/all`** and deleted;
  the slice-splitting procedure in §4 stays the plan for the PR series if a reviewer asks to split
  `port/all` back into per-slice PRs.
- stale branches were removed: `fix/optimizer-rust-redeploy` (merged upstream), `review/upstream-rust`
  (empty), `merge/upstream-sync-20260813` (superseded).
- the worktrees are `~/Stonefish` (on `main`) and `~/stonefish-port` (on `port/all`).

Everything below this box describes the slice methodology; branch names in it refer to the
pre-consolidation layout (each slice can be recreated from `port/all` if needed).
---

## 1. Branch topology

```
upstream/main ─────────────┐
                           │
  port/upstream-model ─────┴── long-lived; upstream layout + our model; merges upstream
       ├── port/rl-model       PR 1 (delete after merge)
       ├── port/rl-env         PR 2
       ├── port/rl-train       PR 3
       ├── port/certify        PR 4
       └── port/docs           PR 5

main (lab) ────────────────   fork trunk; flat layout; checkpoints + eval campaign
   ├── lab/<topic>            short-lived experiments → PR into main
   └── tags: co-lab-2026-12-21, lab-2026-12-21, lab-v8 …
```

| branch | merges from | rebase? | lifetime |
|---|---|---|---|
| `upstream/main` | — | n/a | forever (read-only mirror) |
| `port/upstream-model` | `upstream/main` (**merge only**) | **never** | until all PRs land |
| `port/<slice>` | its base rebased onto port tip | yes, `--force-with-lease` | ≤ 1 PR |
| `main` (lab) | — | **never** | forever |
| `lab/<topic>` | `main` | optional | short |

**Stacked slices:** when one slice needs another (`rl_adapter` consumes `level_policy`), branch it
off that slice's branch, not off the base, and open its PR against that branch; retarget to `main`
after the parent merges. Record the stack in the §3 progress table so a reviewer is never surprised by
a parent's commits in the diff.

Worktrees: lab lives at `~/Stonefish`, port at `~/stonefish-port`. Run port commands **only** from the
port worktree — switching the lab worktree onto a `port/*` branch breaks the lab build.
Port worktree needs `data/` (gitignored cache) symlinked; the lab `.venv` is reused read-only.

```bash
ln -sfn ../Stonefish/data ~/stonefish-port/data
../Stonefish/.venv/bin/python -m pytest tests/test_headless_imports.py -q
```

---

## 2. Hard rules

These are not style preferences; each one has a failure it prevents.

**R1 — Never merge the lab into a port branch.**
`git merge main` inside `port/*` collides the two layouts and produces a 61k-line,
unreviewable diff. Ideas travel by **re-implementation**, not merge.
*Check:* `git log --oneline --merges port/upstream-model | grep -c "branch 'main'"` must be 0.

**R2 — Never rebase `main`, `port/upstream-model`, or any pushed branch.**
Rebasing rewritten history breaks anyone tracking the lab and invalidates open PRs.
Only unmerged `port/<slice>` branches may be rebased, and only with `--force-with-lease`.

**R3 — Never resolve cross-layout conflicts with `-X ours` / `-X theirs`.**
Read `git show main:src/<file>.py` and port the behaviour, then prove it with tests.
Silent strategy flags are how lab features quietly vanish.

**R4 — The port in `port/*` speaks upstream's conventions.**
Korean CLI help strings, `argparse` subcommands in `src/main.py`, paths from
`src/core/config.py`, upstream's pytest layout, `src/sim/*` for anything that simulates,
`src/ml/*` for anything learned. Reviewer friction is the top cause of dead PRs.

**R5 — Keep checkpoint compatibility as an invariant.**
The ported model must load existing `v8_*.pt` files unchanged: do not rename classes,
attributes or `state_dict` keys. If a rename is unavoidable, ship
`tools/convert_lab_ckpt.py` in the same PR and a test that round-trips a real checkpoint.
*Check:* `pytest tests/test_port_parity.py -q` (asserts lab checkpoint → identical logits).

**R6 — One PR = one idea + tests + numbers.**
A 3,000-line first PR gets closed. Every slice PR ships: what it changes, why, a test that
fails without it, and the parity number it moves (see §5).

**R7 — Do not port the world.**
Upstream already owns config/parser/models/roster/loadout/combat/stage/battle_sim/api/main.
Port only what upstream lacks (§4). Duplicated world code is the fastest way to be rejected.

**R8 — Port divergence stays under 15 commits.**
*Check:* `git rev-list --left-right --count upstream/main...port/upstream-model | awk '{print $1}'`.
Above 15: stop porting, sync upstream first. A diverged port branch cannot be reviewed.

**R9 — Every behaviour-changing commit names its source.**
When a ported fix also matters in the lab (or vice versa), record provenance in the commit
body: `ported-from: main@<sha>` or `lab-port: <sha>`; use `git cherry-pick -x` when the file
paths happen to allow it. Traceability beats guessing during the next conflict.

**R10 — The lab trunk stays releasable.**
`main` must always run `pytest -q` green on its own layout. Port work never lands in `main`
except as a cherry-pick that keeps it green, and campaign results are tagged
(`lab-2026-12-21`) before any risky experiment branch is cut.

---

## 3. Phase checklist

### Phase 0 — freeze the lab ✅ 2026-12-21
- [x] tag `lab-2026-12-21` on `main@5470581` (Phase 4 reference numbers)
- [x] tag `co-lab-2026-12-21` on `9438a75` (published fork main before the lab)
- [x] both tags pushed to `origin`
- [ ] re-tag after every closed campaign (`lab-v9`, …)

### Phase 1 — port branch ✅ 2026-12-21
- [x] worktree `~/stonefish-port` on `port/upstream-model` from `upstream/main`
- [x] `rerere` enabled in the worktree
- [x] `data/` symlinked, headless import smoke test green
- [ ] push `port/upstream-model` to `origin` (tracking `origin/...`, not `upstream/main`)

### Phase 2 — port in dependency order (in progress)

Progress log (update here when a slice is ready; slices live on their own branch):

| slice | branch (tip rebased onto this base) | state |
|---|---|---|
| #1 `level_policy` | `port/level-policy` | ✅ ready — 24 tests; table/provenance resolution + profile-first lookup |
| #2 `rl_model` | `port/rl-model` | ✅ ready — 9 tests; `v8_*.pt` signature pinned in `tests/fixtures/port/` |
| #3 `rl_adapter` | `port/rl-adapter` | ✅ ready — 7 tests; pinned 155/94 pool, investment, legal cells, placements (**stacked on #1**) |
| #4 `rl_env` | `port/rl-env` | ✅ ready — `deploy_unit_at` + `wait`/`hold` + `NativeTacticalEnv`; parity test on 1-7 (4 tests). Tile/dir masks + 3-star reward still open |
| #5 `rl_train` | `port/rl-train` | ✅ runs — PPO + BC warm-start + 3-star selection. **Integration branch**: merges #1/#2/#4, so split into per-slice PRs or open after those merge |
| #6 `certificates` | `port/certificates` | ✅ ready — 9 tests. `certify`/`verify` (Python-oracle replay, fail-closed) + `count_clicks` + `prune_clicks`. Complements upstream's `skill_audit`/`enemy_audit`: they audit parsing, this audits outcomes |
| #7 `targeted_search` | — | next — `FailDiag` (Rust) + C1–C7 repair, adjudicated by #6's certificates |

| # | fork file | upstream home | gap |
|---|---|---|---|
| 1 | `level_policy.py` | `src/core/level_policy.py` | trivial (`src/stage.py` → `src/sim/stage.py`) |
| 2 | `rl_model.py` | `src/ml/rl_model.py` | near drop-in; torch only; keep state_dict keys |
| 3 | *(new)* `src/sim/rl_adapter.py` | shim | maps `StageProfile`/`UserRoster`/`Loadout`/`simulate_stage_battle(use_native=…)` to `rl_env`'s expected shape |
| 4 | `rl_env.py` | `src/sim/rl_env.py` | **blocker** — see §6 |
| 5 | `rl_train.py` | `src/ml/rl_train.py` | config paths, stage presets, checkpoint dir |
| 6 | `click_pruner.py` | `src/sim/certificates.py` | targets the Python truth oracle |
| 7 | `targeted_search.py` | `src/sim/targeted_search.py` | needs `FailDiag` (Rust side) |
| 8 | `p1_portfolio.py`, `p2_sampler.py`, `squad_selector.py` | `src/ml/` | presets + roster API |
| 9 | `tabular_models.py`, `roguelike_planner.py`, `maa_importer.py` | `src/ml/`, `src/roguelike/`, `src/ml/` | low risk |
| 10 | CLI subcommands | `src/main.py` | Korean help, `backend`/`--stage-levels` flags |

Never port: `config.py models.py parser.py sync.py roster.py ranges.py loadout.py combat.py
skill_overrides.py vectorizer.py stage.py battle_sim.py danger_zone.py placement.py
roguelike.py api/* main.py`.

### Phase 3 — parity gate (definition of "compatible")
Same checkpoints, same splits, reproduce:

| gate | lab reference | port acceptance |
|---|---|---|
| P1 `easy-holdout` 44 3★ (`K=96`, 3-policy) | `24/44` (54.5%), clear `37/44` | ≥ `22/44` |
| P2 random role-template, 3 draws (`n=132`) | `25/132` (18.9%), `W=21.2%` | ≥ `20/132` |
| `hard-val` P1 (`n=20`) | `2/20` | ≥ `2/20` |
| clicks, pruned median | `7.0–8.0` | ≤ `9.0` |
| certificates | `93/93` replay in Python oracle | `100%` |
| checkpoint loads unchanged | — | byte-identical logits (R5) |

Fixtures: export the lab's `artifacts/ref/gate_*.json` + a handful of `v8_*.pt` tensors into
`tests/fixtures/port/` (small, deterministic) and assert on them in `tests/test_port_parity.py`.
Do not ship the eval campaign itself.

### Phase 4 — PR slices
| PR | head branch | contents | ask |
|---|---|---|---|
| 1 | `port/rl-model` | `src/ml/rl_model.py` + config + forward/ckpt tests | "a policy network, no behaviour change" |
| 2 | `port/rl-env` | env extension + Python-parity tests | "env extension, verified vs `battle_sim`" |
| 3 | `port/rl-train` | trainer + `train-rl` CLI | "trainer behind a flag" |
| 4 | `port/certify` | certificates + `certify` CLI + FailDiag | "read-only verification" |
| 5 | `port/docs` | README + this plan + comparison doc | "docs only" |

```bash
git switch -c port/rl-model port/upstream-model
# commits…
git push -u origin port/rl-model
gh pr create --repo RedLios/Stonefish --base main --head lollipop03:port/rl-model
```

### Sync log

| date | upstream | effect on the port |
|---|---|---|
| 2026-12-21 | `48ced6e` → `7456367` (11 commits) | engine.rs +1214/−145, types.rs +650, physics.rs +146; `rl_env.rs` untouched, so `deploy_at`/`wait`/`hold` stay purely additive. New `skill_audit`/`enemy_audit` (parser side), Rust `run_batch_genes`, legacy PyQt5 GUI deleted. Merged into `port/rl-train` cleanly; rebuilt (1m43) and `test_native_rl_deploy_at.py` 4/4 green. Required one fix: `K` must come from the observation, because `ON_DEPLOY` tokens now add allies beyond the placements. Sim-to-real improved to `clear 0.4687 / 3★ 0.3215` (was `0.3885 / 0.2728`). |

### Phase 5 — steady state (weekly, ~15 min)
```bash
cd ~/stonefish-port
git fetch upstream --prune
git switch port/upstream-model && git merge upstream/main
git push origin port/upstream-model
git rev-list --left-right --count upstream/main...port/upstream-model   # R8 KPI
```
After an upstream merge, re-base the open slice:
```bash
git switch port/rl-env && git rebase --onto port/upstream-model <old-base> && git range-diff
```
Endgame: once PRs 1–3 land, `main` (lab) stops carrying model code — it keeps `checkpoints/`,
`artifacts/ref/` reports and thin drivers importing `src.ml.rl_*` from upstream.

---

## 4. Module mapping (lab → upstream)

| lab (flat) | upstream target | note |
|---|---|---|
| `src/rl_model.py` | `src/ml/rl_model.py` | arch seam: `transformer, mlp_fast, deepsets, gnn, gnn_spatial, hybrid_gnn_attn, spatial_joint` |
| `src/rl_env.py` | `src/sim/rl_env.py` | interactive MDP; action factorisation is the blocker (§6) |
| `src/rl_train.py` | `src/ml/rl_train.py` | PPO + BC + SIL + ReST-EM + KL-GRPO, arch-agnostic |
| `src/squad_selector.py` | `src/ml/squad_selector.py` | REINFORCE; known negative result — ship as optional |
| `src/targeted_search.py` | `src/sim/targeted_search.py` | failure-driven repair (C1–C7) |
| `src/click_pruner.py` | `src/sim/certificates.py` | replay + click pruning + cert persistence |
| `src/p1_portfolio.py` | `src/ml/portfolios.py` | fixed a-priori arms `M=4/M=5` |
| `src/p2_sampler.py` | `src/ml/squad_sampler.py` | role-template random squads |
| `src/level_policy.py` | `src/core/level_policy.py` | `dangerLevel` → investment |
| `src/tabular_models.py` | `src/ml/tabular_models.py` | RF / ET / GBDT / ridge baselines |
| `src/roguelike_planner.py` | `src/roguelike/planner.py` | IS DAG + DP |
| `src/maa_importer.py` | `src/ml/maa_importer.py` | split-disjoint guide import |

---

## 5. Blocker: the two RL environments are not the same MDP

| | upstream `rust/.../rl_env.rs` | lab v3 (`rl_env.py`) |
|---|---|---|
| derive | `1 + 3K` | `3·Nu + 2` + pointer `(tile, dir)` |
| deploy | **tile fixed at compile time** (`engine.rs` has `deploy_unit(uid)` only) | operator → tile → direction chosen live |
| wait | fixed `ticks_per_step` | `WAIT` to next tactical event, `HOLD` to end |
| obs | flat `8 + 10K + 84` floats | zero-ID token set (meta/tile/unit/enemy) + 2D ALiBi |
| reward | kill/lp/death + flat 15/8/−10 | 3★ cliff (+6.50 / +1.20 / +0.50), per-leak/death blame, complexity bonus |

**Decision (owner-approved 2026-12-21): A — extend the Rust env.**
- **A — extend the Rust env** (chosen): add `deploy_unit_at(uid, row, col, dir)`, `WAIT`/`HOLD`,
  tile+direction masks and the 3★-cliff reward in `rust/stonefish_sim/src/{engine,rl_env}.rs`;
  keep `src/ml/rl_model.py` unchanged so `v8_*.pt` loads as-is; `src/sim/rl_env.py` becomes a thin
  client over `NativeBattleEnv`.
- **B — also ship `fast_sim.cpp`** (rejected as the default): working port in days, but upstream
  consolidated on Rust; keep only as a local escape hatch if A blocks a slice.

Consequence for the PR series: PR 1 (`rl_model`) is policy-only and merges cleanly without the env;
PR 2 (`rl-env`) carries the engine change and is the series' only Rust PR.

---

## 6. Failure playbook

| symptom | action |
|---|---|
| conflict in `port/*` during upstream merge | resolve with upstream's shape; if it touches our ported module, re-run `tests/test_port_parity.py` before pushing |
| lab feature needed in port | re-implement on port branch, commit body `ported-from: main@<sha>` (R9) |
| port fix needed in lab | fix upstream-first if the code is shared; otherwise apply the minimal equivalent in `main` and record `upstream-port: <sha>` |
| reviewer asks for a smaller PR | split the slice branch; leave `port/upstream-model` intact |
| upstream rejects the approach | keep the work on `port/upstream-model`, drop the PR, continue the lab; do **not** force the shape (R3) |
| a gate number drops in port | bisect within the port branch only; the lab tags (`lab-*`) are the ground truth |

---

## 7. Memo maintenance

This file is the single source of truth for branch rules; update it in the same PR that
changes a rule. Keep §2 short — a rule without a *check* line is not a rule.
Mirrored to the lab trunk as `docs/upstream-port-plan.md` so the lab keeps the same rules.
