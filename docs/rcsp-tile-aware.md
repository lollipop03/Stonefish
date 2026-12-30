# RCSP slice 2 — 실제 타일 선택을 하는 전투 정책

브랜치 `feat/rcsp`. 이 단계는 RCSP의 **전투 행동** 부분을 고정 타일 타이밍 정책에서 실제
`operator → tile → direction` 선택으로 확장한다. 스쿼드 선택은 여전히 별도 단계이며,
이 구현은 주어진 스쿼드/로스터를 받아 전투 중 배치·스킬·퇴각·대기를 학습한다.

## 구현

### Observation: `src/ml/rcsp/tile_observation.py`

`TileAwareObservationBuilder`가 `StageProfile + episode hints + native observation`을 모델 토큰으로
변환한다. 모델 구조·체크포인트 key는 바꾸지 않는다.

| Tensor | Shape | 구성 |
|---|---:|---|
| `meta` | `(32,)` | native 전역 8개 + 맵 rows/cols/tactical tile 수 + deploy fraction (`META_COL_ACTIVE_FRAC`) |
| `tiles` | `(192,26)` | 12×16 pad; 실제 격자 좌표 0–1, melee/ranged, route/threat/exposure, occupancy/enemy/ally/damage/heal 등 |
| `units` | `(max_units,44)` | loadout static 24 + RL model이 쓰는 dynamic 20 위치에 정확히 매핑 |
| `enemies` | `(12,22)` | native 최근접 적의 7개 상태 피처; 나머지는 0 |
| `tile_action_mask` | `(max_units,192)` | placement 후보 ∩ native exact legality (DP/cooldown/buildability/occupancy) |
| `direction_action_mask` | `(max_units,192,4)` | 기존 `enumerate_operator_candidates`의 유효 `(row,col,dir)` 방향 |
| `pair_feats` | `(max_units,192,12)` | placement candidate action feature 10개 + bounded prior + legal bit |
| `dir_feats` | `(max_units,192,4,9)` | 방향 one-hot + 방향별 route/threat/exposure/prior |

타일 index는 항상 `row * 16 + col` (즉 `GRID_W`)이다. 모든 stage는 고정 150칸이라고
가정하지 않는다. 모델은 최대 12×16 grid에 padding하고 `tile_valid` mask를 쓴다.

이전에 native의 10-float unit 상태를 `units[:, :10]`으로 복사하던 잘못된 mapping을 고쳤다.
예: HP는 `UNIT_STATIC_DIM + 6`, SP는 `+9`, deployed는 `+1`; static ranged/DP-gen/refund는
모델이 실제 참조하는 열 8/15/23에 들어간다.

### Deploy readiness vs tile legality

Rust의 기존 action mask는 `can_deploy_unit(uid)`로 컴파일 시 기본 타일도 확인하므로, 그 타일만
점유된 경우 다른 위치로 배치할 행동까지 막을 수 있다. 이를 분리했다:

- `SimWorld::can_deploy_unit_ready(uid)`는 DP/cooldown/deploy-limit/owner 등 타일 독립 조건.
- `SimWorld::can_deploy_unit_at(uid,row,col)`는 그 readiness와 지정 타일 buildability/occupancy를
  검사하는 단일 predicate.
- `NativeBattleEnv.legal_deploy_tile_mask(uid)`가 현 상태의 전체 tile legality를 Rust에서 계산.
- Python은 native legality와 placement candidate mask의 교집합을 action mask로 사용.
- 최종 `deploy_at[_until]`도 같은 Rust predicate로 재검증.

Python candidate set은 여전히 보수적 pre-filter일 수 있지만 false-positive는 native mask로 제거된다.
불일치 deploy는 policy/entropy loss에서 제외하고 `invalid_deploys`로 기록한다.

### Event-driven deployment

`NativeTacticalEnv.step_deploy_until()`과 Rust `deploy_at_until`을 추가했다. Deploy는 타일·방향을
실제 적용한 다음 `step_until(event_mask,max_ticks)`와 똑같이 다음 이벤트까지 진행한다. GAE의 Δt는
고정 `ticks_per_step`이 아니라 **실제 simulator clock 전후 차이**다.

### PPO batch correctness

- `act_batch`와 `evaluate_actions` 모두 동일한 per-unit/tile `direction_action_mask`를 사용.
- collator는 full tile mask를 저장하고 선택된 unit/tile의 dir mask를 재구성.
- deploy가 native에서 거부되면 policy/entropy loss에서 제외하고 critic 학습만 유지.
- max-step에서 episode가 끝나지 않으면 terminal 3★ label을 만들지 않고, `V(s_T)`로 GAE bootstrap.
- `tile_aware=True`인데 일부 transition에 토큰이 없으면 timing-only tokenizer로 조용히 fallback하지 않고 오류.
- pair/direction candidate feature 테이블은 stage·squad별로 한 번 만들고 모든 step에서 공유하여 PPO buffer의 대량 중복 복사를 피함.

## 실행

```bash
python -m tools.train_tile_policy \
  --stages main_00-01,main_00-07,main_01-08 \
  --updates 20 --envs 2 --steps-per-env 64 \
  --squad-size 6 --max-units 24 --preset tiny --device auto \
  --out records/agent/checkpoints/tile_policy.pt
```

`--device auto`는 CUDA가 있으면 GPU, 없으면 CPU를 선택하고, `--device cuda`로 강제할 수도 있다.
`tools/rl_v2_ab.py`의 과거 고정-placement A/B는 재현성을 위해 `tile_aware=False`를 명시한다.
새 tile-aware 정책과 기존 timing-only 정책의 성능을 직접 비교하려면 **둘 다 같은 squad·stage·seed로
평가하고**, deployment tile을 고르는 정책과 timing-only baseline의 차이를 보고해야 한다.

## Upstream `todo.md` P3 기준의 첫 benchmark

Upstream `todo.md` P3는 (1) Clean Static Core + 구현된 mechanics로 RL 커리큘럼 구성, (2) 불가능한
전략을 실패로 검출하는 negative/precision suite 95%+, (3) HP/ATK와 spawn/skill timing domain
randomization을 완료 조건으로 적는다. 전체 upstream audit의 clean-static-core는 3,003 records다.

이번 첫 실행은 local full-action corpus에서 upstream ledger와 같은 필터
(`is_clean_stage && !has_redeploy_dup && !has_invalid_tile && engine=rust`)를 사용했다. 4개 후보
스테이지를 audit해 **21 clean-static rows**를 뽑았고, 실행 가능한 19개를 평가했다(2개는 합법적인
초기 template placement를 만들 수 없어 제외). `dt=0.2` (upstream `sim_to_real_audit` 기본값),
`ticks_per_step=1`, seed 7, **학습되지 않은 nano 초기화**:

| 기준 | Human audit (동일 19 rows) | Tile-aware policy |
|---|---:|---:|
| clear | 19/19 = **1.000** | 19/19 = **1.000** |
| 3★ | 18/19 = **0.947** | 16/19 = **0.842** |
| 평균 leak | — | **0.474** |
| 평균 결정 수 | — | **17.26** |
| 무효 deploy | — | **0** |

쌍대 McNemar: clear 0 discordant (p=1.0); 3★ policy-only 0 / human-only 2 (p=0.5). **n=19이고
policy는 random initialization**이므로 이는 성능 향상 주장이 아니라, clean-static subset에서 실제
`operator → tile → direction` action이 실행되고 Rust가 거부한 deploy가 0인 integration baseline이다.
Report는 `/tmp/tile_policy_clean_static_core_n21_final.json`에 로컬 저장했다(원본 기록은 repo에
커밋하지 않음).

Negative/precision 첫 gate: `tests/test_rcsp_tile_aware_native.py`가 `main_00-01`에서 ready unit의
Python candidate mask와 Rust `legal_deploy_tile_mask`를 대조(precision/recall 각각 ≥0.95), 6개
`buildable_type=NONE` tile을 모두 거부하고, 허용 tile/facing은 native kernel이 수락하는지 확인한다.
**P3 전체 통과는 아님**: 이건 tile legality slice뿐이고, anti-air 누락/힐러 없는 elemental/저지 불가
누수 등 combat negative suite와 domain randomization은 아직 구현하지 않았다.

### Colab training and same-set Clean Static Core benchmark

Training used a Colab **Tesla T4**; raw contributor records were not uploaded. The staged train set was
`main_02-07, main_03-08, main_04-04, tr_05` (verified clean with `audit_stage_gimmicks`), held out from
the 19 evaluated records on `main_00-01` / `main_00-07`. All runs used tile-aware PPO, event stepping,
`dt=0.2`, `gamma_sec=0.99`, `squad_size=4`, `nano` (88,792 params), and potential shaping:

| total updates | incremental run | LR | Clear | 3★ | avg leaks | invalid deploys |
|---:|---:|---:|---:|---:|---:|---:|
| 0 (seeded random) | — | — | 1.000 | **0.842** | 0.474 | 0 |
| 40 | initial | 2e-3 | 0.789 | 0.263 | 6.632 | 0 |
| 140 | +100 resumed | 5e-4 | **1.000** | 0.579 | **1.526** | 0 |
| 440 | +300 resumed | 2e-4 | 0.789 | 0.526 | 3.842 | 0 |
| human audit | — | — | **1.000** | **0.947** | — | — |

On the final 440-update policy, paired vs human on 19 rows: clear 0.789 vs 1.000; 3★ 0.526 vs 0.947
(8 human-only discordances, p=0.0078). More PPO updates did **not** monotonically improve the held-out
metric; the best pilot was at 140 total updates, still below the seeded-random 3★ rate and human audit.
So this is a useful negative result: **tile actions train and remain Rust-legal, but the current BC-free
PPO objective/pilot data do not generalize to clean held-out records**. Next work should add BC from
recorded action sequences or change the training distribution/reward, then rerun the same test split.

The 19-row clean-static benchmark and 440-update checkpoint/report are local under `/tmp`; no raw records
or checkpoints were committed.

### Stage-disjoint map holdout (to test the overfitting hypothesis)

To separate map-stage generalization from the earlier two-map test, I also selected clean-static records
from **9 stage IDs not used in the RL train list and not in the prior `main_00-01`/`main_00-07` eval**;
then matched the test roster-size distribution to squad sizes 3–4 (the learner trained at size 4). The
14 evaluable rows span `main_00-02`, `00-03`, `00-06`, `00-09`, `00-10`, `00-11` (six stages; a few
stages had no usable 3–4 member clean record). All 14 human audit rows were 3★ clears.

| policy | clear | 3★ | avg leaks | invalid deploys |
|---|---:|---:|---:|---:|
| Human audit | **1.000** | **1.000** | — | — |
| Random initialization | 0.571 | 0.143 | 6.250 | 0 |
| PPO, 140 updates | 0.571 | 0.214 | 8.357 | 0 |
| PPO, 440 updates | 0.357 | 0.214 | 10.000 | 0 |

Paired with random init (`n=14`): u140 clear is tied (0/0 discordant), 3★ has only a 2-to-1 discordance
(p=1.0); u440 has 3 random-only clears (p=0.25). This is **consistent with poor OOD generalization and
possibly overfitting/optimization instability**, but does not identify map overfit by itself: test squads
have different operator identities/roles, and all six held-out maps are still in the prologue family.
It does answer the immediate question: more PPO updates did not normalize performance on unseen stage IDs.
The full map-heldout outputs remain local: `/tmp/tile_policy_unseen_matched_{random,u140,u440}.json`.

## 검증

- `tests/test_rcsp_tile_aware.py` — real map token shape/coord, dynamic slot mapping, occupied tile mask,
  unit×tile pair/dir features, `act → collate → evaluate_actions` log-prob 일치, event deploy dispatch,
  invalid slot rejection, fixed-grid bounds.
- `tests/test_rcsp_tile_aware_native.py` — native legal-mask parity + 6 illegal-tile negative controls +
  one legal tile/facing positive control.
- `tests/test_rcsp_rl_v2.py` — Δt-aware GAE, truncated rollout bootstrap, terminal star3-label mask,
  absorbing-zero potential, PPO buffer.
- Rust extension compiled successfully; `NativeBattleEnv` exposes `deploy_at_until`,
  `deploy_ready_mask`, and `legal_deploy_tile_mask`.
- 8-step real native rollout smoke: `main_00-01`, squad 3 — three distinct policy-selected deployments,
  **3/3 native accepts, invalid_deploys=0**; PPO update completed.

## 아직 의도적으로 안 한 것 / 한계

1. **스쿼드 선택 모델은 아직 연결하지 않았다.** `episode_hints`가 squad를 정하고, 이 정책은 그 squad 안에서 행동한다.
2. Rust observation에는 다음 스폰 상세와 일부 live damage/heal coverage가 없다. 관련 token 열은 neutral로 둔다.
3. auto-spawn token은 runtime 슬롯으로 들어오면 model의 max-unit budget 내에서 state token으로 관측하지만, 알려진 loadout/range가 없으므로 policy가 직접 deploy하지 않게 막는다.
4. 12×16보다 큰 격자는 명시적으로 오류를 낸다. 현재 RL model의 위치 거리/conv 상한과 일치시킨 제한이다.
5. Full P3 negative/precision suite is still open: upstream `todo.md` asks for 95%+ failure detection across
   impossible setups (anti-air omissions, missing healing vs elemental/DoT, un-blockable leaks, etc.). This
   slice only covers tile legality, not those combat-mechanics cases.
6. Domain randomization (HP/ATK ±5–10%, spawn/skill timing ±0.4s) is not implemented yet; the first benchmark
   should use the upstream Clean Static Core filter at `dt=0.2`, then add randomization once the deterministic
   baseline is stable.
7. No trained tile-aware checkpoint is committed/shipped. A 10-update pilot exists only in `/tmp` and
   regresses 3★; treat it as a negative training result, not a deployable policy.
