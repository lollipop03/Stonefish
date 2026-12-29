# RCSP slice 1 — 구현·테스트 기록

`auto-clear-agent-design.md`(7절)의 **RCSP** 설계 중, torch 없이 검증 가능한 핵심 절반을
`src/ml/rcsp/`에 구현하고 테스트했다. 브랜치: `feat/rcsp` (base = `exp/head-to-head` =
main + PR #15 + RL 브랜치).

## 1. 구현 범위

| 모듈 | 설계 절 | 내용 | 테스트 |
|---|---|---|---|
| `src/ml/rcsp/semi_mdp.py` | §8.3, §11 | 초 단위 할인 `γ_sec`, `γ_step = γ_sec^Δt`, 준-MDP GAE `A_t = δ_t + (γλ)^{Δt} A_{t+1}`, done 마스킹, 2-D 벡터 env | 11 |
| `src/ml/rcsp/reward.py` | §9.3 | 잠재 기반 셰이핑 `γ^{Δt}Φ(s') − Φ(s)`, 사전식 가중치 검증, 종료 보상(+15/+8/−10) | 8 |
| `src/ml/rcsp/set_selection.py` | §3.3, §4.3 | **순열 불변** 집합 가치 기반 스쿼드 선택: greedy + 1-swap, required/excluded/카디널리티, 캐시, 재시작 | 13 |
| `src/ml/rcsp/roster.py` | §4.2, §12 | 로스터 조건화 요약 벡터, 로스터 드롭아웃(E3), LOO(E-LOO), 카운터팩추얼 로스터(E4) | 12 |
| `src/ml/rcsp/stats.py` | §13.1 | exact McNemar, 쌍대 부트스트랩 CI, 층화 비율 | 10 |
| `tools/rcsp_demo.py` | §7 Head A, §13 E7 | **실제 배치 가치 헤드(critic) vs Rust 시뮬레이터(oracle)** 스쿼드 랭킹 데모 | 수동 실행 |

총 **58개 테스트**, `pytest` 1.4초(torch 미의존). `tests/test_placement_transformer_v2.py`,
`tests/test_d4_augment.py`와 함께 돌려 69 passed.

## 2. 구현 중 드러난 사실 (테스트가 잡아낸 것)

1. **로스터 요약 벡터의 스케일 버그**: 초기 구현은 `level≈90` 항을 그대로 넣어 L2 정규화 후
   역할/티어 신호가 노이즈에 묻혔다(6★ 로스터 vs 4★ 로스터의 벡터 거리가 0.09). 각 통계를
   [0,1]로 정규화한 뒤 거리가 0.1 이상이 되도록 수정. → **조건화 토큰은 스케일이 곧 표현력**.
2. **1-swap 국소 최적 함정(설계 근거 확인)**: 개별 점수 합 + 시너지 보너스 구조에서 greedy는
   `{d,x,y}=14`에 갇히고, 최적 `{a,b,x}=15`는 **두 자리를 동시에** 바꿔야 도달 가능하다.
   1-swap 이웃이 전부 더 나빠 탈출 불가 → 코드에 이 실패를 **테스트로 고정**하고, 재시작/beam이
   필요한 이유로 문서화했다(§3.3의 비-서브모듈성).
3. **`SelectionResult.evaluations`는 누적이 아니라 실행별**이어야 한다(캐시 재사용 시 0).
   테스트가 잡아 수정.
4. **McNemar 손계산 검증**: `(b,c)=(7,1)` → `p=0.0703` (2·(C(8,0)+C(8,1))/2⁸). 앞선
   head-to-head 보고서의 값과 일치.

## 3. 데모 결과 (`tools/rcsp_demo.py`, 실제 스택)

```
stage=main_01-07  k=3  pool=8 (rarity 3–4)  squads_evaluated=35  elapsed=62.6s
critic  = records/placement_transformer.pt, beam 1 → predicted_clear_prob
oracle  = Rust simulate_stage_battle, score = 1000·clear + 100·stars − 10·leaks
```

| 선택 방식 | oracle 점수 | 클리어 | 3★ | critic p |
|---|---:|---|---:|---:|
| **critic greedy + swap** | 1160 | ✅ | 2 | 1.000 |
| **oracle greedy (상한)** | **1300** | ✅ | **3** | 0.9997 |
| 개별 점수 top-k (null 가설) | **−100** | ❌ | 0 | 0.9967 |
| 랜덤 (10개) | 평균 306, 클리어율 0.30 | | | |

- **Spearman(critic, oracle) = 0.43**, top-1 일치 = False, 최적 대비 regret = **140점**.
- **핵심 증거**: 개별 점수로 상위 k를 뽑는 방식은 **클리어 실패**, 집합 가치 기반 선택은 클리어.
  → "절대 점수 합산"이 아니라 "집합 가치 탐색"이어야 한다는 설계 주장(§1.1, §4.2)을
  실제 sim 결과로 확인.
- **동시에 반증**: 학습된 critic은 순위를 **약하게만** 매긴다(ρ=0.43). critic만으로 3★ 최적을
  고르지 못했다. → 다음 단계는 critic 보정(로스터 다양화·가치 헤드 재학습)이지, critic 신뢰가 아니다.

## 4. 주의할 관측 (로드맵에 반영 필요)

`main_02-07`, `main_03-08`, `main_04-04`, `main_06-15`에서 **서로 다른 스쿼드가 완전히 동일한
leak 수**를 냈다 (각각 5·5·5·5·5 / 3·3·3·3·3 / 2·2·2·2·2 / 1·1·1·1·1).

- 해석: 기본 타이밍(`simulate_stage_battle` 기본 스킬/퇴각 정책)으로는 후반 스테이지의 누수가
  **스쿼드 구성과 무관하게 구조적으로** 발생한다. 따라서 이 구간에서는 배치/스쿼드 차이가
  결과에 드러나지 않는다.
- 함의: RCSP의 실행 정책(§11)이 **스킬 타이밍·퇴각을 실제로 제어**해야만 후반 스테이지에서
  학습 신호가 생긴다. "스쿼드만 잘 고르면 된다"는 가정은 이 4개 스테이지에서 거짓이다.
- 데모는 이 때문에 변별력이 확인된 `main_01-07` + rarity 3–4 + k=3에서 수행했다.

## 5. 재현

```bash
# 테스트 (torch 불필요)
pytest tests/test_rcsp_*.py -q

# 데모: critic vs simulator
python -m tools.rcsp_demo --stage main_01-07 --k 3 --pool 8 \
    --min-rarity 3 --max-rarity 4 --squads 10 \
    --out artifacts/rcsp_demo.json
```

## 6. 다음 단계 (P1 우선)

1. `rl_train.flat_obs_to_tokens`의 더미 타일(`tile_action_mask = eye(K)`)을 실제 타일 토큰으로
   교체 + `deploy_at` 연결 → 실행 정책이 타일을 고를 수 있게.
2. `gamma → gamma_sec` 마이그레이션(`PpoConfig`), 로그에 `describe(Δt)` 출력.
3. `reward.py`의 Φ 셰이핑을 `rl_env.rs`의 스텝 보상에 연결하고 `robust_dts` 게이트를 평가에 기본 ON.
4. critic 보정: 로스터 드롭아웃으로 913행 + zoot 기록을 재학습한 뒤 이 데모의 ρ를 재측정(목표 ρ≥0.7).
