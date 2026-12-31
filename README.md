# Stonefish

Stonefish는 비디오게임 **명일방주(Arknights)**의 오퍼레이터 성능·스테이지 구조·배치/편성 전술을 분석하고 제안하는 엔진을 목표로 개발중인 오픈소스 프로젝트입니다.

## 데이터 출처 및 감사

이 엔진에 필요한 게임 데이터와 리소스는 외부 저장소에서 선택적으로 캐시하여 사용합니다. 기반 데이터 파서와 리소스를 운영·제공해주시는 모든 분들께 감사드립니다.

- [`ArknightsAssets/ArknightsGamedata`](https://github.com/ArknightsAssets/ArknightsGamedata) — 게임 데이터 테이블 (커밋 SHA 고정 선택 다운로드)
- [`yuanyan3060/ArknightsGameResource`](https://github.com/yuanyan3060/ArknightsGameResource) — 맵·오퍼레이터/적/스킬 아이콘·초상화 리소스
- [`ZOOT-Plus/zoot-plus-store`](https://github.com/ZOOT-Plus/zoot-plus-store) / [`zoot.plus`](https://zoot.plus) 및 모든 MAA 作业(작전) 작성자 여러분 — 클리어 기록 데이터 ([ZOOT-Plus/ZootPlusBackend#250](https://github.com/ZOOT-Plus/ZootPlusBackend/issues/250)의 허가 하에 로컬 캐시로만 활용하며 원본 파일은 재배포하지 않습니다). 학습용 데이터 제공을 흔쾌히 승인해주신 MaaAssistantArknights/Zoot-plus 프로젝트에 다시 한 번 감사드립니다.

---

## 주요 기능

- **오퍼레이터 · 로드아웃 · 전투 계산기**: (오퍼레이터 × 장착 스킬) 다중 차원 벡터 기반 유사도 판별, 1:1 스탯·DPS 비교
- **맵 뷰어 · 3D/2.5D 타일 렌더러 · 고성능 전투 시뮬레이터**: 파싱된 인게임 데이터 기반 타일/경로/기믹 시각화, Python 및 **네이티브 Rust 시뮬레이션 커널(`rust/stonefish_sim/`)** 기반 실시간 전투 시뮬레이션·배치/퇴각/스킬 타이밍 최적화, **미구현 기믹·적 특성 2단계 자동 감사(GUI Solid Warn / CLI Soft Warn)**
- **커스텀 스테이지 랩**: 사용자 정의 벤치마크 맵 제작 및 격리 전투 시뮬레이션
- **트랜스포머 모델 기반 편성 · 배치 · 시너지 추론**:
  - `SquadSimplexTransformer` — 스테이지 물리 게이트 기반 편성 클리어 확률·불확실성 평가
  - `SynergyTransformer` — 3×3 / 4×3 맵 패턴 코드북 + 방향·거리·재능 연쇄 기반 다음 오퍼레이터 추론
  - `PlacementTransformer` — 시뮬레이터 자가 증류 기반 배치 위치·방향 추천
- **통합전략(IS2~IS6) 지원**: 테마별 스테이지·승천 스케일링·소장품/분대 버프 집계 및 희망(Hope) 기반 모집·2정예화 픽 코파일럿
- **라이브 모니터 & 로스터 스캐너 (Safe 읽기 전용)**: 게임 창 읽기 전용 캡처로 보유 로스터 자동 누적 및 클리어 기록 초안 생성
- **클리어 기록 샤드 & MAA Copilot 입출력**: 제출자별 신뢰/격리 관리, SHA-256 검증 번들 교환, MAA Copilot JSON 가져오기/내보내기, 스테이지 단위 교차검증 스코어보드
- **선택형 AutoPlay 애드온 (`addons/autoplay/`)**: 기본 본체(`src/`)는 100% 읽기 전용 **Safe Core**로 동작하며, 에뮬레이터(ADB) 제어 코드는 [`addons/autoplay/`](addons/autoplay/README.md)로 완전히 분리되어 있습니다.

---

## GUI 구성

Stonefish는 **Web / Electron 통합 GUI**(`frontend/` + `src/api/api_server.py`)를 단일 공식 인터페이스로 제공합니다.

| 인터페이스 | 설명 | 실행 방법 |
|---|---|---|
| **Web / Electron 통합 GUI** | 전술 맵·시뮬레이터(3모드 진화탐색·미구현 기믹 Solid Warn 포함), 커스텀 스테이지 랩, 시너지 랩, 오퍼·전투·육성 면/점, 통합전략 IS2~6, 라이브 모니터, 로스터(이미지·영상·클립보드 스캔), 클리어 기록·Copilot 통합 앱 | `run_web_gui.bat` (Electron) 또는 `run_web_dev.bat` (브라우저 개발 모드) |

---

## 프로젝트 구조

```text
Stonefish-main/
├── gamedata.lock.json              # 업스트림 커밋 SHA, 활성 서버(kr) 및 다중 서버 파일 해시 고정
├── data/                           # (.gitignore) 로컬 원본 JSON·맵·아이콘·초상화 캐시
├── artifacts/                      # 전처리된 오퍼레이터·로드아웃 벡터, 이름 맵, 패턴 코드북, 스코어보드
├── records/                        # 클리어 기록 샤드, 배치 데이터셋, 모델 체크포인트 (개인 로스터는 .gitignore)
├── src/
│   ├── core/                       # sync, config, models, parser, roster, operator_names, unit_icons, geometry, ranges
│   ├── operators/                  # combat, skill_overrides, loadout, vectorizer, similarity, surface
│   ├── sim/                        # stage, battle_sim, native_bridge, custom_stage, danger_zone, map_patterns, tactic_evolution, gimmick_audit, sim_to_real_audit, enemy_audit, skill_audit
│   ├── ml/                         # squad_transformer, synergy_transformer, placement_transformer, active_learner, recommender, evaluation, clear_records, copilot, zoot_ingest
│   ├── roguelike/                  # roguelike, roguelike_copilot (통합전략 IS2~6 스케일링·유물·드래프트)
│   ├── vision/                     # live_monitor, roster_scanner, battle_vision, battle_tracker, portrait_matcher, skill_matcher, ocr_backend
│   ├── api/                        # Web / Electron GUI용 로컬 Safe REST API 서버 (api_server, api_http, api_serializers)
│   └── main.py                     # 통합 CLI 진입점
├── rust/stonefish_sim/             # PyO3 + Rayon 네이티브 Rust 전투 시뮬레이션 커널 및 RL VecEnv (선택 빌드, 미빌드 시 Python 폴백)
├── frontend/                       # React + TypeScript + Vite + Electron 통합 GUI (Safe Web/Electron UI)
├── addons/autoplay/                # [선택 애드온] ADB 기반 에뮬레이터 자동 실행기 (Safe Core와 완전 분리)
├── docs/                           # 설계 문서 (design.md, emulator-autoplay-design.md, placement-transformer-v2.md, test-triage.md)
├── tests/                          # 데이터 정합성·전투 시뮬·기믹 감사·모델·API·통합전략·모니터 회귀 테스트
└── .github/workflows/              # tests.yml (Python pytest + Frontend tsc), sync-gamedata.yml (일일 동기화 PR)
```

---

## 빠른 시작

### 1. 의존성 설치

```bash
# 핵심 엔진·데이터 파이프라인·API 서버·테스트만 사용 시 (Headless Safe Core)
pip install -r requirements-data.txt

# 화면 캡처·로스터 스캐너(이미지/영상 OCR)까지 모두 사용 시
pip install -r requirements.txt

# (선택) 네이티브 Rust 전투 시뮬레이터 커널 빌드 (미빌드 시 Python 커널로 자동 폴백)
cd rust/stonefish_sim && maturin develop --release
```

### 2. 게임 데이터 동기화 및 아티팩트 빌드

Stonefish는 가동을 위해 외부 레포지토리를 통째로 설치하지 않고, `gamedata.lock.json`에 고정된 커밋 SHA 기준으로 필요한 JSON 테이블만 선택 다운로드합니다. 기본 서버는 한국 서버(`kr`)이며 다중 서버 캐시 및 즉시 전환을 지원합니다.

```bash
# 고정된 커밋 기준으로 게임 데이터 다운로드
python -m src.main sync

# 중국 서버(cn) 등 추가 서버 캐시 및 전환
python -m src.main sync --add-server cn
python -m src.main switch-server cn    # CN 서버로 전환 및 아티팩트 자동 재빌드
python -m src.main switch-server kr    # KR 서버로 복귀
# (최신 업스트림 커밋으로 갱신하려면: python -m src.main sync --update-lock)

# 오퍼레이터 스탯 파싱, 벡터 아티팩트 및 다국어 이름 맵 생성
python -m src.main build
python -m src.main build-names
```

### 3. Web / Electron 통합 GUI 실행 (권장)

Node.js 20+가 설치되어 있어야 합니다.

```bash
# 방법 A: Windows 원클릭 실행 (자동 빌드 후 Electron 앱 + 로컬 API 서버 기동)
run_web_gui.bat
# (프론트엔드 코드 수정 후 강제 재빌드: run_web_gui.bat --build)

# 방법 B: Electron 앱 직접 실행
cd frontend
npm install
npm run electron:start

# 방법 C: 브라우저 개발 모드 (원클릭 또는 터미널 2개)
run_web_dev.bat
# 또는 수동 실행:
python -m src.main api --host 127.0.0.1 --port 8765
cd frontend && npm run dev    # http://localhost:5173
```

---

## 주요 CLI 명령어

### 오퍼레이터 · 전투 · 육성 분석
```bash
python -m src.main loadout 실버애쉬 --skill 3 --top-k 8
python -m src.main combat 실버애쉬 수르트 --skill-a 3 --skill-b 3 --enemy-def 500 --enemy-res 30
python -m src.main detail 실버애쉬
python -m src.main surface 실버애쉬 --top-k 10
python -m src.main match 실버애쉬 --phase 1 --level 50 --trust 50 --top-k 10
python -m src.main info
```

### 스테이지 · 시너지 · 통합전략(IS) · 배치 모델
```bash
python -m src.main stage-info 7-18
python -m src.main recommend 7-18
python -m src.main next-op 7-18 --seed 글래디아#S1 백파이프#S3 --top-k 10
python -m src.main is-draft --stage ro4_b_1 --topic rogue_4 --ticket WARRIOR --hope 6
python -m src.main synergy-train --epochs 25
python -m src.main train-placement
```

### 클리어 기록 · MAA Copilot · 스코어보드 · Simplex 모델
```bash
# MAA copilot 작전 JSON 가져오기 / 내보내기
python -m src.main copilot-import copilot_1-7.json
python -m src.main copilot-export 1-7 --squad 두린#S0,char_124_kroos#S1 --place char_501_durin@3,4,0 -o out.json

# 스코어보드: 스테이지 단위 교차검증 (Brier·log-loss·accuracy, recall@k)
python -m src.main eval --k 10 --json artifacts/scoreboard.json

# Simplex 모델 조회 / 학습 / 평가 / 물리 사전분포 초기화
python -m src.main model-info
python -m src.main model-train --epochs 80
python -m src.main model-eval 1-7 --squad 두린#S0,켈시#S2:2:90
python -m src.main model-reset
```

> **MAA 좌표 규약**: copilot의 `location`은 공식 문서가 없어 zoot.plus 작업 3,767개 배치로 검증했습니다. `[x, y] = [열, 위에서부터의 행]`(Stonefish의 행 0 = 맵 상단)이며, 이 규약일 때 98.9%가 배치 가능 타일에 놓입니다.

### 시뮬레이터 기믹 감사 · Sim-to-Real 캘리브레이션
```bash
# 단일 스테이지 미구현 기믹·적 특성 2단계(Solid / Soft) 조회 (강습 모드는 --cm)
python -m src.sim.gimmick_audit 7-18
python -m src.sim.gimmick_audit --all --soft-only

# 실제 클리어 기록 기반 Sim-to-Real 재현율 벤치마크
python -m src.sim.sim_to_real_audit --max-records 500 --dt 0.20
```

### 테스트 및 타입체크
```bash
# 전체 Python 테스트
pytest -q

# 데이터 정합성 테스트만 빠르게 실행
pytest tests/test_data_integrity.py -v

# 프론트엔드 TypeScript 타입체크
cd frontend && npx tsc --noEmit
```

---

## 기여 및 연락처

이 프로젝트에 기여하고 싶거나 문제점을 발견하시면 편하게 알려주세요.

- Discord: `redlios`
- Email: redlios09@gmail.com
- 소통 서버: https://discord.gg/WjNDgHw3ub
