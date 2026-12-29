- 모델 개선: 최근 대량의 데이터가 확보되었으므로 이제 남은 것은 테스트와 벤치마킹이 될 것 같음
- 맵 뷰어에 내장된 시뮬레이터 개선

---

# 시뮬레이터 기믹 구현 TODO 체크리스트

> 기준 벤치마크: `records/zoot_full_actions.jsonl` (`n = 15,742`, 1,827개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)
> - **현재 (`g5`)**: Overall Clear **61.92%** (9,748) · 3★ **50.17%** (7,898) · Clean Static Core **72.2%** (Normal **75.0%** / CM **60.3%**)
> - **RL 목표선**: Overall Clear **75~78%** · Clean Static Core **82~85%** + Negative/Precision 테스트 구축

---

## 완료된 기믹 (`g1` ~ `g5`)

- [x] Ch.15 및 비전투 `notCountInTotal + lp=0` 오브젝트(`enemy_10072_mpprhd`, `enemy_10082_mpweak`, `enemy_1420_lrmm`, `enemy_1421_lrchld`, `enemy_1334_ristar`) 및 우호 NPC(`enemy_30xx`, `enemy_1313_wdfmr*`) 타겟팅/저지/종료 제외 (`is_untargetable`)
- [x] 오염·이벤트 타일(`tile_toxic*`, `tile_creep*`, `tile_deepsea`, `tile_ice*`, `tile_pollution*`, `tile_ftplant*`) 상시 고정 DoT 오판 제거 및 `tile_infection` ATK/ASPD 버프 반영
- [x] 221종 비폭발 적 `2.2× ATK` 사망 오폭발 버그 제거 및 장진주 `신싱` 무기 소모형 분열(`death_spawn_consume_on_attack`)
- [x] Ch.09 석주(`trap_043_dupilr`) 미파괴 시 경로 차단 및 붕괴 후 원본 경로 기반 동적 재탐색
- [x] 론 트레일(`act25side`) 초기 중력(`trap_121_gractrl`), 행성 파편(`enemy_1334_ristar`) 트랙 끝 장애물, 중력 센서(`tile_grvtybtn`), 순/역중력 ±50% 이속 보정
- [x] 스툴티페라(`act17side`) 명흔 위 저지 불가(`unblockable_on_creep`), 명흔 위 은신(`stealth_on_creep`), 상태이상 시 회피 무효, 성도의 손(`trap_060_bouncy`) 명흔 제거+직선 대미지/기절
- [x] 도솔레스(`act12side`) 만조(`trap_042_tidectrl`), 심해 침식(`drown_dps`), 비저지 물리 회피, 방수 코팅(`trap_046_oxygen`) 공속 패널티 제거
- [x] 이상도시(`act20side`) 기간제/체력 조건부 물리 회피, 비저지 피감(`"저지당하고 있지 않을 때"`), 자율차 출발점(`trap_080_garage`) + 회전판(`trap_081_turngear`) 기본 주행
- [x] 다크나이츠(`act9d0`) 휴면 살카즈(`dormant_duration_sec`) 및 보초 경보 AI(`is_sentinel`)
- [x] 카르네발레(`act38side`) 광란의 시간(`t >= 20s`) 은신/피감 무효화 및 불꽃 발사기(`trap_186_cnvfwks`) 주변 8칸 `+50% ATK` 오라
- [x] 르네상스/호르투스(`act26side`) 파손 목교(`tile_woodrd`, `dynamic <= 0`) 경로 차단 및 다리 수리(`trap_119_rdrepair`)
- [x] 사막/해적(`act39side`) 유사(`tile_quicksand`) 이속 저하 및 비보스 침몰 즉사, 진흙(`tile_mire`) 감속
- [x] 레인보우 식스(`act32side`) 바리케이드(`trap_141_sheltr`) 경로 차단, EDD(`trap_145_edd`), 마테오 대위 연막탄 영구 은신 오판 제거
- [x] 아델/극장(`act43side`) 카메라 존(`trap_247_crfilm`) 3칸 폭 투사 및 피감 해제/속박·취약
- [x] 라테라노(`act42side`) NPC 포탑(`trap_236_hlnpcs`) 주기 공격
- [x] 조건부 적 플래그 오파싱 수정 (`enemy_10141_xdpeng` 파울비스트, `enemy_10115_ymghol` 토둔 닌자, `enemy_1390_dhsbr` 훼이/추훼이, 방향성 실드 피감 상한)
- [x] 쉐라그(`act46side`) 눈사태 유발 장치(`trap_267..269_xdmac*`) 3칸 폭 물리 대미지/기절

---

## P0 — 고영향 미구현/부분구현 이벤트·챕터 기믹 (실패 건수 상위)

- [ ] **벡터 브레이크스루 (`act1break` 215 fails · `act2break` 163 fails, 총 378 fails)**
  - [ ] `env_035_act1break_boss[hud]` 및 벡터 전용 거점/분대 버프 룬(`env_gbuff_new`, `cbuff_*`) 분석 및 반영
  - [ ] 주요 누수 적(`강력한 필드무스`, `머드락의 거대 석상`, `나이트 영지 칩거자`, `궤핵의 집양자`) 원인 분석 및 보완
- [ ] **쉐라그 눈사태 (`act46side`, `env_037_act46side`, 186 fails / 28.5%)**
  - [ ] 성녀상(`trap_265_xdice1`) 금지구역 진입/배치에 따른 눈사태 경보 게이지 및 자동 눈사태 발동(`enemy_avalanche_damage`, `char_avalanche_damage_fail/success`, `char_sp`)
  - [ ] 고지대 충돌 추가 대미지(`눈의 아이`, `눈의 악동`, `협곡 눈정령`) 및 `trap_264_xdplat` 플랫폼 상호작용
  - [ ] `큰 뿔의 루울` 각력 대결(차지 넉백/기절) 및 `동굴 눈정령` 고지대 착륙 메커니즘
- [ ] **제14장 활성 오리지늄 폭풍 (`main_14`, `trap_162_lrctrl`, 162 fails / 37.0%)**
  - [ ] `영혼의 소용돌이`(`enemy_1428_lrsoul`, 63+ leaks) 스폰/이동/은신(`tough_14-*`) 및 오염 구역 상호작용 규명
  - [ ] 활성 오리지늄 폭풍(`enemy_1420_lrmm`) 이동 경로상 일시적 오염(`tile_toxic*` 활성화: 트루 DoT + SP 회복 저하) 및 비콘(`enemy_1421_lrchld`) 정화 반경
- [ ] **화산/온천 증기 (`act27side`, `env_007_act27side`, 154 fails / 56.2%)**
  - [ ] 분홍 증기(아군 지속 대미지·원소손상, 적 강화) / 하얀 증기(아군 보호·피감) 타일 상태 관리
  - [ ] 경관 분수(`trap_122_stmpq`) 주변 증기 면역 + 하얀 증기 생성, 탄산수 병(`trap_123_stmbot`) 격파 시 하얀 증기 생성
  - [ ] 양 조합('젠가')·`온천 '방랑자'` 은신/증기 및 `돌리` 보스 메커니즘 보완
- [ ] **론 트레일 심화 (`act25side`, `trap_121_gractrl`, 145 fails / 52.3%)**
  - [ ] 행성 파편(`enemy_1334_ristar`) 슬라이딩 중 경로상 적 충돌 대미지/기절 및 주변 4칸 아군에 의한 파편 추진
  - [ ] `고급 군용 사냥개` 등 초반 러시 누수 원인(중력 전환 타이밍·파편 초기 위치) 정교화
- [ ] **카르네발레 심화 (`act38side`, `env_020_act38side`, 144 fails / 39.7%)**
  - [ ] 도화선(`tile_cnvfuse`, `tile_cnvfuse_fbd`) 실제 연소 시간 기반 광란의 시간 트리거(고정 `20s` 대체) 및 `trap_186_cnvfwks` 주기적 범위 마법 대미지
  - [ ] `퍼레이드 간식 카트`(`enemy_10037_cnvpcar*`) 및 `'카르네발레 주인공'` 보스 기믹 정교화
- [ ] **스툴티페라 나비스 심화 (`act17side`, `trap_061_creep`, 135 fails / 54.2%)**
  - [ ] 명흔(`trap_061_creep`) 동적 확산/생성 및 소형 핸디(Little Handy) 모듈 효과 반영
  - [ ] `부영양의 포식자`/`폭주자` 명흔 위 회피·신경손상 정교화
- [ ] **아츠/토둔 이벤트 (`act44side`, `env_act44side_level_ctrl`, `trap_252_pckstp`, `tile_bnspck_road`, 120 fails / 46.7%)**
  - [ ] `trap_252_pckstp`('천명 내습') 및 `tile_bnspck_road` 지형/낙하 기믹 구현
- [ ] **라테라노/수면 이벤트 (`act42side`, `env_act42side_level_ctrl`, 113 fails / 60.6%)**
  - [ ] `tile_sleep_road` / `tile_sleep_wall` 수면/각성 지형 및 `defense_buff_add_if_cancelable_buff[enemy]`(113 fails) 반영
- [ ] **제16장 광부 유격대 (`main_16`, `env_v066_mainline16_ctrl`, `mainline16_enemy_target_free`, 106 fails / 49.0%)**
  - [ ] 은폐 갱도(`trap_270_spawnp`)에서 주기적 `광부 유격대` 소환 및 적(`군단 잠입병`/`유령병`, `포트브레이커`) 교전/저지 구현
  - [ ] 오염 시설(`trap_271_fowstn`) 오염 범위 효과
- [ ] **제15장 PRTS 시스템 (`main_15`, `env_v060_mainline15_prtsCtrl`, `tile_mpprts_enemy_born`, 104 fails / 54.8%)**
  - [ ] PRTS 호출/약화 패널(`enemy_10072_mpprhd`, `enemy_10082_mpweak`) 및 `tile_mpprts_enemy_born` 동적 스폰 기믹
- [ ] **제12장 시야·밀정·코스트 상한 (`main_12`, `env_005_mainline12_sightSystem`, `cbuff_max_cost`, 99 fails / 61.0%)**
  - [ ] 노포트 평민/밀정 식별(저지 시 신원 확인 → 평민 통과 시 코스트 상한 증가, 밀정 적대 전환) 및 `cbuff_max_cost` 동적 상한

---

## P1 — 중영향 이벤트 시스템, 특수 지형 & 장치

### 이벤트 시스템 (`env_system_new` / `env_gbuff_new`)
- [ ] `act31side` (`env_010_act31side_pollute`, `trap_139_dhtl` 조류 밸브, 94 fails / 64.1%): 논밭 병해 오염 확산·정화 및 천장-갑(`enemy_1398_dhdcr`) 각성
- [ ] `act43side` (`env_031_act43side`, 86 fails / 48.5%): 카메라 존(`trap_247_crfilm`) 회전/다중 활성화 및 `'트라고디아'` 보스 페이즈 보완
- [ ] `act41side` (`env_026_act41side`, 96 fails / 51.8%): 이벤트 전용 환경 기믹 분석 및 구현
- [ ] `act49side` (`env_037_act49side_print_manager`, `tile_character`, `trap_287..295_zi*`, 91 fails / 51.3%): 활자/인쇄 타일 조합 버프
- [ ] `act29side` (`env_008_act29side_audio_type_switcher`, 81 fails): 음율/화음 모드 전환 기믹
- [ ] `act33side` (`env_012_act33side`, 74 fails): 바벨(BB) 연결/체인 기믹
- [ ] `act48side` (`env_040_act48side`, 73 fails): 이벤트 전용 환경 기믹
- [ ] `act35side` (`env_017_act35side`, 71 fails): 이벤트 전용 환경 기믹
- [ ] `act14side` (브레이크 디 아이스, 97 fails / 43.9%): 눈보라(`trap_050_blizzard`)·냉기 축적·빙결 타일 보완
- [ ] `act23side` (97 fails / 55.9%): 이벤트 전용 기믹 분석 및 구현
- [ ] `act47side` (`env_038_act47side`, 43 fails) / `act51side` (`env_044_act51side`, 40 fails) / `act50side` (`env_039_act50side`, 36 fails) / `act45side` (`env_034_act45side_light`, 32 fails) / `main_17` (`env_v073_mainline17_ctrl`, 21 fails)

### 특수 타일 & 장치
- [ ] `tile_passable_wall` (102 fails) & `tile_stairs` (102 fails): 통행 가능 고지대·계단 이동 규칙
- [ ] `tile_yinyang_wall` (89 fails) & `tile_yinyang_road` (88 fails): 회명 음양 타일 색상 전환 및 상극 대미지/회복 심화
- [ ] `tile_merope` (74 fails) & `tile_rarope` (73 fails): 밧줄/현수교 특수 배치·이동 규칙
- [ ] `trap_048_neonlamp` (111 fails): 네온 램프 주변 4칸 시야(니어 라이트 어둠/시야 시스템)
- [ ] `trap_103_ymdgct` (102 fails): 지형 증감 대미지 컨트롤러
- [ ] `trap_097_hstone` (96 fails): 특수 석비/스톤 장치
- [ ] `trap_020_roadblock` (93 fails): 특수 도로 장애물 (`trap_001_crate`와 구분 확인)
- [ ] `trap_080_garage` / `trap_081_turngear` (`act20side` 111 fails): 자율차 연속 주행·업그레이드 파츠·충돌 판정 정교화 (g5에서 `-1` 회귀 원인 포함 점검)
- [ ] `trap_046_oxygen` (`act12side` 100 fails): 심해 만조 시 방수 코팅 위 침식 대미지 완전 차단 및 적 익사 연계 점검

### 미구현 룬 (Runes)
- [ ] `enemy_talent_blackb_add` (209 fails) & `enemy_talent_blackb_mul` (242 fails, 현재 `boom`만 반영) 일반화
- [ ] `enemy_skill_blackb_mul` (131 fails) 일반화
- [ ] `enemy_dynamic_ability_new` (132 fails) 주요 동적 어빌리티 매핑
- [ ] `env_gbuff_new` (282 fails) & `env_gbuff_new_with_verify` (95 fails) 공통 버프 파서

---

## P2 — Clean Static Core & 오퍼레이터/보스 정밀화 (목표: 72.2% → 82~85%)

### 상위 실패 Clean 스테이지 / 보스
- [ ] `CV-EX-6` (`act28side_ex06`, 15/18 fails): `복사에너지 원석충 α` 자폭/방사능 기믹
- [ ] `WD-EX-3` (`act18d0_ex03`, 13/14 fails): 초반 사냥개 러시 및 황제의 칼날 국토(연기)
- [ ] `7-18` (`main_07-16`, 12/14 fails): `패트리어트` 1/2페이즈 스펙·지뢰 타이밍·투창 타겟팅
- [ ] `6-5` / `6-11` (`main_06`, 132 fails): `폭주한 숙주 투척병`, `프로스트팽`, `눈의 악마 소대` 냉기/빙결 밸런스
- [ ] `IW-EX-5` (`act15side_ex05`, 12/18 fails, avg kill 90.4%): `탕황` 일시 은신 및 `철제 등잔` 타수 처리
- [ ] `DM-EX-5` (`act9d0_ex05`, 11/13 fails): 보초/휴면 경보 타이밍 정교화
- [ ] `9-14` (`main_09-12`, 11/14 fails): 석주 붕괴 방향/타이밍 및 굴절 적 처리
- [ ] `MN-EX-8` (`act13d5_ex08`, 11/16 fails) & `TW-S-1` (`act11d0_s01`, 10/10 fails, `머드락의 거대 석상`)

### 저재현 핵심 오퍼레이터 (`Clean Static Core`, `n >= 15`)
- [ ] `char_322_lmlee#S3` (리 S3, 27.3%): 넉백/도발/상태이상 반사 및 코스트 소모 로직
- [ ] `char_1013_chen2#S3` (수첸 S3, 44.8%): 탄약·연타·방깎·둔화 장판 정밀화
- [ ] `char_4064_mlynar#S3` (무에나 S3, 46.5%): 해방자 충전·트루 추가딜·도발/반사
- [ ] `char_002_amiya#S2` (아미야 S2, 47.4%) / `char_172_svrash#S3` (실버애쉬 S3, 50.5%)
- [ ] `char_350_surtr#S3` (수르트 S3, 52.5%): HP 감소 곡선·불사 8초·마저 무시
- [ ] `char_134_ifrit#S2` (이프리트 S2, 54.6%) / `char_437_mizuki#S1` (미즈키 S1, 54.2%) / `char_4065_judge#S3` (페넌스 S3, 55.0%) / `char_1012_skadi2#S2` (스카디2 S2, 59.5%)

---

## P3 — 강화학습(RL) 환경 완성 조건

- [ ] **Negative / Precision 테스트 스위트 구축** (Reward Hacking 방지: 불법 배치, 대공 누락, 힐러 없는 원소/지속딜, 저지 불가 누수 등 의도적 실패 케이스 95%+ 실패 판정 검증)
- [ ] **RL 학습용 고신뢰 스테이지 커리큘럼 필터 정의** (Clean Static Core + 구현 완료 이벤트 풀)
- [ ] **Domain Randomization 옵션 추가** (적 HP/ATK ±5~10%, 스폰/스킬 타이밍 ±0.4s 노이즈)
- [ ] *(선택, 80%+ 달성 후)* 고정밀 틱(`dt = 0.05~0.10s`) 및 느린 투사체 비행/오퍼레이터별 선딜 정밀화 검토
