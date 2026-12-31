# 시뮬레이터 기믹 구현 완료 기록 (g1 ~ g20)

> 미완료 작업 및 최신 벤치마크는 [todo.md](../todo.md) 참고.

---

## 벤치마크 이력 (g5 ~ g20)

- **최신 전체 기준 (`g20`, `records/zoot_full_actions.jsonl`, `n = 15,856`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: **`missing_char` 422 → 0 (100% 해소)** · Overall Clear **68.88%** (`10,921/15,856`, `g19` 10,887 → **+34 clears / +79 evaluated**) · 3★ **57.20%** (`9,069`, **+17**) · AvgKill **80.19%** · **전 카테고리 미지원 0 유지 (`Tiles 0 · Runes 0 · Devices 0 · Enemies 0`)** · Clean Static Core **n = 13,904** (**72.90%**, `10,136/13,904`, `g19` 10,111 → **+25 clears / +60 evaluated**, Normal **75.26%** / CM **61.96%**, 3★ **60.95%**) · **CN-only 422건 단독**: **47.6% → 64.5%** (**+16.9pp**, Clean Static **67.3%**, CM **11.5% → 55.8%**) · `skill_audit` **오류 0 · 경고 0 · 정보 3** (441 오퍼 / 991 로드아웃) · 7개 스위트 **112/112** 통과
- **이전 전체 기준 (`g19`, `records/zoot_full_actions.jsonl`, `n = 15,777`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **69.01%** (`10,887/15,777`, `g18` 68.79% → **+0.22pp / +34 clears**, `g13` 68.34% → **+0.67pp / +106 clears**) · 3★ **57.37%** (`g18` **+0.10pp**) · AvgKill **80.25%** (**+0.10pp**) · **전 카테고리 미지원 0 유지 (`Tiles 0 · Runes 0 · Devices 0 · Enemies 0`)** · Clean Static Core **n = 13,844** (**73.04%**, `10,111/13,844`, `g18` **+0.19pp / +26 clears**, Normal **75.34%** / CM **62.37%**, 3★ **61.13%**) · 프리픽스 회귀 **0건** (`act1break` +3, `act17side` +2, `act27side` +2, `main` +2, `tough` +2, `act33side` +1, `act46side` +1, `hard` +1) · `skill_audit` **오류 0 · 경고 0 · 정보 ≤ 5**
- **이전 전체 기준 (`g18`, `records/zoot_full_actions.jsonl`, `n = 15,777`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **68.79%** (`10,853/15,777`, `g17` 68.83% → `-0.04pp / -6 clears`, `g13` 68.34% → **+0.45pp / +72 clears**) · 3★ **57.27%** · AvgKill **80.15%** · **★ 전 카테고리 미지원 0 달성 (`Tiles 0 · Runes 0 · Devices 0 · Enemies 0`)** · Unsupported gimmick fails **194 → 0 (-100.0%)** · Clean Non-Camp **n = 15,777** (**100.0%**) · Gimmick Non-Camp **n = 0** · Clean Static Core **n = 13,844** (**72.85%**, `g17` **+0.02pp**, Normal **75.12%** / CM **62.33%** **+0.88pp**, 3★ **61.06%**, **+469 신규 편입**)
- **이전 전체 기준 (`g17`, `records/zoot_full_actions.jsonl`, `n = 15,777`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **68.83%** (`10,859/15,777`, `g16` 68.84% → `-0.01pp / -2 clears`, `g13` 68.34% → **+0.49pp / +78 clears**) · 3★ **57.30%** (`g16` **+0.10pp**) · AvgKill **80.18%** (**+0.02pp**) · **미지원 타일 0 · 룬 0 · 장치 0 달성** · Unsupported gimmick fails **770 → 194 (-576건, -74.8%)** · Clean Non-Camp **n = 15,162** (**96.1%**, **68.85%**, **+1,848 신규 편입**) · Gimmick Non-Camp **n = 615** (**68.29%**) · Clean Static Core **n = 13,375** (**72.83%**, `g16` **+0.08pp**, Normal **75.28%** / CM **61.45%**, 3★ **61.14%**, **+1,553 신규 편입**) · `act46side` **152 → 160 (+8)** · `act21side` **302 → 307 (+5)** · `timeout` **48 → 47 (-1)**
- **이전 전체 기준 (`g16`, `records/zoot_full_actions.jsonl`, `n = 15,777`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **68.84%** (`10,861/15,777`, `g15` 68.76% → **+0.08pp / +12 clears**, `g13` 68.34% → **+0.50pp / +80 clears**) · 3★ **57.20%** (`g15` +0.12pp) · AvgKill **80.16%** (**+0.05pp**) · Unsupported gimmick fails **1,181 → 770 (-411건, -34.8%)** · Clean Non-Camp **n = 13,314** (**68.98%**, **+1,221 신규 편입**) · Gimmick Non-Camp **n = 2,463** (**68.09%**) · Clean Static Core **n = 11,822** (**72.75%**, Normal **75.19%** / CM **61.65%**, 3★ **61.33%**, **+1,088 신규 편입**) · `act1break` **93 → 97 (+4)** · `main_11` **50 → 56 (+6)** · `tough_11` **102 → 107 (+5)** · `hard_12` **13 → 15 (+2)** · 미지원 룬 잔여 **3종**
- **이전 전체 기준 (`g15`, `records/zoot_full_actions.jsonl`, `n = 15,777`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **68.76%** (`10,849/15,777`, `g14` 68.64% → **+0.12pp / +20 clears**, `g13` 68.34% → **+0.42pp / +68 clears**) · 3★ **57.08%** (`g14` +0.26pp) · AvgKill **80.11%** (**+0.14pp**) · Unsupported gimmick fails **1,642 → 1,181 (-461건, -28.1%)** · Clean Non-Camp **n = 12,093** (**69.10%**, **+1,243 신규 편입**) · Gimmick Non-Camp **n = 3,684** (**67.67%**) · Clean Static Core **n = 10,734** (**72.86%**, Normal **75.32%** / CM **61.65%**, **+1,053 신규 편입**) · `act31side` **173 → 182 (+3.4pp / +9)** · `main` **1,516 → 1,529 (+0.6pp / +13)** · `sub` **341 → 349 (+1.7pp / +8)** · `9-12` (`main_09-10`) 샘플 0/14 → **4/4 (3★/CM 1★)**
- **이전 전체 기준 (`g14`, `records/zoot_full_actions.jsonl`, `n = 15,777`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **68.64%** (`10,829/15,777`, `g13` 68.34% → **+0.30pp / +48 clears**, `eb5ff3d` 68.52% → **+0.12pp / +20 clears**) · 3★ **56.82%** (`g13` +0.48pp) · AvgKill **79.97%** (**+0.32pp**) · Unsupported gimmick fails **1,698 → 1,642 (-56건)** · Timeouts **38 → 33 (-5건)** (Clean Static Core **13 → 11**) · Clean Non-Camp **n = 10,850** (**69.69%**, **+387 신규 편입**) · Gimmick Non-Camp **n = 4,927** (**66.33%**) · Clean Static Core **n = 9,681** (**73.07%**, `7,074/9,681`, Normal **75.46%** / CM **61.56%** **+1.60pp**, **+340 신규 편입**) · `act33side` **+1.8pp (+5)** · `act25side` **+1.6pp (+5)** · `act27side` **+0.9pp (+3)** · `tough` **+0.5pp (+4)** · `hard` **+0.4pp (+2)** (`act31side` **-2.7pp / -7** → `g15`에서 완전 복구)

- **이전 전체 기준 (`g13`, `records/zoot_full_actions.jsonl`, `n = 15,775`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **68.34%** (10,781/15,775, `g12` 68.30% → **+0.04pp / +7 clears**) · 3★ **56.34%** (8,887, **+0.14pp / +22**) · AvgKill **79.65%** (**+0.05pp**) · Unsupported gimmick fails **2,300 → 1,698 (-602건, -26.2%)** · Timeouts **38** · Clean Non-Camp **n = 10,463** (**+1,796 신규 편입**, **68.67%**, 3★ **57.14%**) · Gimmick Non-Camp **n = 5,312** (**67.70%**, `g12` 67.29% → **+0.41pp**) · Clean Static Core **n = 9,341** (**+1,601 신규 편입**, **72.08%**, 6,733/9,341, Normal **74.65%** / CM **59.96%** **+1.52pp**, 3★ **60.44%**) · `act27side` **208 → 211 (+3)** · `act42side` **193 → 197 (+4)**
- **이전 전체 기준 (`g12`, `records/zoot_full_actions.jsonl`, `n = 15,775`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **68.30%** (10,774/15,775, `g11` 67.95% → **+0.35pp**) · 3★ **56.20%** (8,865) · AvgKill **79.60%** · Timeouts **47 → 38 (-9건)** (`act38side_10` 4→0, `act35side_09` 3→0, `act35side_s04` 2→1, `act32side_ex08` 7→4) · Clean Non-Camp **n = 8,667** (+1,193 신규 편입, **69.12%**, 3★ **57.07%**) · Gimmick Non-Camp **n = 7,108** (**67.29%**, `g11` 65.6% → **+1.69pp**) · Clean Static Core **n = 7,740** (+1,054 신규 편입, **72.47%**, 5,609/7,740, Normal **75.19%** / CM **58.44%**, 3★ **60.26%**)
- **이전 전체 기준 (`g11`, `records/zoot_full_actions.jsonl`, `n = 16,014`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **67.95%** (10,881/16,014, `g10` 66.83% → **+1.12pp / +179 clears**, `F→T +192 / T→F -13`, 14.8:1) · 3★ **56.16%** (8,993, **+1.29pp / +207**) · AvgKill **79.41%** (**+1.05pp**) · Timeouts **48 → 47** (`act43side` 10 → 3) · Clean Non-Camp **n = 7,474** (**70.7%**) · Gimmick Non-Camp **n = 8,540** (**65.6%**) · Clean Static Core **n = 6,686** (**73.87%**, 4,939/6,686, Normal **77.0%** / CM **59.8%**, +205 신규 편입; 동일 `g10`-clean `n = 6,481` 기준 **73.38% → 73.66%, +0.28pp / +18**)
- **이전 전체 기준 (`g10`, `records/zoot_full_actions.jsonl`, `n = 16,014`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **66.83%** (10,702/16,014, `g9` 65.42% → **+1.41pp / +226 clears**, `F→T +252 / T→F -26`, 9.7:1) · 3★ **54.86%** (8,786, **+1.17pp / +188**) · AvgKill **78.4%** · Timeouts **65 → 48 (-17, `act14side` 17건 전량 해소)** · Clean Non-Camp **n = 7,262** (**70.2%**) · Gimmick Non-Camp **n = 8,752** (**64.1%**) · Clean Static Core **n = 6,481** (**73.38%**, 4,756/6,481, Normal **76.5%** / CM **59.5%**; 동일 `g9`-clean `n = 6,375` 기준 **71.89% → 73.55%, +1.66pp**)
- **이전 전체 기준 (`g9`, `records/zoot_full_actions.jsonl`, `n = 16,014`, 1,855개 스테이지, 1,753개 로컬 캐시, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **65.42%** (10,476/16,014) · 3★ **53.69%** (8,598) · AvgKill **77.36%** · Clean Non-Camp **n = 7,154** (**68.76%**) · Clean Static Core **n = 6,375** (**71.89%**, 4,583/6,375, Normal **75.13%** / CM **57.95%**) — `g8` 대비 Clean Static Core **+1,176건 편입**(신규 해제: `act17side`/`act12side`/`act13side`/`act18side`/`act16d5`/`main_15`), `g8` 동일 로컬 캐시(`zoot_plus.jsonl`, `n = 5,259`) 비교 **60.77% → 61.08% (+0.30% / +16 clears, `F→T +34 / T→F -18`)** · Orig Clean Core(`n = 2,442`) **65.72% → 66.13% (+10 clears)**
- **이전 전체 기준 (`g8`, `records/zoot_full_actions.jsonl`, `n = 15,775`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **65.69%** (10,362/15,775, `g7` 62.47% → **+3.22% / +508 clears**, `F→T +522 / T→F -14`) · 3★ **54.00%** (8,518, **+3.72% / +587**) · Clean Static Core(`n = 5,199`) **72.98%** (3,794/5,199, `g7` 69.69% → **+3.29% / +171**, Normal **76.2%** / CM **59.4%**) · Orig Clean Core(`n = 2,464` vs `g6`) **73.86%** (`g6` 72.81% / `g7` 70.58% → **+3.29% / +81**, `F→T +82 / T→F -1`)
- **이전 (`g7`)**: Overall Clear **62.47%** (9,854/15,775, `g5` 61.92% → **+0.55% / +106 clears**) · 3★ **50.28%** (7,931) · Orig Clean Core(`n = 1,093` exact match) **70.45%** (`+0.00%`, 회귀 0) · `p0_g6_v2` 공통(`n = 3,420`) **58.92% → 60.09%** (**+1.17% / +40 clears**)
- **이전 (`g6`)**: P0 타깃 그룹(`n = 3,321`) **51.2%** (1,700/3,321, `g5` 47.9% → **+3.3% / +110 clears**) · Orig Clean Core(`n = 1,130`) **70.97%** (`+0.09%`, 회귀 0) · New Clean Pool(`n = 1,836`) **65.90%**
- **이전 (`g5`)**: Overall Clear **61.92%** (9,748) · 3★ **50.17%** (7,898) · Clean Static Core **72.2%** (Normal **75.0%** / CM **60.3%**)

---

## 단계별 완료 기믹 (g1 ~ g13)

### g1 ~ g5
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

### g6
- [x] 비전투 환경 오브젝트(`enemy_10092_hlslp*` 드림 타일, `enemy_10111_ymgpck*` '어떤 운명', `durcar`, `ltrock`, `duchns`, `dufrbl_2`, `msfsui`, `ymillu`) `is_untargetable` / `block_cost=0` 처리
- [x] 쉐라그(`act46side`, `env_037_act46side`, **28.5% → 41.5%, +13.1%**) 성녀상(`trap_265_xdice1`) 경보 게이지·자동 눈사태·`xdplat` 보호·`xdmush` 차폐, `xdbird*` 고지대 착륙/대기, `xdsnow`/`xdturt` 고지대 충돌, `xdelk` 각력 대결 차지 기절
- [x] 제14장(`main_14` **50.0% → 61.1%, +11.1%** · `tough_14` **36.5% → 45.3%, +8.8%**) `영혼의 소용돌이`(`enemy_1428_lrsoul`) 흡수(`lrwzrd`/`lrmzrd`/`lrtsia`/`trap_159_lrcore`) 및 활성 오리지늄 폭풍(`enemy_1420_lrmm`) 오라·오염·비콘(`enemy_1421_lrchld`) 정화
- [x] 화산/온천 증기(`act27side`, `env_007_act27side`, **56.2% → 55.7%, -0.6%**) 경관 분수(`trap_122_stmpq`)·탄산수 병(`trap_123_stmbot`) 하얀 증기 보호(피감/분홍 증기 면역), `ddlamb`/`tplamb`/`rllamb` 분홍 증기 생성 1회 폭발+원소손상, `rllamb` 첫 공격 폭발
- [x] 론 트레일(`act25side`, **52.3% → 52.6%, +0.3%**) 행성 파편(`enemy_1334_ristar`) 중력 전환/인접 아군 추진 슬라이딩 충돌 대미지·기절
- [x] 카르네발레(`act38side`, `env_020_act38side`, **39.7% → 44.8%, +5.0%**) 도화선(`tile_cnvfuse*`) `line_inedex` 기반 광란의 시간 트리거, `trap_186_cnvfwks` 주기 마법+소각 손상, `퍼레이드 간식 카트`(`enemy_10037_cnvpcar*`) 저지 시 자폭
- [x] 아츠/토둔(`act44side`, `env_act44side_level_ctrl`, **46.7% → 61.3%, +14.7%**) 토둔 닌자/종사(`enemy_10115_ymghol*`) 구덩이 위장/은신 해제, `ymgds` 강제이동 기절, `ymgsld` 실드 파괴/방깎, `trap_252_pckstp` 및 은총 시스템
- [x] 라테라노/수면(`act42side`, `env_act42side_level_ctrl`, **60.6% → 63.1%, +2.4%**) `tile_sleep_road`/`tile_sleep_wall`, `trap_235_hlnpcm` 각성(+5 DP/+1 배치상한), `trap_237_hlnpcb` 주기 힐, `defense_buff_add_if_cancelable_buff[enemy]`
- [x] 제16장(`main_16`, **56.8% → 60.4%, +3.6%**) 은폐 갱도(`trap_270_spawnp`) 광부 유격대 소환·교전/저지(`enemy_10120_uaghst*`, `enemy_10123_uareap*`), 오염 시설(`trap_271_fowstn`)
- [x] 공통 룬/버프 일반화 (`env_system_new`, `env_gbuff_new`/`env_gbuff_new_with_verify`, `enemy_talent_blackb_add`/`mul`, `enemy_skill_blackb_mul`, `cbuff_max_cost` 동적 상한, `trap_272_nomstn`, `trap_020_roadblock`, `trap_097_hstone`)
- [x] 제12장(`main_12` **72.7% → 68.2%**, `tough_12` **62.4% → 61.2%**) `enemy_1313_wdfmr` 스폰 차단 해제(`isUnharmfulAndAlwaysCountAsKilled` 예외)·아군 확인 기반 `cbuff_max_cost` 동적 확장·`trap_111_wdfarm` `+5 max_dp`·밀정(`enemy_1314_wdnjd*`) 첫 타격 `2.0× ATK` (단, `12-15` `어긋난 살카즈 첩보관` 4건 후속 확인 필요)

### g7
- [x] 스툴티페라(`act17side`, **54.1% → 63.7%, 공통 +10.3% / +21**) `tile_creep` `mode=0/1` 구분·주기적 동적 확산·합성 맵 폴백·`spreads_creep_on_death`·성도의 손(`trap_060_bouncy`) 제거 연동
- [x] 쉐라그 눈사태(`act46side`, **41.5% → 55.0%, 공통 +13.4% / +16**) 트루 대미지 전환·적 밀치기·아군 고지대/플랫폼/후방 빈 칸(`c_ok` vs `c_fail`+기절)·`trap_268_xdmac2` 잠금·`trap_269_xdmac3` 차폐 분리·`bad_duration` 쿨다운
- [x] 라테라노(`act42side`, **63.1% → 65.2%, 공통 +1.6% / +3**) `enemy_10088_hlsnip*` 탄약 제한·제자리 장전(침묵 시 정지)
- [x] 브레이크 디 아이스(`act14side`, **42.2%**) `trap_050_blizzard` 적 냉기/빙결+바람 밀치기·초기 쿨다운 분산·`tile_icetur_*` 확장
- [x] 대황성(`act31side`, **64.1%**) `env_010_act31side_pollute` 청정 논밭 `+50 HP/s` 회복 vs 초기 오염(`init_pollut_value`) 도트·조건부 은신, `trap_139_dhtl` 등록
- [x] 범용 P1 타일/장치 등록 & 구현: `trap_103_ymdgct` 고저차 대미지 보정(`1.3×`/`0.7×`), `tile_yinyang_road`/`wall` 음양 상극(`0.6×`/`1.4×`) 및 동색 저지, `tile_passable_wall`/`tile_stairs`/`tile_merope`/`tile_rarope` 등록
- [x] `trap_111_wdfarm` 다중타깃/광역 스플래시 피격 및 자동스킬 트리거(`max_dp < max_dp_ceil`), 제16장 메딕의 부상 `광부 유격대` 치유 연동 (`MinerUnit.max_hp` 경고 해소; 단, `main_16-09` 1건 회귀)

### g8
- [x] 오퍼레이터 스킬 파싱 수정 (Python↔Rust 패리티): 에이야퍄들라 S2(`fk=3.70`·`1.25` 스플래시·`0.5×` 반감·M3 `-25%` 마저깎, **61.8% → 71.5%, +378**), 전장 전체 사거리(`is_global_skill_range`: 골든글로우 S3 **34.5% → 50.3%**, 라플란드 더 데카덴차 S3 **33.3% → 45.5%**, 르무엔 S2 **14.7% → 23.5%**, 에이야퍄들라 알터 S3 **35.5% → 38.2%**, 앰브리엘 S2), 토가와 사키코 S1(`atk_scale_3` 순차 합산 `4.22×`, **36.2% → 42.9%**), 르무엔 S2(`attack@main_atk_scale=1.8`·회피 무시), 리 S3(`skill_taunt_delta=+1`·비목표 범위 내 밀치기, **28.6% → 37.1%**)
- [x] 적 파싱 및 니어 라이트 시야 등(`trap_048_neonlamp`, `trap_328_newlamp`) 구현: `sleepbuff.sleep_duration`(`enemy_1181_napkgt*` 50s 수면+등불/아군 시야 각성, `act13side` **64.9% → 89.2%, +63**), `revive.unmovable_duration`(`enemy_1303_mhshep*`/`mhwolf` 150s 휴면, `act23side_04` **60.0% → 90.0%**), `bleed.hp_ratio`/`bleed.damage`(`enemy_1164_bmbmot*` 자해 출혈, `act12side_s04` **0.0% → 46.2%**), 기간제/물리 회피 상태이상 해제(`dodge_disabled_by_status`: `enemy_1258_durman*`)
- [x] 론 트레일(`act25side`, **52.6% → 63.8%, +34**) 행성 파편(`enemy_1334_ristar`) 직교 아군 추진 시 중력 방향 연쇄 슬라이딩(`act25side_ex01` **0.0% → 20.0%**) 및 `'교차로'`(`enemy_1331_cbsisy*`) 인접 파편 밀치기(`act25side_ex06` **0.0% → 73.3%, +11**)

### g9
- [x] 스툴티페라 나비스(`act17side`, **64.2% → 68.1%, +3.9% / +11 clears**) `trap_061_creep` 등록, `mode=0` 전체 활성화 오판 버그 수정, `'신탁 도살자'`(`enemy_1529_dsdevr`) `swallow` 처리
- [x] 니어 라이트(`act13side`, **75.2%**) `night_map_default` 글로벌 버프, `trap_049_candle` 카드/조명 등록, `neon_lamp`+`candle_lamp`+아군 전방 2칸 시야 각성 Python↔Rust 패리티, `enemy_1185_nmekgt_2`(`backstab`), `enemy_1524_bldkgt`(`bloodpool`/`summonbldbld`/`reborn`) 구현
- [x] 링거링 에코스(`act18side`, **49.2%**) `character_in_magiccircuit_env` Flux 광선 추적(아군/회전판 굴절·SP 배율), `trap_062_magicstart`/`trap_063_magicturn`/`trap_064_magiccircle`, `tile_magic_circle*`, `enemy_1243_ltswar_2`(`fourdirattack`) 구현
- [x] 도솔레스(`act12side`, **56.0% → 59.8%, +3.8% / +8 clears, 회귀 0**): `trap_040_canoe`/`trap_041_fcanon` 등록, `waterproof_tiles` 심해·만조 피해 차단, `trap_042_tidectrl` 실제 지속시간 파싱, `char_skill_blackb_add` 처리
- [x] 화중인(`act16d5`, **50.9% → 52.8%, +1.8% / +3 clears**): `tile_yinyang_switch` 동적 음양 반전, `trap_026_inverter` 카드 등록, `enemy_1526_sfsui` 스킬 파싱
- [x] 제15장 PRTS(`main_15`): `tile_mpprts_enemy_born`, `trap_227_mpweak` 등록 및 `enemy_10072_mpprhd` 비전투 제외 정리
- [x] 공통 지형/장치/룬: `tile_wooden_wall`, `trap_010_frosts`(3×3 냉기 펄스), `enemy_skill_radius_mul`(십자/직선 과확대 방지 보정 포함), `map_tile_blackb_mul/add/assign`, `enemy_dynamic_ability_new`(`unbalancedimmue`/`unblockable`/`camouflage`) 확장
- [x] 보스/적 기믹: `'황제의 칼날'`(`enemy_1520_empgrd`) 검은 안개(`black_fog_zones`: -50 ASPD, 50% 피감) & `blackringp1/2`, `머드락`(`enemy_1511_mdrock`) `refreshshield`(보호막 주기 갱신·+50 ASPD) & `occupy`, 제14장 `enemy_1431_lrmzrd`(`summonfireball`)
- [x] 핵심 오퍼레이터 정확도 수정 (Python↔Rust 패리티): 수르트 S3 체력 감소 램프 패리티(`20.0% → 52.4%`), 실버애쉬 S3 자가 방깎 오파싱 수정, 미즈키 S1(1재능 마법 추가타 `talent_scale=3.0`·2재능), 무에나 S3(1재능 `1.13×/1.18×`·2재능 트루 반사), 페넌스 S3(보호막 가시 이중 반사 제거·스킬 공격력 반영), 리 S3(2재능 기절/빙결 상쇄·반격)

### g10
- [x] 고저차 계단 경로 탐색 (`tile_passable_wall` ↔ `tile_stairs` Python↔Rust 패리티, `act23side` **53.6% → 71.2%, +39 / -0**, `act23side_01` 7/10 → 9/10)
- [x] 플레이어 배치 트랩/장애물(`trap_001_crate` 등) 좌표 기반 퇴각 및 동적 재탐색 (`native_bridge.py`, `engine.rs`)
- [x] `t=0` `ACTIVATE_PREDEFINED` 즉시 해금 수정 + 도솔레스(`trap_042_tidectrl`) 유한 만조 구간 및 `sea_drown[enemy]`(-40% 이속, -60 ASPD, 40/100 트루 도트) 구현 (`act12side` **58.0% → 80.8%, +51 / +69 -18**, `DH-S-4` 0/14 → 11/14)
- [x] 브레이크 디 아이스(`trap_050_blizzard`) 유한 지속시간(`duration_left`) 만료 처리 및 쿨다운 정상화 (`act14side` **44.0% → 62.9%, +33 / -0**, 타임아웃 **17건 → 0건**, `BI-6` 0/10 → 7/10)
- [x] 오리지늄 얼음 결정(`trap_010_frosts`) 공식 수치 보정 (`init_cd=15s`, `cd=15s`, 냉기 `10s`)
- [x] 오리지뉴턴트 더스트(`act17d0`) 토석 구조물(`trap_032_mound`), 모래 폭풍(`trap_036_storm`), 방호벽 보강(`trap_034_machst`) 등록 및 풍상 차폐 판정 구현 (`act17d0` **33.1% → 86.3%, +74 / -0**, `OD-1` 0/5 → 5/5)
- [x] `night_map_default_new` 지원 + 핵심 오퍼레이터 파싱/기믹 패리티 수정: 리드 알터 S3(사망 마법 폭발 6단 연쇄 + 도트, **40.0% → 46.7%**), 노시스 S3(기본 공격력 분리, +130 ASPD, 빙결 연장 및 종료 시 `6.0×` 파쇄), 총웨 S3(1재능 치명 기대 배율 `1.175×`, 2재능 스킬 처치 +3 SP, **50.0% → 52.2%**)
- [x] 오프라인 패리티 테스트 `test_g10_pathfinding_crates_tide_blizzard_sandstorm_and_ops_parity` 추가 및 통과

### g11
- [x] 사전 배치 스토리 오퍼레이터(`predefines.characterInsts`) 자동 투입 + 우르수스 방패병(`trap_024_npcsld`) 배치 (`main_08-09` **+17/-0**, `a001_03` +5, `tough_14-18` +5 등 `main` +19)
- [x] 동적 웨이브 연동 `ACTIVATE_PREDEFINED` 해금 타이밍(`unlock_wave_idx`, `unlock_rel_sec`) (`act12side` **80.8% → 82.6%, +4/-0**)
- [x] 휴면/수면 및 수명 소모 적 탤런트 보강: `mode.enemy_crrol[lifetime].hp_ratio` (`act43side` **48.2% → 54.8%, +11/-0**, 타임아웃 **10 → 3**), `sleep.interval` (`act30side` **73.7% → 91.4%, +33/-0**, `RS-EX-6` +13, `RS-EX-8` +10), `sleepwalking.unmove_duration`, `sleep2wake.sp_warning/sp` (`act45side` **56.4% → 64.5%, +14**)
- [x] 더블린 잔불/잿불 타수 부활(`Revive[Trigger].prop_max_hp`, `ember_hits`/`ember_duration_sec`) 및 영구 은신 오판 제거 (`act22side` **64.4% → 76.6%, +23/-0**)
- [x] 카르네발레 보스 `'카르네발레 주인공'`(`enemy_1560_cnvlap`) 1페이즈 부동(`p1_immobile`) 구현
- [x] `act48side` 분수대 수조(`trap_279_pirene`, `tile_act48side`, `env_040_act48side`) 아군 치유 연동 및 꽃향기 오라(+2 SP/s, 적 이속 -20%, 적 명중률 -40%) 구현 (`act48side` +1)
- [x] `act29side` 조화 장치(`trap_134_condtr`, `trap_135_portlent`, `trap_136_portlexi`, `env_008_act29side_audio_type_switcher`) 열정(+50 ASPD)/침울(+60% ATK, -10 ASPD) 오디오 페이즈 버프 구현 (`act29side` **70.2% → 73.3%, +8**)
- [x] Rust `SimWorld` 미사용 `tide_*` 경고 정리(경고 0개) 및 오프라인 패리티 테스트 `test_g11_predef_units_wave_unlock_sleep_ember_carnival_fountain_audio_parity` 추가·통과

### g12
- [x] 조건부 적 피해감소(`damage_reduction`) 오적용 수정 및 보스 타임아웃 해소: `enemy_1558_sgactr`(`gems.damage_resistance`는 `enemy_10009_sggem` 생존 시에만 적용, `AS-9` **8/10 → 10/10**, `AS-S-4` **10/14 → 11/14**), `enemy_1292_duskld_2`(`aura.damage_resistance` 부활 후 적용, `FC-EX-8` **4/12 → 5/12**), `enemy_1568_dirctr`(카메라 존 피감 해제), `enemy_1560_cnvlap`(광란의 시간/`t>=45s` P1 이동 해제, `PV-10` **5/10 → 8/10**, 타임아웃 **4 → 0**), `enemy_1551_bolicp` + 폭발성 통(`trap_142_barrel`, `CR-EX-8` 타임아웃 **7 → 4**)
- [x] 명일방주 원본 SPFA 방식 **4방향 역방향 최단거리 + `(우, 하, 좌, 상)` 타이브레이킹** 경로 탐색(`_find_ground_path` / `find_ground_path_rs`) 및 동적 장애물 회수 시 생환 적 재탐색(`reroute_for_crates` `was_detoured` + `force_recompute`) Python↔Rust 패리티 구현 (`WR-EX-6` 일반 모드 **0/10 → 8/10**, 전체 Clean Static Core **+31 clears**)
- [x] 상위 미구현 이벤트 환경 6종 + 장치/타일 구현(Python↔Rust 패리티): `act35side` (`env_017_act35side`, `trap_181_sgray`, `trap_182_sglink`, `enemy_10009_sggem`), `act33side` (`env_012_act33side`, `trap_148_amblls`, `trap_147_spblls`, **73.8%**), `act45side` (`env_034_act45side_light` 회전 스포트라이트 + `act45side_ally/enemy_global_buff` 상시 적 버프 오판 제거, `trap_249_mjcsdw`), `act49side` (`env_037_act49side_print_manager`, `tile_character*`, `trap_285..295_*`), `act41side` (`env_026_act41side`, `trap_218..221_*`), `act43side` (`env_031_act43side`, `trap_248_crprop`) + `act1break` 과일/상자(`trap_172..176_*`)
- [x] 고빈도 적 스킬 파싱 및 실행 구현: `enemy_8014_mcnelp`(`courage`), `enemy_8012_mcnd`(`shield`), `enemy_10123_uareap_2`(`skyprojectile`), `enemy_10116_ymgtop_2`(`switchmodetrigger` 회전 AoE), `enemy_10144_xdelk_2`(`skill`), `enemy_10039_cnvber_2`(`bigattack`) 및 오프라인 패리티 테스트 `test_g12_crate_removal_conditional_dr_events_and_enemy_skills_parity` 추가·통과

### g20
- [x] **KR 우선 + CN 폴백 병합 헬퍼(`load_merged_excel_json`) 추가 및 전 로더 연결**: `src/core/parser.py` (`uniequip_table.json` 1단계 중첩 `setdefault` 병합으로 CN 전용 모듈/서브직군 `dispatcher`·`mechanizedrifleman` 보존, 기존 KR 항목 덮어쓰기 0), `src/core/ranges.py`, `src/sim/battle_sim.py` (`_load_excel_json_cached`), `src/operators/loadout.py` (`_STORY_TABLES_CACHE`), `src/sim/stage.py` (`get_trap_info`), `src/core/unit_icons.py` (`load_skill_icon_id_map`)
- [x] **아티팩트 확장**: `421 → 441` 오퍼레이터 (`+20` CN-only), `944 → 991` 로드아웃 (`+47`), `operator_names.json` `441/441` (누락 0), `skipped.missing_char` **422 → 0 (100% 해소)**
- [x] **중문 스킬/특성 파싱 보강**: `src/sim/battle_sim.py` (`停止攻击`, `部署费用`, `结束后...晕眩` 자가기절, `束缚`/`浮空`/`沉睡`/`恐惧`, `dp_gen` 상한 `22 → 30`), `src/operators/loadout.py` (`sub_id == "bearer"`, `部署费用`/`回复费用`/`法术伤害`/`真实伤害`/`元素损伤`/`治疗友方`/`群体`/`推开`/`召唤` 등) → `char_4218_aigis#S1` `SUSTAINED_PERMASTUN` 해소 및 `char_4237_jcinta#S2` DP 회복(27) 복원
- [x] **CN 핵심 6★ 오퍼 4종 스킬·재능 수정** (Python↔Rust 패리티, `skill_overrides.py` 등록): `유우키 마코토`(`char_4217_makoto` S1/S2/S3 20s 페르소나 상태·T1 `+85% ATK/+35% HP/+0.4s BAT/8s sluggish`·T2 `450%` 트루 AoE·S3 `+60 ASPD`/오르페우스 2저지+힐, **`39.5% → 63.2%`**), `탈룰라`(`char_4247_oxi` T1 기본 마법딜·S2 반격 5스택·S3 전역 화염파동 과부하 2.0s+연소 폭발, **`39.1% → >72.2%`**), `클레멘티아`(`char_4231_clemnt` T2 `-30%` 피감·S2 `+100 ASPD`/250% 5타겟/소용돌이 DoT·S3 탄약 `1→10` 수정), `토카 S2`(`char_4244_tocka` `+50 ASPD` 버프, **`56.2% → 62.5%`**)
- [x] `test_g20_cn_operator_fallback_and_parity` 추가, `skill_audit` **오류 0 · 경고 0 · 정보 3**, 7개 테스트 스위트 **112/112** 통과, CN-only 422건 **47.6% → 64.5% (+16.9pp)**, Overall **10,921/15,856 (+34 clears)**

### g19
- [x] **1★ 로봇 8종 배치 수 미차감 버그 수정** (`uses_deploy_limit=(op.rarity > 1)`) + **배치 즉시 재능 구현** (Python↔Rust 패리티): `Lancet-2`(`on_deploy_global_heal=500`), `THRM-EX`(`400% Phys` + `30%` 취약 8s), `Castle-3`(20s 전역 `+20% ATK/+20% DEF`), `Friston-3`(10s `+20% DEF`), `CONFESS-47`(`+4 DP`)
- [x] 신규 `AllySpec` 필드 4종 및 `TickBuffs.atk_pct` Python↔Rust 패리티 (`skill_range_ally_atk_pct`, `on_deploy_global_heal`, `on_deploy_fragile_pct`, `on_deploy_fragile_dur`)
- [x] **저재현 핵심 스킬 수정**: `데겐블레허 S3`(`skchr_blkkgt_3` 3s/0.3s `245% Phys` 6타겟 + 즉시 끌어당김, `skill_overrides.py` 등록), `위디 S2`(`광역 공격으로 변경` 스플래시+6타겟 + `ability_range_forward_extend` 사거리 전방 확장), `Mon3tr S1/S2`(`heal_scale`/`chain.max_target`/`talent_scale`), `슈 S3`(광역 힐 `0.80`, `+25% ATK` 오라, `0.65` 감속), `르무엔 S2`(`main`/`fin` 평균 `3.025×` 반영)
- [x] **`skill_audit` `ZERO_PARSED_EFFECT` 정리** (`21 → ≤ 5건`, `오류 0 · 경고 0`): `attack@atk`/`attack@def`/`attack@atk_scale`, `s1_atk`/`s1_def`, `peak_performance.atk`, `attack@tomimi_s_2.*`, `attack@atk_to_hp_recovery_ratio`, `damage_scale`, `atk_scale_up`, `prob`, `move_speed`, `attack@sluggish`/`sluggish` 파싱 + `skill_audit.py` 효과 판정 필드 보강
- [x] `test_g19_robots_and_core_operator_skills_parity` 추가, Rust release 빌드 경고 0개, 5개 테스트 스위트 **71/71** 통과

### g18
- [x] 구 `SPECIAL_UNSUPPORTED_ENEMY_SCRIPTS` 4종 정식 처리 (`gimmick_audit.py` 빈 딕셔너리화): `enemy_3001_upeopl`(우르수스 평민, `dead.value` 마킹 및 `lp_reduce=0`), `enemy_1504_cqbw`(W, `c4`), `enemy_1508_faust`(파우스트, `criticalhit`/`summonballis`, `invincible.duration` 마킹), `enemy_10211_murad`(누출원, `hideroundlaser`/`roundlaser`/`levelup`, `checkappear.*` 마킹)
- [x] 잔여 미지원 적 **25개 프리픽스** 전량 스킬 파싱(`stage.py`): `enemy_1547_blord`, `enemy_1512_mcmstr`, `enemy_1527_martyr`, `enemy_1521_dslily`, `enemy_1556_dsbish`, `enemy_10008_trbbox`, `enemy_1580_mnchrn`, `enemy_1581_mnchrs`, `enemy_10171_ssttz`, `enemy_1523_mandra`, `enemy_1553_lrdead`, `enemy_1554_lrtsia`, `enemy_8007_eltrsm`, `enemy_1569_ldevil`, `enemy_10137_pycvol`, `enemy_1573_pyczog`, `enemy_1565_mpprme`, `enemy_10209_mubag`, `enemy_5503_arcslma`, `enemy_18008_lhbbos`, `enemy_1539_reid`, `enemy_4012_mumssi`, `enemy_1579_nstmom`, `enemy_1587_ubbplwq`, `enemy_10210_muwiz`
- [x] 2,404개 스테이지/CM 쌍 전수 감사 **타일 0 · 룬 0 · 장치 0 · 적 0** 달성, `Clean Non-Camp` **15,777 / 15,777 (100.0%)**, `unsupported_gimmick` **0건**
- [x] `test_g18_zero_unsupported_gimmicks_audit` 추가 및 5개 테스트 스위트 **70/70** 통과

### g17
- [x] 잔여 미지원 **타일 4종 → 0종** (`tile_allygoal`, `tile_enemygoal`, `tile_football`, `tile_act27side`)
- [x] 잔여 미지원 **룬 3종 → 0종** (`char_attribute_mulkkk` 실제 배율 연동, `cooperate_enemy_side_shared`, `env_v074_football_cup_mgr`)
- [x] 잔여 미지원 **장치 29종 → 0종** (Python↔Rust 패리티, 신규 `DeviceKind` 9종): `trap_137_winfire`(`EmergencyHeater`, 3×3 아군 냉기/빙결 해제, `act46side` **+8**), `trap_005_sensor`(`StealthDetector`, 반경 2.5 은신 해제), `trap_002_emp`(`EmpDevice`, 10 DP 스킬 `1000 Arts`+7s 기절), `trap_023_ore_friend`(`FriendAltar`, 15s `2000 TRUE`), `trap_022_frosts_friend`(`FriendFrost`, 15s 냉기/빙결), `trap_027_stone`(`Crate` + `_ROADBLOCK_DEVICE_IDS`), `trap_075_bgarmn`/`trap_077_rmtarmn`(`PowerArmor`), `trap_255_pckzhn`(`SlashCard`, 1회성 `1500 Phys`), `trap_127_bldore`(`BloodThrone`, 15s `200 Arts`), `trap_160_lrlgun`(`TorrentGun`, `PrtsWeak` 패턴 10s `250 Arts/s`), `trap_053_airbomb`(`AirBomb`, 1회성 `500 Phys`+1.5s 기절) + `stage_object` 17종(`trap_031_sleep`, `trap_161_lrcage`, `trap_178_trrbox`, `trap_288_sunmao`, `trap_293_suishan`, `trap_187..192_*`, `trap_424_pushtw`, `trap_210_arcgrg`, `trap_165_muftbl`, `trap_1528_lhruin`, `trap_1500_lhgras`, `trap_277_pycblk`) + `_card_specs` 10종
- [x] 상위 미지원 적 **37개 프리픽스** 스킬 파싱(`stage.py`): `enemy_1574_xdagt`, `enemy_1575_xdmon`, `enemy_1576_spbell`, `enemy_10016_sggint`, `enemy_2018_csdoll`, `enemy_2019_cshost`, `enemy_2020_cswrtr`, `enemy_1572_folchr`, `enemy_1368_spilot`, `enemy_1379_ltncdt`, `enemy_1378_ltnmst`, `enemy_10058_cjfrog`, `enemy_8010_mcnist`, `enemy_1356_egun`, `enemy_1217_rescar`, `enemy_1535_wlfmster`, `enemy_10051_cjmag`, `enemy_1429_lrwzrd`, `enemy_10020_sgcat`, `enemy_10090_hlgrd`, `enemy_10006_trsmgi`, `enemy_1522_captan`, `enemy_1205_sfpin`, `enemy_1532_minima`, `enemy_10107_mjcdog`, `enemy_1085_sotiwz`, `enemy_1311_mhkryk`, `enemy_1509_mousek`, `enemy_1538_ymmons`, `enemy_1544_cledub`, `enemy_1562_cjtaot`, `enemy_1519_bgball`, `enemy_1537_mhrors`, `enemy_1549_windoc`, `enemy_1557_trcerb`, `enemy_1561_crzjdg`, `enemy_2039_syskad`, `enemy_1515_bsnake` → 잔여 미지원 적 **35개 엔트리**뿐
- [x] 오프라인 패리티 테스트 `test_g17_zero_tiles_runes_devices_and_enemies_parity` 추가, Rust 릴리즈 빌드 경고 0개, 5개 테스트 스위트 **69/69** 통과

### g16
- [x] `g15` 회귀 3건 해소(Python↔Rust 패리티): `trap_086_larva`(`CorrodedTree`) 반경 `2.5→1.2`·`40→10 Arts/s`, `trap_212_cjbtow`(`EnemyFlameTower`) `init_cd=25s`·`cd=30s`·`400 TRUE→200 ARTS`, `enemy_1542_wdslm` `syncattackp1` `r=1.8, scale=0.45, cd=35s, init=20s` (`act1break` 93→**97**, `main_11` 50→**56**, `tough_11` 102→**107**, `hard_12` 13→**15**)
- [x] `latch_onto_ally` 사거리 `1.6 → max(1.6, range_radius)` 수정 (Python↔Rust 패리티, `HS-S-4` `enemy_1399_dhtb_2` `range_radius=2.5`)
- [x] `g15` 실측 상위 미구현 장치 10종 등록·구현(Python↔Rust 패리티): `trap_015_tree`(`GiantMushroom`, 인접 4칸 아군 `+150 DEF`), `trap_1507_lhukmi`/`trap_120_rdblock`(`_card_specs` 5 DP)/`trap_177_tentcl`(`StageObject`), `trap_155_aegiret`(`RouteBeacon`, `PrtsWeak` 패턴 스킬 발동 시 무한 `-60%` 감속+`50 Arts/s`), `trap_284_ctlzog`(`ZinogreCharge`, `_card_specs` 0 DP 1회성 직선 `2000 Phys`+3s 기절), `trap_038_dsbell`(`FirstAidBell`, 인접 아군 존재 시 3s마다 반경 2.5 `elem_gauge -150`+`+80 HP`), `trap_196_cnnon`(`BlazeCannon`, 16s/`skill` 즉시 발사 지상 `400 Phys` 스플래시), `trap_013_blower`(`AirflowBlower`, 전방 3칸 동/역방향 아군 ATK ±30%·적 이속 ±50%, `TickBuffs.blower_atk_mult`), `trap_124_eradio`(`WasteHeatVent`, `PrtsWeak` 패턴 스킬 발동 시 10s 지상 `200 Arts/s`+적 `-70%` 감속)
- [x] `g15` 실측 상위 적 9종 스킬 파싱(`stage.py`): `enemy_1530_white`(`p1/p2_resonance`, `p1/p2_crazy*`, `rebornendinvincible`), `enemy_1531_bbrain`(`attackudlr`, `attacklr`, `blink`, `aoe*`, `e_spd=0.0` 이동 불가), `enemy_10025_vtmstr`(`getequip`), `enemy_1513_dekght`(`tripleattack`), `enemy_1300_ymmir`(`guide`), `enemy_10163_mnctur`(`rush*`), `enemy_1209_sfden`(`invisibleshield`), `enemy_10101_crgun`(`biu`), `enemy_1570_ymgscm`(`m0/m2advancesuddenly`, `boomcard`)
- [x] 잔여 `globalBuffs`/`runes` 처리: `mainline14_enemy_sign_effect`·`game_city_mode_feature`·`character_not_withdrawable`(`globalBuffs`), `level_input_card_delete`, `env_006_act25side_extra`, `env_008_lightning_ally_enemy`, `env_023_act1arcade_car_buff`, `HitChar.hit_value`(`bk.endswith(".hit_value")`) → 미지원 룬 **3종** 잔여
- [x] 오프라인 패리티 테스트 `test_g16_devices_enemies_latch_and_runes_parity` 추가, Rust 릴리즈 빌드 경고 0개, 5개 테스트 스위트 **68/68** 통과

### g15
- [x] 제9장 망가진 기둥(`trap_043_dupilr`) **2칸(`<전장의 폐허>`) 붕괴** 공용화(`collapse_pillar`) 및 `trap_045_dublst` 연동 (Python↔Rust 패리티, `9-12` `main_09-10` 0/14→**4/4 3★/CM 1★**)
- [x] `BoomAura` 폭발 시 음양(`0.6×`/`1.4×`) **이중 배율 곱셈 버그 수정** (`pending_booms` `attacker=None` 전달, `test_boom_aura.py` 음양 테스트 6건 전량 통과)
- [x] `act31side` 회귀 해소: `WaterPump`(`trap_140_dhsb`)·`Valve`(`trap_139_dhtl`) 청정 구역 아군 회복(`+250 HP/5s`) 및 Rust `DeviceState.refund_dp` 기반 카드 장치 퇴각 50% DP 환급 (`act31side` 173→**182/262, +3.4pp**)
- [x] `g14` 실측 상위 미구현 장치 10종 등록·구현(Python↔Rust 패리티): `trap_212_cjbtow`(버려진 화로), `trap_146_dhdcr`(천주), `trap_098_mire`, `trap_118_rockfl`(낙석), `trap_157_bounc2`(조력자 + `_card_specs`), `trap_037_airsup`(전술 격납고), `trap_086_larva`(부식된 고목 DoT), `trap_283_ctlblk`(+ `_card_specs`), `trap_057_wpnsts`(젤라토 머신 `+1 SP/2s`), `trap_076_bgarms`
- [x] `g14` 실측 상위 적 9종 스킬 파싱: `enemy_10079_mpmage_2`(`stopcost`), `enemy_1104_lfkght_2`(`atkdesweaken`), `enemy_1567_pope`(`m1/m2rangeprojectile`), `enemy_1517_xi`(`crossattack`/`shieldburst`), `enemy_1548_ltniak`(`deathmarks1/2`/`switchaudiotype`/`blinks1/2`/`rebuilds1/2`/`suicide`), `enemy_1542_wdslm`(`syncattack*`/`halfhpsummon`), `enemy_10027_vtsk`(`multicombat`), `enemy_1559_vtlionk`(`equip`/`store`), `enemy_1321_wdarft_2`(`bornbugs`)
- [x] 잔여 CM/전투 룬 처리: `enemy_skill_blackb_add`, `enemy_damage_scale_when_whether_blocked`, `char_skill_blackb_mul`, `assign_global_blackboard`, `mainline14_enemy_sign_effect`, `env_v050_mainline14_lrdeadP2Ctrl`, `env_gbuff_new(heal_scale)` 및 잔여 블랙보드 키(`.sp`, `attack@def`, `damage_scale`, `attack@cnt`, `bleed.damage` 등)
- [x] 오프라인 패리티 테스트 `test_g15_pillar_collapse_yinyang_boom_devices_enemies_and_runes_parity` 추가 및 5개 테스트 스위트 67/67 통과

### g14
- [x] `sim_to_real_audit.py` CM 감사 누락 수정 (`stage_audits` `(sid, cm)` 키 분리 + `challenge_mode=cm` 전달)
- [x] Dict 포맷 `rune["blackboard"]` / `globalBuffs.blackboard` 파싱 버그 수정 (구형 141개 스테이지 CM `global_lifepoint` 등 복원)
- [x] `char_attribute_mul` / `cbuff_attribute` / `char_attribute_add` 스코프 필터(`professionMask`/`buildableMask`/`char`) 및 `attack_speed`·`magic_resistance` 반영 (`_apply_char_attr_runes` 공용화, `WR-EX-6` CM 공속 반감, `main_16-12` CM 트랩 HP 오적용 차단)
- [x] CM/전투 룬 확장: `global_squad_num_limit`, `cbuff_token_initial_cnt`, `global_token_cnt_add`, `ebuff_talent_blackb_mul`, `enemy_talent_blackb_max`, `sp_recovery_reduction`, `deploy_damage`, `map_tile_blackb_*` `location` 좌표 필터 및 잔여 블랙보드 키(`shield_add_rate`, `circleshield`, `attack_speed`, `max_hp`, `atk`, `unmove`, `sleep`, `interval`, `.value`)
- [x] `DeviceKind::Supply` 오매핑 15종 분리(`stage_object`) 및 신규 플레이어 트랩/스킬 장치 13종 등록(`trap_138_winstone`, `trap_045_dublst`, `trap_009_battery`, `trap_100_mhlbmb`, `trap_099_mhflsb`, `trap_143_rnfcar`, `trap_016_peon`, `trap_286_tjgsd`, `trap_008_farm`, `trap_025_prison`, `trap_033_sbomb`, `trap_211_cjgtow`, `trap_171_trpot`)
- [x] `compile_full_action_episode_json` `_card_specs` 16→33종 확장(9,900+건 배치 드롭 해소), `token_cnt_deltas` 재고 반영, 트랩 스킬 발동 17종 + 지원 장치 확장 및 Rust `try_trigger_device_skill` 범용 디스패처 구현(`DeviceSkillOutcome::NotFound` 1s 타임아웃으로 `16-13` 6s 스톨 해소)
- [x] Rust↔Python 장치 실구현 추가: `Valve`(`trap_139_dhtl`), `PortalEntry`(`trap_135_portlent`), `SpBattery`(`trap_009_battery`), `OriginiumBarrel`(`trap_100_mhlbmb` 연쇄 기폭), `PrtsWeak`(`trap_227_mpweak`), `Flint`(`trap_138_winstone`), `ExplosiveCharge`(`trap_045_dublst` 석주 붕괴 연동), `FlashBomb`(`trap_099_mhflsb`), `CarvingKnife`(`trap_286_tjgsd`), `Barrel`(`trap_142_barrel` 반경 `2.2` 보정)
- [x] 핵심 스테이지·보스·타임아웃 적 기믹 파싱/런타임 패리티 구현: `enemy_1367_dseed`(고정 `move_speed=0` + 자해 소멸, `13-7` CM 0/22→6/22), `enemy_10128_fearpj`(아군/광부 접근 `0.95` 자폭, `16-13` Normal 0/63→클리어), `enemy_10071_ftprg*`(`spawn_1..3` 위장 대기 + 아군 사거리 각성 `wake_on_ally_range`, `EA-EX-6` Normal/CM 모두 30/30 클리어), `enemy_10109_mjcgst*`(달빛 조건부 은신/저지 `stealth_unblockable_in_dark`), `enemy_10103_mjcppp*`(`wakeup` + `dmg_red_only_dormant`), `enemy_1399_dhtb*`(`latch_onto_ally`), `enemy_1400_dhtbgj*`(비전투 제외), `enemy_1552_mmamiy`(`BB-10` `-1.2% HP/s` 생존 감소, 941.8s→348.8s), `enemy_1536_ncrmcr`(`chain_1/2`, `sacrifice_1/2`, `arson`)
- [x] 오프라인 패리티 테스트 `test_g14_audit_cm_runes_traps_and_enemy_gimmicks_parity` 추가 및 5개 테스트 스위트 66/66 통과

### g13
- [x] 배리어 조건부 피감(`dmg_red_only_with_barrier`) Python↔Rust 패리티 구현 및 비전투 석상 제외: `enemy_10091_hlsttu*`(`is_untargetable`, `act42side` **193 → 197, +4**), `enemy_10128_fearpj`(10% HP 배리어 연동), `enemy_1545_shpkg`(돌리 1,200 배리어 연동 + `burst` 1.4/0.5× 보정, `act27side` **208 → 211, +3**)
- [x] 제13장 적 및 고빈도 보스 스킬 구현: `enemy_1367_dseed`(`block_cost=0`/자해), `enemy_1369_bmbcar1`/`enemy_1370_bmbcar2`(중립 폭탄 아군 오폭 방지), `enemy_1266_nhapos`(오염 오라), `enemy_1273_stmgun`(`cannon`), `enemy_1543_cstlrs`(`becomestar` 등), `enemy_1417_mmdudu`(`rockyou`), `enemy_10085_hllevi`(`roar`) — `SPECIAL_UNSUPPORTED_ENEMY_SCRIPTS` 4건 해제
- [x] 상위 누락 장치 20종·타일 7종 등록 및 7종 액티브 핸들러 구현(Python↔Rust 패리티): `trap_125_bonore`, `trap_140_dhsb`(오염 논밭 정화), `trap_087_allady`, `trap_117_ltstat`, `trap_006_antidr`(대공 마법딜+둔화), `trap_078_rmtarms`(근접 적 물리 사격), `trap_184_vtarsn`, `trap_126_outset`, `trap_156_dsshell`, `trap_092_vgctrl`, `trap_316..318_ub*`, `trap_329_rift`, `trap_273..282_pyc*/ctl*` · 타일 `tile_balloon*`/`tile_sandrope*`/`tile_green`/`tile_*_cooperate` (잔여 미구현 타일 3종·4건뿐)
- [x] 상위 룬 반영: `strife_mode_feature`, `global_enemy_taunt_level_pow`, `char_talent_blackb_assign`, `env_038_act47side`/`env_044_act51side`/`env_039_act50side`/`env_v073_mainline17*`, `enemy_talent_blackb_mul/add`의 `periodic_damage.damage`·`bleed.hp_ratio` 매핑 (`main_06-05` CM 자해 중단 등) 및 오프라인 패리티 테스트 `test_g13_barrier_dr_ch13_pump_antidr_and_boss_skills_parity` 추가·통과

---

## 세부 완료 항목 (기존 P0/P1 체크 항목)

### P0 이벤트·챕터별 완료 항목

#### 쉐라그 눈사태 심화 (`act46side`, `env_037_act46side`)
- [x] 성녀상(`trap_265_xdice1`) 금지구역 진입/배치에 따른 눈사태 경보 게이지 및 자동 눈사태 발동(`enemy_avalanche_damage`, `char_avalanche_damage_fail/success`, `char_sp`)
- [x] 고지대 충돌 추가 대미지(`눈의 아이`, `눈의 악동`, `협곡 눈정령`) 및 `trap_264_xdplat` 플랫폼 상호작용
- [x] `큰 뿔의 루울` 각력 대결(차지 넉백/기절) 및 `동굴 눈정령` 고지대 착륙 메커니즘
- [x] **(g7)** 트루 대미지 전환, 적 밀치기, 아군 후방 빈 칸 기반 `c_ok`/`c_fail`, `xdmac2`(잠금)/`xdmac3`(차폐) 분리

#### 제14장 활성 오리지늄 폭풍 심화 (`main_14` · `tough_14`)
- [x] `영혼의 소용돌이`(`enemy_1428_lrsoul`) 흡수(`lrwzrd`/`lrmzrd`/`lrtsia`/`trap_159_lrcore`) 및 `enemy_1420_lrmm`/`enemy_1421_lrchld` 오라·오염·정화

#### 화산/온천 증기 심화 (`act27side`, `env_007_act27side`)
- [x] 분홍 증기(1회 생성 폭발·원소손상, 적 강화) / 하얀 증기(아군 보호·피감) 타일 상태 관리
- [x] 경관 분수(`trap_122_stmpq`) 주변 증기 면역 + 하얀 증기 생성, 탄산수 병(`trap_123_stmbot`) 격파 시 하얀 증기 생성

#### 론 트레일 심화 (`act25side`, `trap_121_gractrl`)
- [x] 행성 파편(`enemy_1334_ristar`) 슬라이딩 중 경로상 적 충돌 대미지/기절 및 주변 4칸 아군에 의한 파편 추진
- [x] **(g8)** 직교 아군 추진 시 중력 방향 연쇄 슬라이딩(`ex01` **0/20 → 4/20**) 및 `'교차로'`(`enemy_1331_cbsisy*`) 인접 파편 밀치기(`ex06` **0/15 → 11/15**)

#### 카르네발레 심화 (`act38side`, `env_020_act38side`)
- [x] 도화선(`tile_cnvfuse`, `tile_cnvfuse_fbd`) 실제 연소 시간 기반 광란의 시간 트리거(고정 `20s` 대체) 및 `trap_186_cnvfwks` 주기적 범위 마법 대미지
- [x] `퍼레이드 간식 카트`(`enemy_10037_cnvpcar*`) 저지 시 자폭 및 소각 손상

#### 스툴티페라 나비스 심화 (`act17side`, `trap_061_creep`)
- [x] **(g7)** 명흔(`tile_creep`/`tile_creepf`) `mode=0/1` 구분, 주기적 동적 확산, `spreads_creep_on_death`, 성도의 손(`trap_060_bouncy`) 제거 연동
- [x] **(g9)** `trap_061_creep` 등록 및 `mode=0` 전체 활성화 오판 버그 수정 (`act17side` **64.2% → 68.1%, +3.9%**), `'신탁 도살자'`(`enemy_1529_dsdevr`) `swallow` 처리

#### 아츠/토둔 이벤트 심화 (`act44side`)
- [x] `trap_252_pckstp`('천명 내습') 및 `tile_bnspck_road` 지형/은총·`ymghol`/`ymgds`/`ymgsld` 기믹 구현

#### 라테라노/수면 이벤트 심화 (`act42side`)
- [x] `tile_sleep_road` / `tile_sleep_wall`, `trap_235_hlnpcm`, `trap_237_hlnpcb`, `defense_buff_add_if_cancelable_buff[enemy]` 반영
- [x] **(g7)** `enemy_10088_hlsnip*` 탄약 제한 및 제자리 장전(침묵 시 정지)

#### 제16장 광부 유격대 심화 (`main_16`)
- [x] 은폐 갱도(`trap_270_spawnp`)에서 주기적 `광부 유격대` 소환 및 적(`군단 잠입병`/`유령병`, `포트브레이커`) 교전/저지 구현
- [x] 오염 시설(`trap_271_fowstn`) 오염 범위 효과
- [x] **(g7)** 광부 유격대 메딕 치유 연계 (`MinerUnit.max_hp` 경고 해소; `main_16-09` 1건 후속 확인)

#### 제15장 PRTS 시스템 (`main_15`)
- [x] **(g9)** PRTS 약화 패널(`trap_227_mpweak`), 호출 오브젝트(`enemy_10072_mpprhd` 비전투 제외) 및 `tile_mpprts_enemy_born` 등록

#### 제12장 시야·밀정·코스트 상한 심화 (`main_12` · `tough_12`)
- [x] 노포트 평민/밀정 식별(평민 통과/확인 시 코스트 상한 증가, 밀정 첫 타격 `2×`) 및 `cbuff_max_cost` 동적 상한

### P1 특수 타일·장치 완료 항목
- [x] **(g7)** `tile_passable_wall` & `tile_stairs` 등록 및 `trap_103_ymdgct` 고저차 보정(`1.3×`/`0.7×`)
- [x] **(g7)** `tile_yinyang_wall` & `tile_yinyang_road` 등록, 음양 상극(`0.6×`/`1.4×`) 및 동색 저지 규칙 반영 (동적 색상 전환 심화 남음)
- [x] **(g7)** `tile_merope` & `tile_rarope` 등록
- [x] **(g9)** `trap_048_neonlamp` / `trap_049_candle` / `night_map_default`: 네온 램프/등불/아군 전방 시야 각성 Python↔Rust 패리티 구현
- [x] **(g7)** `trap_103_ymdgct` (지형 대미지 제어 → `terrain_dmg_ctrl`)
- [x] `trap_097_hstone` (방호벽 바리케이드 → `shelter`)
- [x] `trap_020_roadblock` (도로 장애물 → `crate`) & `trap_272_nomstn` (차단암벽 → `crate`)
- [x] **(g9)** `trap_046_oxygen` & `trap_040_canoe` (`act12side` **56.0% → 59.8%, +3.8% / 회귀 0**): 심해/만조 침식 대미지 차단 및 `trap_042_tidectrl` 지속시간 파싱 완료

### P1 룬 완료 항목
- [x] `enemy_talent_blackb_add` & `enemy_talent_blackb_mul` 일반화 (`damage_reduction`, `ep_damage_ratio`, `drown_dps`, `heal_scale`, `move_speed`, `defense`, `magic_resistance`, `range_radius`, `barrier_hp`, `death_spawn_count`, `summon_count`, `blink_dist`, `cooldown`)
- [x] `enemy_skill_blackb_mul` 일반화
- [x] **(g9)** `enemy_dynamic_ability_new` 확장 (`invisible`, 상태이상 면역, `unbalancedimmue`/`shiftimmue`, `unblockable`, `camouflage`)
- [x] `env_gbuff_new` & `env_gbuff_new_with_verify` 공통 버프 파서 (`defense_buff_add_if_cancelable_buff[enemy]`, `mainline16_enemy_target_free`, `act45side_*`, 일반 스탯 보정)
