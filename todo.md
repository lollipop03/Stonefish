- 모델 개선: 최근 대량의 데이터가 확보되었으므로 이제 남은 것은 테스트와 벤치마킹이 될 것 같음
- 맵 뷰어에 내장된 시뮬레이터 개선

---

# 시뮬레이터 기믹 구현 TODO 체크리스트

> 기준 벤치마크:
> - **최신 전체 기준 (`g20`, `records/zoot_full_actions.jsonl`, `n = 15,856`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: **`missing_char` 422 → 0 (100% 해소)** · Overall Clear **68.88%** (`10,921/15,856`, `g19` 10,887 → **+34 clears / +79 evaluated**) · 3★ **57.20%** (`9,069`, **+17**) · AvgKill **80.19%** · *(구 2티어 감사기 기준 `zoot_full_actions.jsonl` 범위 미지원 0)* · Clean Static Core **n = 13,904** (**72.90%**, `10,136/13,904`, `g19` 10,111 → **+25 clears / +60 evaluated**, Normal **75.26%** / CM **61.96%**, 3★ **60.95%**) · **CN-only 422건 단독**: **47.6% → 64.5%** (**+16.9pp**, Clean Static **67.3%**, CM **11.5% → 55.8%**) · Failure Modes(Clean Static Core): `dps_or_block_leak` **1,394** · `frontline_collapse` **1,389** · `early_dp_or_rush` **947** · `timeout` **38** · Skipped: `uncached_stage` **1,107** · `missing_char` **0** · `camp_*` 제외 **2,272**
> - **최신 3티어 기믹 감사 실측 (`solid` / `stub` / `soft`, CM 포함)**:
>   - **정규 (`--server merged --category regular --cm --strict`, 2,418개)**: `Clean` **2,290** (`Strictly Clean` **1,458**) · `Stub Warn` **869** · `Solid Warn` **128** (`main` 652: solid **14** / stub **170** / strict **478** · `event` 1,731: solid **114** / stub **690** / strict **954** · `camp` 35: solid **0** / stub **9** / strict **26**)
>   - **전체 KR 캐시 (`--all --cm --strict`, 3,638개)**: `Clean` **2,535** (`Strictly Clean` **1,668**) · `Stub Warn` **1,119** · `Solid Warn` **1,103** (`roguelike` 696: solid **612** / stub **91** · `sss` 227: solid **227** / stub **16** · `multi` 109: solid **109** / stub **105** · `other` 188: solid **27** / stub **38**)
> - **RL 목표선**: Overall Clear **75~78%** · Clean Static Core **82~85%** + Negative/Precision 테스트 구축
> - **완료 기믹 및 이전 벤치마크 이력 (`g1`~`g20`)**: [docs/completed-gimmicks.md](docs/completed-gimmicks.md)

---

## Phase 2 오차 저감 진행 (`g20` 완료 → `g21` 우선 과제)

> `g14`~`g20` 상세 완료 항목은 [docs/completed-gimmicks.md](docs/completed-gimmicks.md) 참고 (`g20`: **KR 우선 + CN 폴백 통합**으로 CN 전용 오퍼 20종·스킬 134종·사거리 2종·모듈/서브직군(`dispatcher`, `mechanizedrifleman`) 연동, **441 오퍼 / 991 로드아웃**, **`missing_char` 422 → 0**, `makoto`/`oxi`/`clemnt`/`tocka`/`jcinta`/`aigis` 중문 파싱 및 스킬 수정 → CN-only 422건 **47.6% → 64.5%**, Overall **10,921/15,856 (+34 clears)**, `skill_audit` **오류 0 · 경고 0 · 정보 3**, 7개 스위트 **112/112** 통과).

### 1. 우선 오차 저감 대상 (`g21` 후보)
- [ ] **1★ 로봇 & 저재현 오퍼 잔여 메커니즘 심화**: `Friston-3`(`17.4%`), `위디 S2`(`20.0%`, 물대포 소환수+밀치기), `THRM-EX`(`23.8%`, 3s 지연 자폭), `네크라스 S3`(`26.7%`, 망령 소환/합체), `Castle-3`(`27.8%`), `Mon3tr S1`(`38.5%`), `노시스 S1`(`38.5%`), `실버애쉬 더 레인프로스트 S2`(`38.9%`), `리 S3`(`39.7%`), `링 S1`(`41.2%`), `르무엔 S2`(`41.7%`), `휴머스 S1`(`43.8%`)
- [x] ~~**CN 전용 오퍼 폴백 연동** (`missing_char` **422건 스킵** 복원 → **0건**)~~ — `g20` 완료 (`char_4217_makoto`, `char_1015_aglna2`, `char_4247_oxi`, `char_4244_tocka`, `char_4231_clemnt`, `char_4235_thumpy`, `char_4237_jcinta`, `char_4246_dminon` 외 12종)
- [ ] **`timeout` 49건 (Clean Static Core 38건)** 및 `main_09` 미세 변동 (`172→170`) 점검
- [x] **기믹 검사기 3티어(`solid`/`stub`/`soft`) SSOT 개편 완료** — `native_bridge.py` 스텁 장치/타일 레지스트리(`STUB_DEVICE_IDS`, `STUB_TILE_KEYS`, `CONTROLLER_MARKER_DEVICE_KINDS`), `battle_sim.py` `stub_runes` 추적 및 `ebuff_skill_radius` 별칭(`main_04-10` CM 해소), `stage.py` `stub_skills` 20개 분기 추적, `gimmick_audit.py` 활성 `tokenCards`/웨이브 활성화 hidden 장치/미구현 웨이브 액션/`--server`/`--category`/`--strict` 지원, `placement_transformer.py` 구버전 필터 정리(`tr_22` 정상 제외 복구), 프런트엔드 MapViewer 스텁 배지, `test_rust_engine_device_kind_ssot_self_consistency` 드리프트 방지 테스트 (`18 passed`, `tsc --noEmit` 통과)
- [ ] **새 감사기로 드러난 활성 `tokenCards` 및 정규 `SOLID` 미구현 기믹 정리** (정규 128개 스테이지): `trap_144_ads`(28), `trap_101_mhshok`/`trap_102_mhwrbg`/`trap_105_mhwrct`(각 26), `trap_154_mugtps`(14), `trap_183_sheltk`(10), `trap_163_foolcrate`(6), `main_15` 카드(`trap_229_mpcata`, `trap_230_mpcatab`, `trap_232_mpgroub`, `trap_234_mpmageb`, `trap_228_mptxs`), `main_14` (`trap_164_lrsiege`, `trap_158_lrsteam`, `level_deck_cards_enable`), `main_15-13` CM(`env_030_random_tile_selector`), `main_17-15`(`enemy_10210_muwiz_2`), `act1/2autochess`(`tile_achand`, `tile_acshop`, `trap_1100..1112_*`), `act1/2/3enemyduel`(`tile_*_dqq`, `env_025_act1enemyduel`)
- [ ] **스텁(`STUB`) 룬 실구현 검토** (`battle_sim.py` `_record_stub`): `env_system_new` 13종(`env_005_mainline12_sightSystem`, `env_v060_mainline15_prtsCtrl`, `env_035_act1break_boss[hud]`, `env_038_act47side`, `env_044_act51side`, `env_039_act50side`, `env_v073_mainline17*`, `env_v050_mainline14_lrdeadP2Ctrl`, `env_006_act25side_extra`, `env_008_lightning_ally_enemy`, `env_023_act1arcade_car_buff`, `env_v074_football_cup_mgr`), Rust 미참조 env(`forest_env`/`env_026_act41side`, `theater_env`/`env_031_act43side`), 미사용 파싱 필드(`global_squad_num_limit`, `env_gbuff_new(deploy_damage)`), `globalBuffs`(`act27sisde_enemy_global_buff`, `mainline12_sightManager`, `strife_mode_feature`, `mainline14_enemy_sign_effect`, `game_city_mode_feature`), `env_gbuff_new`(`mainline16_enemy_target_free`, `act45side_mujica_special`, `character_not_withdrawable`, `heal_scale`) 등
- [ ] **Rust `engine.rs` no-op 장치 실구현 검토** (`STUB_DEVICE_KINDS` 12종): `FateBumper`, `MagicCircle`, `WaterCannon`, `MujicaShadow`, `ForestTree`(3종), `StageProp`, `PrintType`(10종, `trap_287..295_*` 각 36~37개 스테이지), `SeaShell`, `VendettaCtrl`(`trap_092_vgctrl`, 47개 스테이지), `TianzhuPillar`, `Peon`, `StageObject`(36종: `trap_329_rift` 31, `trap_274_pyctrn`/`trap_281_ctlrol` 27, `trap_316..318_ub*` 등)
- [ ] **런타임 미구현 등록 타일(`STUB_TILE_KEYS` 18종) 실구현 검토**: `tile_rarope`(35), `tile_sleep_road`/`tile_sleep_wall`(34), `tile_mpprts_enemy_born`(33), `tile_merope`(32), `tile_balloon`/`tile_balloon_fbd`, `tile_act48side`, `tile_green`, `tile_sandrope`/`tile_sandrope_2`, `tile_football`/`tile_allygoal`/`tile_enemygoal`, `tile_act27side`, `tile_end_cooperate`/`tile_start_cooperate`, `tile_wooden_wall`
- [ ] **적 순수 no-op 스킬(`stub_skills` 20개 분기) 및 미구현 웨이브 액션(`WITHDRAW_PREDEFINED`, `BATTLE_EVENTS`) 점검**: `enemy_1554_lrtsia`, `enemy_1527_martyr`, `enemy_1568_dirctr`, `enemy_1543_cstlrs`, `enemy_1538_ymmons`, `enemy_1549_windoc`, `enemy_1576_spbell`, `enemy_10171_ssttz`, `enemy_1580_mnchrn`, `enemy_18008_lhbbos` 등
- [ ] **`test_boom_aura.py` 잔여 2건 정리**: `test_regular_death_boom_still_uses_tag_fallback`

### 2. CM↔Normal 격차 해소 (Normal **75.34%** vs CM **62.37%**, `-13.0pp`) & 상위 실패 Clean 스테이지
- [ ] `HE-EX-2` (`act26side_ex02`, 0/17, `굶주린 노오비스트` 17)
- [ ] `HS-S-4` (`act31side_s04`, 0/15, `폭주한 천주 - 을형` 12)
- [ ] `CV-EX-6` (`act28side_ex06`, 3/18, `복사에너지 원석충 α` 15)
- [ ] `LE-EX-8` (`act18side_ex08`, 0/14, `'길거리 취객'` 14)
- [ ] `OS-S-5` (`act46side_s05`, 0/14) / `H6-4` (`hard_06-04`, 0/14) / `6-14` (`main_06-12`, 0/12)
- [ ] `CW-EX-1` (`act25side_ex01`, 5/19, `고급 군용 사냥개` 14)
- [ ] `MT-S-2` (`act42side_s02`, 2/15) / `SL-EX-5` (`act27side_ex05`, 4/17)
- [ ] `AS-EX-1` (`act35side_ex01`, 0/12, `파손된 대형 그릇`) / `SN-EX-6` (`act17side_ex06`, 1/13, `부영양의 분출자`)

### 3. 저재현 핵심 오퍼레이터 (`g20` Clean Static Core, `n >= 15`)
- [ ] `char_4093_frston#S0` (17.4%, 19/23) / `char_400_weedy#S2` (20.0%, 12/15) / `char_376_therex#S0` (23.8%, 16/21)
- [ ] `char_450_necras#S3` (26.7%, 11/15) / `char_286_cast3#S0` (27.8%, 26/36)
- [ ] `char_4179_monstr#S1` (38.5%, 24/39) / `char_206_gnosis#S1` (38.5%, 16/26) / `char_1045_svash2#S2` (38.9%, 11/18)
- [ ] `char_322_lmlee#S3` (39.7%, 38/63) / `char_2023_ling#S1` (41.2%, 10/17) / `char_4193_lemuen#S2` (41.7%, 28/48) / `char_491_humus#S1` (43.8%, 9/16)

---

## P0 — 고영향 미구현/부분구현 이벤트·챕터 기믹 (실패 건수 상위)

- [ ] **벡터 브레이크스루 (`act1break` 203 fails / 32.1% · `act2break` 141 fails / 48.0%, 총 344 fails)**
  - [ ] `env_035_act1break_boss[hud]` 및 벡터 전용 거점/분대 버프 룬(`env_gbuff_new`, `cbuff_*`) 분석 및 반영
  - [ ] 주요 누수 적(`강력한 필드무스`, `머드락의 거대 석상`, `나이트 영지 칩거자`, `궤핵의 집양자`) 원인 분석 및 보완
- [ ] **쉐라그 눈사태 심화 (`act46side`, `env_037_act46side`, 58.1%, 109 fails)**
  - [ ] 남은 누수(`눈의 악동`, `협곡 눈정령`, `빙설을 두른 소녀`) 및 `xdseal` 눈덩이 흡수 정교화
- [ ] **제14장 활성 오리지늄 폭풍 심화 (`main_14` 69.4% · `tough_14` 64.1%)**
  - [ ] 남은 누수(`살카즈 부패의 선봉`, `악성 분진 원석충` 폭풍 증폭 연계) 정교화
- [ ] **화산/온천 증기 심화 (`act27side`, `env_007_act27side`, 59.9%, 141 fails)**
  - [ ] 양 조합('젠가')·`온천 '방랑자'` 은신/증기 및 `돌리` 보스 메커니즘 보완
- [ ] **론 트레일 심화 (`act25side`, `trap_121_gractrl`, 65.1%, 106 fails)**
  - [ ] 남은 `ex01`/`ex07` 초반 누수(`고급 군용 사냥개`) 정교화
- [ ] **카르네발레 심화 (`act38side`, `env_020_act38side`, 45.2%, 131 fails)**
  - [ ] `'카르네발레 주인공'` 보스 기믹 정교화
- [ ] **스툴티페라 나비스 심화 (`act17side`, `trap_061_creep`, 83 fails / 71.9%)**
  - [ ] 소형 핸디(Little Handy) 모듈 효과 및 `부영양의 포식자`/`폭주자` 신경손상 정교화
- [ ] **아츠/토둔 이벤트 심화 (`act44side`, 56.4%, 98 fails)**
  - [ ] 남은 `토둔 종사`·`어떤 운명` 물리 바운스 정교화
- [ ] **라테라노/수면 이벤트 심화 (`act42side`, 68.6%, 90 fails)**
  - [ ] `'성도'` 보스 및 탄약 탈취(`enemy_10084_hlegle`) 정교화
- [ ] **제16장 광부 유격대 심화 (`main_16`, 58.6%, 70 fails)**
  - [ ] `포트브레이커` 유도탄 정교화
- [ ] **제15장 PRTS 시스템 (`main_15`, `env_v060_mainline15_prtsCtrl`, `tile_mpprts_enemy_born`, 73 fails / 61.4%)**
- [ ] **제12장 시야·밀정·코스트 상한 심화 (`main_12` 68.2% · `tough_12` 61.2%)**
  - [ ] `main_12-15`/`tough_12-15` `어긋난 살카즈 첩보관` 회귀(4건) 및 시야 시스템 정교화

---

## P1 — 중영향 이벤트 시스템, 특수 지형 & 장치

### 이벤트 시스템 (`env_system_new` / `env_gbuff_new`)
- [ ] `act31side` (`env_010_act31side_pollute`, `trap_139_dhtl` 조류 밸브, 82 fails / 68.7%): **(g7)** 청정 논밭 회복/초기 오염 도트/조건부 은신 및 밸브 등록 완료 — 동적 오염 확산·정화, `trap_139_dhtl`/`trap_140_dhsb` 플레이어 배치 연동 & `Valve` 실구현, `폭주한 천주 - 을형`·`천장-갑` 처리 남음
- [ ] `act43side` (`env_031_act43side`, 70 fails / 58.1%): **(g12)** `env_031_act43side` 1차 구현 — `StageProp` 실구현·카메라 존 회전/다중 활성화·`'트라고디아'` 보스 보완 남음
- [ ] `act41side` (`env_026_act41side`, 84 fails / 57.8%): **(g12)** `env_026_act41side` 1차 등록 — `ForestTree` 실구현 및 `'중점'` 위장/소환(`EA-EX-6` 0/11) 구현 남음
- [ ] `act49side` (`env_037_act49side_print_manager`, `tile_character`, `trap_287..295_zi*`, 88 fails / 52.9%): **(g12)** `env_037_act49side_print_manager` 1차 구현 — `PrintType` 실구현·활자 조합 버프·`쉐이` 4부위 보스(`TA-10` 타임아웃) 남음
- [ ] `act29side` (`env_008_act29side_audio_type_switcher`, 70 fails / 73.0%): **(g11)** 오디오 페이즈 구현 — `PortalEntry`/`PortalExit`(`trap_135_portlent` 1,798회 배치 드롭) 실구현 남음
- [ ] `act33side` (`env_012_act33side`, 70 fails / 74.2%): **(g12)** `env_012_act33side`·바벨 발리스타 구현 — `BB-10` `'아미야'` `bleeding` 타임아웃(5건) 남음
- [ ] `act48side` (`env_040_act48side`, 71 fails / 54.5%): **(g11)** 분수대 수조 구현 — 잔여 이벤트 기믹 심화 남음
- [ ] `act35side` (`env_017_act35side`, 54 fails / 79.0%): **(g12)** `env_017_act35side`·프리즘 구현 — `trap_181_sgray`/`trap_182_sglink` 플레이어 배치 연동 및 `AS-EX-1` `파손된 대형 그릇` 초반 누수 남음
- [ ] `act14side` (브레이크 디 아이스, 100 fails / 42.2%): **(g7)** `trap_050_blizzard` 적 냉기/빙결+바람 밀치기·분산 쿨다운·`tile_icetur_*` 확장 완료 — 동적 빙결 타일 상호작용 심화 남음
- [ ] `act23side` (97 fails / 55.9%): 이벤트 전용 기믹 분석 및 구현
- [ ] `act45side` (`env_034_act45side_light`, 36 fails / 78.8%): **(g12)** 회전 스포트라이트 구현 — `MujicaShadow` 실구현 및 `울프의 실루엣` 조건부 저지(`blk=0` 오파싱 수정)·`깊게 잠든 어금니` `wakeup` 남음
- [ ] `act47side` (`env_038_act47side`) / `act51side` (`env_044_act51side`) / `act50side` (`env_039_act50side`, 34 fails / 55.8%) / `main_17` (`env_v073_mainline17_ctrl`): **(g13)** `_parse_stage_runes`에서 `pass` 처리만 된 상태 — 실제 환경 기믹 구현 필요

### 특수 타일 & 장치
- [ ] `trap_080_garage` / `trap_081_turngear` (`act20side` 111 fails): 자율차 연속 주행·업그레이드 파츠·충돌 판정 정교화 (g5에서 `-1` 회귀 원인 포함 점검)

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

### 저재현 핵심 오퍼레이터 (`Clean Static Core`, `n >= 15`, `eb5ff3d` 실측 기준)
- [ ] `char_4116_blkkgt#S3` (데겐블레허 S3, 33.3%, 10/15) / `char_1045_svash2#S2` (실버애쉬 더 레인프로스트 S2, 33.3%, 10/15, 토큰 연동)
- [ ] `char_206_gnosis#S1` (노시스 S1, 38.9%, 11/18) / `char_1016_agoat2#S3` (에이야퍄들라 더 크비트 아스카 S3, 41.2%, 10/17)
- [ ] `char_4064_mlynar#S3` (무에나 S3, 46.0%, **107/198 fails** — 최다 실패 기여)
- [ ] `char_1044_hsgma2#S2` (호시구마 더 브리처 S2, 46.5%, 46/86)
- [ ] `char_4182_oblvns#S3/#S1` (토가와 사키코 S3 46.7%, 8/15 / S1 49.2%, 32/63) / `char_4186_tmoris#S1` (야하타 우미리 S1, 46.9%, 34/64)
- [ ] `char_4080_lin#S1` (린 S1, 47.4%, 10/19) / `char_2025_shu#S3` (슈 S3, 47.6%, 22/42) / `char_017_huang#S1` (블레이즈 S1, 47.6%, 11/21)
- [ ] `char_322_lmlee#S3` (리 S3, 52.2%, 22/46) / `char_4179_monstr#S1` (Mon3tr S1, 52.4%, 10/21) / `char_002_amiya#S2` (아미야 S2, 52.6%, 27/57) / `char_172_svrash#S3` (실버애쉬 S3, 53.6%, **91/196 fails**) / `char_1042_phatm2#S1` (트라고디아 S1, 54.9%, 23/51)

### 정적 스킬 감사(`skill_audit`) 미파싱 스킬 20종 및 소환수/토큰 정밀화
- [ ] **`ZERO_PARSED_EFFECT` (14종)**: `char_4179_monstr#S2`, `char_4184_dolris#S1`, `char_4222_taraxa#S2`, `char_248_mgllan#S1`, `char_118_yuki#S1`, `char_302_glaze#S1`, `char_378_asbest#S1`, `char_411_tomimi#S2`, `char_4142_laios#S1`, `char_265_sophia#S1`, `char_308_swire#S1`, `char_101_sora#S1`, `char_110_deepcl#S2`, `char_282_catap#S1`
- [ ] **`PASSIVE_ZERO_PARSED_EFFECT` (6종)**: `char_1033_swire2#S2`, `char_4162_cathy#S1`, `char_215_mantic#S1`, `char_145_prove#S1`, `char_137_brownb#S1`, `char_242_otter#S1`
- [ ] **소환수/토큰 정밀화**: `링 S3`(토큰 배치 11,351회, Clean Static 최다 격파 아군 **1위 62회**), `char_2027_wang`(1,362회), `char_1042_phatm2`(941회), `char_4179_monstr`(302회), `char_1045_svash2`(286회), 함정술사(`char_4048_doroth`/`char_4123_ela`/`char_451_robin`), `char_4195_radian`

---

## 기타 개선사항 (데이터 커버리지 · 감사 · 패리티)

- [x] ~~**CN 신규 오퍼레이터 10인 아티팩트 동기화 (`missing_char` 430건 해소)**~~ — `g20` 완료 (`missing_char` 422 → 0, CN-only 20종 병합 완료)
- [ ] **미캐시 스테이지 맵 데이터 확보 (`uncached_stage` 1,107건)**: `act1~4bossrush`(915건), `act14~16mini`(190건)
- [ ] **섬멸전(`camp_*`, 2,272건, 35/35 로컬 캐시 보유) 별도 벤치마크 트랙 추가**: 현재 `--no-camp`로 전면 제외되어 검증 사각지대
- [ ] **Python↔Rust 패리티 및 감사 추가 정교화**: `battle_sim.py`와 `engine.rs` 간 단일-엔진 전용 분기 정리(`enemy_10144_xdelk` vs `enemy_1313_wdfmr` 등), Python 폴백 엔진 미참조 장치 79종 격차 관리, `NORMAL` 등급 적의 고빈도 미구현 스킬(`wakeup` 등) 및 `cd=0` 스킬(`unhandled_passive_skills`)을 소프트 경고 외 별도 집계 추가
- [ ] **비정규 모드(록라 `roguelike`, 보안파견 `sss`, 멀티 `multi`) 기믹 지원 여부 결정**: `sss` 227/227, `multi` 109/109, `roguelike` 612/696 스테이지가 `SOLID` 경고 중(`legion_mode_enemy_boost`, `rogue_4_parasitic_buff`, `trap_251_buftrp`, `tile_dygmny_*`, `trap_179_muctrl` 등)

---

## P3 — 강화학습(RL) 환경 완성 조건

- [ ] **Negative / Precision 테스트 스위트 구축** (Reward Hacking 방지: 불법 배치, 대공 누락, 힐러 없는 원소/지속딜, 저지 불가 누수 등 의도적 실패 케이스 95%+ 실패 판정 검증)
- [ ] **RL 학습용 고신뢰 스테이지 커리큘럼 필터 정의** (Clean Static Core + 구현 완료 이벤트 풀)
- [ ] **Domain Randomization 옵션 추가** (적 HP/ATK ±5~10%, 스폰/스킬 타이밍 ±0.4s 노이즈)
- [ ] *(선택, 80%+ 달성 후)* 고정밀 틱(`dt = 0.05~0.10s`) 및 느린 투사체 비행/오퍼레이터별 선딜 정밀화 검토
