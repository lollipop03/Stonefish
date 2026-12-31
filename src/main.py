"""Stonefish CLI - sync ArknightsGamedata, build grouped operator vectors, and query similarities.

Examples:
    python -m src.main sync --update-lock
    python -m src.main build
    python -m src.main similar 실버애쉬 --top-k 10
    python -m src.main similar 수르트 --mode offense --top-k 8
    python -m src.main similar 호시구마 --mode survivability --top-k 8
    python -m src.main compare 실버애쉬 수르트
    python -m src.main info
"""

from __future__ import annotations

import argparse
import sys

from pathlib import Path

from src.ml.clear_records import ClearPlacement, ClearRecord, ClearRecordStore, ClearSquadMember
from src.operators.combat import evaluate_loadout_cycle
from src.core.config import (
    ARTIFACTS_DIR,
    CLEAR_RECORDS_FILE,
    EXPERIMENT_QUEUE_FILE,
    LOCK_FILE,
    SUPPORTED_SERVERS,
)
from src.operators.loadout import LoadoutSimilarityEngine, VALID_LOADOUT_MODES
from src.ml.recommender import StageRecommender
from src.operators.similarity import OperatorLookupError, SimilarityEngine, VALID_VECTOR_MODES
from src.sim.stage import StageRepository
from src.operators.surface import SurfaceEngine
from src.core.sync import (
    get_configured_servers,
    list_cached_servers,
    load_lock,
    switch_server,
    sync_gamedata,
)
from src.operators.vectorizer import build_artifacts, load_artifacts

PROFESSION_LABELS: dict[str, str] = {
    "PIONEER": "뱅가드",
    "WARRIOR": "가드",
    "TANK": "디펜더",
    "SNIPER": "스나이퍼",
    "CASTER": "캐스터",
    "MEDIC": "메딕",
    "SUPPORT": "서포터",
    "SPECIAL": "스페셜리스트",
}

GROUP_LABELS: dict[str, str] = {
    "offense": "화력",
    "survivability": "생존",
    "utility": "운영",
    "kit": "스킬/킷",
    "role": "직군",
}

SKILL_TYPE_KR: dict[str, str] = {
    "MANUAL": "수동 발동",
    "AUTO": "자동 발동",
    "PASSIVE": "패시브",
}

SP_TYPE_KR: dict[str, str] = {
    "INCREASE_WITH_TIME": "자연 회복",
    "INCREASE_WHEN_ATTACK": "공격 회복",
    "INCREASE_WHEN_TAKEN_DAMAGE": "피격 회복",
    "PASSIVE": "패시브",
}

CAPABILITY_KR: dict[str, str] = {
    "cap_arts_damage": "마법딜",
    "cap_true_damage": "트루딜",
    "cap_elemental": "원소피해",
    "cap_healing": "힐링",
    "cap_aoe": "광역/다수타겟",
    "cap_crowd_control": "제어(CC)",
    "cap_slow": "감속/정지",
    "cap_debuff": "디버프",
    "cap_buff_support": "아군지원",
    "cap_dp_gen": "코스트회복",
    "cap_fast_redeploy": "쾌속부활",
    "cap_shift": "강제이동",
    "cap_summon": "소환",
    "cap_stealth_reveal": "은신/위장",
    "cap_survivability_kit": "생존유틸",
}


def _cmd_sync(args: argparse.Namespace) -> int:
    result = sync_gamedata(
        update_lock=args.update_lock,
        force=args.force,
        server=args.server,
        servers=args.servers,
        add_servers=args.add_server,
        check_only=args.check_only,
    )
    if args.check_only:
        if result.updated:
            print(
                f"[UPDATE AVAILABLE] {result.previous_sha[:10]} -> {result.current_sha[:10]}"
            )
        else:
            print(f"[UP TO DATE] {result.current_sha[:10]}")
        return 0

    lock_data = load_lock(LOCK_FILE)
    status = "UPDATED" if result.updated else "PINNED"
    print(
        f"[{status}] active={lock_data.get('server')} servers={','.join(get_configured_servers(lock_data))} "
        f"commit={result.current_sha[:10]} "
        f"downloaded={len(result.downloaded_files)} skipped={len(result.skipped_files)}"
    )
    return 0


def _cmd_update_data(args: argparse.Namespace) -> int:
    from src.core.update_data import run_update_pipeline

    return run_update_pipeline(
        check_only=args.check_only,
        force=args.force,
        skip_levels=args.skip_levels,
        all_levels=args.all_levels,
        skip_icons=args.skip_icons,
        skip_tests=args.skip_tests,
        workers=args.workers,
    )


def _cmd_switch_server(args: argparse.Namespace) -> int:
    result = switch_server(
        args.server,
        sync_if_missing=not args.no_sync,
    )
    print(
        f"[SERVER SWITCHED] active={args.server} commit={result.current_sha[:10]} "
        f"downloaded={len(result.downloaded_files)} cached={len(result.skipped_files)}"
    )
    if not args.no_rebuild:
        _, metadata = build_artifacts(artifacts_dir=ARTIFACTS_DIR, server=args.server)
        print(
            f"[REBUILT] server={metadata.server} operators={metadata.operator_count} "
            f"loadouts={metadata.loadout_count}"
        )
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    if args.sync:
        sync_gamedata(update_lock=args.update_lock, server=args.server)
    _, metadata = build_artifacts(artifacts_dir=ARTIFACTS_DIR, server=args.server)
    group_dims = ", ".join(
        f"{g}={len(feats)}" for g, feats in metadata.stat_groups.items()
    )
    print(
        f"[BUILT] server={metadata.server} commit={metadata.commit_sha[:10]} "
        f"operators={metadata.operator_count} dims={metadata.total_dimensions} "
        f"({group_dims}, role={len(metadata.categorical_features)})"
    )
    return 0


def _cmd_similar(args: argparse.Namespace) -> int:
    engine = SimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    try:
        src_op, matches = engine.find_similar(
            args.operator,
            top_k=args.top_k,
            mode=args.mode,
            profession=args.profession,
            rarity=args.rarity,
            same_profession=args.same_profession,
            exclude_same_profession=args.diff_profession,
        )
    except OperatorLookupError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    prof_kr = PROFESSION_LABELS.get(src_op.profession, src_op.profession)
    sub_label = src_op.sub_profession_name or src_op.sub_profession_id
    print(
        f"기준 오퍼레이터: {src_op.name} ({src_op.appellation}) [{src_op.char_id}]\n"
        f"  {src_op.rarity}★ | {prof_kr} ({sub_label}) | {src_op.position} | "
        f"HP {src_op.effective_hp} / ATK {src_op.effective_atk} / DEF {src_op.effective_def} / "
        f"RES {src_op.effective_magic_resistance:g} / Cost {src_op.cost} / "
        f"Block {src_op.block_cnt} / BAT {src_op.base_attack_time}s / Range {src_op.range_tiles}\n"
        f"  모드: {args.mode} (Top {len(matches)})\n"
    )
    print(
        f"{'순위':>4}  {'기준점수':>7}  {'화력':>6}  {'생존':>6}  {'운영':>6}  {'킷':>6}  "
        f"{'이름':<16}  {'레어':>4}  {'직군':<10}  {'세부직군':<14}"
    )
    print("-" * 100)
    for rank, match in enumerate(matches, start=1):
        op = match.operator
        p_kr = PROFESSION_LABELS.get(op.profession, op.profession)
        sp_kr = op.sub_profession_name or op.sub_profession_id
        gs = match.group_similarities
        print(
            f"{rank:>4}  {match.cosine_similarity:>7.4f}  "
            f"{gs.get('offense', 0.0):>6.3f}  {gs.get('survivability', 0.0):>6.3f}  "
            f"{gs.get('utility', 0.0):>6.3f}  {gs.get('kit', 0.0):>6.3f}  "
            f"{op.name:<16}  {op.rarity:>3}★  {p_kr:<10}  {sp_kr:<14}"
        )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    engine = SimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    try:
        comp = engine.compare(args.operator_a, args.operator_b)
    except OperatorLookupError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    a, b = comp.source, comp.target
    print(f"비교: {a.name} ({a.char_id}) vs {b.name} ({b.char_id})")
    print(f"  전체 유사도 (스탯+직군): {comp.cosine_similarity_full:.4f}")
    print(f"  순수 스탯 유사도:        {comp.cosine_similarity_stats:.4f}")
    group_line = "  축별 유사도:             " + " | ".join(
        f"{GROUP_LABELS.get(g, g)} {score:.4f}"
        for g, score in comp.group_similarities.items()
    )
    print(group_line + "\n")

    print(f"{'지표':<28}  {a.name:>12}  {b.name:>12}  {'차이(B-A)':>12}")
    print("-" * 70)
    for g_name, diffs in comp.stat_diffs_by_group.items():
        if g_name == "kit":
            continue
        g_kr = GROUP_LABELS.get(g_name, g_name)
        print(f"[{g_kr} / {g_name}] (유사도 {comp.group_similarities.get(g_name, 0.0):.4f})")
        for feat, (va, vb, diff) in diffs.items():
            print(f"  {feat:<26}  {va:>12.2f}  {vb:>12.2f}  {diff:>+12.2f}")
    return 0


def _cmd_detail(args: argparse.Namespace) -> int:
    engine = SimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    try:
        _, op = engine.resolve_operator(args.operator)
    except OperatorLookupError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    prof_kr = PROFESSION_LABELS.get(op.profession, op.profession)
    sub_kr = op.sub_profession_name or op.sub_profession_id
    caps = [
        label for field, label in CAPABILITY_KR.items() if getattr(op.kit, field, 0.0) >= 0.5
    ]

    print(f"=== {op.name} ({op.appellation}) [{op.char_id}] ===")
    print(f"  분류: {op.rarity}★ | {prof_kr} ({sub_kr}) | {op.position} | 기본속성: {op.basic_damage_type}")
    print(
        f"  만렙(신뢰100%): HP {op.effective_hp} / ATK {op.effective_atk} / "
        f"DEF {op.effective_def} / RES {op.effective_magic_resistance:g} / "
        f"Cost {op.cost} / Block {op.block_cnt} / BAT {op.base_attack_time}s / "
        f"Range {op.range_tiles}칸 (폭±{op.range_lateral_width}, 후방 {op.range_back_reach})"
    )
    print(
        f"  화력 지표: 평타DPS {op.dps_raw:.1f} | "
        f"최대 스킬 단일DPS {op.kit.peak_skill_dps:.1f} / 다수DPS {op.kit.peak_skill_total_dps:.1f}"
    )
    if op.trait_description:
        print(f"  특성: {op.trait_description}")
    if op.tags:
        print(f"  태그: {', '.join(op.tags)}")
    if caps:
        print(f"  전술 특성: {', '.join(caps)}")

    if op.talents:
        print("\n[재능]")
        for i, t in enumerate(op.talents, start=1):
            print(f"  {i}. {t.name}: {t.description}")

    if op.skills:
        print("\n[스킬 (최대 마스터리 기준)]")
        for s in op.skills:
            st_kr = SKILL_TYPE_KR.get(s.skill_type, s.skill_type)
            sp_kr = SP_TYPE_KR.get(s.sp_type, s.sp_type)
            if s.is_infinite:
                dur_str = "무한 지속"
            elif s.is_ammo:
                dur_str = "탄약제"
            elif s.duration > 0:
                dur_str = f"지속 {s.duration:g}초"
            else:
                dur_str = "즉발/패시브"
            charge_str = f" | {s.max_charge}스택" if s.max_charge > 1 else ""
            rng_str = f" | 사거리 {s.range_tiles}칸" if s.range_tiles > 0 else ""
            print(
                f"  S{s.slot} {s.name} (Lv.{s.max_level}) "
                f"[{sp_kr} · {st_kr} | SP {s.init_sp}/{s.sp_cost} | {dur_str}{charge_str}{rng_str}]"
            )
            print(f"     {s.description}")

    if op.tokens:
        print(f"\n[소환수 · 함정 · 지원 장치 ({len(op.tokens)}개)]")
        for tok in op.tokens:
            dps_s = f" | DPS {tok.dps_raw:.0f} ({tok.damage_type})" if tok.can_attack else ""
            print(
                f"  - {tok.name} [{tok.kind}] HP {tok.max_hp} / ATK {tok.atk} / DEF {tok.defense} / "
                f"RES {tok.magic_resistance:g} / 저지 {tok.block_cnt} / 코스트 {tok.cost}{dps_s}"
            )
            if tok.description:
                print(f"     {tok.description}")

    if op.modules.count > 0:
        print(f"\n[모듈 ({op.modules.count}개)]")
        for name, tname in zip(op.modules.names, op.modules.type_names):
            print(f"  - [{tname}] {name}")
        print(
            f"  최대 보너스: HP +{op.modules.best_hp_bonus:g} / ATK +{op.modules.best_atk_bonus:g} / "
            f"DEF +{op.modules.best_def_bonus:g} / RES +{op.modules.best_res_bonus:g} / "
            f"ASPD +{op.modules.best_aspd_bonus:g}"
        )

    if op.potentials:
        pot_text = " | ".join(f"잠재{p.rank}: {p.description}" for p in op.potentials)
        print(f"\n[잠재능력]\n  {pot_text}")
    return 0


def _model_manager(args: argparse.Namespace):
    from src.core.config import SIMPLEX_MODEL_FILE
    from src.ml.squad_transformer import SimplexModelManager

    return SimplexModelManager(Path(args.model_file) if args.model_file else SIMPLEX_MODEL_FILE)


def _cmd_model_info(args: argparse.Namespace) -> int:
    mgr = _model_manager(args)
    print("=== Simplex 모델 체크포인트 ===")
    print(f"  경로: {mgr.model_path}")
    if not mgr.model_path.exists():
        print("  상태: 체크포인트 없음 (물리 사전분포 초기 상태)")
        return 0
    print(f"  학습 기록 수: {mgr.trained_record_count}")
    print(f"  마지막 손실: {mgr.last_loss:.4f}")
    print(f"  마지막 정확도: {mgr.last_accuracy:.3f}")
    return 0


def _cmd_model_train(args: argparse.Namespace) -> int:
    store = ClearRecordStore(Path(args.records_file) if args.records_file else None)
    records, weights = store.load_for_training()
    if not records:
        print("오류: 학습할 클리어 기록이 없습니다. 체크포인트는 변경되지 않았습니다.", file=sys.stderr)
        return 1
    from src.ml.active_learner import ActiveLearningController, build_stage_lookup

    loadout_engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    stage_repo = StageRepository()
    ctrl = ActiveLearningController(loadout_engine, stage_repo, _model_manager(args))
    summary = ctrl.model_manager.train_from_records(
        records,
        build_stage_lookup(records, stage_repo, cached_only=bool(args.cached_only)),
        ctrl.loadout_by_id,
        contributor_weights=weights,
        epochs=args.epochs,
        batch_size=int(args.batch_size),
    )
    if summary.real_record_count == 0:
        print(
            "오류: 학습에 사용할 수 있는 기록이 없습니다 (스테이지 데이터 또는 편성 로드아웃을 찾지 못함). "
            "`python -m src.main sync`로 게임 데이터를 받은 뒤 다시 시도하세요. 체크포인트는 변경되지 않았습니다.",
            file=sys.stderr,
        )
        return 1
    ctrl.model_manager.save()
    print(
        f"[학습 완료] 에폭 {summary.epochs} | 기록 {summary.real_record_count}건 "
        f"(클리어 {summary.clear_count} / 실패 {summary.fail_count}) | "
        f"손실 {summary.final_loss:.4f} | 정확도 {summary.real_accuracy:.3f}"
    )
    print(f"  저장: {summary.model_path}")
    return 0


_SQUAD_FORMAT = "id_or_name#S<슬롯>[:정예화:레벨] (쉼표로 구분, 예: 두린#S0,char_124_kroos#S1:2:90)"
_PLACE_FORMAT = "char_id@row,col,dir (예: char_501_durin@3,4,0)"


def _parse_squad_arg(text: str, *, names_loader) -> list[ClearSquadMember]:
    """Parse 'id_or_name#S<slot>[:phase:level],...' (defaults: slot 1, phase 2, level 90).

    `names_loader` is called lazily (only when a non-`char_` name needs resolving).
    """
    from src.ml.copilot import DEFAULT_LEVEL, DEFAULT_PHASE

    names = None
    squad: list[ClearSquadMember] = []
    for token in (t.strip() for t in text.split(",") if t.strip()):
        head, _, slot_part = token.partition("#S")
        parts = slot_part.split(":") if slot_part else []
        try:
            slot = int(parts[0]) if parts and parts[0] else 1
            phase = int(parts[1]) if len(parts) > 1 and parts[1] else DEFAULT_PHASE
            level = int(parts[2]) if len(parts) > 2 and parts[2] else DEFAULT_LEVEL
        except ValueError:
            raise ValueError(f"편성 형식 오류 '{token}': {_SQUAD_FORMAT}") from None
        if head.startswith("char_"):
            cid = head
        else:
            if names is None:
                names = names_loader()
            cid = names.resolve(head)
        squad.append(ClearSquadMember(char_id=cid, skill_slot=slot, phase=phase, level=level))
    if not squad:
        raise ValueError(f"편성이 비어 있습니다: {_SQUAD_FORMAT}")
    return squad


def _load_operator_names():
    from src.core.operator_names import OperatorNameIndex

    return OperatorNameIndex.load()


def _squad_loadout_problems(squad: list[ClearSquadMember], loadout_by_id: dict) -> list[str]:
    problems: list[str] = []
    for m in squad:
        if m.loadout_id in loadout_by_id:
            continue
        slots = sorted(
            lid.rsplit("#S", 1)[1] for lid in loadout_by_id if lid.startswith(f"{m.char_id}#S")
        )
        if slots:
            problems.append(f"{m.char_id}: 스킬 슬롯 S{m.skill_slot} 없음 (사용 가능: {', '.join('S' + x for x in slots)})")
        else:
            problems.append(f"{m.char_id}: 알 수 없는 오퍼레이터")
    return problems


def _cmd_model_eval(args: argparse.Namespace) -> int:
    from src.ml.active_learner import ActiveLearningController

    try:
        squad = _parse_squad_arg(args.squad, names_loader=_load_operator_names)
        stage = StageRepository().load_stage(args.stage)
    except (ValueError, LookupError, RuntimeError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    loadout_engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    ctrl = ActiveLearningController(loadout_engine, StageRepository(), _model_manager(args))
    problems = _squad_loadout_problems(squad, ctrl.loadout_by_id)
    if problems:
        print("오류: 편성에 사용할 수 없는 멤버가 있습니다.\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    evaluation, _rec, _placements = ctrl.evaluate_custom_squad(stage, squad)
    print(f"스테이지: {stage.code} ({stage.stage_id}) | 편성 {len(squad)}명")
    print(f"  클리어 확률: {evaluation.clear_prob:.1%}")
    print(f"  불확실성: {evaluation.uncertainty:.3f}")
    print(f"  병목 게이트: {evaluation.bottleneck_gate_name} (마진 {evaluation.bottleneck_margin:+.3f})")
    print(f"  {'게이트':<20} {'비율':>7} {'마진':>8}  활성")
    for g in evaluation.gates:
        print(f"  {g.gate_name:<20} {g.ratio:>7.3f} {g.margin:>+8.3f}  {'O' if g.active else '-'}")
    return 0


def _cmd_model_reset(args: argparse.Namespace) -> int:
    mgr = _model_manager(args)
    mgr.reset_to_physics_prior()
    print(f"모델을 물리 사전분포로 초기화했습니다 (체크포인트 삭제: {mgr.model_path})")
    return 0


def _cmd_info(_args: argparse.Namespace) -> int:
    lock_data = load_lock(LOCK_FILE)
    print("=== Lock 정보 (gamedata.lock.json) ===")
    print(f"  Repo:        {lock_data['repo']} ({lock_data.get('branch', 'master')})")
    print(f"  Server:      {lock_data.get('server')} (configured: {', '.join(get_configured_servers(lock_data))})")
    cached_srvs = list_cached_servers()
    print(f"  Cached:      {', '.join(cached_srvs) if cached_srvs else '(없음)'}")
    print(f"  Commit SHA:  {lock_data.get('commit_sha')}")
    print(f"  Committed:   {lock_data.get('committed_at')}")
    print(f"  Files:       {len(lock_data.get('files', []))}")

    try:
        _, metadata = load_artifacts(ARTIFACTS_DIR)
    except FileNotFoundError:
        print("\n=== Artifacts ===\n  아직 생성되지 않았습니다. `python -m src.main build`를 실행하세요.")
        return 0

    print("\n=== Artifacts 정보 (artifacts/metadata.json) ===")
    print(f"  Schema:      {metadata.schema_version}")
    print(f"  Commit SHA:  {metadata.commit_sha}")
    print(f"  Operators:   {metadata.operator_count}")
    print(f"  Vector Dim:  {metadata.total_dimensions}")
    print("  Stat Groups:")
    for g_name, feats in metadata.stat_groups.items():
        w = metadata.group_weights.get(g_name, 1.0)
        print(f"    - {g_name} (weight={w}): {', '.join(feats)}")
    print(
        f"    - role (weight={metadata.group_weights.get('role', 1.0)}): "
        f"{len(metadata.categorical_features)} one-hot dims"
    )
    print(f"  Log Scaled:  {', '.join(metadata.log_features)}")
    in_sync = metadata.commit_sha == lock_data.get("commit_sha")
    print(f"  Lock 일치:   {'YES' if in_sync else 'NO (재빌드 필요)'}")
    return 0


def _cmd_surface(args: argparse.Namespace) -> int:
    engine = SurfaceEngine.from_artifacts(ARTIFACTS_DIR)
    try:
        src_op, matches = engine.find_closest_surfaces(
            args.operator,
            top_k=args.top_k,
            source_phase=args.source_phase,
            target_phase=args.target_phase,
            profession=args.profession,
            rarity=args.rarity,
            same_profession=args.same_profession,
            exclude_same_profession=args.diff_profession,
        )
    except (OperatorLookupError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    prof_kr = PROFESSION_LABELS.get(src_op.profession, src_op.profession)
    print(
        f"[일반 모드: 면 vs 면] 기준: {src_op.name} ({src_op.rarity}★ {prof_kr}, {src_op.char_id})\n"
    )
    print(
        f"{'순위':>4}  {'근접도':>7}  {'거리':>6}  {'기준 매칭 지점':<20}  "
        f"{'대상 오퍼레이터':<16}  {'대상 매칭 지점':<20}  {'직군':<8}"
    )
    print("-" * 98)
    for rank, m in enumerate(matches, start=1):
        p_kr = PROFESSION_LABELS.get(m.target.operator.profession, m.target.operator.profession)
        print(
            f"{rank:>4}  {m.closeness:>7.4f}  {m.distance:>6.3f}  {m.source.label:<20}  "
            f"{m.target.operator.name:<16}  {m.target.label:<20}  {p_kr:<8}"
        )
    return 0


def _cmd_match(args: argparse.Namespace) -> int:
    engine = SurfaceEngine.from_artifacts(ARTIFACTS_DIR)
    try:
        src_pt, matches = engine.match_point_to_surfaces(
            args.operator,
            phase=args.phase,
            level=args.level,
            trust=args.trust,
            top_k=args.top_k,
            target_phase=args.target_phase,
            profession=args.profession,
            rarity=args.rarity,
            same_profession=args.same_profession,
            exclude_same_profession=args.diff_profession,
        )
    except (OperatorLookupError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    s = src_pt.stats
    print(
        f"[고급 모드: 점 vs 면] 기준 상태: {src_pt.operator.name} ({src_pt.label})\n"
        f"  HP {s['hp']:.0f} / ATK {s['atk']:.0f} / DEF {s['defense']:.0f} / "
        f"RES {s['magic_resistance']:g} / DPS {s['dps_raw']:.1f} / Cost {s['cost']:.0f} / "
        f"Block {s['block_cnt']:.0f} / Range {s['range_tiles']:.0f}\n"
    )
    if matches:
        best = matches[0]
        print(
            f"=> '{src_pt.operator.name} ({src_pt.label})' 상태는 "
            f"'{best.target.operator.name} ({best.target.label})'와 가장 비슷합니다 "
            f"(근접도 {best.closeness:.4f}, 거리 {best.distance:.3f}).\n"
        )
    print(
        f"{'순위':>4}  {'근접도':>7}  {'거리':>6}  {'대상 오퍼레이터':<16}  "
        f"{'매칭 상태':<20}  {'레어':>4}  {'HP':>5}  {'ATK':>5}  {'DEF':>4}"
    )
    print("-" * 88)
    for rank, m in enumerate(matches, start=1):
        ts = m.target.stats
        print(
            f"{rank:>4}  {m.closeness:>7.4f}  {m.distance:>6.3f}  {m.target.operator.name:<16}  "
            f"{m.target.label:<20}  {m.target.operator.rarity:>3}★  "
            f"{ts['hp']:>5.0f}  {ts['atk']:>5.0f}  {ts['defense']:>4.0f}"
        )
    return 0


def _cmd_combat(args: argparse.Namespace) -> int:
    engine = SimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    try:
        _, a = engine.resolve_operator(args.operator_a)
        _, b = engine.resolve_operator(args.operator_b)
    except OperatorLookupError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    frag = args.fragile / 100.0
    elem_frag = args.elemental_fragile / 100.0
    ca = evaluate_loadout_cycle(
        a,
        skill_slot=args.skill_a,
        enemy_def=args.enemy_def,
        enemy_res=args.enemy_res,
        fragile_pct=frag,
        elemental_fragile_pct=elem_frag,
    )
    cb = evaluate_loadout_cycle(
        b,
        skill_slot=args.skill_b,
        enemy_def=args.enemy_def,
        enemy_res=args.enemy_res,
        fragile_pct=frag,
        elemental_fragile_pct=elem_frag,
    )
    ea, eb = ca.active, cb.active
    ia, ib = ca.inactive, cb.inactive
    print(
        f"[실전 전투 비교] 적 DEF={args.enemy_def:g}, RES={args.enemy_res:g}, "
        f"취약={args.fragile:g}%, 원소취약={args.elemental_fragile:g}%\n"
        f"  A: {a.name} [{ea.skill_name}] ({ca.archetype})\n"
        f"  B: {b.name} [{eb.skill_name}] ({cb.archetype})\n"
    )
    print(f"{'지표':<26}  {a.name:>18}  {b.name:>18}")
    print("-" * 66)
    print(f"{'활성 속성':<26}  {ea.damage_type:>18}  {eb.damage_type:>18}")
    print(
        f"{'평시(비활성) 단일 DPS':<26}  "
        f"{('공격불가' if not ia.can_attack else f'{ia.inactive_single_dps:.1f}'):>18}  "
        f"{('공격불가' if not ib.can_attack else f'{ib.inactive_single_dps:.1f}'):>18}"
    )
    print(f"{'활성 타당 ATK':<26}  {ea.active_atk_per_hit:>18.0f}  {eb.active_atk_per_hit:>18.0f}")
    print(
        f"{'1타 피해 (DPH)':<26}  "
        f"{(f'{ea.hit_damage:.1f}' + (' [5%]' if ea.hit_scratch_floor else '')):>18}  "
        f"{(f'{eb.hit_damage:.1f}' + (' [5%]' if eb.hit_scratch_floor else '')):>18}"
    )
    print(
        f"{'연사 × 타겟':<26}  "
        f"{f'{ea.hit_count}연 × {ea.max_targets}타겟':>18}  "
        f"{f'{eb.hit_count}연 × {eb.max_targets}타겟':>18}"
    )
    print(f"{'활성 단일 DPS (30FPS)':<26}  {ea.single_target_dps:>18.1f}  {eb.single_target_dps:>18.1f}")
    print(f"{'활성 다수 타겟 DPS':<26}  {ea.multi_target_dps:>18.1f}  {eb.multi_target_dps:>18.1f}")
    print(f"{'사이클 평균 단일 DPS':<26}  {ca.cycle_single_dps:>18.1f}  {cb.cycle_single_dps:>18.1f}")
    print(f"{'사이클 평균 다수 DPS':<26}  {ca.cycle_multi_dps:>18.1f}  {cb.cycle_multi_dps:>18.1f}")
    print(
        f"{'첫발동 / 주기 (가동률)':<26}  "
        f"{f'{ca.first_cast_sec:.1f}s / {ca.cycle_sec:.1f}s ({ca.uptime*100:.0f}%)':>18}  "
        f"{f'{cb.first_cast_sec:.1f}s / {cb.cycle_sec:.1f}s ({cb.uptime*100:.0f}%)':>18}"
    )
    print(
        f"{'스킬 화력 의존도':<26}  "
        f"{f'{ca.skill_dps_dependency*100:.0f}%':>18}  "
        f"{f'{cb.skill_dps_dependency*100:.0f}%':>18}"
    )
    print(
        f"{'평시→활성 저지':<26}  "
        f"{f'{ia.inactive_block} -> {ea.active_block}':>18}  "
        f"{f'{ib.inactive_block} -> {eb.active_block}':>18}"
    )
    print(f"{'활성 HP / DEF / RES':<26}  {f'{ea.active_hp:.0f}/{ea.active_def:.0f}/{ea.active_res:.0f}':>18}  {f'{eb.active_hp:.0f}/{eb.active_def:.0f}/{eb.active_res:.0f}':>18}")
    if ca.token is not None or cb.token is not None:
        ta = f"{ca.token.name}({ca.token.cycle_dps:.0f})" if ca.token else "-"
        tb = f"{cb.token.name}({cb.token.cycle_dps:.0f})" if cb.token else "-"
        print(f"{'소환물/장치 (사이클DPS)':<26}  {ta:>18}  {tb:>18}")
        print(f"{'본체+소환물 합산 DPS':<26}  {ca.combined_cycle_dps:>18.1f}  {cb.combined_cycle_dps:>18.1f}")
    return 0


def _cmd_loadout(args: argparse.Namespace) -> int:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    try:
        src_lo, matches = engine.find_similar(
            args.operator,
            skill_slot=args.skill,
            top_k=args.top_k,
            mode=args.mode,
            exclude_same_operator=not args.include_same_operator,
            profession=args.profession,
            rarity=args.rarity,
            same_profession=args.same_profession,
            exclude_same_profession=args.diff_profession,
        )
    except OperatorLookupError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    op = src_lo.operator
    cyc = src_lo.cycle
    inact = cyc.inactive
    ev = cyc.active
    prof_kr = PROFESSION_LABELS.get(op.profession, op.profession)
    caps = ", ".join(src_lo.capabilities) if src_lo.capabilities else "-"
    off_txt = "공격불가" if not inact.can_attack else f"{inact.inactive_single_dps:.0f}"
    tok_str = ""
    if cyc.token is not None:
        tk = cyc.token
        tok_str = (
            f"  유틸리티: {tk.name} [{tk.kind}] HP {tk.active_hp:.0f} / DEF {tk.active_def:.0f} / "
            f"저지 {tk.block_cnt} / 코스트 {tk.cost}"
            + (f" / DPS {tk.cycle_dps:.0f} (활성 {tk.active_dps:.0f})" if tk.can_attack else "")
            + f" | 합산DPS {cyc.combined_cycle_dps:.0f}\n"
        )
    print(
        f"[로드아웃 유사도] 기준: {src_lo.display_name} [{src_lo.loadout_id}] ({cyc.archetype})\n"
        f"  {op.rarity}★ {prof_kr} | 활성속성 {ev.damage_type} | "
        f"평시DPS {off_txt} -> 활성DPS {ev.single_target_dps:.0f} (다수 {ev.multi_target_dps:.0f}) | "
        f"사이클DPS {cyc.cycle_single_dps:.0f} (의존도 {cyc.skill_dps_dependency*100:.0f}%)\n"
        f"  첫발동 {cyc.first_cast_sec:.1f}s / 주기 {cyc.cycle_sec:.1f}s (지속 {cyc.active_duration_sec:.1f}s · 가동률 {cyc.uptime*100:.0f}%) | "
        f"저지 {inact.inactive_block}->{ev.active_block} / 사거리 {ev.active_range_tiles}칸\n"
        f"{tok_str}"
        f"  단독 전술 태그: {caps}\n"
        f"  모드: {args.mode} (Top {len(matches)})\n"
    )
    print(
        f"{'순위':>4}  {'유사도':>7}  {'화력':>6}  {'생존':>6}  {'운영':>6}  {'스킬':>6}  "
        f"{'오퍼레이터':<14}  {'장착 스킬':<18}  {'레어':>4}  {'직군':<8}"
    )
    print("-" * 106)
    for rank, match in enumerate(matches, start=1):
        lo = match.loadout
        cop = lo.operator
        p_kr = PROFESSION_LABELS.get(cop.profession, cop.profession)
        gs = match.group_similarities
        print(
            f"{rank:>4}  {match.cosine_similarity:>7.4f}  "
            f"{gs.get('offense', 0.0):>6.3f}  {gs.get('survivability', 0.0):>6.3f}  "
            f"{gs.get('utility', 0.0):>6.3f}  {gs.get('skill', 0.0):>6.3f}  "
            f"{cop.name:<14}  {lo.skill_short_label:<18}  {cop.rarity:>3}★  {p_kr:<8}"
        )
    return 0


def _cmd_stage_info(args: argparse.Namespace) -> int:
    repo = StageRepository()
    try:
        st = repo.load_stage(args.stage)
    except (LookupError, ValueError, RuntimeError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    t = st.tiles
    e = st.enemies
    print(f"=== 스테이지 정보: {st.code} {st.name} [{st.stage_id}] ===")
    print(
        f"  권장 레벨: {st.danger_level or '-'} | 레벨ID: {st.level_id}\n"
        f"  배치 상한: {st.character_limit}명 | 방어선 HP: {st.max_life_point} | "
        f"초기 코스트: {st.initial_cost} (최대 {st.max_cost}, 회복 {st.cost_increase_time:g}초/1DP)"
    )
    print(
        f"\n[타일 구성 ({t.cols}x{t.rows}, 총 {t.total_tiles}칸)]"
    )
    print(
        f"  배치 가능: {t.total_deployable}칸 (근거리 {t.melee_tiles} [{t.melee_ratio*100:.0f}%] / "
        f"원거리 {t.ranged_tiles} [{t.ranged_ratio*100:.0f}%] / 겸용 {t.all_buildable_tiles})\n"
        f"  특수 타일: 구멍 {t.hole_tiles} | 위험(독/용암 등) {t.hazard_tiles} | "
        f"버프/특수 {t.buff_tiles} | 출현 {t.spawn_tiles} -> 방어 {t.goal_tiles} | "
        f"이동경로 {st.route_count}개 (비행 {st.fly_route_count})"
    )
    print(f"\n[적 웨이브 & 스탯 분포 (총 {e.total_enemies}체)]")
    print(
        f"  등급/특성: 보스 {e.boss_count} | 정예 {e.elite_count} | 비행 {e.aerial_count} | "
        f"원거리 {e.ranged_enemy_count} | 은신 {e.stealth_count} | 침묵대상 {e.silenceable_enemy_count} | "
        f"마법딜 {e.arts_enemy_count} | 원소손상 {e.elemental_enemy_count} | 쌍방탱커 {e.dual_tank_count}\n"
        f"  방어력(DEF): 평균 {e.avg_def:.0f} / P90 {e.p90_def:.0f} / 최대 {e.max_def:.0f}\n"
        f"  마법저항(RES): 평균 {e.avg_res:.0f} / P90 {e.p90_res:.0f} / 최대 {e.max_res:.0f}\n"
        f"  위협도: 최대 HP {e.max_hp:,.0f} | 최대 ATK {e.max_atk:,.0f} | "
        f"최대 스폰속도 {e.peak_spawn_rate:.2f}/s | 초반 25초 러시 {e.early_rush_count}체"
    )

    if e.entries:
        print(f"\n[주요 등장 적 (상위 {min(args.max_enemies, len(e.entries))}종)]")
        print(
            f"{'등급':<6}  {'수량':>4}  {'이동':<4}  {'HP':>8}  {'ATK':>6}  {'DEF':>5}  {'RES':>4}  {'무게':>3}  {'이름 / 주요 기믹'}"
        )
        print("-" * 92)
        for ent in e.entries[: args.max_enemies]:
            tag_s = f" [{', '.join(ent.gimmick_tags[:3])}]" if ent.gimmick_tags else ""
            print(
                f"{ent.level_type:<6}  {ent.count:>4}  {ent.motion:<4}  "
                f"{ent.max_hp:>8.0f}  {ent.atk:>6.0f}  {ent.defense:>5.0f}  "
                f"{ent.magic_resistance:>4.0f}  {ent.mass_level:>3}  {ent.name}{tag_s}"
            )

        # Print official handbook abilityList for bosses & enemies with special gimmicks
        notable = [ent for ent in e.entries if ent.abilities][:6]
        if notable:
            print("\n[적 특수 기믹 상세 (enemy_handbook_table)]")
            for ent in notable:
                races_s = f" ({'/'.join(ent.races)})" if ent.races else ""
                print(f"  ● {ent.name} [{ent.level_type}]{races_s} | 목표HP -{ent.life_point_reduce}")
                for ab in ent.abilities:
                    if ab.text_format == "TITLE":
                        print(f"      ▸ {ab.text}")
                    elif ab.text_format == "SILENCE":
                        print(f"      - [침묵 가능] {ab.text}")
                    else:
                        print(f"      - {ab.text}")
    return 0


def _cmd_recommend(args: argparse.Namespace) -> int:
    loadout_engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    store = ClearRecordStore(Path(args.records_file) if args.records_file else None)
    recommender = StageRecommender(loadout_engine, clear_store=store)
    try:
        report = recommender.recommend(
            args.stage,
            top_k=args.top_k,
            squad_size=args.squad_size,
            unique_operators=not args.include_same_operator,
        )
    except (LookupError, ValueError, RuntimeError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    st = report.stage
    t = st.tiles
    e = st.enemies
    print(f"=== 스테이지 추천 분석: {st.code} {st.name} [{st.stage_id}] ===")
    print(
        f"  타일: 근거리 {t.melee_tiles} ({t.melee_ratio*100:.0f}%) / 원거리 {t.ranged_tiles} ({t.ranged_ratio*100:.0f}%) / "
        f"배치상한 {st.character_limit} / 초기DP {st.initial_cost}"
    )
    print(
        f"  적군: 총 {e.total_enemies}체 (보스 {e.boss_count}, 정예 {e.elite_count}, 비행 {e.aerial_count}, "
        f"은신 {e.stealth_count}) | DEF 평균 {e.avg_def:.0f} (P90 {e.p90_def:.0f}) / "
        f"RES 평균 {e.avg_res:.0f} (P90 {e.p90_res:.0f})"
    )
    print(
        f"  클리어 학습 반영: 직접 {report.clear_record_count_direct}건 / 전체 {report.clear_record_count_total}건 "
        f"(학습 가중치 α={report.learned_blend_alpha:.2f})\n"
    )

    print(f"[추천 로드아웃 Top {len(report.top_loadouts)}]")
    print(
        f"{'순위':>4}  {'총점':>6}  {'물리':>5}  {'학습':>5}  {'역할':<10}  "
        f"{'오퍼레이터':<14}  {'스킬':<16}  {'실전DPS':>7}  {'추천 근거'}"
    )
    print("-" * 114)
    for rank, rec in enumerate(report.top_loadouts, start=1):
        lo = rec.loadout
        reasons_txt = " · ".join(rec.reasons) if rec.reasons else "-"
        print(
            f"{rank:>4}  {rec.total_score:>6.3f}  {rec.physics_score:>5.3f}  {rec.learned_score:>5.3f}  "
            f"{rec.primary_role:<10}  {lo.operator.name:<14}  {lo.skill_short_label:<16}  "
            f"{rec.live_single_dps:>7.0f}  {reasons_txt}"
        )

    if not args.no_squad and report.recommended_squad:
        print(f"\n[역할 균형 추천 편성 ({len(report.recommended_squad)}인)]")
        print(
            f"{'역할':<10}  {'총점':>6}  {'오퍼레이터':<14}  {'장착 스킬':<18}  {'레어':>4}  {'근거'}"
        )
        print("-" * 96)
        for rec in report.recommended_squad:
            lo = rec.loadout
            reasons_txt = " · ".join(rec.reasons[:2]) if rec.reasons else "-"
            print(
                f"{rec.primary_role:<10}  {rec.total_score:>6.3f}  {lo.operator.name:<14}  "
                f"{lo.skill_short_label:<18}  {lo.operator.rarity:>3}★  {reasons_txt}"
            )
    return 0


def _cmd_clear_add(args: argparse.Namespace) -> int:
    loadout_engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    store = ClearRecordStore(Path(args.records_file) if args.records_file else None)

    try:
        stage_meta = repo.resolve_stage_meta(args.stage)
    except (LookupError, ValueError, RuntimeError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    members: list[ClearSquadMember] = []
    seen_char_ids: set[str] = set()
    resolved_labels: list[str] = []

    for token in args.loadouts:
        try:
            _, lo = loadout_engine.resolve_loadout(token)
        except OperatorLookupError as exc:
            print(f"오류 (편성 '{token}'): {exc}", file=sys.stderr)
            return 1
        cid = lo.operator.char_id
        if cid in seen_char_ids:
            continue
        seen_char_ids.add(cid)
        members.append(
            ClearSquadMember(
                char_id=cid,
                skill_slot=lo.skill_slot,
                phase=lo.operator.max_phase,
                level=lo.operator.max_level,
            )
        )
        resolved_labels.append(f"{lo.operator.name} S{lo.skill_slot}")

    record = ClearRecord(
        stage_id=str(stage_meta["stageId"]),
        stage_code=str(stage_meta.get("code") or stage_meta["stageId"]),
        squad=members,
        stars=args.stars,
        challenge_mode=args.cm,
        auto_stable=not args.unstable,
        source=args.source,
        notes=args.notes,
        contributor_id=getattr(args, "contributor", None) or "local",
        contributor_name=getattr(args, "contributor_name", None) or "",
    )
    saved = store.add(record)
    print(
        f"[저장 완료] id={saved.record_id} | 제출자={saved.contributor_id} | 스테이지={saved.stage_code} ({saved.stage_id}) | "
        f"{saved.stars}★{' [강습]' if saved.challenge_mode else ''} | 가중치={saved.quality_weight():.2f}"
    )
    print(f"  편성 ({len(members)}인): {', '.join(resolved_labels)}")
    print(f"  샤드 파일: {store.shard_path_for(saved.contributor_id)}")
    return 0


def _cmd_clear_list(args: argparse.Namespace) -> int:
    store = ClearRecordStore(Path(args.records_file) if args.records_file else None)
    records = (
        store.filter_by_stage(args.stage, include_excluded=True)
        if args.stage
        else store.load_all(include_excluded=True, contributor_id=getattr(args, "contributor", None))
    )
    if not records:
        print(f"저장된 클리어 기록이 없습니다. ({store.path})")
        return 0

    name_map: dict[str, str] = {}
    try:
        bundle, _ = load_artifacts(ARTIFACTS_DIR)
        name_map = {op.char_id: op.name for op in bundle.operators}
    except Exception:
        pass

    reg = store.load_trust_registry()
    print(f"=== 저장된 클리어 기록 ({len(records)}건) [{store.path}] ===")
    for r in records:
        squad_txt = ", ".join(
            f"{name_map.get(m.char_id, m.char_id)} S{m.skill_slot}"
            for m in r.squad
        )
        tr = store.get_contributor_trust(r.contributor_id, registry=reg)
        tr_tag = "" if tr.status == "trusted" else f" [{tr.status.upper()}]"
        flags = f"{r.stars}★" + (" 강습" if r.challenge_mode else "") + ("" if r.auto_stable else " 불안정")
        print(
            f"  [{r.record_id}] {r.stage_code:<8} | {r.contributor_id}{tr_tag} | {flags} | "
            f"{len(r.squad)}인 (w={r.quality_weight():.2f}) | {squad_txt}"
        )
        if r.notes:
            print(f"     메모: {r.notes}")
    return 0


def _cmd_clear_delete(args: argparse.Namespace) -> int:
    store = ClearRecordStore(Path(args.records_file) if args.records_file else None)
    if store.delete(args.record_id):
        print(f"[삭제 완료] id={args.record_id}")
        return 0
    print(f"오류: 기록을 찾을 수 없습니다: '{args.record_id}'", file=sys.stderr)
    return 1


def _cmd_clear_export(args: argparse.Namespace) -> int:
    store = ClearRecordStore(Path(args.records_file) if args.records_file else None)
    out_p = Path(args.output)
    bundle = store.export_bundle(
        out_p,
        contributor_id=args.contributor,
        include_all_trusted=args.all_trusted,
    )
    print(
        f"[익스포트 완료] {out_p} | 제출자={bundle.contributor_id} ({bundle.contributor_name}) | "
        f"기록 {bundle.record_count}건 | SHA-256={bundle.sha256[:16]}..."
    )
    return 0


def _cmd_clear_import(args: argparse.Namespace) -> int:
    store = ClearRecordStore(Path(args.records_file) if args.records_file else None)
    try:
        rep = store.import_bundle(
            Path(args.input),
            contributor_override=args.contributor,
            default_status="quarantined" if args.quarantine else "trusted",
            allow_blocked=args.allow_blocked,
        )
    except Exception as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    print(f"[임포트 완료] 배치ID={rep.batch_id} | {rep.summary_kr}")
    if rep.contributor_ids:
        print(f"  반영 제출자: {', '.join(rep.contributor_ids)}")
    return 0


def _cmd_copilot_import(args: argparse.Namespace) -> int:
    import json
    import uuid

    from src.ml.copilot import parse_copilot
    from src.core.operator_names import OperatorNameIndex

    names = OperatorNameIndex.load()
    repo = StageRepository()
    store = ClearRecordStore(Path(args.records_file) if args.records_file else None)
    local_ids = {"", "local", store.get_local_profile().contributor_id}
    batch_id = f"imp_{uuid.uuid4().hex[:8]}"  # same scheme as ClearRecordStore.import_bundle
    imported = 0
    skipped = 0
    for fname in args.files:
        try:
            data = json.loads(Path(fname).read_text(encoding="utf-8"))
            rec = parse_copilot(data, names=names, stage_repo=repo)
            # Duplicate = same contributor + same content hash + identical placements
            # (content_hash ignores placements, so different routes for one squad are kept).
            chash = rec.content_hash()
            if any(
                e.contributor_id in local_ids and e.content_hash() == chash and e.placements == rec.placements
                for e in store.load_all(include_excluded=True)
            ):
                skipped += 1
                print(f"중복 건너뜀: {fname}")
                continue
            store.add(rec.model_copy(update={"import_batch_id": batch_id}))
        except (OSError, ValueError, LookupError, RuntimeError) as exc:
            print(f"오류 ({fname}): {exc}", file=sys.stderr)
            continue
        imported += 1
        print(f"가져옴: {fname} -> {rec.stage_code} 편성 {len(rec.squad)}명, 배치 {len(rec.placements)}건")
    print(f"총 {imported}/{len(args.files)}개 파일 가져오기 완료 | 중복 건너뜀 {skipped}건")
    return 0 if imported or skipped else 1


def _parse_place_arg(token: str, order: int) -> ClearPlacement:
    try:
        cid, sep, rest = token.partition("@")
        if not sep or not cid:
            raise ValueError
        row, col, direction = (int(v) for v in rest.split(","))
        if direction not in (0, 1, 2, 3):
            raise ValueError
    except ValueError:
        raise ValueError(f"--place 형식 오류 '{token}': {_PLACE_FORMAT}, 방향 0=우 1=하 2=좌 3=상") from None
    return ClearPlacement(char_id=cid, row=row, col=col, direction=direction, order=order)


def _cmd_zoot_ingest(args: argparse.Namespace) -> int:
    import json

    from src.ml.zoot_ingest import ingest_zoot_store

    summary = ingest_zoot_store(
        args.store,
        out_path=args.output,
        exclusions_path=args.exclusions,
        verify_tiles=not args.no_verify_tiles,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_copilot_export(args: argparse.Namespace) -> int:
    import json

    from src.ml.copilot import export_copilot
    from src.core.operator_names import OperatorNameIndex

    try:
        names = OperatorNameIndex.load()
        stage = StageRepository().load_stage(args.stage)
        squad = _parse_squad_arg(args.squad, names_loader=lambda: names)
        placements = [_parse_place_arg(tok, order) for order, tok in enumerate(args.place or [])]
        loadout_engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
        problems = _squad_loadout_problems(
            squad, {lo.loadout_id: lo for lo in loadout_engine.bundle.loadouts}
        )
        if problems:
            print("오류: 편성에 사용할 수 없는 멤버가 있습니다.\n  " + "\n  ".join(problems), file=sys.stderr)
            return 1
        data = export_copilot(stage, squad, placements, names=names)
    except (ValueError, LookupError, RuntimeError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(data, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
        print(f"MAA copilot JSON 저장: {args.output}")
    else:
        print(text)
    return 0


def _cmd_build_names(args: argparse.Namespace) -> int:
    from src.core.operator_names import NAMES_ARTIFACT, build_operator_names

    out = Path(args.output) if args.output else NAMES_ARTIFACT
    count = build_operator_names(out)
    print(f"오퍼레이터 이름 맵 생성: {count}명 -> {out}")
    return 0


def _cmd_clear_contributors(args: argparse.Namespace) -> int:
    store = ClearRecordStore(Path(args.records_file) if args.records_file else None)
    items = store.list_contributors()
    if not items:
        print(f"등록된 제출자 샤드가 없습니다. ({store.path})")
        return 0
    print(f"=== 제출자별 클리어 데이터 샤드 ({len(items)}명) [{store.path}] ===")
    print(f"{'제출자ID':<20}  {'이름':<12}  {'상태':<11}  {'가중치':>5}  {'기록(성공/실패)':>14}  {'이상진단':<8}  {'사유'}")
    print("-" * 100)
    for c in items:
        cnt_s = f"{c.total_records} ({c.clear_count}/{c.fail_count})"
        print(
            f"{c.contributor_id:<20}  {c.display_name:<12}  {c.status:<11}  {c.trust_weight:>5.2f}  "
            f"{cnt_s:>14}  {c.suspect_label:<8}  {c.reason or '-'}"
        )
    return 0


def _cmd_clear_trust(args: argparse.Namespace) -> int:
    store = ClearRecordStore(Path(args.records_file) if args.records_file else None)
    if args.purge:
        removed = store.block_and_purge_contributor(
            args.contributor_id,
            purge_shard=True,
            reason=args.reason or "CLI 차단 및 샤드 영구 삭제",
        )
        print(f"[차단·삭제 완료] 제출자={args.contributor_id} | 삭제된 기록 {removed}건 (향후 임포트 자동 차단)")
        return 0
    ent = store.set_contributor_trust(
        args.contributor_id,
        status=args.status,
        trust_weight=args.weight,
        reason=args.reason,
    )
    print(
        f"[신뢰 정책 갱신] 제출자={ent.contributor_id} | 상태={ent.status} | 가중치={ent.trust_weight:.2f} | 사유={ent.reason or '-'}"
    )
    return 0


def _cmd_clear_rollback_batch(args: argparse.Namespace) -> int:
    store = ClearRecordStore(Path(args.records_file) if args.records_file else None)
    removed = store.rollback_import_batch(args.batch_id)
    print(f"[배치 롤백 완료] batch_id={args.batch_id} | 제거된 기록 {removed}건")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    import json
    from src.ml.evaluation import (
        BaseRateModel,
        PopularityRanker,
        SimplexOutcomeModel,
        StageRecommenderRanker,
        report_to_jsonable,
        run_scoreboard,
    )

    store = ClearRecordStore(Path(args.records_file) if args.records_file else None)
    records, weights = store.load_for_training()
    loadout_engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    stage_repo = StageRepository()
    if args.cached_only:
        records = [
            r for r in records
            if stage_repo.is_stage_cached(r.stage_id) or stage_repo.is_stage_cached(r.stage_code)
        ]
    if args.max_stages and int(args.max_stages) > 0:
        # Keep stages with the most records (plus all stages containing failure records)
        by_st: dict[str, list[ClearRecord]] = {}
        for r in records:
            by_st.setdefault(r.stage_id, []).append(r)
        ranked_stages = sorted(
            by_st.keys(),
            key=lambda sid: (0 if any(not r.cleared for r in by_st[sid]) else 1, -len(by_st[sid]), sid),
        )
        kept_stages = set(ranked_stages[: int(args.max_stages)])
        records = [r for r in records if r.stage_id in kept_stages]
    report = run_scoreboard(
        records,
        [
            BaseRateModel(),
            SimplexOutcomeModel(
                loadout_engine,
                stage_repo,
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                cached_only=bool(args.cached_only),
                contributor_weights=weights,
            ),
        ],
        [PopularityRanker(), StageRecommenderRanker(loadout_engine, stage_repo)],
        k=args.k,
    )

    print("=== 스코어보드 (스테이지 단위 교차검증) ===")
    print(f"  기록 {report.n_records}건 / 스테이지 {report.n_stages}개 / 폴드 {report.n_folds}개 / k={report.k}")
    if report.insufficient_data:
        print(f"  데이터 부족: {report.reason} 평가를 건너뜁니다.")
    else:
        if report.n_records < 50:
            print("  주의: 기록이 적어 수치는 참고용입니다.")
        for task, title in (("outcome", "[클리어 확률 예측] brier·log_loss는 낮을수록, accuracy(임계값 0.5)는 높을수록 좋음"), ("ranking", f"[오퍼레이터 추천 순위] recall@{report.k}, 높을수록 좋음")):
            rows = [r for r in report.results if r.task == task]
            print(f"\n{title}")
            for r in rows:
                if r.error == "데이터 부족":
                    print(f"  {r.name:<20} 데이터 부족")
                elif r.error:
                    print(f"  {r.name:<20} 오류: {r.error}")
                else:
                    vals = "  ".join(f"{m}={v:.4f}" for m, v in r.metrics.items())
                    print(f"  {r.name:<20} n={r.n:<4} {vals}")
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report_to_jsonable(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(f"\nJSON 저장: {out}")
    return 0


def _cmd_sync_portraits(args: argparse.Namespace) -> int:
    from src.vision.portrait_matcher import sync_portrait_index

    bundle, _ = load_artifacts(ARTIFACTS_DIR)
    ops = list(bundle.operators)
    print(f"ArknightsGameResource/portrait 동기화 시작 (대상 오퍼레이터 {len(ops)}명)...")

    def _prog(cur: int, tot: int, msg: str) -> None:
        print(f"  [{cur}/{tot}] {msg}")

    summary = sync_portrait_index(
        ops,
        keep_png=bool(args.keep_png),
        progress_cb=_prog,
    )
    print(
        f"[PORTRAIT INDEX BUILT] total={summary.indexed_count}/{summary.total_available} "
        f"(new={summary.newly_downloaded}, reused={summary.reused_count}, failed={summary.failed_count}) "
        f"-> {summary.index_path}"
    )
    return 0


def _cmd_sync_icons(args: argparse.Namespace) -> int:
    from src.core.unit_icons import sync_unit_icons

    only_flags = [bool(args.allies_only), bool(args.enemies_only), bool(args.skills_only)]
    if any(only_flags):
        inc_allies = bool(args.allies_only)
        inc_enemies = bool(args.enemies_only)
        inc_skills = bool(args.skills_only)
    else:
        inc_allies = True
        inc_enemies = True
        inc_skills = True
    print("ArknightsGameResource 인게임 아바타/적/스킬 아이콘 로컬 동기화 시작...")

    def _prog(done: int, tot: int, new_c: int, reuse_c: int, fail_c: int) -> None:
        print(f"  [{done}/{tot}] 신규={new_c}, 캐시재사용={reuse_c}, 미존재/실패={fail_c}", flush=True)

    summary = sync_unit_icons(
        include_allies=inc_allies,
        include_enemies=inc_enemies,
        include_skills=inc_skills,
        workers=int(args.workers),
        force=bool(args.force),
        progress_cb=_prog,
    )
    print(
        f"[UNIT ICONS SYNCED] total={summary.total_requested} "
        f"(allies={summary.ally_count}, enemies={summary.enemy_count}, skills={summary.skill_count}) | "
        f"new={summary.newly_downloaded}, reused={summary.reused_count}, missing={summary.failed_count} | "
        f"time={summary.elapsed_sec:.1f}s -> {summary.avatar_dir}, {summary.enemy_dir}, {summary.skill_dir}"
    )
    return 0


def _cmd_train_placement(args: argparse.Namespace) -> int:
    from src.ml.active_learner import CURATED_BENCHMARK_CODES
    from src.core.config import PLACEMENT_DATASET_FILE, PLACEMENT_MODEL_FILE
    from src.ml.placement_transformer import (
        PlacementModelManager,
        distill_placement_examples_from_simulator,
        load_placement_examples,
        save_placement_examples,
    )

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    dataset_path = Path(args.dataset) if args.dataset else PLACEMENT_DATASET_FILE
    model_path = Path(args.model) if args.model else PLACEMENT_MODEL_FILE

    examples = [] if args.rebuild_dataset else load_placement_examples(dataset_path)
    if not args.dataset and not args.rebuild_dataset:
        zoot_ds = PLACEMENT_DATASET_FILE.parent / "placement_dataset_zoot.jsonl"
        if zoot_ds.is_file():
            examples.extend(load_placement_examples(zoot_ds))
    if args.distill or not examples:
        stages = list(args.stages) if args.stages else list(CURATED_BENCHMARK_CODES)
        print(f"[DISTILL] 시뮬레이터 기반 배치 데이터 생성 시작 ({len(stages)}개 스테이지, max_evals={args.max_evals})...")
        new_examples = distill_placement_examples_from_simulator(
            stages,
            engine,
            repo,
            max_evals_per_stage=int(args.max_evals),
        )
        if args.rebuild_dataset:
            examples = new_examples
            save_placement_examples(examples, dataset_path, append=False)
        else:
            save_placement_examples(new_examples, dataset_path, append=True)
            examples = load_placement_examples(dataset_path)
        n_3s = sum(1 for ex in new_examples if ex.cleared and ex.stars >= 3)
        print(f"[DISTILL DONE] 신규 {len(new_examples)}건 (3★ {n_3s}건) / 누적 {len(examples)}건 -> {dataset_path}")

    if not examples:
        print("오류: 학습할 배치 데이터가 없습니다.", file=sys.stderr)
        return 1

    stage_lookup = {}
    for ex in examples:
        if ex.stage_id not in stage_lookup:
            try:
                st = repo.load_stage(ex.stage_id)
                stage_lookup[st.stage_id] = st
                stage_lookup[st.code.lower()] = st
            except Exception:
                continue
    loadout_by_id = {lo.loadout_id: lo for lo in engine.bundle.loadouts}

    mgr = PlacementModelManager(model_path=model_path)
    summary = mgr.train_from_examples(
        examples,
        stage_lookup,
        loadout_by_id,
        epochs=int(args.epochs),
        lr=float(args.lr),
        batch_size=int(getattr(args, "batch_size", 32) or 32),
    )
    print(
        f"[PLACEMENT TRANSFORMER TRAINED] epochs={summary.epochs} "
        f"examples={summary.total_examples} (expert_3★={summary.expert_examples}) "
        f"loss={summary.initial_loss:.4f}->{summary.final_loss:.4f} "
        f"top1_acc={summary.policy_top1_acc * 100:.1f}% value_mae={summary.value_mae:.2f} "
        f"time={summary.elapsed_sec:.2f}s -> {summary.model_path}"
    )
    return 0


def _cmd_selfplay_tutorials(args: argparse.Namespace) -> int:
    from src.core.config import PLACEMENT_DATASET_FILE, PLACEMENT_MODEL_FILE
    from src.ml.placement_transformer import (
        CLEAN_PREDEFINED_TUTORIAL_STAGE_IDS,
        PlacementModelManager,
        collect_predefined_selfplay_examples,
        load_placement_examples,
        save_placement_examples,
    )

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    dataset_path = Path(args.dataset) if args.dataset else PLACEMENT_DATASET_FILE
    model_path = Path(args.model) if args.model else PLACEMENT_MODEL_FILE

    stage_ids = list(args.stages) if args.stages else list(CLEAN_PREDEFINED_TUTORIAL_STAGE_IDS)
    mgr = PlacementModelManager(model_path=model_path)
    if args.fresh:
        mgr.reset_to_physics_prior()

    loadout_by_id = {lo.loadout_id: lo for lo in engine.bundle.loadouts}
    accumulated = [] if args.rebuild_dataset else load_placement_examples(dataset_path)
    seen_keys: set[tuple[str, tuple[tuple[str, int, int, int], ...]]] = {
        (ex.stage_id, tuple(sorted((u.char_id, u.row, u.col, u.direction) for u in ex.units)))
        for ex in accumulated
    }

    n_rounds = max(1, int(args.rounds))
    for r_idx in range(1, n_rounds + 1):
        print(
            f"\n=== [SELF-PLAY ROUND {r_idx}/{n_rounds}] 대상 {len(stage_ids)}개 고정편성 튜토리얼 "
            f"(beam={args.beam}, rollouts={args.rollouts}, opt_evals={args.opt_evals}) ==="
        )
        new_exs, audits, reports = collect_predefined_selfplay_examples(
            stage_ids,
            engine,
            repo,
            placement_model=mgr,
            beam_width=int(args.beam),
            n_stochastic_rollouts=int(args.rollouts),
            optimizer_max_evals=int(args.opt_evals),
            max_positive_per_stage=int(args.max_pos),
            max_negative_per_stage=int(args.max_neg),
            seed=42 + r_idx * 1000,
        )

        excluded = [a for a in audits if not a.is_clean]
        if excluded and r_idx == 1:
            print(f"[제외된 스테이지 {len(excluded)}개]")
            for ex_a in excluded:
                print(f"  - {ex_a.stage_id} ({ex_a.stage_code} {ex_a.stage_name}): {', '.join(ex_a.exclusion_reasons)}")

        print(
            f"{'스테이지':<12} {'코드':<8} {'카드/선배치':>9} {'시뮬수':>6} "
            f"{'1-shot':>6} {'자가배치':>8} {'최적화':>6} {'3★발견':>6} {'비3★':>5} {'채택':>4} {'최고점':>7}"
        )
        print("-" * 92)
        tot_sims = 0
        oneshot_3s = 0
        rollout_3s = 0
        opt_3s = 0
        for rep in reports:
            tot_sims += rep.total_unique_sims
            if rep.model_oneshot_stars >= 3:
                oneshot_3s += 1
            if rep.model_rollout_best_stars >= 3:
                rollout_3s += 1
            if rep.optimizer_best_stars >= 3:
                opt_3s += 1
            print(
                f"{rep.stage_id:<12} {rep.stage_code:<8} {rep.deployable_cards:>4}/{rep.pre_deployed_count:<4} "
                f"{rep.total_unique_sims:>6} {rep.model_oneshot_stars:>5}★ {rep.model_rollout_best_stars:>7}★ "
                f"{rep.optimizer_best_stars:>5}★ {rep.clears_3star_found:>6} {rep.non_3star_found:>5} "
                f"{rep.examples_kept:>4} {rep.best_total_score:>7.1f}"
            )
        print("-" * 92)
        print(
            f"[ROUND {r_idx} 요약] 클린 스테이지={len(reports)} | 총 고유 시뮬={tot_sims}회 | "
            f"모델 1-shot 3★={oneshot_3s}/{len(reports)} | 자가배치(Beam+샘플) 3★={rollout_3s}/{len(reports)} | "
            f"최적화 포함 3★={opt_3s}/{len(reports)}"
        )

        added_cnt = 0
        for ex in new_exs:
            k = (ex.stage_id, tuple(sorted((u.char_id, u.row, u.col, u.direction) for u in ex.units)))
            if k not in seen_keys:
                seen_keys.add(k)
                accumulated.append(ex)
                added_cnt += 1

        save_placement_examples(accumulated, dataset_path, append=False)
        n_pos_tot = sum(1 for ex in accumulated if ex.cleared and ex.stars >= 3)
        n_neg_tot = len(accumulated) - n_pos_tot
        print(
            f"[DATASET] 신규 고유 샘플 +{added_cnt}건 -> 누적 {len(accumulated)}건 "
            f"(3★ {n_pos_tot}건 / 비3★ {n_neg_tot}건) -> {dataset_path}"
        )

        if not args.no_train and accumulated:
            stage_lookup = {}
            for ex in accumulated:
                if ex.stage_id not in stage_lookup:
                    try:
                        st = repo.load_stage(ex.stage_id)
                        stage_lookup[st.stage_id] = st
                        stage_lookup[st.code.lower()] = st
                    except Exception:
                        continue
            summary = mgr.train_from_examples(
                accumulated,
                stage_lookup,
                loadout_by_id,
                epochs=int(args.epochs),
                lr=float(args.lr),
                reset_before_train=True,
                save_checkpoint=True,
            )
            print(
                f"[TRAIN ROUND {r_idx}] epochs={summary.epochs} examples={summary.total_examples} "
                f"(expert_3★={summary.expert_examples}) loss={summary.initial_loss:.4f}->{summary.final_loss:.4f} "
                f"top1_acc={summary.policy_top1_acc * 100:.1f}% value_mae={summary.value_mae:.2f} "
                f"time={summary.elapsed_sec:.1f}s -> {summary.model_path}"
            )

    return 0


def _cmd_is_draft(args: argparse.Namespace) -> int:
    from src.roguelike.roguelike_copilot import (
        PROFESSION_KR_LABELS,
        DraftSquadMember,
        RoguelikeDraftCopilot,
    )

    repo = StageRepository()
    rl_tbl = repo.get_roguelike_table()
    if rl_tbl is None:
        print("오류: roguelike_topic_table.json이 없습니다. 먼저 sync를 실행해주세요.", file=sys.stderr)
        return 1

    topic_id = args.topic
    if not topic_id:
        for sq in args.stage:
            info = repo.get_roguelike_stage_info(sq)
            if info is not None:
                topic_id = info.topic_id
                break
    if not topic_id:
        print("오류: 통합전략 테마(--topic)를 판별할 수 없습니다. IS 스테이지 코드(예: IS5-1-1) 또는 --topic rogue_4를 지정하세요.", file=sys.stderr)
        return 1

    # Normalize Korean / English ticket profession tokens
    kr_to_prof = {
        "전체": "ALL",
        "뱅가드": "PIONEER",
        "가드": "WARRIOR",
        "디펜더": "TANK",
        "스나이퍼": "SNIPER",
        "캐스터": "CASTER",
        "메딕": "MEDIC",
        "서포터": "SUPPORT",
        "스페셜": "SPECIAL",
        "스페셜리스트": "SPECIAL",
    }
    ticket_profs = [kr_to_prof.get(t.strip(), t.strip().upper()) for t in args.ticket]

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    copilot = RoguelikeDraftCopilot(engine, repo)

    # Resolve optional current squad specs: "사리아:E1" or "사리아:E2:S3" or "char_202_demkni"
    name_to_cid = {op.name.lower(): cid for cid, op in copilot._op_by_char.items()}
    squad_members: list[DraftSquadMember] = []
    for raw in args.squad:
        parts = [p.strip() for p in raw.split(":") if p.strip()]
        if not parts:
            continue
        key = parts[0]
        cid = key if key in copilot._op_by_char else name_to_cid.get(key.lower())
        if cid is None:
            print(f"경고: 분대 오퍼레이터 '{key}'를 찾을 수 없어 건너뜁니다.", file=sys.stderr)
            continue
        op = copilot._op_by_char[cid]
        phase = min(op.max_phase, 1)
        skill_slot = 0
        for tok in parts[1:]:
            up = tok.upper()
            if up.startswith("E") and up[1:].isdigit():
                phase = min(op.max_phase, max(0, int(up[1:])))
            elif up.startswith("S") and up[1:].isdigit():
                skill_slot = int(up[1:])
        squad_members.append(DraftSquadMember(char_id=cid, skill_slot=skill_slot, phase=phase))

    # Resolve relics by exact ID or Korean name substring
    relics_list = rl_tbl.list_relics(topic_id)
    relic_by_id = {r.relic_id: r.relic_id for r in relics_list}
    resolved_relics: list[str] = []
    for rq in args.relics:
        if rq in relic_by_id:
            resolved_relics.append(rq)
            continue
        low = rq.strip().lower()
        hit = next((r.relic_id for r in relics_list if r.name.lower() == low), None)
        if hit is None:
            hit = next((r.relic_id for r in relics_list if low in r.name.lower()), None)
        if hit is not None:
            resolved_relics.append(hit)
        else:
            print(f"경고: 소장품/분대 '{rq}'를 찾을 수 없어 건너뜁니다.", file=sys.stderr)

    try:
        res = copilot.recommend_draft_picks(
            topic_id=topic_id,
            target_stage_ids=args.stage,
            ticket_professions=ticket_profs,
            current_squad=squad_members,
            hope=args.hope,
            grade=args.grade,
            relic_ids=resolved_relics,
            ingots=args.ingots,
            top_k=args.top_k,
        )
    except Exception as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    print(
        f"[통합전략 픽 코파일럿] {res.topic_name} · 승천 N{res.grade}\n"
        f"  대상 스테이지: {', '.join(res.target_stage_codes)} | {res.ticket_label} | 보유 희망: {res.available_hope} | 각뿔: {res.relics.ingots}"
    )
    if res.relics.relic_names:
        eff = " | ".join(res.relics.summary_lines) if res.relics.summary_lines else "특수 유틸"
        print(f"  적용 소장품/분대({len(res.relics.relic_names)}): {', '.join(res.relics.relic_names)}")
        print(f"  버프 요약: {eff}")
    print(
        f"  현재 분대({len(squad_members)}명) 예상 클리어율: {res.baseline_clear_prob * 100:.1f}% "
        f"(주요 병목: {res.baseline_bottleneck_gate})\n"
    )
    print(
        f"{'순위':>4}  {'행동':<7}  {'오퍼레이터':<16}  {'직군':<8}  {'스킬':<4}  "
        f"{'희망':>4}  {'클리어율':>7}  {'Δ변화':>7}  {'추천 근거'}"
    )
    print("-" * 106)
    for idx, p in enumerate(res.picks, start=1):
        act = "2정예" if p.action == "PROMOTE" else ("즉시E2" if p.target_phase >= 2 else "모집")
        p_kr = PROFESSION_KR_LABELS.get(p.profession, p.profession)
        print(
            f"{idx:>4}  {act:<7}  {f'{p.rarity}★ {p.name}':<16}  {p_kr:<8}  {p.skill_label:<4}  "
            f"{p.hope_cost:>4}  {p.new_clear_prob * 100:>6.1f}%  {p.delta_clear_prob * 100:>+6.1f}%  {p.reason}"
        )
    return 0


def _cmd_auto_plan(args: argparse.Namespace) -> int:
    from src.ml.active_learner import ActiveLearningController
    from src.ml.experiment_mutator import ExperimentMutator, MutationConfig, save_experiment_queue
    from src.core.roster import UserRosterStore

    loadout_engine = LoadoutSimilarityEngine.from_artifacts()
    stage_repo = StageRepository()
    advisor = ActiveLearningController(loadout_engine, stage_repo)
    mutator = ExperimentMutator(loadout_engine, stage_repo, advisor=advisor)

    roster = UserRosterStore().load()
    store = ClearRecordStore()
    existing_records = store.load_all()

    cfg = MutationConfig(
        max_plans_per_stage=max(1, int(args.max_per_stage)),
        practice_mode=not bool(args.non_practice),
        challenge_mode=bool(args.challenge),
        include_placement_mutations=not bool(args.no_placement_mut),
        run_battle_sim=not bool(args.no_sim),
        optimize_squad_placements=not bool(args.no_sim),
        max_sim_evals=max(4, int(args.max_sim_evals)),
        random_seed=int(args.seed),
    )

    plans = mutator.generate_batch_queue(
        args.stage,
        roster=roster,
        existing_records=existing_records,
        config=cfg,
    )
    if not plans:
        print("생성된 신규 변형 실험 계획이 없습니다 (이미 기록되었거나 유효한 편성 없음).")
        return 0

    out_path = Path(args.output) if args.output else EXPERIMENT_QUEUE_FILE
    save_experiment_queue(plans, out_path)

    print(f"[자율 변형 실험 큐 생성 완료] 총 {len(plans)}건 -> {out_path}")
    print(
        f"{'#':>3}  {'스테이지':<8}  {'변형유형':<18}  {'인원':>3}  {'액션':>4}  "
        f"{'시뮬예상':<9}  {'정보량':>6}  {'편성라벨':<6}  {'메모'}"
    )
    print("-" * 104)
    for idx, p in enumerate(plans, start=1):
        sim_s = (
            f"{'클리어' if p.sim_expectation.cleared else '실패'}({p.sim_expectation.stars}★)"
            if p.sim_expectation is not None
            else "-"
        )
        sq_flag = "반영" if p.affects_squad_label else "배치전용"
        print(
            f"{idx:>3}  {p.stage_code:<8}  {p.mutation_kind:<18}  {len(p.squad):>3}  "
            f"{len(p.actions):>4}  {sim_s:<9}  {p.info_gain:>6.3f}  {sq_flag:<6}  {p.mutation_note}"
        )
    return 0


def _parse_seed_loadout_spec(raw: str, engine: LoadoutSimilarityEngine):
    """Parse `'글래디아#S1'` or `'백파이프'` into an `OperatorLoadout`."""
    token = raw.strip()
    slot: int | None = None
    if "#" in token:
        name_part, sk_part = token.split("#", 1)
        sk_s = sk_part.strip().upper().lstrip("S")
        if sk_s.isdigit():
            slot = int(sk_s)
        token = name_part.strip()
    _, lo = engine.resolve_loadout(token, skill_slot=slot)
    return lo


def _cmd_virtual_op(args: argparse.Namespace) -> int:
    from src.core.roster import UserRosterStore
    from src.ml.virtual_op_recommender import VirtualOpRecommender
    from src.sim.map_patterns import get_or_build_pattern_codebook

    engine = LoadoutSimilarityEngine.from_artifacts()
    stage_repo = StageRepository()
    stage = stage_repo.load_stage(args.stage)
    codebook = get_or_build_pattern_codebook(stage_repo, force_rebuild=False)
    roster = UserRosterStore().load()

    vr = (
        VirtualOpRecommender(engine, model_path=Path(args.model))
        if args.model
        else VirtualOpRecommender(engine)
    )

    if args.evolve:
        lvl = stage_repo.load_level_json_for_stage(stage.stage_id)
        rec, evo = vr.evolve_squad_for_stage(
            stage,
            codebook=codebook,
            level_json=lvl,
            stage_repo=stage_repo,
            roster=roster,
            squad_size=max(2, int(args.squad_size)),
            pool_size=max(int(args.squad_size), int(args.pool_size)),
            population_size=max(12, int(args.pop)),
            elite_count=max(2, min(int(args.pop) // 2, 8)),
            offspring_per_elite=5,
            max_generations=max(1, int(args.gens)),
            maximize_clears=False,
            seed=int(args.seed),
        )
        sim = evo.sim_result
        print(
            f"[가상 오퍼레이터 + 진화탐색] {stage.code} {stage.name} | "
            f"클리어={'YES' if sim.cleared else 'NO'} ({sim.stars if sim.cleared else 0}★) | "
            f"처치={sim.enemies_killed}/{sim.total_enemies} | 세대={evo.generations_run}"
        )
        for h in evo.placements:
            if not h.is_token:
                print(
                    f"  - {h.loadout.operator.name}#S{h.loadout.skill_slot} "
                    f"@ ({h.row}, {h.col}) dir={h.direction}"
                )
        return 0

    rec = vr.recommend_for_stage(
        stage,
        codebook=codebook,
        roster=roster,
        top_single=max(1, int(args.top_single)),
        top_pair=max(0, int(args.top_pair)),
    )
    print(f"[가상 오퍼레이터 추론] {stage.code} {stage.name} (학습 기록={vr.trained_records})")
    for sl in rec.slots:
        print(
            f"\n  Slot#{sl.slot_idx} (활성도 {sl.active_prob:.2f}) [{sl.role_summary_kr}] "
            f"요구={', '.join(sl.top_requirements_kr)}"
        )
        for i, m in enumerate(sl.best_singles, 1):
            lo = m.loadouts[0]
            print(
                f"    1인#{i}: {lo.operator.name}#S{lo.skill_slot} "
                f"(충족={m.coverage*100:.1f}%, DP={m.total_dp_cost}, 점수={m.score:.3f})"
            )
        for i, m in enumerate(sl.best_pairs, 1):
            nms = " + ".join(f"{lo.operator.name}#S{lo.skill_slot}" for lo in m.loadouts)
            print(
                f"    2인합집합#{i}: {nms} "
                f"(충족={m.coverage*100:.1f}%, DP={m.total_dp_cost}, 점수={m.score:.3f})"
            )
    return 0


def _cmd_train_virtual_op(args: argparse.Namespace) -> int:
    import json
    import numpy as np

    from src.ml.clear_records import ClearRecord, ClearSquadMember
    from src.ml.virtual_op_recommender import VIRTUAL_OP_MODEL_FILE, VirtualOpRecommender
    from src.sim.map_patterns import get_or_build_pattern_codebook

    engine = LoadoutSimilarityEngine.from_artifacts()
    stage_repo = StageRepository()
    codebook = get_or_build_pattern_codebook(stage_repo, force_rebuild=False)

    zoot_path = Path(args.zoot_file)
    records: list[ClearRecord] = []
    if zoot_path.is_file():
        with zoot_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                if not d.get("cleared", True):
                    continue
                units = [u for u in (d.get("units") or []) if not u.get("pre_deployed")]
                if not units:
                    continue
                sid = str(d.get("stage_id") or "")
                if not sid:
                    continue
                records.append(
                    ClearRecord(
                        stage_id=sid,
                        stage_code=str(d.get("stage_code") or ""),
                        squad=[
                            ClearSquadMember(
                                char_id=str(u["char_id"]),
                                skill_slot=int(u.get("skill_slot", 1)),
                                phase=int(u.get("phase", 2)),
                                level=int(u.get("level", 90)),
                            )
                            for u in units
                        ],
                        cleared=True,
                        stars=int(d.get("stars", 3)),
                        source=str(d.get("source") or "zoot_plus"),
                    )
                )
    if args.max_records > 0 and len(records) > args.max_records:
        rng = np.random.default_rng(int(args.seed))
        idx = rng.choice(len(records), size=int(args.max_records), replace=False)
        records = [records[int(i)] for i in idx]

    stage_lookup = {}
    for sid in sorted({r.stage_id for r in records}):
        try:
            stage_lookup[sid] = stage_repo.load_stage(sid)
        except Exception:
            continue

    model_path = Path(args.model) if args.model else VIRTUAL_OP_MODEL_FILE
    vr = VirtualOpRecommender(engine, num_slots=int(args.slots), model_path=model_path)
    summary = vr.train_from_records(
        records,
        stage_lookup,
        codebook=codebook,
        epochs=max(1, int(args.epochs)),
        lr=float(args.lr),
        seed=int(args.seed),
        save=True,
    )
    print(
        f"[VirtualOp 학습 완료] records={summary.records_used}, stages={len(stage_lookup)}, "
        f"epochs={summary.epochs}, loss={summary.final_loss:.4f}, "
        f"matched_cosine={summary.mean_matched_cosine:.4f} -> {summary.model_path}"
    )
    return 0


def _cmd_next_op(args: argparse.Namespace) -> int:
    from src.sim.map_patterns import get_or_build_pattern_codebook
    from src.core.roster import UserRosterStore
    from src.ml.synergy_transformer import SynergyModelManager

    engine = LoadoutSimilarityEngine.from_artifacts()
    stage_repo = StageRepository()
    stage = stage_repo.load_stage(args.stage)
    codebook = get_or_build_pattern_codebook(stage_repo, force_rebuild=False)
    roster = UserRosterStore().load()

    seed_loadouts = []
    for raw_seed in args.seed or []:
        try:
            seed_loadouts.append(_parse_seed_loadout_spec(raw_seed, engine))
        except Exception as exc:
            print(f"오류: 시드 오퍼레이터 '{raw_seed}' 해석 실패 — {exc}", file=sys.stderr)
            return 1

    mgr = SynergyModelManager(
        engine,
        model_path=Path(args.model) if args.model else None,
    ) if args.model else SynergyModelManager(engine)

    suggestions = mgr.suggest_next_operators(
        stage,
        seed_loadouts,
        codebook=codebook,
        roster=roster,
        top_k=max(1, int(args.top_k)),
    )

    seed_desc = ", ".join(f"{lo.operator.name}#S{lo.skill_slot}" for lo in seed_loadouts) or "(없음)"
    print(f"[다음 오퍼레이터 시너지 추론] {stage.code} {stage.name} | 현재 편성: {seed_desc}")
    print(
        f"{'순위':>4}  {'오퍼레이터':<16}  {'스킬':<4}  {'총점':>6}  {'스테이지':>7}  "
        f"{'재능시너지':>8}  {'잔차':>6}  {'추천 근거'}"
    )
    print("-" * 102)
    for idx, s in enumerate(suggestions, start=1):
        op = s.loadout.operator
        sk = f"S{s.loadout.skill_slot}" if s.loadout.skill_slot > 0 else "기본"
        reason_str = " · ".join(s.synergy_reasons) if s.synergy_reasons else "-"
        if s.best_partner_name and s.talent_synergy_score >= 0.4:
            reason_str = f"({s.best_partner_name} 연계) {reason_str}"
        print(
            f"{idx:>4}  {f'{op.rarity}★ {op.name}':<16}  {sk:<4}  {s.total_score:>6.2f}  "
            f"{s.stage_gap_score:>7.2f}  {s.talent_synergy_score:>8.2f}  {s.neural_residual:>+6.2f}  {reason_str}"
        )
    return 0


def _cmd_synergy_train(args: argparse.Namespace) -> int:
    from src.ml.active_learner import build_stage_lookup
    from src.sim.map_patterns import get_or_build_pattern_codebook
    from src.ml.synergy_transformer import SynergyModelManager

    engine = LoadoutSimilarityEngine.from_artifacts()
    stage_repo = StageRepository()
    store = ClearRecordStore()
    records, _ = store.load_for_training()
    lookup = build_stage_lookup(records, stage_repo)
    codebook = get_or_build_pattern_codebook(stage_repo, force_rebuild=False)

    mgr = (
        SynergyModelManager(engine, model_path=Path(args.model))
        if args.model
        else SynergyModelManager(engine)
    )
    summary = mgr.train_from_records(
        records,
        lookup,
        codebook=codebook,
        epochs=max(1, int(args.epochs)),
        lr=float(args.lr),
        save=True,
    )
    print(
        f"[시너지 트랜스포머 학습 완료] records={summary.records_used} | masked_samples={summary.masked_samples} | "
        f"epochs={summary.epochs} | loss={summary.final_loss:.4f} | "
        f"Top-5 Recall={summary.top5_recall*100:.1f}% | MRR={summary.mrr:.3f}\n"
        f"  체크포인트: {summary.model_path}"
    )
    return 0


def _cmd_build_pattern_priors(args: argparse.Namespace) -> int:
    from src.core.config import (
        PATTERN_PLACEMENT_PRIOR_NPZ,
        PLACEMENT_DATASET_FILE,
        RECORDS_DIR,
    )
    from src.ml.active_learner import build_stage_lookup
    from src.ml.pattern_placement_prior import build_pattern_placement_priors
    from src.ml.placement_transformer import load_placement_examples
    from src.sim.map_patterns import get_or_build_pattern_codebook

    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    repo = StageRepository()
    codebook = get_or_build_pattern_codebook(repo, force_rebuild=False)

    examples = load_placement_examples(PLACEMENT_DATASET_FILE)
    zoot_ds = RECORDS_DIR / "placement_dataset_zoot.jsonl"
    if zoot_ds.is_file():
        examples.extend(load_placement_examples(zoot_ds))

    store = ClearRecordStore()
    records, _ = store.load_for_training()
    local_recs_with_pl = [r for r in records if r.placements and r.contributor_id != "zoot_plus"]

    stage_lookup = build_stage_lookup(local_recs_with_pl, repo, cached_only=True)
    seen_missing: set[str] = set()
    for ex in examples:
        if ex.stage_id in stage_lookup or ex.stage_id in seen_missing:
            continue
        if not (repo.is_stage_cached(ex.stage_id) or repo.is_stage_cached(ex.stage_code)):
            seen_missing.add(ex.stage_id)
            continue
        try:
            st = repo.load_stage(ex.stage_id)
        except Exception:
            try:
                st = repo.load_stage(ex.stage_code)
            except Exception:
                seen_missing.add(ex.stage_id)
                continue
        stage_lookup[st.stage_id] = st
        stage_lookup[st.code.lower()] = st

    out_path = Path(args.output) if args.output else PATTERN_PLACEMENT_PRIOR_NPZ
    tbl = build_pattern_placement_priors(
        codebook,
        engine,
        stage_lookup,
        placement_examples=examples,
        clear_records=local_recs_with_pl,
        save_path=out_path,
    )
    print(
        f"[패턴-배치 PMI Prior 생성 완료] examples={tbl.total_examples} | "
        f"placements={tbl.total_placements} | loadouts={len(tbl.loadout_ids)} | "
        f"slots={tbl.n_dir_slots} -> {out_path}"
    )
    return 0


def _snapshot_python_files(roots: list[Path]) -> dict[str, tuple[int, int]]:
    """Return `{path: (mtime_ns, size)}` for all `.py` files under `roots` (excluding `__pycache__`)."""
    snap: dict[str, tuple[int, int]] = {}
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*.py"):
            if "__pycache__" in p.parts:
                continue
            try:
                st = p.stat()
                snap[str(p)] = (st.st_mtime_ns, st.st_size)
            except OSError:
                continue
    return snap


def _serve_api_with_reload(host: str, port: int, *, poll_sec: float = 0.6) -> int:
    """Supervise `src.main api` in a child process and auto-restart when `src/**/*.py` changes."""
    import os
    import subprocess
    import time

    repo_root = Path(__file__).resolve().parent.parent
    watch_roots = [repo_root / "src"]
    if (repo_root / "addons").exists():
        watch_roots.append(repo_root / "addons")

    child_cmd = [sys.executable, "-m", "src.main", "api", "--host", str(host), "--port", str(port)]
    child_env = os.environ.copy()
    child_env["STONEFISH_RELOAD_CHILD"] = "1"

    def _spawn() -> subprocess.Popen[bytes]:
        return subprocess.Popen(child_cmd, cwd=str(repo_root), env=child_env)

    def _stop(proc: subprocess.Popen[bytes] | None) -> None:
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=4.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass

    print(
        f"[Stonefish Reload] 자동 재시작 감시 활성화 (대상: src/**/*.py · http://{host}:{port} · Ctrl+C로 종료)",
        flush=True,
    )
    last_snap = _snapshot_python_files(watch_roots)
    proc: subprocess.Popen[bytes] | None = _spawn()
    crashed_reported = False

    try:
        while True:
            time.sleep(max(0.2, float(poll_sec)))
            if proc is not None and proc.poll() is not None and not crashed_reported:
                print(
                    f"[Stonefish Reload] API 서버가 종료되었습니다 (exit={proc.returncode}). "
                    "Python 파일이 수정되면 자동으로 다시 시작합니다.",
                    flush=True,
                )
                crashed_reported = True

            cur_snap = _snapshot_python_files(watch_roots)
            if cur_snap != last_snap:
                changed = sorted(
                    {
                        k
                        for k in (set(cur_snap.keys()) | set(last_snap.keys()))
                        if cur_snap.get(k) != last_snap.get(k)
                    }
                )
                # Brief debounce for multi-file or atomic editor saves
                time.sleep(0.25)
                last_snap = _snapshot_python_files(watch_roots)
                rel_labels = []
                for fpath in changed[:3]:
                    try:
                        rel_labels.append(str(Path(fpath).relative_to(repo_root)))
                    except ValueError:
                        rel_labels.append(fpath)
                suffix = f" 외 {len(changed) - 3}건" if len(changed) > 3 else ""
                print(
                    f"[Stonefish Reload] 변경 감지: {', '.join(rel_labels)}{suffix} — API 서버 재시작 중...",
                    flush=True,
                )
                _stop(proc)
                time.sleep(0.15)
                proc = _spawn()
                crashed_reported = False
    except KeyboardInterrupt:
        print("\n[Stonefish Reload] 종료 중...", flush=True)
    finally:
        _stop(proc)
    return 0


def _cmd_api(args: argparse.Namespace) -> int:
    import os

    if getattr(args, "reload", False) and os.environ.get("STONEFISH_RELOAD_CHILD") != "1":
        return _serve_api_with_reload(host=args.host, port=args.port)

    from src.api.api_server import create_api_server

    server = create_api_server(host=args.host, port=args.port)
    print(f"[Stonefish Safe API] http://{args.host}:{args.port} 에서 대기 중 (Ctrl+C로 종료)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _register_optional_addons(sub: argparse._SubParsersAction) -> None:
    """Load optional local addons when installed; silent no-op in Safe distributions."""
    try:
        from addons.autoplay.cli import register_cli as register_autoplay_cli
    except ImportError:
        return
    register_autoplay_cli(sub)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stonefish",
        description="Stonefish - 명일방주 오퍼레이터 스탯 벡터화 및 유사도 분석 CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser("sync", help="업스트림 ArknightsGamedata JSON 파일 동기화")
    p_sync.add_argument("--update-lock", action="store_true", help="최신 커밋으로 Lock 갱신")
    p_sync.add_argument("--check-only", action="store_true", help="업데이트 여부만 확인")
    p_sync.add_argument("--force", action="store_true", help="캐시 무시하고 다시 다운로드")
    p_sync.add_argument("--server", choices=SUPPORTED_SERVERS, default=None, help="활성 서버 전환 (기존 캐시 유지)")
    p_sync.add_argument("--servers", nargs="+", choices=SUPPORTED_SERVERS, default=None, help="동기화할 서버 목록 지정 (예: --servers kr cn)")
    p_sync.add_argument("--add-server", action="append", choices=SUPPORTED_SERVERS, default=None, help="기존 서버에 추가 동기화할 서버 (반복 가능)")
    p_sync.set_defaults(func=_cmd_sync)

    p_upd = sub.add_parser(
        "update-data",
        help="최신 게임 데이터 동기화·아티팩트 재빌드·신규 레벨/아이콘·무결성 테스트 일괄 실행",
    )
    p_upd.add_argument("--check-only", action="store_true", help="업스트림 최신 커밋 여부만 확인 (파일 수정 없음)")
    p_upd.add_argument("--force", action="store_true", help="해시 일치 여부와 무관하게 테이블·아티팩트·아이콘 강제 갱신")
    p_upd.add_argument("--skip-levels", action="store_true", help="신규 스테이지/통합전략 레벨 JSON 다운로드 생략")
    p_upd.add_argument("--all-levels", action="store_true", help="신규뿐 아니라 미캐시된 전체 레벨 JSON 다운로드")
    p_upd.add_argument("--skip-icons", action="store_true", help="인게임 아바타/적/스킬 아이콘 동기화 생략")
    p_upd.add_argument("--skip-tests", action="store_true", help="완료 후 pytest 무결성·감사 테스트 생략")
    p_upd.add_argument("--workers", type=int, default=12, help="병렬 다운로드 워커 수 (기본 12)")
    p_upd.set_defaults(func=_cmd_update_data)

    p_sw = sub.add_parser("switch-server", help="캐시된 서버/언어로 활성 데이터 전환 (기본: 아티팩트 자동 재빌드)")
    p_sw.add_argument("server", choices=SUPPORTED_SERVERS, help="전환할 서버 (kr, cn, en, jp, tw)")
    p_sw.add_argument("--no-rebuild", action="store_true", help="Lock만 전환하고 아티팩트 재빌드 생략")
    p_sw.add_argument("--no-sync", action="store_true", help="로컬 캐시가 없으면 다운로드하지 않고 오류 반환")
    p_sw.set_defaults(func=_cmd_switch_server)

    p_build = sub.add_parser("build", help="캐시된 게임 데이터를 파싱하고 벡터 아티팩트 생성")
    p_build.add_argument("--sync", action="store_true", help="빌드 전에 sync 실행")
    p_build.add_argument("--update-lock", action="store_true", help="--sync와 함께 최신 커밋으로 갱신")
    p_build.add_argument("--server", choices=SUPPORTED_SERVERS, default=None, help="특정 서버 캐시로 빌드")
    p_build.set_defaults(func=_cmd_build)

    p_sim = sub.add_parser("similar", help="지정한 오퍼레이터와 스탯이 유사한 오퍼레이터 검색")
    p_sim.add_argument("operator", help="오퍼레이터 이름, 영문명(appellation), 또는 char_id")
    p_sim.add_argument("-k", "--top-k", type=int, default=10, help="상위 K명 출력 (기본 10)")
    p_sim.add_argument(
        "--mode",
        choices=VALID_VECTOR_MODES,
        default="full",
        help="full(스탯+킷+직군), stats(순수스탯), offense(화력), survivability(생존), utility(운영), kit(스킬/킷)",
    )
    p_sim.add_argument("--profession", default=None, help="특정 직군만 필터 (예: WARRIOR, CASTER)")
    p_sim.add_argument("--rarity", type=int, choices=range(1, 7), default=None, help="특정 레어도 필터 (1~6)")
    p_sim.add_argument("--same-profession", action="store_true", help="같은 직군 내에서만 검색")
    p_sim.add_argument("--diff-profession", action="store_true", help="다른 직군에서만 검색")
    p_sim.set_defaults(func=_cmd_similar)

    p_cmp = sub.add_parser("compare", help="두 오퍼레이터의 유사도와 그룹별 세부 스탯 비교")
    p_cmp.add_argument("operator_a", help="첫 번째 오퍼레이터")
    p_cmp.add_argument("operator_b", help="두 번째 오퍼레이터")
    p_cmp.set_defaults(func=_cmd_compare)

    p_det = sub.add_parser("detail", help="오퍼레이터의 스킬·재능·잠재·모듈 세부 성능 정보 출력")
    p_det.add_argument("operator", help="오퍼레이터 이름, 영문명, 또는 char_id")
    p_det.set_defaults(func=_cmd_detail)

    p_cbt = sub.add_parser("combat", help="적 방어력·마법저항·취약·스킬 발동 조건에서 두 오퍼레이터 비교")
    p_cbt.add_argument("operator_a", help="첫 번째 오퍼레이터")
    p_cbt.add_argument("operator_b", help="두 번째 오퍼레이터")
    p_cbt.add_argument("--skill-a", type=int, choices=(0, 1, 2, 3), default=0, help="A 스킬 슬롯 (0=평타, 1~3=S1~S3)")
    p_cbt.add_argument("--skill-b", type=int, choices=(0, 1, 2, 3), default=0, help="B 스킬 슬롯 (0=평타, 1~3=S1~S3)")
    p_cbt.add_argument("--enemy-def", type=float, default=500.0, help="적 방어력 (기본 500)")
    p_cbt.add_argument("--enemy-res", type=float, default=30.0, help="적 마법 저항 (기본 30)")
    p_cbt.add_argument("--fragile", type=float, default=0.0, help="일반 취약 % (기본 0)")
    p_cbt.add_argument("--elemental-fragile", type=float, default=0.0, help="원소 취약 % (기본 0)")
    p_cbt.set_defaults(func=_cmd_combat)

    p_lo = sub.add_parser("loadout", help="(오퍼레이터 × 장착 스킬) 로드아웃 단위 유사도 검색")
    p_lo.add_argument("operator", help="오퍼레이터 이름 또는 '실버애쉬 S3' / 'char_172_svrash#S3'")
    p_lo.add_argument("--skill", type=int, choices=(0, 1, 2, 3), default=None, help="장착 스킬 슬롯 (미지정 시 최고 스킬)")
    p_lo.add_argument("-k", "--top-k", type=int, default=10, help="상위 K개 로드아웃 출력 (기본 10)")
    p_lo.add_argument(
        "--mode",
        choices=VALID_LOADOUT_MODES,
        default="full",
        help="full(5축전체), stats(순수스탯), offense(화력), survivability(생존), utility(운영), skill(스킬단독)",
    )
    p_lo.add_argument("--include-same-operator", action="store_true", help="같은 오퍼레이터의 다른 스킬도 결과에 포함")
    p_lo.add_argument("--profession", default=None, help="특정 직군만 필터")
    p_lo.add_argument("--rarity", type=int, choices=range(1, 7), default=None, help="특정 레어도 필터")
    p_lo.add_argument("--same-profession", action="store_true", help="같은 직군만")
    p_lo.add_argument("--diff-profession", action="store_true", help="다른 직군만")
    p_lo.set_defaults(func=_cmd_loadout)

    p_surf = sub.add_parser("surface", help="[일반 모드] 두 오퍼레이터의 육성 면(레벨×신뢰도) 최소 거리 탐색")
    p_surf.add_argument("operator", help="기준 오퍼레이터 이름, 영문명, 또는 char_id")
    p_surf.add_argument("-k", "--top-k", type=int, default=10, help="상위 K명 출력 (기본 10)")
    p_surf.add_argument("--source-phase", type=int, choices=(0, 1, 2), default=None, help="기준 정예화 제한")
    p_surf.add_argument("--target-phase", type=int, choices=(0, 1, 2), default=None, help="대상 정예화 제한")
    p_surf.add_argument("--profession", default=None, help="특정 직군만 필터")
    p_surf.add_argument("--rarity", type=int, choices=range(1, 7), default=None, help="특정 레어도 필터")
    p_surf.add_argument("--same-profession", action="store_true", help="같은 직군만")
    p_surf.add_argument("--diff-profession", action="store_true", help="다른 직군만")
    p_surf.set_defaults(func=_cmd_surface)

    p_match = sub.add_parser("match", help="[고급 모드] 특정 정예화·레벨·신뢰도 점과 가장 비슷한 육성 상태 탐색")
    p_match.add_argument("operator", help="기준 오퍼레이터 이름, 영문명, 또는 char_id")
    p_match.add_argument("--phase", type=int, choices=(0, 1, 2), required=True, help="기준 정예화 단계 (0/1/2)")
    p_match.add_argument("--level", type=int, required=True, help="기준 레벨 (1~최대레벨)")
    p_match.add_argument("--trust", type=int, default=100, help="기준 신뢰도 0~100 (기본 100)")
    p_match.add_argument("-k", "--top-k", type=int, default=10, help="상위 K명 출력 (기본 10)")
    p_match.add_argument("--target-phase", type=int, choices=(0, 1, 2), default=None, help="대상 정예화 제한")
    p_match.add_argument("--profession", default=None, help="특정 직군만 필터")
    p_match.add_argument("--rarity", type=int, choices=range(1, 7), default=None, help="특정 레어도 필터")
    p_match.add_argument("--same-profession", action="store_true", help="같은 직군만")
    p_match.add_argument("--diff-profession", action="store_true", help="다른 직군만")
    p_match.set_defaults(func=_cmd_match)

    p_st = sub.add_parser("stage-info", help="스테이지 타일 구조 및 등장 적 스탯/웨이브 정보 조회")
    p_st.add_argument("stage", help="스테이지 코드(예: 7-18, 1-7) 또는 stageId(예: main_07-16)")
    p_st.add_argument("--max-enemies", type=int, default=15, help="표시할 최대 적 종류 수 (기본 15)")
    p_st.set_defaults(func=_cmd_stage_info)

    p_rec = sub.add_parser("recommend", help="스테이지 타일·적 스탯 + 클리어 기록 기반 추천 오퍼레이터/편성 산출")
    p_rec.add_argument("stage", help="스테이지 코드(예: 7-18, 1-7) 또는 stageId")
    p_rec.add_argument("-k", "--top-k", type=int, default=15, help="상위 K개 로드아웃 출력 (기본 15)")
    p_rec.add_argument("--squad-size", type=int, default=12, help="역할 균형 추천 편성 인원 (기본 12)")
    p_rec.add_argument("--no-squad", action="store_true", help="역할 균형 편성 표 생략")
    p_rec.add_argument("--include-same-operator", action="store_true", help="같은 오퍼레이터의 다른 스킬도 Top-K에 포함")
    p_rec.add_argument("--records-file", default=None, help="사용자 지정 클리어 기록 JSONL 파일 경로")
    p_rec.set_defaults(func=_cmd_recommend)

    p_cadd = sub.add_parser("clear-add", help="실제 스테이지 클리어 편성 기록 추가 (학습 데이터 축적)")
    p_cadd.add_argument("stage", help="스테이지 코드(예: 7-18) 또는 stageId")
    p_cadd.add_argument("loadouts", nargs="+", help="클리어 편성 로드아웃 목록 (예: '실버애쉬 S3' '켈시 S3' '머틀 S1')")
    p_cadd.add_argument("--stars", type=int, choices=(1, 2, 3), default=3, help="클리어 성급 (기본 3)")
    p_cadd.add_argument("--cm", action="store_true", help="강습 작전 클리어 여부")
    p_cadd.add_argument("--unstable", action="store_true", help="자동 지휘 불안정 클리어 표시")
    p_cadd.add_argument("--source", default="manual", help="기록 출처 태그 (기본 manual)")
    p_cadd.add_argument("--notes", default="", help="메모/택틱 설명")
    p_cadd.add_argument("--contributor", default=None, help="제출자 ID (생략 시 로컬 기기 프로필 ID 사용)")
    p_cadd.add_argument("--contributor-name", default=None, help="제출자 표시 이름")
    p_cadd.add_argument("--records-file", default=None, help="사용자 지정 클리어 기록 디렉터리/JSONL 경로")
    p_cadd.set_defaults(func=_cmd_clear_add)

    p_clist = sub.add_parser("clear-list", help="저장된 스테이지 클리어 기록 목록 조회")
    p_clist.add_argument("--stage", default=None, help="특정 스테이지 코드/ID만 필터")
    p_clist.add_argument("--contributor", default=None, help="특정 제출자 ID만 필터")
    p_clist.add_argument("--records-file", default=None, help="사용자 지정 클리어 기록 디렉터리/JSONL 경로")
    p_clist.set_defaults(func=_cmd_clear_list)

    p_cdel = sub.add_parser("clear-delete", help="저장된 클리어 기록 삭제")
    p_cdel.add_argument("record_id", help="삭제할 기록의 record_id")
    p_cdel.add_argument("--records-file", default=None, help="사용자 지정 클리어 기록 디렉터리/JSONL 경로")
    p_cdel.set_defaults(func=_cmd_clear_delete)

    p_cexp = sub.add_parser("clear-export", help="제출자 클리어 기록을 SHA-256 검증 번들 JSON으로 익스포트")
    p_cexp.add_argument("output", help="저장할 번들 JSON 파일 경로")
    p_cexp.add_argument("--contributor", default=None, help="특정 제출자 ID만 익스포트 (생략 시 내 기기 기록)")
    p_cexp.add_argument("--all-trusted", action="store_true", help="신뢰된 모든 제출자의 기록 통합 익스포트")
    p_cexp.add_argument("--records-file", default=None, help="사용자 지정 클리어 기록 디렉터리/JSONL 경로")
    p_cexp.set_defaults(func=_cmd_clear_export)

    p_cimp = sub.add_parser("clear-import", help="외부 제출자 번들 JSON 또는 샤드 JSONL 임포트")
    p_cimp.add_argument("input", help="임포트할 번들(.json) 또는 샤드(.jsonl) 경로")
    p_cimp.add_argument("--contributor", default=None, help="제출자 ID 강제 지정")
    p_cimp.add_argument("--quarantine", action="store_true", help="임포트 시 즉시 학습하지 않고 격리(검토 대기) 상태로 저장")
    p_cimp.add_argument("--allow-blocked", action="store_true", help="차단된 제출자 기록도 강제 임포트")
    p_cimp.add_argument("--records-file", default=None, help="사용자 지정 클리어 기록 디렉터리/JSONL 경로")
    p_cimp.set_defaults(func=_cmd_clear_import)

    p_ccon = sub.add_parser("clear-contributors", help="제출자별 샤드 목록, 신뢰 상태 및 이상 데이터 진단 조회")
    p_ccon.add_argument("--records-file", default=None, help="사용자 지정 클리어 기록 디렉터리/JSONL 경로")
    p_ccon.set_defaults(func=_cmd_clear_contributors)

    p_ctrust = sub.add_parser("clear-trust", help="특정 제출자 학습 제외(격리/롤백)·신뢰 복원·차단/영구삭제")
    p_ctrust.add_argument("contributor_id", help="대상 제출자 ID")
    p_ctrust.add_argument("--status", choices=("trusted", "quarantined", "blocked"), default=None, help="신뢰 상태 변경")
    p_ctrust.add_argument("--weight", type=float, default=None, help="학습 가중치 0.0~1.0")
    p_ctrust.add_argument("--purge", action="store_true", help="제출자 차단 + 샤드 파일 영구 삭제")
    p_ctrust.add_argument("--reason", default="", help="변경/제외 사유 메모")
    p_ctrust.add_argument("--records-file", default=None, help="사용자 지정 클리어 기록 디렉터리/JSONL 경로")
    p_ctrust.set_defaults(func=_cmd_clear_trust)

    p_crb = sub.add_parser("clear-rollback-batch", help="특정 임포트 배치 ID의 모든 기록 일괄 롤백")
    p_crb.add_argument("batch_id", help="롤백할 import_batch_id")
    p_crb.add_argument("--records-file", default=None, help="사용자 지정 클리어 기록 디렉터리/JSONL 경로")
    p_crb.set_defaults(func=_cmd_clear_rollback_batch)

    p_cpi = sub.add_parser("copilot-import", help="MAA copilot JSON 파일을 클리어 기록으로 가져오기")
    p_cpi.add_argument("files", nargs="+", help="가져올 copilot JSON 파일 경로 (여러 개 가능)")
    p_cpi.add_argument("--records-file", default=None, help="사용자 지정 클리어 기록 디렉터리/JSONL 경로")
    p_cpi.set_defaults(func=_cmd_copilot_import)

    p_cpe = sub.add_parser("copilot-export", help="편성·배치를 MAA copilot JSON으로 내보내기")
    p_cpe.add_argument("stage", help="스테이지 코드(예: 1-7) 또는 stageId")
    p_cpe.add_argument("--squad", required=True, help="편성 목록 id_or_name#S슬롯[:정예화:레벨] (예: 두린#S0,char_124_kroos#S1:2:90; 기본 정예화2·레벨90)")
    p_cpe.add_argument(
        "--place", action="append", default=[],
        help="배치 순서대로 지정 char_id@행,열,방향 (방향 0=우 1=하 2=좌 3=상, 행 0=맵 상단, 여러 번 지정 가능)",
    )
    p_cpe.add_argument("-o", "--output", default=None, help="저장할 JSON 경로 (생략 시 표준 출력)")
    p_cpe.set_defaults(func=_cmd_copilot_export)

    p_zi = sub.add_parser("zoot-ingest", help="로컬 zoot-plus-store 체크아웃을 전체 동작 재현용 JSONL로 변환 (출처·제외 사유 기록)")
    p_zi.add_argument("store", help="zoot-plus-store 로컬 체크아웃 경로")
    p_zi.add_argument("-o", "--output", default="records/zoot_full_actions.jsonl", help="출력 JSONL 경로")
    p_zi.add_argument("--exclusions", default="records/zoot_exclusions.jsonl", help="제외된 파일과 사유 JSONL 경로")
    p_zi.add_argument("--no-verify-tiles", action="store_true", help="레벨 JSON을 받지 않고 타일 범위 검증 생략")
    p_zi.set_defaults(func=_cmd_zoot_ingest)

    p_bn = sub.add_parser("build-names", help="CN/KR 캐릭터 테이블에서 오퍼레이터 이름 맵(artifacts/operator_names.json) 생성")
    p_bn.add_argument("-o", "--output", default=None, help="저장 경로 (기본 artifacts/operator_names.json)")
    p_bn.set_defaults(func=_cmd_build_names)

    p_eval = sub.add_parser("eval", help="스코어보드: 스테이지 단위 교차검증으로 모델 평가 (클리어 확률·추천 순위)")
    p_eval.add_argument("--records-file", default=None, help="사용자 지정 클리어 기록 디렉터리/JSONL 경로")
    p_eval.add_argument("--k", type=int, default=10, help="recall@k 의 k (기본 10)")
    p_eval.add_argument("--epochs", type=int, default=30, help="폴드당 Simplex 학습 에폭 수 (기본 30)")
    p_eval.add_argument("--batch-size", type=int, default=256, help="Simplex 미니배치 크기 (기본 256)")
    p_eval.add_argument("--cached-only", action="store_true", help="로컬 캐시된 스테이지만 평가 (오프라인 고속)")
    p_eval.add_argument("--max-stages", type=int, default=0, help="평가에 사용할 최대 스테이지 수 (0=전체, 대용량 고속 샘플링용)")
    p_eval.add_argument("--json", default=None, help="결과를 JSON 파일로 저장할 경로")
    p_eval.set_defaults(func=_cmd_eval)

    mf_help = "모델 체크포인트 경로 (기본 records/simplex_transformer.pt)"
    p_mi = sub.add_parser("model-info", help="Simplex 모델 체크포인트 상태 조회")
    p_mi.add_argument("--model-file", default=None, help=mf_help)
    p_mi.set_defaults(func=_cmd_model_info)

    p_mt = sub.add_parser("model-train", help="저장된 클리어 기록으로 Simplex 모델 학습 후 체크포인트 저장")
    p_mt.add_argument("--records-file", default=None, help="사용자 지정 클리어 기록 디렉터리/JSONL 경로")
    p_mt.add_argument("--epochs", type=int, default=80, help="학습 에폭 수 (기본 80)")
    p_mt.add_argument("--batch-size", type=int, default=256, help="미니배치 크기 (기본 256)")
    p_mt.add_argument("--cached-only", action="store_true", help="로컬 캐시된 스테이지만 학습 (오프라인 고속)")
    p_mt.add_argument("--model-file", default=None, help=mf_help)
    p_mt.set_defaults(func=_cmd_model_train)

    p_me = sub.add_parser("model-eval", help="편성 하나의 클리어 확률·불확실성·게이트별 비율/마진 평가")
    p_me.add_argument("stage", help="스테이지 코드(예: 1-7) 또는 stageId")
    p_me.add_argument(
        "--squad", required=True,
        help="편성 목록 id#S슬롯[:정예화:레벨],... (예: char_501_durin#S1,켈시#S2:2:90; 이름은 한/영/중 가능)",
    )
    p_me.add_argument("--model-file", default=None, help=mf_help)
    p_me.set_defaults(func=_cmd_model_eval)

    p_mr = sub.add_parser("model-reset", help="Simplex 모델 체크포인트를 삭제하고 물리 사전분포로 초기화")
    p_mr.add_argument("--model-file", default=None, help=mf_help)
    p_mr.set_defaults(func=_cmd_model_reset)

    p_info = sub.add_parser("info", help="현재 Lock 파일 및 벡터 아티팩트 상태 확인")
    p_info.set_defaults(func=_cmd_info)

    p_port = sub.add_parser(
        "sync-portraits",
        help="ArknightsGameResource/portrait 초상화(기본/2정/스킨) 시각 매칭 인덱스 생성·갱신",
    )
    p_port.add_argument("--keep-png", action="store_true", help="원본 초상화 PNG를 data/portraits/에 함께 캐시")
    p_port.set_defaults(func=_cmd_sync_portraits)

    p_icons = sub.add_parser(
        "sync-icons",
        help="맵 뷰어·스캐너용 인게임 오퍼레이터·소환물·적·스킬 아이콘 PNG를 로컬 data/에 일괄 사전 다운로드",
    )
    p_icons.add_argument("--allies-only", action="store_true", help="아군(오퍼레이터·소환물) 아이콘만 동기화")
    p_icons.add_argument("--enemies-only", action="store_true", help="적 유닛 아이콘만 동기화")
    p_icons.add_argument("--skills-only", action="store_true", help="오퍼레이터 스킬 아이콘만 동기화")
    p_icons.add_argument("--workers", type=int, default=12, help="병렬 다운로드 워커 수 (기본 12)")
    p_icons.add_argument("--force", action="store_true", help="이미 캐시된 아이콘도 다시 다운로드")
    p_icons.set_defaults(func=_cmd_sync_icons)

    p_tp = sub.add_parser(
        "train-placement",
        help="시뮬레이터 자가 증류(Self-Distillation)로 Placement Policy & Value Transformer 학습",
    )
    p_tp.add_argument("--stages", nargs="*", default=None, help="증류할 스테이지 코드 목록 (미지정 시 대표 벤치마크 사용)")
    p_tp.add_argument("--distill", action="store_true", help="기존 데이터셋이 있어도 시뮬레이터 증류 추가 실행")
    p_tp.add_argument("--rebuild-dataset", action="store_true", help="데이터셋을 새로 덮어써서 생성")
    p_tp.add_argument("--max-evals", type=int, default=24, help="스테이지당 시뮬레이터 탐색 예산 (기본 24)")
    p_tp.add_argument("--epochs", type=int, default=35, help="학습 에포크 수 (기본 35)")
    p_tp.add_argument("--lr", type=float, default=4e-3, help="학습률 (기본 4e-3)")
    p_tp.add_argument("--dataset", default=None, help="사용자 지정 배치 데이터셋 JSONL 경로")
    p_tp.add_argument("--model", default=None, help="사용자 지정 Placement Transformer 체크포인트 경로")
    p_tp.set_defaults(func=_cmd_train_placement)

    p_sp = sub.add_parser(
        "selfplay-tutorials",
        help="미구현 기믹이 없는 고정편성 튜토리얼 스테이지에서 자가 배치 시뮬레이션 데이터 수집 및 반복 학습",
    )
    p_sp.add_argument("--stages", nargs="*", default=None, help="대상 스테이지 ID 목록 (미지정 시 검증된 18개 클린 고정편성 스테이지 사용)")
    p_sp.add_argument("--rounds", type=int, default=2, help="자가 배치 수집 -> 학습 반복 라운드 수 (기본 2)")
    p_sp.add_argument("--beam", type=int, default=6, help="모델 Beam Search 폭 (기본 6)")
    p_sp.add_argument("--rollouts", type=int, default=16, help="스테이지당 모델 확률적 자가 배치 롤아웃 횟수 (기본 16)")
    p_sp.add_argument("--opt-evals", type=int, default=36, help="스테이지당 시뮬레이터 최적화 탐색 예산 (기본 36)")
    p_sp.add_argument("--max-pos", type=int, default=6, help="스테이지당 최대 3★ 양성 샘플 보존 수 (기본 6)")
    p_sp.add_argument("--max-neg", type=int, default=4, help="스테이지당 최대 비3★ 음성 샘플 보존 수 (기본 4)")
    p_sp.add_argument("--epochs", type=int, default=40, help="라운드별 학습 에포크 수 (기본 40)")
    p_sp.add_argument("--lr", type=float, default=4e-3, help="학습률 (기본 4e-3)")
    p_sp.add_argument("--fresh", action="store_true", help="기존 체크포인트를 초기화하고 물리 사전지식에서 시작")
    p_sp.add_argument("--rebuild-dataset", action="store_true", help="기존 배치 데이터셋을 비우고 새로 수집")
    p_sp.add_argument("--no-train", action="store_true", help="데이터 수집만 수행하고 학습은 생략")
    p_sp.add_argument("--dataset", default=None, help="사용자 지정 배치 데이터셋 JSONL 경로")
    p_sp.add_argument("--model", default=None, help="사용자 지정 체크포인트 경로")
    p_sp.set_defaults(func=_cmd_selfplay_tutorials)

    p_isd = sub.add_parser(
        "is-draft",
        help="통합전략(록라) 희망·모집권·소장품·승천 기반 모집/2정예화 픽 코파일럿 추천",
    )
    p_isd.add_argument(
        "--stage",
        nargs="+",
        required=True,
        help="대상 IS 스테이지 코드 또는 ID (여러 개 지정 시 합산 평가, 예: IS5-1-1 ro4_b_1)",
    )
    p_isd.add_argument("--topic", default=None, help="통합전략 테마 ID (생략 시 첫 스테이지에서 자동 판별, 예: rogue_4)")
    p_isd.add_argument(
        "--ticket",
        nargs="+",
        default=["ALL"],
        help="모집권 직군 (ALL/PIONEER/WARRIOR/TANK/SNIPER/CASTER/MEDIC/SUPPORT/SPECIAL 또는 한글 직군명)",
    )
    p_isd.add_argument("--hope", type=int, default=6, help="보유 희망 (기본 6)")
    p_isd.add_argument("--grade", type=int, default=0, help="승천 난이도 N0..N18 (기본 0)")
    p_isd.add_argument("--ingots", type=int, default=0, help="보유 각뿔 수량 (각뿔 비례 소장품 반영, 기본 0)")
    p_isd.add_argument(
        "--squad",
        nargs="*",
        default=[],
        help="현재 록라 분대 목록 (예: 사리아:E1 머틀:E1 위셔델:E2:S3)",
    )
    p_isd.add_argument(
        "--relics",
        nargs="*",
        default=[],
        help="보유 소장품 또는 시작 분대 ID/이름 목록 (예: rogue_4_band_10 원거리)",
    )
    p_isd.add_argument("-k", "--top-k", type=int, default=10, help="상위 K개 추천 출력 (기본 10)")
    p_isd.set_defaults(func=_cmd_is_draft)

    p_ap = sub.add_parser("auto-plan", help="보유 로스터·시뮬레이터 기반 변형 실험 큐(JSONL) 생성")
    p_ap.add_argument("--stage", nargs="+", required=True, help="대상 스테이지 코드 또는 ID (예: 1-7 CE-5)")
    p_ap.add_argument("--max-per-stage", type=int, default=6, help="스테이지당 최대 변형 실험 수 (기본 6)")
    p_ap.add_argument("--non-practice", action="store_true", help="연습 모드 대신 일반 작전으로 표시")
    p_ap.add_argument("--challenge", action="store_true", help="하드(강습) 작전 기준 변형")
    p_ap.add_argument("--no-placement-mut", action="store_true", help="배치/방향/순서 변형 제외")
    p_ap.add_argument("--no-sim", action="store_true", help="사전 전투 시뮬레이션 검증 생략 (빠른 생성)")
    p_ap.add_argument("--max-sim-evals", type=int, default=12, help="배치 최적화 시뮬 평가 상한 (기본 12)")
    p_ap.add_argument("--seed", type=int, default=42, help="난수 시드 (기본 42)")
    p_ap.add_argument("-o", "--output", default="", help=f"실험 큐 저장 경로 (기본 {EXPERIMENT_QUEUE_FILE})")
    p_ap.set_defaults(func=_cmd_auto_plan)

    p_no = sub.add_parser(
        "next-op",
        help="스테이지 3×3·4×3 패턴·적·현재 편성 기반 방향/거리·재능 시너지 다음 오퍼레이터 추론",
    )
    p_no.add_argument("stage", help="스테이지 코드 또는 ID (예: 1-7, 7-18)")
    p_no.add_argument(
        "--seed",
        nargs="*",
        default=[],
        help="이미 편성한 시드 오퍼레이터 목록 (예: 글래디아#S1 백파이프#S3)",
    )
    p_no.add_argument("-k", "--top-k", type=int, default=10, help="상위 K명 추천 (기본 10)")
    p_no.add_argument("--model", default="", help="사용자 지정 시너지 모델 체크포인트 경로")
    p_no.set_defaults(func=_cmd_next_op)

    p_vo = sub.add_parser(
        "virtual-op",
        help="스테이지 패턴·적 기반 가상 오퍼레이터 슬롯 추론 및 1인/2인 합집합 복원 (선택적 진화탐색 연동)",
    )
    p_vo.add_argument("stage", help="스테이지 코드 또는 ID (예: 1-7, M8-8, 10-16)")
    p_vo.add_argument("--top-single", type=int, default=3, help="슬롯당 1인 추천 수 (기본 3)")
    p_vo.add_argument("--top-pair", type=int, default=2, help="슬롯당 2인 합집합 추천 수 (기본 2)")
    p_vo.add_argument("--evolve", action="store_true", help="추론된 후보 풀로 편성+배치 진화탐색까지 실행")
    p_vo.add_argument("--squad-size", type=int, default=6, help="진화탐색 편성 인원 (기본 6)")
    p_vo.add_argument("--pool-size", type=int, default=24, help="진화탐색 후보 풀 크기 (기본 24)")
    p_vo.add_argument("--pop", type=int, default=48, help="진화탐색 개체군 크기 (기본 48)")
    p_vo.add_argument("--gens", type=int, default=6, help="진화탐색 최대 세대 수 (기본 6)")
    p_vo.add_argument("--seed", type=int, default=42, help="난수 시드 (기본 42)")
    p_vo.add_argument("--model", default="", help="사용자 지정 VirtualOp 체크포인트 경로")
    p_vo.set_defaults(func=_cmd_virtual_op)

    p_tvo = sub.add_parser(
        "train-virtual-op",
        help="zootplus 클리어 데이터(실제 클리어 스펙 반영)로 VirtualOpRecommender 학습 및 저장",
    )
    p_tvo.add_argument(
        "--zoot-file",
        default="records/placement_dataset_zoot.jsonl",
        help="학습용 zootplus JSONL 경로 (기본 records/placement_dataset_zoot.jsonl)",
    )
    p_tvo.add_argument("--slots", type=int, default=6, help="가상 오퍼레이터 슬롯 수 (기본 6)")
    p_tvo.add_argument("--epochs", type=int, default=16, help="학습 에포크 수 (기본 16)")
    p_tvo.add_argument("--lr", type=float, default=2e-3, help="학습률 (기본 2e-3)")
    p_tvo.add_argument("--max-records", type=int, default=0, help="최대 학습 기록 수 (0=전체)")
    p_tvo.add_argument("--seed", type=int, default=42, help="난수 시드 (기본 42)")
    p_tvo.add_argument("--model", default="", help="저장할 체크포인트 경로 (기본 records/virtual_op_recommender.pt)")
    p_tvo.set_defaults(func=_cmd_train_virtual_op)

    p_st_tr = sub.add_parser(
        "synergy-train",
        help="클리어 기록으로 방향·거리/재능 시너지 트랜스포머(Masked Set Completion) 학습",
    )
    p_st_tr.add_argument("--epochs", type=int, default=25, help="학습 에폭 수 (기본 25)")
    p_st_tr.add_argument("--lr", type=float, default=2e-3, help="학습률 (기본 0.002)")
    p_st_tr.add_argument("--model", default="", help="사용자 지정 체크포인트 저장 경로")
    p_st_tr.set_defaults(func=_cmd_synergy_train)

    p_pp = sub.add_parser(
        "build-pattern-priors",
        help="3×3·4×3 D4 패턴-슬롯 오퍼레이터 배치 PMI Prior(artifacts/pattern_placement_priors.npz) 생성",
    )
    p_pp.add_argument("-o", "--output", default="", help="저장 경로 (기본 artifacts/pattern_placement_priors.npz)")
    p_pp.set_defaults(func=_cmd_build_pattern_priors)

    p_api = sub.add_parser(
        "api",
        help="웹 / Electron 통합 GUI용 로컬 Safe REST API 서버 실행",
    )
    p_api.add_argument("--host", default="127.0.0.1", help="바인딩 호스트 (기본 127.0.0.1)")
    p_api.add_argument("--port", type=int, default=8765, help="포트 번호 (기본 8765)")
    p_api.add_argument("--reload", action="store_true", help="src/**/*.py 변경 감지 시 API 서버 자동 재시작")
    p_api.set_defaults(func=_cmd_api)

    _register_optional_addons(sub)

    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
