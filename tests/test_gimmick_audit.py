"""Unit tests for the SSOT 2-tier (Solid / Soft) gimmick & enemy trait auditor."""

from __future__ import annotations

from typing import Any

from src.sim.gimmick_audit import audit_stage_gimmicks, format_stage_audit_cli
from src.sim.stage import (
    StagePredefinedDevice,
    StageEnemyEntry,
    StageEnemySummary,
    StageProfile,
    StageTileCell,
    StageTileSummary,
    _resolve_stage_enemy_entry,
)


def _make_stage(
    *,
    tile_keys: list[str] = ("tile_road",),
    devices: list[StagePredefinedDevice] = (),
    enemies: list[StageEnemyEntry] = (),
) -> StageProfile:
    cells = [
        StageTileCell(
            row=0,
            col=i,
            tile_key=tk,
            buildable_type="MELEE",
            height_type="LOWLAND",
            passable_mask="ALL",
        )
        for i, tk in enumerate(tile_keys)
    ]
    return StageProfile(
        stage_id="test_stage_01",
        level_id="test/level_01",
        code="T-1",
        name="Test Stage",
        tiles=StageTileSummary(rows=1, cols=max(1, len(cells)), total_tiles=max(1, len(cells))),
        tile_grid=[cells],
        enemies=StageEnemySummary(total_enemies=len(enemies), entries=list(enemies)),
        predefined_devices=list(devices),
    )


def test_device_ssot_solid_vs_soft() -> None:
    # Already-implemented devices in native_bridge must NOT trigger any warning
    clean_stage = _make_stage(
        devices=[
            StagePredefinedDevice(device_id="trap_121_gractrl", row=0, col=0),
            StagePredefinedDevice(device_id="trap_267_xdmac1", row=0, col=0),
            StagePredefinedDevice(device_id="trap_042_tidectrl", row=0, col=0),
        ]
    )
    res_clean = audit_stage_gimmicks(clean_stage, None)
    assert res_clean.is_clean is True
    assert not res_clean.solid_warnings
    assert not res_clean.soft_warnings

    # Hidden unimplemented device -> soft warn only (GUI clean, CLI visible)
    hidden_stage = _make_stage(
        devices=[StagePredefinedDevice(device_id="trap_999_future", row=0, col=0, hidden=True)]
    )
    res_hidden = audit_stage_gimmicks(hidden_stage, None)
    assert res_hidden.is_clean is True
    assert not res_hidden.unsupported_devices
    assert any("trap_999_future" in d for d in res_hidden.soft_devices)

    # Active unimplemented device -> solid warn (GUI + CLI)
    active_stage = _make_stage(
        devices=[StagePredefinedDevice(device_id="trap_999_future", row=0, col=0, hidden=False)]
    )
    res_active = audit_stage_gimmicks(active_stage, None)
    assert res_active.is_clean is False
    assert "trap_999_future" in res_active.unsupported_devices


def test_tile_ssot_solid_vs_soft() -> None:
    # Implemented event tiles + cosmetic marker tile -> clean for GUI, soft warn for CLI
    st_soft = _make_stage(tile_keys=["tile_road", "tile_woodrd", "tile_quicksand", "tile_grvtybtn", "tile_rcm_operator"])
    res_soft = audit_stage_gimmicks(st_soft, None)
    assert res_soft.is_clean is True
    assert not res_soft.unsupported_tiles
    assert res_soft.soft_tiles == ["tile_rcm_operator"]

    # Unimplemented combat tile -> solid warn
    st_solid = _make_stage(tile_keys=["tile_road", "tile_future_unimplemented"])
    res_solid = audit_stage_gimmicks(st_solid, None)
    assert res_solid.is_clean is False
    assert res_solid.unsupported_tiles == ["tile_future_unimplemented"]


def test_rune_ssot_normal_vs_cm_and_cosmetic() -> None:
    level_json: dict[str, Any] = {
        "runes": [
            {"key": "enemy_attribute_mul", "difficultyMask": "ALL", "blackboard": [{"key": "atk", "value": 1.2}]},
            {"key": "level_bgm_change", "difficultyMask": "ALL", "blackboard": []},
            {"key": "env_future_cm_gimmick", "difficultyMask": "FOUR_STAR", "blackboard": []},
        ],
        "globalBuffs": [],
    }
    st = _make_stage()

    # Normal mode: cosmetic rune & CM-only unimplemented rune are soft warnings only
    res_normal = audit_stage_gimmicks(st, level_json, challenge_mode=False)
    assert res_normal.is_clean is True
    assert "level_bgm_change" in res_normal.soft_runes
    assert "env_future_cm_gimmick(CM)" in res_normal.soft_runes

    # Challenge Mode: FOUR_STAR unimplemented rune becomes a solid warning!
    res_cm = audit_stage_gimmicks(st, level_json, challenge_mode=True)
    assert res_cm.is_clean is False
    assert "env_future_cm_gimmick" in res_cm.unsupported_runes
    assert "level_bgm_change" in res_cm.soft_runes


def test_enemy_skill_and_talent_ssot_tracking() -> None:
    enemy_db = {
        "enemy_test_boss": [
            {
                "level": 0,
                "enemyData": {
                    "name": {"m_defined": True, "m_value": "테스트 보스"},
                    "levelType": {"m_defined": True, "m_value": "BOSS"},
                    "attributes": {"maxHp": {"m_defined": True, "m_value": 50000}},
                    "talentBlackboard": [
                        {"key": "evade.prob", "value": 0.3},  # handled by parser
                        {"key": "mystery_aura.radius", "value": 2.5},  # unhandled -> soft
                    ],
                    "skills": [
                        {"prefabKey": "blink", "cooldown": 15.0, "blackboard": [{"key": "dist", "value": 2.0}]},
                        {"prefabKey": "unmodeled_ultimate", "cooldown": 25.0, "blackboard": [{"key": "x", "value": 1.0}]},
                    ],
                },
            }
        ],
        "enemy_test_mob": [
            {
                "level": 0,
                "enemyData": {
                    "name": {"m_defined": True, "m_value": "테스트 일반몹"},
                    "levelType": {"m_defined": True, "m_value": "NORMAL"},
                    "attributes": {"maxHp": {"m_defined": True, "m_value": 3000}},
                    "talentBlackboard": [{"key": "minor_flag.val", "value": 1.0}],
                    "skills": [],
                },
            }
        ],
    }

    boss = _resolve_stage_enemy_entry("enemy_test_boss", 1, 0, None, enemy_db, {}, {})
    assert "unmodeled_ultimate" in boss.unhandled_skills
    assert "blink" not in boss.unhandled_skills
    assert "mystery_aura" in boss.unhandled_talents
    assert "evade" not in boss.unhandled_talents

    mob = _resolve_stage_enemy_entry("enemy_test_mob", 1, 0, None, enemy_db, {}, {})
    assert not mob.unhandled_skills
    assert "minor_flag" in mob.unhandled_talents

    # Mob-only stage: clean for GUI, soft warn for CLI
    res_mob = audit_stage_gimmicks(_make_stage(enemies=[mob]), None)
    assert res_mob.is_clean is True
    assert len(res_mob.soft_warnings) == 1

    # Boss stage: unhandled active skill -> solid warn (GUI + CLI), unparsed talent -> soft warn (CLI)
    res_boss = audit_stage_gimmicks(_make_stage(enemies=[boss]), None)
    assert res_boss.is_clean is False
    assert any(w.category == "enemy" and w.code == "enemy_test_boss" for w in res_boss.solid_warnings)
    assert any(w.category == "enemy" and w.code == "enemy_test_boss" for w in res_boss.soft_warnings)

    # CLI formatter & API payload shape
    cli_txt = format_stage_audit_cli(res_boss)
    assert "[SOLID -" in cli_txt
    assert "[SOFT -" in cli_txt
    api_d = res_boss.to_api_dict()
    assert api_d["is_clean"] is False
    assert len(api_d["solid_warnings"]) >= 1
    assert api_d["soft_warning_count"] >= 1


def test_token_cards_and_wave_activated_hidden_devices() -> None:
    # Active hidden tokenCard (initial_cnt > 0) -> SOLID warning
    st_active_card = _make_stage(
        devices=[
            StagePredefinedDevice(
                device_id="trap_999_future_card",
                row=-1,
                col=-1,
                hidden=True,
                is_card=True,
                initial_cnt=2,
            )
        ]
    )
    res_active = audit_stage_gimmicks(st_active_card, None)
    assert res_active.is_clean is False
    assert "trap_999_future_card" in res_active.unsupported_devices

    # Inactive hidden tokenCard (initial_cnt == 0, not activated) -> SOFT warning only
    st_inactive_card = _make_stage(
        devices=[
            StagePredefinedDevice(
                device_id="trap_999_future_card",
                row=-1,
                col=-1,
                hidden=True,
                is_card=True,
                initial_cnt=0,
            )
        ]
    )
    res_inactive = audit_stage_gimmicks(st_inactive_card, None)
    assert res_inactive.is_clean is True
    assert not res_inactive.unsupported_devices
    assert any("trap_999_future_card" in d for d in res_inactive.soft_devices)

    # Hidden tokenInst activated by wave ACTIVATE_PREDEFINED -> SOLID warning
    st_wave_dev = _make_stage(
        devices=[
            StagePredefinedDevice(
                device_id="trap_179_muctrl",
                alias="trap_179_muctrl#1",
                row=0,
                col=0,
                hidden=True,
                is_card=False,
            )
        ]
    )
    lvl_wave: dict[str, Any] = {
        "waves": [
            {
                "fragments": [
                    {
                        "actions": [
                            {"actionType": "ACTIVATE_PREDEFINED", "key": "trap_179_muctrl#1"},
                        ]
                    }
                ]
            }
        ]
    }
    res_wave = audit_stage_gimmicks(st_wave_dev, lvl_wave)
    assert res_wave.is_clean is False
    assert "trap_179_muctrl" in res_wave.unsupported_devices


def test_stub_tier_tiles_devices_runes_enemies_and_waves() -> None:
    enemy_db = {
        "enemy_1527_martyr": [
            {
                "level": 0,
                "enemyData": {
                    "name": {"m_defined": True, "m_value": "테스트 순교자"},
                    "levelType": {"m_defined": True, "m_value": "BOSS"},
                    "attributes": {"maxHp": {"m_defined": True, "m_value": 50000}},
                    "talentBlackboard": [],
                    "skills": [
                        {"prefabKey": "bounceattackp1", "cooldown": 15.0, "blackboard": []},
                    ],
                },
            }
        ],
    }
    boss = _resolve_stage_enemy_entry("enemy_1527_martyr", 1, 0, None, enemy_db, {}, {})
    assert "bounceattackp1" in boss.stub_skills
    assert not boss.unhandled_skills

    st = _make_stage(
        tile_keys=["tile_road", "tile_sleep_road", "tile_balloon"],
        devices=[
            StagePredefinedDevice(device_id="trap_316_ubtower", row=0, col=0),
            StagePredefinedDevice(device_id="trap_218_fttree", row=0, col=0),
        ],
        enemies=[boss],
    )
    level_json: dict[str, Any] = {
        "runes": [
            {
                "key": "env_system_new",
                "difficultyMask": "ALL",
                "blackboard": [{"key": "key", "valueStr": "env_005_mainline12_sightSystem"}],
            },
            {
                "key": "global_squad_num_limit",
                "difficultyMask": "ALL",
                "blackboard": [{"key": "value", "value": 8}],
            },
            {
                "key": "env_gbuff_new",
                "difficultyMask": "ALL",
                "blackboard": [
                    {"key": "key", "valueStr": "deploy_damage"},
                    {"key": "hp_ratio", "value": -0.2},
                ],
            },
            {
                "key": "env_system_new",
                "difficultyMask": "ALL",
                "blackboard": [{"key": "key", "valueStr": "env_026_act41side"}],
            },
        ],
        "globalBuffs": [],
        "waves": [
            {
                "fragments": [
                    {"actions": [{"actionType": "WITHDRAW_PREDEFINED", "key": "x"}]}
                ]
            }
        ],
    }
    res = audit_stage_gimmicks(st, level_json)
    assert res.is_clean is True
    assert res.is_strictly_clean is False
    assert "tile_sleep_road" in res.stubbed_tiles
    assert "tile_balloon" in res.stubbed_tiles
    assert "trap_316_ubtower" in res.stubbed_devices
    assert "trap_218_fttree" in res.stubbed_devices
    assert "env_system_new(env_005_mainline12_sightSystem)" in res.stubbed_runes
    assert "global_squad_num_limit" in res.stubbed_runes
    assert "env_gbuff_new(deploy_damage)" in res.stubbed_runes
    assert "env_system_new(env_026_act41side)" in res.stubbed_runes
    assert any("enemy_1527_martyr" in e for e in res.stubbed_enemies)
    assert res.unsupported_wave_actions == ["WITHDRAW_PREDEFINED"]

    cli_txt = format_stage_audit_cli(res)
    assert "STUB_WARN(" in cli_txt
    assert "[STUB -" in cli_txt
    api_d = res.to_api_dict()
    assert api_d["is_clean"] is True
    assert api_d["is_strictly_clean"] is False
    assert api_d["stub_warning_count"] == len(res.stub_warnings)


def test_ebuff_skill_radius_alias_supported() -> None:
    from src.sim.battle_sim import _parse_stage_runes

    level_json: dict[str, Any] = {
        "runes": [
            {
                "key": "ebuff_skill_radius",
                "difficultyMask": "FOUR_STAR",
                "blackboard": [
                    {"key": "enemy", "valueStr": "enemy_1505_frstar"},
                    {"key": "scale", "value": 1.5},
                ],
            }
        ],
        "globalBuffs": [],
    }
    runes_cm = _parse_stage_runes(level_json, challenge_mode=True)
    assert not runes_cm.unhandled_runes
    assert runes_cm.enemy_skill_radius_mul.get("enemy_1505_frstar") == 1.5


def test_rust_engine_device_kind_ssot_self_consistency() -> None:
    """Guarantee STUB_DEVICE_KINDS + CONTROLLER_MARKER_DEVICE_KINDS never drift from Rust engine.rs."""
    import re
    from pathlib import Path

    from src.sim.native_bridge import CONTROLLER_MARKER_DEVICE_KINDS, STUB_DEVICE_KINDS

    root = Path(__file__).resolve().parents[1]
    types_src = (root / "rust" / "stonefish_sim" / "src" / "types.rs").read_text(encoding="utf-8")
    engine_src = (root / "rust" / "stonefish_sim" / "src" / "engine.rs").read_text(encoding="utf-8")

    m_enum = re.search(r"pub enum DeviceKind \{([^}]+)\}", types_src)
    assert m_enum is not None
    variants = [
        ln.strip().rstrip(",")
        for ln in m_enum.group(1).splitlines()
        if ln.strip() and not ln.strip().startswith(("#", "//"))
    ]

    # Locate the empty `{}` arm in tick_devices and the instant self-destruct arm dynamically.
    m_empty = re.search(
        r"DeviceKind::[A-Za-z0-9_]+(?:\s*\|\s*DeviceKind::[A-Za-z0-9_]+)*\s*=>\s*\{\s*\}",
        engine_src,
    )
    m_empty_all = list(
        re.finditer(
            r"DeviceKind::[A-Za-z0-9_]+(?:\s*\|\s*DeviceKind::[A-Za-z0-9_]+)*\s*=>\s*\{\s*\}",
            engine_src,
        )
    )
    assert m_empty is not None and m_empty_all
    m_self_destruct = re.search(
        r"DeviceKind::[A-Za-z0-9_]+(?:\s*\|\s*DeviceKind::[A-Za-z0-9_]+)*\s*=>\s*\{\s*self\.devices\[di\]\.triggered\s*=\s*true;\s*self\.devices\[di\]\.active\s*=\s*false;\s*false\s*\}",
        engine_src,
    )
    assert m_self_destruct is not None

    ignored_spans = [m.span() for m in m_empty_all] + [m_self_destruct.span()]

    def _to_snake(name: str) -> str:
        return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()

    detected_noops: set[str] = set()
    for v in variants:
        if v == "Other":
            continue
        real_hits = 0
        for mh in re.finditer(r"DeviceKind::" + re.escape(v) + r"\b", engine_src):
            pos = mh.start()
            if any(lo <= pos < hi for lo, hi in ignored_spans):
                continue
            real_hits += 1
        if real_hits == 0:
            detected_noops.add(_to_snake(v))

    expected = STUB_DEVICE_KINDS | CONTROLLER_MARKER_DEVICE_KINDS
    assert detected_noops == expected, (
        f"Drift detected between Rust engine.rs no-op DeviceKinds and native_bridge SSOT!\n"
        f"  Only in Rust no-ops : {sorted(detected_noops - expected)}\n"
        f"  Only in Python SSOT : {sorted(expected - detected_noops)}"
    )
