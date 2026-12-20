"""Unit tests for Phase 2 `spatial_joint` architecture (2D Grid CNN + Lane tokens + Joint Unit x Tile)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from src.rl_env import TacticalDeploymentEnv, load_prepared_stages
from src.rl_model import (
    GRID_DYN_C,
    GRID_H,
    GRID_STATIC_C,
    GRID_W,
    LANE_DIM,
    MAX_LANES,
    TacticalTransformer,
    TransformerConfig,
)
from src.rl_train import EliteStar3Buffer, PPOConfig, ReSTConfig, train_ppo, train_rest_em
from src.targeted_search import search_stage_targeted_with_transitions


def test_spatial_joint_obs_act_eval_grad_and_roundtrip(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    stages, cat = load_prepared_stages(
        ["synth:corridor", "synth:split"], min_rarity=1, max_rarity=4, dt=0.25, max_tiles=40, warm_ranges=False
    )
    env = TacticalDeploymentEnv(stages, cat, pool_size=12, backend="cpp", max_tiles=40)
    try:
        obs0 = env.reset(1)  # synth:split has 2 distinct lanes
        assert obs0["grid_static"].shape == (GRID_STATIC_C, GRID_H, GRID_W)
        assert obs0["grid_dyn"].shape == (GRID_DYN_C, GRID_H, GRID_W)
        assert obs0["tile_rc"].shape == (env.max_tiles, 2)
        assert obs0["lanes"].shape == (MAX_LANES, LANE_DIM)
        assert obs0["lane_valid"].shape == (MAX_LANES,)
        assert obs0["tile_lane_inc"].shape == (env.max_tiles, MAX_LANES)
        assert int(obs0["lane_valid"].sum().item()) == 2
        assert float(obs0["tile_lane_inc"].max().item()) >= 0.99

        cfg = TransformerConfig.from_preset("small", arch="spatial_joint", ffn_type="swiglu")
        model = TacticalTransformer(cfg)
        assert model.use_grid_cnn and model.use_lanes and model.joint_unit_tile
        model.eval()

        # act vs act_batch exact match
        a1, t1, d1, lp1, v1, pf1, df1 = model.act(
            obs0, env.tile_pair_features, env.dir_features, deterministic=True
        )
        b_res = model.act_batch(
            [obs0, obs0],
            [env.tile_pair_features, env.tile_pair_features],
            [env.dir_features, env.dir_features],
            deterministic=True,
        )
        assert b_res[0][:3] == (a1, t1, d1)
        assert abs(b_res[0][3] - lp1) < 1e-5
        assert abs(b_res[0][4] - v1) < 1e-5

        # evaluate_actions exact log_prob & value match + full gradient flow
        safe_u = min(a1, env.max_units - 1)
        batch = {
            "meta": obs0["meta"].unsqueeze(0),
            "tiles": obs0["tiles"].unsqueeze(0),
            "tile_valid": obs0["tile_valid"].unsqueeze(0),
            "units": obs0["units"].unsqueeze(0),
            "unit_valid": obs0["unit_valid"].unsqueeze(0),
            "enemies": obs0["enemies"].unsqueeze(0),
            "enemy_valid": obs0["enemy_valid"].unsqueeze(0),
            "action_mask": obs0["action_mask"].unsqueeze(0),
            "tile_action_mask": obs0["tile_action_mask"][safe_u].unsqueeze(0),
            "tile_mask_all": obs0["tile_action_mask"].unsqueeze(0),
            "tile_pair_feats": pf1.clone().unsqueeze(0),
            "dir_feats": df1.clone().unsqueeze(0),
            "grid_static": obs0["grid_static"].unsqueeze(0),
            "grid_dyn": obs0["grid_dyn"].unsqueeze(0),
            "tile_rc": obs0["tile_rc"].unsqueeze(0),
            "lanes": obs0["lanes"].unsqueeze(0),
            "lane_valid": obs0["lane_valid"].unsqueeze(0),
            "tile_lane_inc": obs0["tile_lane_inc"].unsqueeze(0),
            "act_id": torch.tensor([a1], dtype=torch.long),
            "t_act": torch.tensor([t1], dtype=torch.long),
            "d_act": torch.tensor([d1], dtype=torch.long),
        }
        model.train()
        ev_lp, ev_ent, ev_val, ev_s3 = model.evaluate_actions(batch, return_star3_logit=True)
        assert abs(float(ev_lp.item()) - lp1) < 1e-4, f"lp mismatch: {ev_lp.item()} vs {lp1}"
        assert abs(float(ev_val.item()) - v1) < 1e-4
        assert torch.isfinite(ev_ent).all() and torch.isfinite(ev_s3).all()

        loss = -ev_lp.mean() + ev_val.pow(2).mean() + ev_s3.pow(2).mean()
        loss.backward()
        assert model.grid_cnn is not None and model.grid_cnn.stem.weight.grad is not None
        assert model.lane_proj is not None and model.lane_proj.weight.grad is not None
        assert model.joint_lse_scale is not None and model.joint_lse_scale.grad is not None
        assert model.joint_role_w is not None and model.joint_role_w.weight.grad is not None

        # Checkpoint round-trip
        ckpt = tmp_path / "sj.pt"
        model.eval()
        model.save_checkpoint(ckpt, extra={"tag": "phase2"})
        reloaded, extra = TacticalTransformer.load_checkpoint(ckpt)
        assert extra["tag"] == "phase2"
        assert reloaded.arch == "spatial_joint"
        r_lp, _, r_val = reloaded.evaluate_actions(batch)
        assert abs(float(r_lp.item()) - float(ev_lp.item())) < 1e-5
        assert abs(float(r_val.item()) - float(ev_val.item())) < 1e-5

        # Legacy v4 checkpoint compatibility on obs with new grid/lane keys
        v4_path = Path("checkpoints/v4_p1_4star_s1.best.pt")
        if v4_path.exists():
            v4_m, _ = TacticalTransformer.load_checkpoint(v4_path)
            assert not v4_m.use_grid_cnn and not v4_m.use_lanes and not v4_m.joint_unit_tile
            va, vt, vd, vlp, vv, _, _ = v4_m.act(obs0, env.tile_pair_features, env.dir_features, deterministic=True)
            assert np.isfinite(vlp) and np.isfinite(vv) and 0 <= va < env.num_primary_actions
    finally:
        env.close()


def test_spatial_joint_targeted_search_buffer_ppo_and_rest(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    stages, cat = load_prepared_stages(
        ["synth:corridor"], min_rarity=1, max_rarity=4, dt=0.25, max_tiles=32, warm_ranges=False
    )
    env = TacticalDeploymentEnv(stages, cat, pool_size=12, backend="cpp", max_tiles=32)
    try:
        cfg = TransformerConfig.from_preset("nano", arch="spatial_joint", ffn_type="swiglu")
        model = TacticalTransformer(cfg)
        out, trs = search_stage_targeted_with_transitions(model, env, 0, budget=6)
        assert out.total_enemies > 0
        assert len(trs) > 0

        # Buffer save/load with max_tiles expansion
        buf = EliteStar3Buffer(max_per_stage=2, max_total_eps=8)
        buf.add(0, env.default_pool, out, trs, min_stars=0)
        assert buf.num_episodes == 1
        bpath = tmp_path / "buf.pt"
        buf.save(bpath, [s.stage.code for s in stages])

        buf2 = EliteStar3Buffer(max_per_stage=2, max_total_eps=8)
        loaded = buf2.load(bpath, [s.stage.code for s in stages], max_tiles=40, max_units=12)
        assert loaded == 1
        sb = buf2.sample_batch(4, np.random.default_rng(0))
        assert sb is not None
        assert sb["grid_static"].shape == (4, GRID_STATIC_C, GRID_H, GRID_W)
        assert sb["grid_dyn"].shape == (4, GRID_DYN_C, GRID_H, GRID_W)
        assert sb["tile_rc"].shape == (4, 40, 2)
        assert sb["lanes"].shape == (4, MAX_LANES, LANE_DIM)
        assert sb["tile_lane_inc"].shape == (4, 40, MAX_LANES)
        assert sb["tile_mask_all"].shape == (4, 12, 40)

        # 1-update PPO smoke test
        p_cfg = PPOConfig(
            updates=1,
            episodes_per_update=2,
            batch_envs=2,
            ppo_epochs=1,
            minibatch_size=8,
            eval_every=1,
            checkpoint_dir=tmp_path,
            run_name="sj_ppo_smoke",
            threads=1,
        )
        m_ppo, hist_p, _ = train_ppo(env, cfg, p_cfg)
        assert len(hist_p) == 1 and m_ppo.arch == "spatial_joint"

        # 1-round ReST-EM with Phase 1 targeted repair smoke test
        r_cfg = ReSTConfig(
            rounds=1,
            seed_heur_trials=2,
            seed_hard_extra=0,
            samples_canon=1,
            samples_rand=0,
            m_steps_per_round=2,
            batch_size=8,
            repair_budget=4,
            repair_max_stages=1,
            repair_mode="targeted",
            batch_envs=2,
            checkpoint_dir=tmp_path,
            run_name="sj_rest_smoke",
            threads=1,
        )
        m_rest, hist_r, _ = train_rest_em(env, cfg, r_cfg)
        assert len(hist_r) == 1 and m_rest.arch == "spatial_joint"
    finally:
        env.close()


def test_ppo_balanced_p2_kl_grpo_smoke(tmp_path: Path) -> None:
    """Smoke test `train_ppo` with balanced P1/P2 sampling, `grpo_group_size=2`, `kl_coef>0`, and `init_buffer_path`."""
    from dataclasses import replace
    import math
    from src.rl_env import TacticalDeploymentEnv, load_prepared_stages
    from src.rl_model import TacticalTransformer, TransformerConfig
    from src.rl_train import EliteStar3Buffer, PPOConfig, train_ppo

    stages, cat4 = load_prepared_stages(["synth:corridor"], min_rarity=1, max_rarity=4, dt=0.25, max_tiles=40)
    env = TacticalDeploymentEnv(
        stages,
        cat4,
        pool_size=12,
        backend="cpp",
        max_tiles=40,
        use_p1_squad=True,
        use_p2_template=True,
        guard_premature_hold=True,
    )
    try:
        cfg = TransformerConfig.from_preset("tiny", arch="spatial_joint", ffn_type="swiglu", enemy_spatial_bias=True)
        model = TacticalTransformer(cfg)

        # Build a minimal valid 3★ buffer episode so `init_buffer_path` is exercised deterministically.
        bpath = tmp_path / "seed_buf.pt"
        obs = env.reset(0)
        pool = list(env.active_pool_indices)
        trs = []
        done = False
        out = None
        while not done:
            pf = env.tile_pair_features(0)
            df = env.dir_features(0, 0)
            a_i = env.act_hold_id if bool(obs["action_mask"][env.act_hold_id].item()) else env.act_wait_id
            n_obs, rw, done, out = env.step(a_i, 0, 0)
            trs.append((obs, obs["tile_action_mask"][0], pf, df, int(a_i), 0, 0, 0.0, 0.0, float(rw)))
            obs = n_obs
        assert out is not None
        ebuf = EliteStar3Buffer(max_per_stage=2, max_total_eps=8)
        added = ebuf.add(0, pool, replace(out, cleared=True, stars=3, leaked_count=0, ally_deaths=0), trs, min_stars=3)
        assert added
        ebuf.save(bpath, [s.stage.code for s in stages])

        p_cfg = PPOConfig(
            updates=2,
            episodes_per_update=4,
            batch_envs=2,
            ppo_epochs=1,
            minibatch_size=8,
            p2_ratio=0.5,
            kl_coef=0.05,
            grpo_group_size=2,
            init_buffer_path=bpath,
            sil_coef=0.2,
            sil_steps_per_epoch=1,
            sil_batch_size=8,
            eval_every=2,
            checkpoint_dir=tmp_path,
            run_name="sj_grpo_smoke",
            threads=1,
        )
        statuses: list[str] = []
        trained, hist, best_pt = train_ppo(env, cfg, p_cfg, on_status=statuses.append)
        assert len(hist) == 2
        assert best_pt.exists()
        assert all(math.isfinite(m.policy_loss) and math.isfinite(m.value_loss) for m in hist)
        assert any("[PPO init buf] loaded 1 eps" in s for s in statuses)
        assert trained.cfg.arch == "spatial_joint"
    finally:
        env.close()

