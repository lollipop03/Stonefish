from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_core_modules_import_without_pyqt5_or_cv2():
    code = (
        "import sys\n"
        "sys.modules['PyQt5'] = None\n"
        "sys.modules['cv2'] = None\n"
        "sys.modules['PIL'] = None\n"
        "import src.ml.active_learner, src.sim.danger_zone, src.sim.battle_sim_models, "
        "src.sim.battle_sim, src.sim.battle_sim_optimizer, src.ml.squad_transformer, src.ml.recommender, "
        "src.roguelike.roguelike, src.roguelike.roguelike_copilot, src.sim.action_plan, src.ml.experiment_mutator, "
        "src.ml.synergy_transformer, src.ml.pattern_placement_prior, src.core.text_search, src.api.api_serializers, src.api.api_http, "
        "src.api.api_server, src.main\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr


def test_battle_vision_imports_without_pyqt5():
    pytest.importorskip("cv2")
    code = (
        "import sys\n"
        "sys.modules['PyQt5'] = None\n"
        "import src.vision.battle_vision\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
