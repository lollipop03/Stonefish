"""Bootstrap fresh Colab T4 session with cached wheel support, then run any script in a clean child process."""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

env = os.environ.copy()
cargo_bin = os.path.expanduser("~/.cargo/bin")
env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
env["PYTHONUNBUFFERED"] = "1"
env["PYTHONPATH"] = "/content/Stonefish"


def run(cmd: list[str] | str, *, cwd: str | None = None, shell: bool = False) -> None:
    print(f"\n>>> RUN (cwd={cwd or os.getcwd()}): {cmd}", flush=True)
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env, shell=shell,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise SystemExit(rc)


if shutil.which("nvidia-smi"):
    subprocess.call(["nvidia-smi"])
import torch  # noqa: E402
print(f"Python: {sys.version} | cpus: {os.cpu_count()} | torch: {torch.__version__} | cuda: {torch.cuda.is_available()}", flush=True)

# 1) Clone base branch + extract full code patch
run("rm -rf /content/Stonefish && git clone --depth 1 -b pr/rcsp-tactical-policy https://github.com/lollipop03/Stonefish.git /content/Stonefish", shell=True)
with tarfile.open("/content/code_patch_full.tar.gz", "r:gz") as tf:
    tf.extractall("/content/Stonefish", filter="data")
run(["git", "status", "-s"], cwd="/content/Stonefish")

# 2) Install prebuilt wheel if uploaded, else build once and save to /content/stonefish_sim_prebuilt.whl
prebuilt = Path("/content/stonefish_sim_prebuilt.whl")
if prebuilt.exists():
    print("[WHEEL] Installing prebuilt stonefish_sim wheel!", flush=True)
    pep_whl = Path("/tmp/stonefish_sim-0.1.0-cp313-cp313-manylinux_2_35_x86_64.whl")
    shutil.copy2(prebuilt, pep_whl)
    run([sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", "--ignore-requires-python", str(pep_whl)])
else:
    run([sys.executable, "-m", "pip", "install", "-q", "maturin"])
    if not shutil.which("cargo", path=env["PATH"]):
        run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y", shell=True)
    run("rm -rf /tmp/wheels && mkdir -p /tmp/wheels", shell=True)
    run(["maturin", "build", "--release", "--interpreter", sys.executable, "--out", "/tmp/wheels"], cwd="/content/Stonefish/rust/stonefish_sim")
    wheels = glob.glob("/tmp/wheels/stonefish_sim-*.whl")
    if not wheels:
        raise SystemExit("No stonefish_sim wheel built")
    shutil.copy2(wheels[0], prebuilt)
    run([sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", "--ignore-requires-python", wheels[0]])

run([sys.executable, "-c", "import stonefish_sim; print('stonefish_sim:', stonefish_sim.engine_info(), 'NativeEnvSnapshot:', hasattr(stonefish_sim, 'NativeEnvSnapshot'))"], cwd="/content/Stonefish")

# 3) Sync KR gamedata + sparse-checkout levels pinned to gamedata.lock.json
run([sys.executable, "-m", "src.main", "sync", "--server", "kr"], cwd="/content/Stonefish")
lock_sha = json.loads(Path("/content/Stonefish/gamedata.lock.json").read_text(encoding="utf-8"))["commit_sha"]
run("rm -rf /tmp/ak_levels && git clone --depth 1 --filter=blob:none --sparse https://github.com/ArknightsAssets/ArknightsGamedata.git /tmp/ak_levels", shell=True)
run(["git", "sparse-checkout", "set", "kr/gamedata/levels"], cwd="/tmp/ak_levels")
rc_pin = subprocess.call(["git", "fetch", "--depth", "1", "origin", lock_sha], cwd="/tmp/ak_levels")
if rc_pin == 0:
    subprocess.call(["git", "checkout", "--detach", lock_sha], cwd="/tmp/ak_levels")
run("mkdir -p /content/Stonefish/data/kr/gamedata/levels && cp -r --update=none /tmp/ak_levels/kr/gamedata/levels/. /content/Stonefish/data/kr/gamedata/levels/", shell=True)
run("rm -rf /tmp/ak_levels", shell=True)
lvl_count = sum(1 for _ in Path("/content/Stonefish/data/kr/gamedata/levels").rglob("level_*.json"))
print(f"[BOOTSTRAP_V2_DONE] Total level_*.json installed: {lvl_count}", flush=True)
