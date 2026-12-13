#!/usr/bin/env bash
# Unattended experiment queue v2. Fixes the v1 self-matching pgrep wait.
set -u
cd /home/ubuntu/Stonefish
L=logs
mkdir -p "$L" artifacts/ref

say() { echo; echo "########## $(date -u +%H:%M:%S) $* ##########"; }

GATE=".venv/bin/python scripts/gate_eval.py"

# ---------- 1. hard-val gate for the hard-trained checkpoint ----------
say "STEP 1: hard-val gate, v3_m8_hardtrain, 3 draws (m8 collapsed in-training: 0.0%)"
$GATE --checkpoint checkpoints/v3_m8_hardtrain.best.pt \
  --stages real:hard-val --pools 0,901,902 --search-k 1 \
  --label "m8 hard-val" --out artifacts/ref/gate_hardval_m8.json 2>&1 | tee "$L/s1.log" | tail -28

# ---------- 2. fresh 44-map easy holdout ----------
say "STEP 2a: easy-holdout 44 maps, v3_d2b (never trained on these)"
$GATE --checkpoint checkpoints/v3_d2b_lowcplx_tiny45.best.pt \
  --stages real:easy-holdout --pools 0,901,902 --search-k 1 \
  --label "d2b easy-holdout" --out artifacts/ref/gate_easyhold_d2b.json 2>&1 | tee "$L/s2a.log" | tail -18

say "STEP 2b: easy-holdout 44 maps, v3_m7_mega (CONTAMINATED - trained on them; reference only)"
$GATE --checkpoint checkpoints/v3_m7_mega.best.pt \
  --stages real:easy-holdout --pools 0,901,902 --search-k 1 \
  --label "m7 easy-holdout (contaminated)" --out artifacts/ref/gate_easyhold_m7.json 2>&1 | tee "$L/s2b.log" | tail -18

# ---------- 3. is 85% even reachable? squad census on hard-val ----------
say "STEP 3: hard-val census, 8 squad draws, K=4 portfolio (bounds the 85% gate)"
$GATE --checkpoint checkpoints/v3_d2b_lowcplx_tiny45.best.pt \
  --stages real:hard-val --pools 0,901,902,303,404,505,606,707 --search-k 4 --search-mode portfolio \
  --label "d2b hard-val census 8 draws" --out artifacts/ref/gate_hardval_census.json 2>&1 | tee "$L/s3.log" | tail -32

# ---------- 4. search depth on hard maps (best available model, not the collapsed one) ----------
say "STEP 4: hard-val K=16 hybrid + exact-Python top-m, v3_d2b"
$GATE --checkpoint checkpoints/v3_d2b_lowcplx_tiny45.best.pt \
  --stages real:hard-val --pools 0,901,902 --search-k 16 \
  --extra="--search-mode hybrid --guard-hold --verify-python --verify-top-m 6" \
  --label "d2b hard-val K16 hybrid python" --out artifacts/ref/gate_hardval_search.json 2>&1 | tee "$L/s4.log" | tail -28

# ---------- 5. warm-start hard training from the easy-best policy ----------
say "STEP 5: hard-train warm-started from v3_m7_mega (avoids the from-scratch collapse)"
timeout 7000 .venv/bin/stonefish train \
  --resume checkpoints/v3_m7_mega.best.pt \
  --stages real:hard-train --val-stages real:hard-val \
  --preset small --ffn-type swiglu --max-rarity 4 \
  --roster artifacts/ref/roster_e0_median.json --stage-levels \
  --bc-trials 6 --bc-hard-extra 20 --rest-rounds 3 --updates 0 --lr 4.5e-4 \
  --batch-envs 12 --threads 1 --name v3_m10_hard_warm 2>&1 | tee "$L/s5.log" | tail -22

if [ -f checkpoints/v3_m10_hard_warm.best.pt ]; then
  say "STEP 6: hard-val gate for the warm-started model"
  $GATE --checkpoint checkpoints/v3_m10_hard_warm.best.pt \
    --stages real:hard-val --pools 0,901,902 --search-k 1 \
    --label "m10 hard warm" --out artifacts/ref/gate_hardval_m10.json 2>&1 | tee "$L/s6.log" | tail -28
fi

say "QUEUE COMPLETE"
