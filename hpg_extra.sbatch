#!/bin/bash
# 1.6B AdamW trained to Muon's 5,000-step held-out loss (7,700 steps), with all canary insertions in its last 5,000
# steps. Completes the "AdamW lengthened" design at 1.6B. One GPU; about 18 h of training.
#   sbatch code/hpg_extra.sbatch          (from /blue/gaitor_club/$USER/muonmem)
# The job reads its own time limit, saves before it runs out, and re-submits itself until the run is finished,
# so it works with any --time the partition allows (12:00:00 below; raise it if longer jobs are permitted).
#SBATCH --job-name=muonmem6
#SBATCH --account=gaitor_club
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -uo pipefail
ROOT=${ROOT:-/blue/gaitor_club/$USER/muonmem}
cd "$ROOT"
module load python >/dev/null 2>&1 || true
source env/bin/activate
D="$ROOT/data"; R="$ROOT/runs"; mkdir -p "$R" logs
RESUB=${RESUB:-0}; MAXRESUB=${MAXRESUB:-4}
NAME=adamw_hf1600_eqd; STEPS=7700; WIN=5000
ARGS="--opt adamw --lr 5e-4 --n_layer 48 --n_head 25 --d_model 1600 --chunk 8"
COMMON="--batch 32 --accum 16 --seq 1024 --eval_every 250 --save_every_min 10 --resume --compile --ckpt_fracs 1.0"
HF="0,1,2,4,8,16,32,64,128"; NPG=500; NNON=16000; NUNSEEN=16000
if [ -n "${TEST_TINY:-}" ]; then  # local smoke test only
  NAME=tiny_eqd; STEPS=30; WIN=20; ARGS="--opt adamw --lr 3e-3 --n_layer 1 --n_head 2 --d_model 64 --chunk 2"
  COMMON="--batch 4 --accum 2 --seq 128 --eval_every 6 --save_every_min 10 --resume --ckpt_fracs 1.0"
  HF="0,1,2"; NPG=3; NNON=20; NUNSEEN=10
fi

# Time left in this allocation, in hours (squeue %L: [D-]HH:MM:SS or MM:SS). Fallback: 12 h.
left_h() {
  local t; t=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %L 2>/dev/null | tail -n 1)
  python - "$t" <<'PY'
import sys
t = sys.argv[1].strip() if len(sys.argv) > 1 else ""
try:
    d, _, hms = t.rpartition("-")
    p = [int(x) for x in hms.split(":")]
    while len(p) < 3: p.insert(0, 0)
    print((int(d or 0) * 86400 + p[0] * 3600 + p[1] * 60 + p[2]) / 3600)
except Exception:
    print(12.0)
PY
}
LEFT=$(left_h)
TRAIN_H=$(python -c "print(max(0.2, $LEFT - 1.5))")      # keep 1.5 h for evaluation and upload
SOFT_S=$(python -c "print(int(max(0.0, $LEFT - 0.75) * 3600))")
echo "[$(date)] $NAME, attempt $((RESUB + 1)) on $(hostname): ${LEFT} h allocated, training for up to ${TRAIN_H} h"

again() {  # $1 = reason
  bash "$ROOT/code/push_results.sh" "extra $NAME (partial)" || true
  if [ "$RESUB" -lt "$MAXRESUB" ] && sbatch --export=ALL,RESUB=$((RESUB + 1)) "$ROOT/code/hpg_extra.sbatch"; then
    echo "CONTINUES in a new job ($1)"
  else
    echo "NOT FINISHED ($1): run  sbatch code/hpg_extra.sbatch  to resume"
  fi
  exit 0
}

cd "$ROOT/code"
OUT="$R/$NAME"; mkdir -p "$OUT"
CAN="$D/canaries_${STEPS}_w${WIN}_f0-128.pt"
(  flock 9
   [ -f "$CAN" ] || python canaries.py --heldout "$D/heldout.bin" --n_per_group $NPG --total_steps $STEPS \
                      --freqs "$HF" --window $WIN --out "$CAN"
) 9>"$D/.canaries.lock"
[ -f "$CAN" ] || { echo "!! canary file missing: $CAN"; exit 1; }
if [ ! -f "$OUT/DONE" ]; then
  python train.py --data "$D" --canaries "$CAN" --out "$OUT" --steps $STEPS $ARGS $COMMON \
    --time_limit_h "$TRAIN_H" >> "$OUT/train.log" 2>&1 || echo "!! train exited with an error"
fi
tail -n 2 "$OUT/train.log"
[ -f "$OUT/DONE" ] || again "training not complete"
if [ ! -f "$OUT/mem_final.json" ]; then
  [ "$SECONDS" -lt "$SOFT_S" ] || again "no time left for canary evaluation"
  python eval_mem.py --ckpt "$OUT/ckpt_${STEPS}.pt" --canaries "$CAN" --out "$OUT/mem_final.json" \
    --per_canary "$OUT/per_canary.npz" > "$OUT/eval.log" 2>&1 || echo "!! eval exited with an error"
fi
if [ ! -f "$OUT/natural_big.npz" ]; then
  [ "$SECONDS" -lt "$SOFT_S" ] || again "no time left for the ordinary-text test"
  python eval_natural.py --ckpt "$OUT/ckpt_${STEPS}.pt" --data "$D" --canaries "$CAN" --out "$OUT/natural_big.npz" \
    --n_steps 100000 --rows 8 --n_non $NNON --n_unseen $NUNSEEN --cover_steps $STEPS --bs 32 > "$OUT/nat.log" 2>&1 \
    || echo "!! ordinary-text test failed"
  tail -n 1 "$OUT/nat.log"
fi
[ -f "$OUT/mem_final.json" ] && [ -f "$OUT/natural_big.npz" ] && rm -f "$OUT/state.pt"
ls "$OUT" | tr '\n' ' '; echo
bash "$ROOT/code/push_results.sh" "extra $NAME" || echo "!! upload failed (results are still on disk)"
[ -f "$OUT/natural_big.npz" ] && echo "FINISHED $NAME" || echo "NOT FINISHED $NAME: run  sbatch code/hpg_extra.sbatch"
