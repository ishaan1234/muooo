#!/bin/bash
# Round 2: matched-loss + density controls at 405M/840M/1.6B, LR robustness at 405M, longer (8B-token) training at 405M.
#   sbatch code/hpg_round2.sbatch          (from /blue/gaitor_club/$USER/muonmem)
# Re-submitting the same command resumes unfinished runs; finished runs exit immediately.
# 4 CPU / 30G per task so 8 concurrent tasks fit the group QoS (cpu=32, gpu=8, mem=250G).
#SBATCH --job-name=muonmem2
#SBATCH --account=gaitor_club
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=12:00:00
#SBATCH --array=0-13%8
#SBATCH --output=logs/%x_%a_%j.out

set -uo pipefail
ROOT=${ROOT:-/blue/gaitor_club/$USER/muonmem}
cd "$ROOT"
module load python >/dev/null 2>&1 || true
source env/bin/activate
D="$ROOT/data"; R="$ROOT/runs"; mkdir -p "$R" logs
TIME_LIMIT_H=${TIME_LIMIT_H:-11.0}   # leave ~1 h of the 12 h allocation for evaluation + upload
HF="0,1,2,4,8,16,32,64,128"
COMMON="--batch 32 --accum 16 --seq 1024 --eval_every 250 --ckpt_fracs 0.5,1.0 --save_every_min 10 --resume --compile"
S162="--n_layer 12 --n_head 12 --d_model 768"
S405="--n_layer 24 --n_head 16 --d_model 1024"
S840="--n_layer 36 --n_head 20 --d_model 1280 --chunk 16"
S1600="--n_layer 48 --n_head 25 --d_model 1600 --chunk 8"
# name | steps | args        (longest first: array tasks start in index order)
# Matched-loss step counts are set so Muon's final val loss ~= AdamW's at 5000 steps
# (405M 2.951, 840M 2.880, 1.6B 2.853). AdamW at the same short length = equal canary density control.
JOBS=(
  "muon_hf1600_s3600|3600|--opt muon --lr 5e-4 $S1600"
  "adamw_hf1600_s3600|3600|--opt adamw --lr 5e-4 $S1600"
  "adamw_hf405_long|15000|--opt adamw --lr 1e-3 $S405"            # ~7.9B tokens (~Chinchilla for 405M)
  "muon_hf405_long|15000|--opt muon --lr 1e-3 $S405"
  "muon_hf840_s3900|3900|--opt muon --lr 7.5e-4 $S840"
  "adamw_hf840_s3900|3900|--opt adamw --lr 7.5e-4 $S840"
  "muon_hf405_s4000|4000|--opt muon --lr 1e-3 $S405"
  "adamw_hf405_s4000|4000|--opt adamw --lr 1e-3 $S405"
  "adamw_hf405_lr2e-3|5000|--opt adamw --lr 2e-3 $S405"            # LR robustness (base lr 1e-3)
  "adamw_hf405_lr3e-3|5000|--opt adamw --lr 3e-3 $S405"
  "adamw_hf405_lr5e-4|5000|--opt adamw --lr 5e-4 $S405"
  "muon_hf405_lr2e-3|5000|--opt muon --lr 2e-3 $S405"
  "muon_hf405_lr5e-4|5000|--opt muon --lr 5e-4 $S405"
  "adamw_hf162_s4250|4250|--opt adamw --lr 1.5e-3 $S162"          # density control for muon_hf162_s4250
)
if [ -n "${TEST_TINY:-}" ]; then  # local smoke test only
  COMMON="--batch 4 --accum 2 --seq 128 --eval_every 6 --ckpt_fracs 0.5,1.0 --save_every_min 10 --resume"
  for i in "${!JOBS[@]}"; do IFS='|' read -r n s a <<< "${JOBS[$i]}"
    a=$(echo "$a" | sed -E 's/--n_layer [0-9]+ --n_head [0-9]+ --d_model [0-9]+( --chunk [0-9]+)?/--n_layer 1 --n_head 2 --d_model 64 --chunk 2/')
    JOBS[$i]="$n|$((s/300))|$a"; done
  HF="0,1,2"
fi
IFS='|' read -r NAME STEPS ARGS <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
OUT="$R/$NAME"; mkdir -p "$OUT"
CAN="$D/canaries_${STEPS}_f0-128.pt"
echo "[$(date)] task $SLURM_ARRAY_TASK_ID: $NAME ($STEPS steps) on $(hostname)"
cd "$ROOT/code"
(  flock 9   # build each canary file once, even when several tasks start together
   [ -f "$CAN" ] || python canaries.py --heldout "$D/heldout.bin" --n_per_group ${NPG:-500} \
                      --total_steps "$STEPS" --freqs "$HF" --out "$CAN"
) 9>"$D/.canaries.lock"
[ -f "$CAN" ] || { echo "!! canary file missing: $CAN"; exit 1; }
if [ ! -f "$OUT/DONE" ]; then
  python train.py --data "$D" --canaries "$CAN" --out "$OUT" --steps "$STEPS" $ARGS $COMMON \
    --time_limit_h "$TIME_LIMIT_H" >> "$OUT/train.log" 2>&1 || echo "!! train exited with an error"
fi
if [ -f "$OUT/DONE" ] && [ ! -f "$OUT/mem_final.json" ]; then
  python eval_mem.py --ckpt "$OUT/ckpt_${STEPS}.pt" --canaries "$CAN" --out "$OUT/mem_final.json" \
    --per_canary "$OUT/per_canary.npz" > "$OUT/eval.log" 2>&1 || echo "!! eval exited with an error"
fi
tail -n 3 "$OUT/train.log"; ls "$OUT"
bash "$ROOT/code/push_results.sh" "r2 task $SLURM_ARRAY_TASK_ID $NAME" || echo "!! upload failed (results are still on disk)"
[ -f "$OUT/mem_final.json" ] && echo "FINISHED $NAME" || echo "NOT FINISHED $NAME: re-submit to resume"
