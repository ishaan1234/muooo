#!/bin/bash
# Round 2: matched-loss Muon runs at 405M/840M/1.6B, a canary-density control, an LR sweep at 405M,
# and a second seed at 840M. One run per B200, resumable, results auto-upload to Kaggle.
#   sbatch --array=0-4,7-12%6 --mem=26G code/hpg_round2.sbatch   (405M/840M tasks)
#   sbatch --array=5-6 --mem=46G code/hpg_round2.sbatch          (1.6B tasks)
# Re-submitting resumes unfinished runs; finished runs exit immediately.
#SBATCH --job-name=muonmem2
#SBATCH --account=gaitor_club
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=26G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%a_%j.out

set -uo pipefail
ROOT=${ROOT:-/blue/gaitor_club/$USER/muonmem}
cd "$ROOT"
module load python >/dev/null 2>&1 || true
source env/bin/activate
D="$ROOT/data"; R="$ROOT/runs"; mkdir -p "$R" logs
TIME_LIMIT_H=${TIME_LIMIT_H:-11.0}
HF="0,1,2,4,8,16,32,64,128"
COMMON="--batch 32 --accum 16 --seq 1024 --eval_every 250 --ckpt_fracs 0.5,1.0 --save_every_min 10 --resume --compile"
S405="--n_layer 24 --n_head 16 --d_model 1024"
S840="--n_layer 36 --n_head 20 --d_model 1280 --chunk 16"
S1600="--n_layer 48 --n_head 25 --d_model 1600 --chunk 8"
# name | steps | args        (AdamW 5000-step val loss: 405M 2.951, 840M 2.880, 1.6B 2.853)
JOBS=(
  "muon_hf405_s3250|3250|--opt muon --lr 1e-3 $S405"          # 0  matched loss, bracket low
  "muon_hf405_s3750|3750|--opt muon --lr 1e-3 $S405"          # 1  matched loss, bracket high
  "adamw_hf405_s3500|3500|--opt adamw --lr 1e-3 $S405"        # 2  density control (shorter AdamW)
  "muon_hf840_s3250|3250|--opt muon --lr 7.5e-4 $S840"        # 3  matched loss
  "muon_hf840_s3750|3750|--opt muon --lr 7.5e-4 $S840"        # 4
  "muon_hf1600_s3000|3000|--opt muon --lr 5e-4 $S1600"        # 5  matched loss (1.6B: needs --mem=46G)
  "muon_hf1600_s3500|3500|--opt muon --lr 5e-4 $S1600"        # 6
  "adamw_hf405_lr5e-4|5000|--opt adamw --lr 5e-4 $S405"       # 7  LR sweep at 405M
  "muon_hf405_lr5e-4|5000|--opt muon --lr 5e-4 $S405"         # 8
  "adamw_hf405_lr2e-3|5000|--opt adamw --lr 2e-3 $S405"       # 9
  "muon_hf405_lr2e-3|5000|--opt muon --lr 2e-3 $S405"         # 10
  "adamw_hf840_seed1|5000|--opt adamw --lr 7.5e-4 --seed 1 $S840"   # 11 second seed at 840M
  "muon_hf840_seed1|5000|--opt muon --lr 7.5e-4 --seed 1 $S840"     # 12
)
IFS='|' read -r NAME STEPS ARGS <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
OUT="$R/$NAME"; mkdir -p "$OUT"
CAN="$D/canaries_${STEPS}_f0-128.pt"   # same canaries for every length; only the step schedule scales
echo "[$(date)] task $SLURM_ARRAY_TASK_ID: $NAME ($STEPS steps) on $(hostname)"
cd "$ROOT/code"
(  flock 9
   [ -f "$CAN" ] || python canaries.py --heldout "$D/heldout.bin" --n_per_group 500 \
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
bash "$ROOT/code/push_results.sh" "task $SLURM_ARRAY_TASK_ID $NAME" || echo "!! upload failed (results are still on disk)"
[ -f "$OUT/mem_final.json" ] && echo "FINISHED $NAME" || echo "NOT FINISHED $NAME: re-submit to resume"
