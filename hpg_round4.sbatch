#!/bin/bash
# Round 4 (evaluation only, no training): large-sample membership test on ordinary training text
# for every finished run, so runs of different length can be compared at matched loss.
#   sbatch code/hpg_round4.sbatch          (from /blue/gaitor_club/$USER/muonmem)
#SBATCH --job-name=muonmem4
#SBATCH --account=gaitor_club
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%a_%j.out
set -uo pipefail
ROOT=${ROOT:-/blue/gaitor_club/$USER/muonmem}
cd "$ROOT"
module load python >/dev/null 2>&1 || true
source env/bin/activate
D="$ROOT/data"; R="$ROOT/runs"
NSTEPS=${NSTEPS:-100000}; ROWS=${ROWS:-8}; NNON=${NNON:-16000}; NTASK=${NTASK:-4}
# never-trained-on train.bin windows as a second non-member set; COVER makes all runs of up to 7,200 steps share them
NUNSEEN=${NUNSEEN:-16000}; COVER=${COVER:-7200}
cd "$ROOT/code"
i=0
for d in "$R"/*/; do d=${d%/}; i=$((i+1))
  [ $((i % NTASK)) -eq "$SLURM_ARRAY_TASK_ID" ] || continue
  [ -f "$d/DONE" ] || continue
  [ -f "$d/natural_big.npz" ] && continue
  ck=$(ls "$d"/ckpt_*.pt 2>/dev/null | sort -V | tail -n 1); [ -n "$ck" ] || continue
  s=${ck##*_}; s=${s%.pt}
  c=$(ls "$D"/canaries_${s}_w*_f0-128.pt 2>/dev/null | head -n 1)
  case "$d" in *_eqd) ;; *) c="$D/canaries_${s}_f0-128.pt";; esac
  [ -f "$c" ] || { echo "skip $d (no canary file)"; continue; }
  python eval_natural.py --ckpt "$ck" --data "$D" --canaries "$c" --out "$d/natural_big.npz" \
    --n_steps "$NSTEPS" --rows "$ROWS" --n_non "$NNON" --n_unseen "$NUNSEEN" --cover_steps "$COVER" --bs 64 > "$d/natural_big.log" 2>&1 || echo "!! failed: $d"
  tail -n 1 "$d/natural_big.log"
done
bash "$ROOT/code/push_results.sh" "r4 natural eval $SLURM_ARRAY_TASK_ID" || echo "!! upload failed (results are still on disk)"
echo "FINISHED round 4 task $SLURM_ARRAY_TASK_ID"
