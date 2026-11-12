#!/bin/bash
# Round 3: second seeds at 405M/840M, equal-density matched loss (AdamW trained longer), mechanism at 405M,
# and a membership test on ordinary training text for every finished run.
#   sbatch code/hpg_round3.sbatch          (from /blue/gaitor_club/$USER/muonmem)
# Re-submitting the same command resumes unfinished runs; finished runs exit immediately.
#SBATCH --job-name=muonmem3
#SBATCH --account=gaitor_club
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=12:00:00
#SBATCH --array=0-14%8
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
S405="--n_layer 24 --n_head 16 --d_model 1024"
S840="--n_layer 36 --n_head 20 --d_model 1280 --chunk 16"
NAT_STEPS=${NAT_STEPS:-2000}
# name | steps | args | canary window (0 = insertions over the whole run)
JOBS=(
  "NATEVAL|0||0"                                                        # ordinary-text membership test on all finished runs
  "adamw_hf840_eqd|7200|--opt adamw --lr 7.5e-4 $S840|5000"            # AdamW trained longer (toward Muon's 5000-step loss), same insertion density
  "muon_hf405_p0.5|5000|--opt muon --lr 1e-3 --spectral_p 0.5 --spectral_gram $S405|0"    # partial flattening (slow)
  "muon_hf405_p0.25|5000|--opt muon --lr 1e-3 --spectral_p 0.25 --spectral_gram $S405|0"
  "adamw_hf840_seed1|5000|--opt adamw --lr 7.5e-4 --seed 1 $S840|0"
  "muon_hf840_seed1|5000|--opt muon --lr 7.5e-4 --seed 1 $S840|0"
  "muon_hf840_s3900_seed1|3900|--opt muon --lr 7.5e-4 --seed 1 $S840|0"
  "adamw_hf840_s3900_seed1|3900|--opt adamw --lr 7.5e-4 --seed 1 $S840|0"
  "adamw_hf405_eqd|7000|--opt adamw --lr 1e-3 $S405|5000"
  "adamw_hf405_seed1|5000|--opt adamw --lr 1e-3 --seed 1 $S405|0"
  "muon_hf405_seed1|5000|--opt muon --lr 1e-3 --seed 1 $S405|0"
  "muon_hf405_s4000_seed1|4000|--opt muon --lr 1e-3 --seed 1 $S405|0"
  "adamw_hf405_s4000_seed1|4000|--opt adamw --lr 1e-3 --seed 1 $S405|0"
  "muon_hf405_attn|5000|--opt muon --lr 1e-3 --muon_on attn $S405|0"   # Muon on attention matrices only
  "muon_hf405_mlp|5000|--opt muon --lr 1e-3 --muon_on mlp $S405|0"     # Muon on MLP matrices only
)
if [ -n "${TEST_TINY:-}" ]; then  # local smoke test only
  COMMON="--batch 4 --accum 2 --seq 128 --eval_every 6 --ckpt_fracs 0.5,1.0 --save_every_min 10 --resume"
  for i in "${!JOBS[@]}"; do IFS='|' read -r n s a w <<< "${JOBS[$i]}"
    a=$(echo "$a" | sed -E 's/--n_layer [0-9]+ --n_head [0-9]+ --d_model [0-9]+( --chunk [0-9]+)?/--n_layer 1 --n_head 2 --d_model 64 --chunk 2/')
    JOBS[$i]="$n|$((s/300))|$a|$((w/300))"; done
  HF="0,1,2"; NAT_STEPS=8
fi
IFS='|' read -r NAME STEPS ARGS WIN <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
cd "$ROOT/code"
nat_eval() {  # $1 = run dir, $2 = checkpoint, $3 = canary file
  [ -f "$1/natural.npz" ] && return 0
  python eval_natural.py --ckpt "$2" --data "$D" --canaries "$3" --out "$1/natural.npz" --n_steps "$NAT_STEPS" \
    > "$1/natural.log" 2>&1 || echo "!! natural eval failed for $1"
  tail -n 1 "$1/natural.log"
}
if [ "$NAME" = "NATEVAL" ]; then
  echo "[$(date)] task $SLURM_ARRAY_TASK_ID: ordinary-text membership test on finished runs, on $(hostname)"
  for d in "$R"/*/; do d=${d%/}
    [ -f "$d/DONE" ] || continue
    ck=$(ls "$d"/ckpt_*.pt 2>/dev/null | sort -V | tail -n 1); [ -n "$ck" ] || continue
    s=${ck##*_}; s=${s%.pt}; c="$D/canaries_${s}_f0-128.pt"
    case "$d" in *_eqd) continue;; esac          # those runs evaluate themselves (different canary file)
    [ -f "$c" ] || { echo "skip $d (no $c)"; continue; }
    nat_eval "$d" "$ck" "$c"
  done
  bash "$ROOT/code/push_results.sh" "r3 natural eval" || echo "!! upload failed (results are still on disk)"
  echo "FINISHED NATEVAL"; exit 0
fi
OUT="$R/$NAME"; mkdir -p "$OUT"
if [ "$WIN" -gt 0 ]; then CAN="$D/canaries_${STEPS}_w${WIN}_f0-128.pt"; WARG="--window $WIN"
else CAN="$D/canaries_${STEPS}_f0-128.pt"; WARG=""; fi
echo "[$(date)] task $SLURM_ARRAY_TASK_ID: $NAME ($STEPS steps) on $(hostname)"
(  flock 9   # build each canary file once, even when several tasks start together
   [ -f "$CAN" ] || python canaries.py --heldout "$D/heldout.bin" --n_per_group ${NPG:-500} \
                      --total_steps "$STEPS" --freqs "$HF" $WARG --out "$CAN"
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
[ -f "$OUT/DONE" ] && nat_eval "$OUT" "$OUT/ckpt_${STEPS}.pt" "$CAN"
tail -n 3 "$OUT/train.log"; ls "$OUT"
bash "$ROOT/code/push_results.sh" "r3 task $SLURM_ARRAY_TASK_ID $NAME" || echo "!! upload failed (results are still on disk)"
[ -f "$OUT/mem_final.json" ] && echo "FINISHED $NAME" || echo "NOT FINISHED $NAME: re-submit to resume"
