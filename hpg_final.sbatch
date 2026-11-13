#!/bin/bash
# Final round. One submission; a task that runs out of time re-submits itself and resumes.
#   sbatch code/hpg_final.sbatch          (from /blue/gaitor_club/$USER/muonmem)
#  - constant-learning-rate AdamW and Muon runs at 405M, 840M and 1.6B, scored at many checkpoints, so the two
#    optimizers can be compared at exactly the same held-out loss and without a learning-rate decay phase
#  - a second seed at 1.6B, and a second seed for the partial-flattening runs at 405M
#SBATCH --job-name=muonmem5
#SBATCH --account=gaitor_club
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=12:00:00
#SBATCH --array=0-10%6
#SBATCH --output=logs/%x_%a_%j.out

set -uo pipefail
ROOT=${ROOT:-/blue/gaitor_club/$USER/muonmem}
cd "$ROOT"
module load python >/dev/null 2>&1 || true
source env/bin/activate
D="$ROOT/data"; R="$ROOT/runs"; mkdir -p "$R" logs
TIME_LIMIT_H=${TIME_LIMIT_H:-10.5}     # training saves and stops after this long
SOFT=${SOFT:-40300}                    # seconds; after this no new evaluation is started (the task re-submits itself)
RESUB=${RESUB:-0}; ID=$SLURM_ARRAY_TASK_ID
HF="0,1,2,4,8,16,32,64,128"
COMMON="--batch 32 --accum 16 --seq 1024 --eval_every 250 --save_every_min 10 --resume --compile"
S405="--n_layer 24 --n_head 16 --d_model 1024"
S840="--n_layer 36 --n_head 20 --d_model 1280 --chunk 16"
S1600="--n_layer 48 --n_head 25 --d_model 1600 --chunk 8"
# name | steps | args | first scored checkpoint (0 = final checkpoint only; otherwise every 500 steps from there)
JOBS=(
  "adamw_hf1600_const|5000|--opt adamw --lr 5e-4 --decay_frac 0 $S1600|2000"
  "muon_hf1600_const|5000|--opt muon --lr 5e-4 --decay_frac 0 $S1600|2000"
  "adamw_hf1600_seed1|5000|--opt adamw --lr 5e-4 --seed 1 $S1600|0"
  "muon_hf1600_seed1|5000|--opt muon --lr 5e-4 --seed 1 $S1600|0"
  "adamw_hf840_const|6500|--opt adamw --lr 7.5e-4 --decay_frac 0 $S840|2500"
  "muon_hf840_const|6500|--opt muon --lr 7.5e-4 --decay_frac 0 $S840|2500"
  "adamw_hf405_const|6500|--opt adamw --lr 1e-3 --decay_frac 0 $S405|2500"
  "muon_hf405_const|6500|--opt muon --lr 1e-3 --decay_frac 0 $S405|2500"
  "muon_hf405_p0.5_seed1|5000|--opt muon --lr 1e-3 --spectral_p 0.5 --spectral_gram --seed 1 $S405|0"
  "muon_hf405_p0.25_seed1|5000|--opt muon --lr 1e-3 --spectral_p 0.25 --spectral_gram --seed 1 $S405|0"
  "muon_hf405_lr5e-4_seed1|5000|--opt muon --lr 5e-4 --seed 1 $S405|0"
)
CKEVERY=500; NNON=16000; NUNSEEN=16000; COVER=7200
if [ -n "${TEST_TINY:-}" ]; then  # local smoke test only
  COMMON="--batch 4 --accum 2 --seq 128 --eval_every 6 --save_every_min 10 --resume"
  for i in "${!JOBS[@]}"; do IFS='|' read -r n s a c <<< "${JOBS[$i]}"
    a=$(echo "$a" | sed -E 's/--n_layer [0-9]+ --n_head [0-9]+ --d_model [0-9]+( --chunk [0-9]+)?/--n_layer 1 --n_head 2 --d_model 64 --chunk 2/')
    JOBS[$i]="$n|$((s/300))|$a|$((c/300))"; done
  HF="0,1,2"; CKEVERY=4; NNON=20; NUNSEEN=10; COVER=30
fi
IFS='|' read -r NAME STEPS ARGS CK0 <<< "${JOBS[$ID]}"
OUT="$R/$NAME"; mkdir -p "$OUT"
CAN="$D/canaries_${STEPS}_f0-128.pt"
echo "[$(date)] task $ID (attempt $((RESUB + 1))): $NAME ($STEPS steps) on $(hostname)"
cd "$ROOT/code"
# training states of runs that are completely finished are no longer needed (their final checkpoints are kept)
for d in "$R"/*/; do [ -f "$d/DONE" ] && [ -f "$d/mem_final.json" ] && rm -f "$d/state.pt"; done

finish_later() {  # $1 = reason. Upload what exists, queue this task again, stop.
  bash "$ROOT/code/push_results.sh" "final task $ID $NAME (partial)" || true
  if [ "$RESUB" -lt 4 ] && sbatch --array="$ID" --export=ALL,RESUB=$((RESUB + 1)) "$ROOT/code/hpg_final.sbatch"; then
    echo "CONTINUES in a new job ($1)"
  else
    echo "NOT FINISHED $NAME ($1): run  sbatch --array=$ID code/hpg_final.sbatch  to resume"
  fi
  exit 0
}
budget() { [ "$SECONDS" -lt "$SOFT" ] || finish_later "out of time before: $1"; }

(  flock 9
   [ -f "$CAN" ] || python canaries.py --heldout "$D/heldout.bin" --n_per_group ${NPG:-500} \
                      --total_steps "$STEPS" --freqs "$HF" --out "$CAN"
) 9>"$D/.canaries.lock"
[ -f "$CAN" ] || { echo "!! canary file missing: $CAN"; exit 1; }
CKS="$STEPS"; ROWS=8
if [ "$CK0" -gt 0 ]; then CKS=$(seq "$CK0" "$CKEVERY" "$STEPS" | tr '\n' ' '); CKS="${CKS% }"; ROWS=16
  case " $CKS " in *" $STEPS "*) ;; *) CKS="$CKS $STEPS";; esac; fi
if [ ! -f "$OUT/DONE" ]; then
  python train.py --data "$D" --canaries "$CAN" --out "$OUT" --steps "$STEPS" $ARGS $COMMON --ckpt_fracs 1.0 \
    --ckpt_steps "$(echo $CKS | tr ' ' ',')" --time_limit_h "$TIME_LIMIT_H" >> "$OUT/train.log" 2>&1 || echo "!! train exited with an error"
fi
tail -n 2 "$OUT/train.log"
[ -f "$OUT/DONE" ] || finish_later "training not complete"
if [ ! -f "$OUT/mem_final.json" ]; then
  budget "canary evaluation"
  python eval_mem.py --ckpt "$OUT/ckpt_${STEPS}.pt" --canaries "$CAN" --out "$OUT/mem_final.json" \
    --per_canary "$OUT/per_canary.npz" > "$OUT/eval.log" 2>&1 || echo "!! eval exited with an error"
fi
for s in $CKS; do
  o="$OUT/nat_${s}.npz"; [ "$s" = "$STEPS" ] && o="$OUT/natural_big.npz"
  if [ ! -f "$o" ]; then
    [ -f "$OUT/ckpt_${s}.pt" ] || { echo "!! missing checkpoint $s"; continue; }
    budget "ordinary-text test at step $s"
    python eval_natural.py --ckpt "$OUT/ckpt_${s}.pt" --data "$D" --canaries "$CAN" --out "$o" --n_steps 100000 \
      --rows "$ROWS" --n_non "$NNON" --n_unseen "$NUNSEEN" --cover_steps "$COVER" --bs 32 > "$OUT/nat_${s}.log" 2>&1 \
      || echo "!! ordinary-text test failed at step $s"
    tail -n 1 "$OUT/nat_${s}.log"
  fi
  [ -f "$o" ] && [ "$s" != "$STEPS" ] && rm -f "$OUT/ckpt_${s}.pt"     # intermediate checkpoints are only needed for this test
done
ok=1; [ -f "$OUT/mem_final.json" ] || ok=0
for s in $CKS; do o="$OUT/nat_${s}.npz"; [ "$s" = "$STEPS" ] && o="$OUT/natural_big.npz"; [ -f "$o" ] || ok=0; done
[ "$ok" = 1 ] && rm -f "$OUT/state.pt"
ls "$OUT" | tr '\n' ' '; echo
bash "$ROOT/code/push_results.sh" "final task $ID $NAME" || echo "!! upload failed (results are still on disk)"
[ "$ok" = 1 ] && echo "FINISHED $NAME" || echo "NOT FINISHED $NAME: run  sbatch --array=$ID code/hpg_final.sbatch"
