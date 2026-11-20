#!/bin/bash
# Experiments prepared ahead of review (405M unless noted). One submission; a task that runs out of time re-submits
# itself and resumes. Results upload to the Kaggle results dataset as they finish.
#   sbatch code/hpg_rebuttal.sbatch          (from /blue/gaitor_club/$USER/muonmem)
#  0  reference model for calibrated membership inference: 405M AdamW that never trains on any scored window,
#     then reference scores for every scored window of the existing runs
#  1-2  stronger attack scores (Min-K%, Min-K%++, zlib, re-scored loss) of the existing checkpoints
#  3-4  third seed, AdamW and Muon
#  5-6  second seed of the constant-learning-rate pair (exact matched loss)
#  7  Muon with the exact polar factor instead of Newton-Schulz (one numerical method for the whole dial)
#  8-9  Lion on the block matrices, two learning rates (entry-wise instead of spectral flattening)
#  10 update spectra and the location of sequence-specific gradient signal (probe on step-2,500 checkpoints)
#SBATCH --job-name=muonmem7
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
TIME_LIMIT_H=${TIME_LIMIT_H:-10.5}
SOFT=${SOFT:-40300}
RESUB=${RESUB:-0}; ID=$SLURM_ARRAY_TASK_ID
HF="0,1,2,4,8,16,32,64,128"
COMMON="--batch 32 --accum 16 --seq 1024 --eval_every 250 --save_every_min 10 --resume --compile"
S405="--n_layer 24 --n_head 16 --d_model 1024"
CKEVERY=500; NNON=16000; NUNSEEN=16000; COVER=7200; REFSTEPS=5000; PROBE_STEP=2500
# existing runs whose ordinary-text windows are scored with the stronger attacks
TARGETS_A="adamw_hf1600 muon_hf1600 adamw_hf1600_seed1 muon_hf1600_seed1 adamw_hf840 muon_hf840 adamw_hf840_seed1 muon_hf840_seed1"
TARGETS_B="adamw_hf162 muon_hf162 adamw_hf162_seed1 muon_hf162_seed1 adamw_hf405 muon_hf405 adamw_hf405_seed1 muon_hf405_seed1
 adamw_hf405_eqd adamw_hf840_eqd adamw_hf1600_eqd muon_hf405_s4000 muon_hf840_s3900 muon_hf1600_s3600 muon_hf405_s4000_seed1
 muon_hf840_s3900_seed1"
# name | steps | args | first scored checkpoint (0 = final only) | self-score with the stronger attacks (1/0)
JOBS=(
  "ref|||"
  "score_a|||"
  "score_b|||"
  "adamw_hf405_seed2|5000|--opt adamw --lr 1e-3 --seed 2 $S405|0|0"
  "muon_hf405_seed2|5000|--opt muon --lr 1e-3 --seed 2 $S405|0|0"
  "adamw_hf405_const_seed1|6500|--opt adamw --lr 1e-3 --decay_frac 0 --seed 1 $S405|2500|0"
  "muon_hf405_const_seed1|6500|--opt muon --lr 1e-3 --decay_frac 0 --seed 1 $S405|2500|0"
  "muon_hf405_exact|5000|--opt muon --lr 1e-3 --spectral_exact $S405|0|1"
  "lion_hf405_m0.1|5000|--opt lion --lr 1e-3 --hidden_lr_mult 0.1 $S405|0|1"
  "lion_hf405_m0.3|5000|--opt lion --lr 1e-3 --hidden_lr_mult 0.3 $S405|0|1"
  "probe|||"
)
REFARGS="--opt adamw --lr 1e-3 --seed 7 $S405"
if [ -n "${TEST_TINY:-}" ]; then  # local smoke test only
  COMMON="--batch 4 --accum 2 --seq 128 --eval_every 6 --save_every_min 10 --resume"
  tiny() { echo "$1" | sed -E 's/--n_layer [0-9]+ --n_head [0-9]+ --d_model [0-9]+/--n_layer 1 --n_head 2 --d_model 64/'; }
  for i in "${!JOBS[@]}"; do IFS='|' read -r n s a c x <<< "${JOBS[$i]}"
    [ -n "$s" ] && JOBS[$i]="$n|$((s/250))|$(tiny "$a")|$((c/250))|$x"; done
  REFARGS=$(tiny "$REFARGS"); REFSTEPS=20; PROBE_STEP=10; NPG=3
  HF="0,1,2"; CKEVERY=4; NNON=20; NUNSEEN=10; COVER=30
fi
IFS='|' read -r NAME STEPS ARGS CK0 SELF <<< "${JOBS[$ID]}"
echo "[$(date)] task $ID (attempt $((RESUB + 1))): $NAME on $(hostname)"
cd "$ROOT/code"

finish_later() {  # $1 = reason
  bash "$ROOT/code/push_results.sh" "rebuttal task $ID $NAME (partial)" || true
  if [ "$RESUB" -lt 4 ] && sbatch --array="$ID" --export=ALL,RESUB=$((RESUB + 1)) "$ROOT/code/hpg_rebuttal.sbatch"; then
    echo "CONTINUES in a new job ($1)"
  else
    echo "NOT FINISHED $NAME ($1): run  sbatch --array=$ID code/hpg_rebuttal.sbatch  to resume"
  fi
  exit 0
}
budget() { [ "$SECONDS" -lt "$SOFT" ] || finish_later "out of time before: $1"; }
canaries() {  # $1 = steps, $2 = freqs, $3 = file
  (  flock 9
     [ -f "$3" ] || python canaries.py --heldout "$D/heldout.bin" --n_per_group ${4:-${NPG:-500}} --total_steps "$1" \
                      --freqs "$2" --out "$3"
  ) 9>"$D/.canaries.lock"
  [ -f "$3" ] || { echo "!! canary file missing: $3"; exit 1; }
}
selfscore() {  # $1 = run name
  local o="$R/$1/scores_self.npz"
  [ -f "$o" ] && return 0
  [ -f "$R/$1/natural_big.npz" ] || { echo "skip $1: no natural_big.npz"; return 0; }
  local st; st=$(python -c "import numpy as np,sys; print(int(np.load(sys.argv[1])['steps_total']))" "$R/$1/natural_big.npz")
  local ck="$R/$1/ckpt_${st}.pt"
  [ -f "$ck" ] || { echo "skip $1: no $ck"; return 0; }
  budget "stronger-attack scores of $1"
  python score_windows.py --ckpt "$ck" --data "$D" --windows "$R/$1/natural_big.npz" --out "$o" --bs 16 \
    > "$R/$1/scores_self.log" 2>&1 || echo "!! scoring failed for $1"
  tail -n 2 "$R/$1/scores_self.log"
}

case "$NAME" in
ref)
  OUT="$R/ref_hf405"; mkdir -p "$OUT"
  CAN="$D/canaries_${REFSTEPS}_none.pt"; canaries "$REFSTEPS" 0 "$CAN" 1
  EXCL="$D/ref_exclude.npy"
  if [ ! -f "$EXCL" ]; then
    python - "$R" "$EXCL" $TARGETS_A $TARGETS_B <<'PY'
import sys, os, numpy as np
R, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
s = set()
for n in names:
    f = os.path.join(R, n, "natural_big.npz")
    if os.path.exists(f):
        z = np.load(f); s |= set(z["member_offs"].tolist()) | set(z["unseen_offs"].tolist())
np.save(out, np.array(sorted(s), dtype=np.int64)); print(f"excluding {len(s)} windows")
PY
  fi
  if [ ! -f "$OUT/DONE" ]; then
    python train.py --data "$D" --canaries "$CAN" --out "$OUT" --steps "$REFSTEPS" $REFARGS $COMMON --ckpt_fracs 1.0 \
      --exclude "$EXCL" --time_limit_h "$TIME_LIMIT_H" >> "$OUT/train.log" 2>&1 || echo "!! train exited with an error"
  fi
  tail -n 2 "$OUT/train.log"
  [ -f "$OUT/DONE" ] || finish_later "reference training not complete"
  if [ ! -f "$OUT/scores_ref.npz" ]; then
    budget "reference scores"
    W=""; for n in $TARGETS_A $TARGETS_B muon_hf405_exact lion_hf405_m0.1 lion_hf405_m0.3; do
      [ -f "$R/$n/natural_big.npz" ] && W="$W $R/$n/natural_big.npz"; done
    # the new seed-0 runs share their windows with the seed-0 runs above, so this also covers them
    python score_windows.py --ckpt "$OUT/ckpt_${REFSTEPS}.pt" --data "$D" --windows $W --out "$OUT/scores_ref.npz" --bs 16 \
      > "$OUT/scores_ref.log" 2>&1 || echo "!! reference scoring failed"
    tail -n 2 "$OUT/scores_ref.log"
  fi
  rm -f "$OUT/state.pt"
  ;;
score_a) for n in $TARGETS_A; do selfscore "$n"; done ;;
score_b) for n in $TARGETS_B; do selfscore "$n"; done ;;
probe)
  OUT="$R/probe_spectra.json"
  if [ ! -f "$OUT" ]; then
    V=""
    for spec in "adamw=adamw_hf405:opt=adamw" "muon=muon_hf405:opt=muon" "muon_exact=muon_hf405:opt=muon,exact" \
                "p0.5=muon_hf405_p0.5:opt=muon,p=0.5,gram" "p0.25=muon_hf405_p0.25:opt=muon,p=0.25,gram"; do
      n=${spec%%=*}; rest=${spec#*=}; run=${rest%%:*}; fl=${rest#*:}
      ck="$R/$run/ckpt_${PROBE_STEP}.pt"; [ -f "$ck" ] && V="$V $n=$ck:$fl" || echo "skip $n: no $ck"
    done
    python probe_spectra.py --data "$D" --out "$OUT" $V > "$R/probe_spectra.log" 2>&1 || echo "!! probe failed"
    tail -n 8 "$R/probe_spectra.log"
  fi
  ;;
*)
  OUT="$R/$NAME"; mkdir -p "$OUT"
  CAN="$D/canaries_${STEPS}_f0-128.pt"; canaries "$STEPS" "$HF" "$CAN"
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
    [ -f "$o" ] && [ "$s" != "$STEPS" ] && rm -f "$OUT/ckpt_${s}.pt"
  done
  [ "$SELF" = 1 ] && selfscore "$NAME"
  ok=1; [ -f "$OUT/mem_final.json" ] || ok=0
  for s in $CKS; do o="$OUT/nat_${s}.npz"; [ "$s" = "$STEPS" ] && o="$OUT/natural_big.npz"; [ -f "$o" ] || ok=0; done
  [ "$ok" = 1 ] && rm -f "$OUT/state.pt"
  ;;
esac
ls "$R/${NAME}" 2>/dev/null | tr '\n' ' '; echo
bash "$ROOT/code/push_results.sh" "rebuttal task $ID $NAME" || echo "!! upload failed (results are still on disk)"
echo "FINISHED task $ID $NAME"
