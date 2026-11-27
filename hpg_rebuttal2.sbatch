#!/bin/bash
# Follow-up to hpg_rebuttal.sbatch (about 4 GPU-hours in total).
#  0  Muon reference model (405M, same excluded windows and data order as the AdamW reference ref_hf405), then its
#     scores for every scored window, so each target can be calibrated against a reference trained like itself
#  1  probe of update spectra and gradient locality, with the full-subspace measure (probe_spectra.py, part 3)
#   sbatch code/hpg_rebuttal2.sbatch          (from /blue/gaitor_club/$USER/muonmem)
#SBATCH --job-name=muonmem8
#SBATCH --account=gaitor_club
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x_%a_%j.out

set -uo pipefail
ROOT=${ROOT:-/blue/gaitor_club/$USER/muonmem}
cd "$ROOT"
module load python >/dev/null 2>&1 || true
source env/bin/activate
D="$ROOT/data"; R="$ROOT/runs"; mkdir -p "$R" logs
TIME_LIMIT_H=${TIME_LIMIT_H:-10.5}; RESUB=${RESUB:-0}; ID=$SLURM_ARRAY_TASK_ID
COMMON="--batch 32 --accum 16 --seq 1024 --eval_every 250 --save_every_min 10 --resume --compile"
REFARGS="--opt muon --lr 1e-3 --seed 7 --n_layer 24 --n_head 16 --d_model 1024"; REFSTEPS=5000; PROBE_STEP=2500
if [ -n "${TEST_TINY:-}" ]; then  # local smoke test only
  COMMON="--batch 4 --accum 2 --seq 128 --eval_every 6 --save_every_min 10 --resume"
  REFARGS="--opt muon --lr 3e-3 --seed 7 --n_layer 1 --n_head 2 --d_model 64"; REFSTEPS=20; PROBE_STEP=10
fi
echo "[$(date)] task $ID (attempt $((RESUB + 1))) on $(hostname)"
cd "$ROOT/code"
if [ "$ID" = 0 ]; then
  OUT="$R/ref_muon_hf405"; mkdir -p "$OUT"
  CAN="$D/canaries_${REFSTEPS}_none.pt"; EXCL="$D/ref_exclude.npy"
  [ -f "$CAN" ] && [ -f "$EXCL" ] || { echo "!! $CAN or $EXCL missing (made by hpg_rebuttal.sbatch task 0)"; exit 1; }
  if [ ! -f "$OUT/DONE" ]; then
    python train.py --data "$D" --canaries "$CAN" --out "$OUT" --steps "$REFSTEPS" $REFARGS $COMMON --ckpt_fracs 1.0 \
      --exclude "$EXCL" --time_limit_h "$TIME_LIMIT_H" >> "$OUT/train.log" 2>&1 || echo "!! train exited with an error"
  fi
  tail -n 2 "$OUT/train.log"
  if [ ! -f "$OUT/DONE" ]; then
    bash "$ROOT/code/push_results.sh" "rebuttal2 task 0 (partial)" || true
    [ "$RESUB" -lt 3 ] && sbatch --array=0 --export=ALL,RESUB=$((RESUB + 1)) "$ROOT/code/hpg_rebuttal2.sbatch" && echo "CONTINUES in a new job"
    exit 0
  fi
  if [ ! -f "$OUT/scores_ref.npz" ]; then
    # exactly the runs whose windows the references were kept away from (TARGETS_A and TARGETS_B of hpg_rebuttal.sbatch)
    W=""; for n in adamw_hf1600 muon_hf1600 adamw_hf1600_seed1 muon_hf1600_seed1 adamw_hf840 muon_hf840 adamw_hf840_seed1 \
        muon_hf840_seed1 adamw_hf162 muon_hf162 adamw_hf162_seed1 muon_hf162_seed1 adamw_hf405 muon_hf405 adamw_hf405_seed1 \
        muon_hf405_seed1 adamw_hf405_eqd adamw_hf840_eqd adamw_hf1600_eqd muon_hf405_s4000 muon_hf840_s3900 muon_hf1600_s3600 \
        muon_hf405_s4000_seed1 muon_hf840_s3900_seed1; do [ -f "$R/$n/natural_big.npz" ] && W="$W $R/$n/natural_big.npz"; done
    python score_windows.py --ckpt "$OUT/ckpt_${REFSTEPS}.pt" --data "$D" --windows $W --out "$OUT/scores_ref.npz" --bs 16 \
      > "$OUT/scores_ref.log" 2>&1 || echo "!! reference scoring failed"
    tail -n 2 "$OUT/scores_ref.log"
  fi
  rm -f "$OUT/state.pt"
else
  OUT="$R/probe_spectra2.json"
  V=""
  for spec in "adamw=adamw_hf405:opt=adamw" "muon=muon_hf405:opt=muon" "muon_exact=muon_hf405:opt=muon,exact" \
              "p0.5=muon_hf405_p0.5:opt=muon,p=0.5,gram" "p0.25=muon_hf405_p0.25:opt=muon,p=0.25,gram"; do
    n=${spec%%=*}; rest=${spec#*=}; run=${rest%%:*}; fl=${rest#*:}
    ck="$R/$run/ckpt_${PROBE_STEP}.pt"; [ -f "$ck" ] && V="$V $n=$ck:$fl" || echo "skip $n: no $ck"
  done
  [ -f "$OUT" ] || python probe_spectra.py --data "$D" --out "$OUT" $V > "$R/probe_spectra2.log" 2>&1 || echo "!! probe failed"
  tail -n 6 "$R/probe_spectra2.log"
fi
bash "$ROOT/code/push_results.sh" "rebuttal2 task $ID" || echo "!! upload failed (results are still on disk)"
echo "FINISHED task $ID"
