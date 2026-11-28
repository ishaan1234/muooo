#!/bin/bash
# Scale and learning-rate controls. Submit with hpg_scale2_submit.sh (tasks 12-21 wait for hpg_bigdata.sbatch).
#   0-11   learning-rate sweeps at 1.6B, 840M and 162M: half and twice the main rate, both optimizers, 5,000 steps on
#          data/ (the main runs' setup, so they share windows with the main runs)
#   12-19  fixed tokens per parameter: every size trained to 5 tokens per parameter, each on a prefix of data_big/
#          sized so every token is used 0.971 times on average, as in the main runs
#   20-21  405M for 15,000 steps on an 8.1B-token prefix (the 15,000-step pair without repeating the data)
# A task that runs out of time saves, re-submits itself and resumes (it reads its own time limit).
#SBATCH --job-name=muonmem9
#SBATCH --account=gaitor_club
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x_%a_%j.out

set -uo pipefail
ROOT=${ROOT:-/blue/gaitor_club/$USER/muonmem}
cd "$ROOT"
module load python >/dev/null 2>&1 || true
source env/bin/activate
R="$ROOT/runs"; mkdir -p "$R" logs
RESUB=${RESUB:-0}; MAXRESUB=${MAXRESUB:-6}; ID=$SLURM_ARRAY_TASK_ID
HF="0,1,2,4,8,16,32,64,128"; NPG=500; NNON=16000; NUNSEEN=16000
COMMON="--batch 32 --accum 16 --seq 1024 --eval_every 250 --save_every_min 10 --resume --compile --ckpt_fracs 1.0"
S162="--n_layer 12 --n_head 12 --d_model 768"
S405="--n_layer 24 --n_head 16 --d_model 1024"
S840="--n_layer 36 --n_head 20 --d_model 1280 --chunk 16"
S1600="--n_layer 48 --n_head 25 --d_model 1600 --chunk 8"
# name | steps | args | data dir | train tokens (0 = whole file) | eval member steps | cover steps
JOBS=(
  "adamw_hf1600_lr2.5e-4|5000|--opt adamw --lr 2.5e-4 $S1600|data|0|100000|7200"
  "muon_hf1600_lr2.5e-4|5000|--opt muon --lr 2.5e-4 $S1600|data|0|100000|7200"
  "adamw_hf1600_lr1e-3|5000|--opt adamw --lr 1e-3 $S1600|data|0|100000|7200"
  "muon_hf1600_lr1e-3|5000|--opt muon --lr 1e-3 $S1600|data|0|100000|7200"
  "adamw_hf840_lr3.75e-4|5000|--opt adamw --lr 3.75e-4 $S840|data|0|100000|7200"
  "muon_hf840_lr3.75e-4|5000|--opt muon --lr 3.75e-4 $S840|data|0|100000|7200"
  "adamw_hf840_lr1.5e-3|5000|--opt adamw --lr 1.5e-3 $S840|data|0|100000|7200"
  "muon_hf840_lr1.5e-3|5000|--opt muon --lr 1.5e-3 $S840|data|0|100000|7200"
  "adamw_hf162_lr7.5e-4|5000|--opt adamw --lr 7.5e-4 $S162|data|0|100000|7200"
  "muon_hf162_lr7.5e-4|5000|--opt muon --lr 7.5e-4 $S162|data|0|100000|7200"
  "adamw_hf162_lr3e-3|5000|--opt adamw --lr 3e-3 $S162|data|0|100000|7200"
  "muon_hf162_lr3e-3|5000|--opt muon --lr 3e-3 $S162|data|0|100000|7200"
  "adamw_hf1600_tpp5|15599|--opt adamw --lr 5e-4 $S1600|data_big|8423460000|5000|0"
  "muon_hf1600_tpp5|15599|--opt muon --lr 5e-4 $S1600|data_big|8423460000|5000|0"
  "adamw_hf840_tpp5|7979|--opt adamw --lr 7.5e-4 $S840|data_big|4308660000|5000|0"
  "muon_hf840_tpp5|7979|--opt muon --lr 7.5e-4 $S840|data_big|4308660000|5000|0"
  "adamw_hf405_tpp5|3863|--opt adamw --lr 1e-3 $S405|data_big|2086020000|5000|0"
  "muon_hf405_tpp5|3863|--opt muon --lr 1e-3 $S405|data_big|2086020000|5000|0"
  "adamw_hf162_tpp5|1547|--opt adamw --lr 1.5e-3 $S162|data_big|835380000|5000|0"
  "muon_hf162_tpp5|1547|--opt muon --lr 1.5e-3 $S162|data_big|835380000|5000|0"
  "adamw_hf405_long1pass|15000|--opt adamw --lr 1e-3 $S405|data_big|8100000000|100000|0"
  "muon_hf405_long1pass|15000|--opt muon --lr 1e-3 $S405|data_big|8100000000|100000|0"
)
if [ -n "${TEST_TINY:-}" ]; then  # local smoke test only
  COMMON="--batch 4 --accum 2 --seq 128 --eval_every 6 --save_every_min 10 --resume --ckpt_fracs 1.0"
  for i in "${!JOBS[@]}"; do IFS='|' read -r n s a d t e c <<< "${JOBS[$i]}"
    a=$(echo "$a" | sed -E 's/--n_layer [0-9]+ --n_head [0-9]+ --d_model [0-9]+( --chunk [0-9]+)?/--n_layer 1 --n_head 2 --d_model 64 --chunk 2/')
    [ "$t" != 0 ] && t=$((t / 4000))
    [ "$c" != 0 ] && c=30
    JOBS[$i]="$n|$((s / 250 + 2))|$a|$d|$t|$e|$c"; done
  HF="0,1,2"; NPG=3; NNON=20; NUNSEEN=10
fi
IFS='|' read -r NAME STEPS ARGS DDIR TTOK NSTEPS COVER <<< "${JOBS[$ID]}"
D="$ROOT/$DDIR"
[ "$COVER" = 0 ] && COVER=$STEPS
[ -f "$D/train.bin" ] || { echo "!! $D/train.bin missing (data_big is made by hpg_bigdata.sbatch)"; exit 1; }
[ "$DDIR" = data ] || [ -f "$D/READY" ] || { echo "!! $D is not finished (no READY file)"; exit 1; }

# time left in this allocation, in hours (squeue %L), as in hpg_extra.sbatch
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
    print(20.0)
PY
}
LEFT=$(left_h)
TRAIN_H=$(python -c "print(max(0.2, $LEFT - 1.6))")       # keep time for evaluation and upload
SOFT_S=$(python -c "print(int(max(0.0, $LEFT - 0.8) * 3600))")
echo "[$(date)] task $ID $NAME (attempt $((RESUB + 1))) on $(hostname): $STEPS steps on $DDIR (train tokens $TTOK), ${LEFT} h allocated"

again() {  # $1 = reason
  bash "$ROOT/code/push_results.sh" "scale2 task $ID $NAME (partial)" || true
  if [ "$RESUB" -lt "$MAXRESUB" ] && sbatch --array="$ID" --export=ALL,RESUB=$((RESUB + 1)) "$ROOT/code/hpg_scale2.sbatch"; then
    echo "CONTINUES in a new job ($1)"
  else
    echo "NOT FINISHED $NAME ($1): run  sbatch --array=$ID code/hpg_scale2.sbatch  to resume"
  fi
  exit 0
}

cd "$ROOT/code"
OUT="$R/$NAME"; mkdir -p "$OUT"
CAN="$D/canaries_${STEPS}_f0-128.pt"
(  flock 9
   [ -f "$CAN" ] || python canaries.py --heldout "$D/heldout.bin" --n_per_group $NPG --total_steps "$STEPS" \
                      --freqs "$HF" --out "$CAN"
) 9>"$D/.canaries.lock"
[ -f "$CAN" ] || { echo "!! canary file missing: $CAN"; exit 1; }
TT=""; [ "$TTOK" != 0 ] && TT="--train_tokens $TTOK"
if [ ! -f "$OUT/DONE" ]; then
  python train.py --data "$D" --canaries "$CAN" --out "$OUT" --steps "$STEPS" $ARGS $COMMON $TT \
    --time_limit_h "$TRAIN_H" >> "$OUT/train.log" 2>&1 || echo "!! train exited with an error"
fi
tail -n 2 "$OUT/train.log"
[ -f "$OUT/DONE" ] || again "training not complete"
if [ ! -f "$OUT/mem_final.json" ]; then
  [ "$SECONDS" -lt "$SOFT_S" ] || again "no time left for the canary evaluation"
  python eval_mem.py --ckpt "$OUT/ckpt_${STEPS}.pt" --canaries "$CAN" --out "$OUT/mem_final.json" \
    --per_canary "$OUT/per_canary.npz" > "$OUT/eval.log" 2>&1 || echo "!! canary evaluation failed"
fi
if [ ! -f "$OUT/natural_big.npz" ]; then
  [ "$SECONDS" -lt "$SOFT_S" ] || again "no time left for the ordinary-text test"
  python eval_natural.py --ckpt "$OUT/ckpt_${STEPS}.pt" --data "$D" --canaries "$CAN" --out "$OUT/natural_big.npz" \
    --n_steps "$NSTEPS" --rows 8 --n_non $NNON --n_unseen $NUNSEEN --cover_steps "$COVER" --bs 32 > "$OUT/nat.log" 2>&1 \
    || echo "!! ordinary-text test failed"
  tail -n 1 "$OUT/nat.log"
fi
[ -f "$OUT/mem_final.json" ] && [ -f "$OUT/natural_big.npz" ] && rm -f "$OUT/state.pt"
ls "$OUT" | tr '\n' ' '; echo
bash "$ROOT/code/push_results.sh" "scale2 task $ID $NAME" || echo "!! upload failed (results are still on disk)"
[ -f "$OUT/natural_big.npz" ] && [ -f "$OUT/mem_final.json" ] && echo "FINISHED $NAME" || echo "NOT FINISHED $NAME: run  sbatch --array=$ID code/hpg_scale2.sbatch"
