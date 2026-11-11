#!/bin/bash
# 162M (12L-768) AdamW vs Muon with high-frequency canaries (0..128), on ONE big GPU (B200/H100/A100-80GB).
# Both runs train concurrently on the same GPU, then both are evaluated. Re-running resumes.
#   ROOT=/path/with/code,data  TIME_LIMIT_H=3.5  bash code/hpg_run.sh
set -euo pipefail
ROOT=${ROOT:?set ROOT to the folder holding code/ and data/}
TIME_LIMIT_H=${TIME_LIMIT_H:-3.5}     # training stops + saves before this many hours (leave ~40 min for eval)
COMPILE=${COMPILE:---compile}         # set COMPILE= to disable torch.compile
cd "$ROOT/code"
D="$ROOT/data"; R="$ROOT/runs"; mkdir -p "$R"
CAN="$D/canaries_5000_f0-128.pt"
[ -f "$CAN" ] || python canaries.py --heldout "$D/heldout.bin" --n_per_group 500 --total_steps 5000 \
                   --freqs 0,1,2,4,8,16,32,64,128 --out "$CAN"
M="--batch 32 --accum 16 --seq 1024 --n_layer 12 --n_head 12 --d_model 768 --eval_every 250 \
   --ckpt_fracs 0.5,1.0 --lr 1.5e-3 --steps 5000 --save_every_min 10 --resume $COMPILE"
pids=()
for opt in adamw muon; do
  out="$R/${opt}_hf162"; mkdir -p "$out"
  if [ ! -f "$out/DONE" ]; then
    python train.py --data "$D" --canaries "$CAN" --out "$out" --opt $opt $M \
      --time_limit_h "$TIME_LIMIT_H" >> "$out/train.log" 2>&1 &
    pids+=($!)
  fi
done
for p in "${pids[@]:-}"; do [ -n "$p" ] && { wait "$p" || echo "!! job $p exited with an error (see train.log / eval.log below)"; }; done
pids=()
for opt in adamw muon; do
  out="$R/${opt}_hf162"
  if [ -f "$out/DONE" ] && [ ! -f "$out/mem_final.json" ]; then
    python eval_mem.py --ckpt "$out/ckpt_5000.pt" --canaries "$CAN" --out "$out/mem_final.json" \
      --per_canary "$out/per_canary.npz" > "$out/eval.log" 2>&1 &
    pids+=($!)
  fi
done
for p in "${pids[@]:-}"; do [ -n "$p" ] && { wait "$p" || echo "!! job $p exited with an error (see train.log / eval.log below)"; }; done
for opt in adamw muon; do
  out="$R/${opt}_hf162"; echo "== $opt"; tail -n 3 "$out/train.log"; [ -f "$out/eval.log" ] && tail -n 3 "$out/eval.log"
  ls "$out" | tr '\n' ' '; echo
done
if [ -f "$R/adamw_hf162/mem_final.json" ] && [ -f "$R/muon_hf162/mem_final.json" ]; then
  python analyze_extraction.py "$R/adamw_hf162:$R/muon_hf162:AdamW:Muon"
  python analyze_pair.py "$R/adamw_hf162/per_canary.npz" "$R/muon_hf162/per_canary.npz" --names AdamW Muon --pool 32,64,128
else
  echo "NOT FINISHED: re-run this script in a new allocation to resume."
fi
