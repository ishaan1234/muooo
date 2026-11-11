#!/bin/bash
# Runs ON the 8-GPU node (Ubuntu 22.04, NVIDIA driver already working: `nvidia-smi` lists 8 GPUs).
# Usage:  bash vultr_node_run.sh /root/.env
# Launches 8 independent jobs (one per GPU), resumable; evaluates each when done; every 30 min
# uploads small result files to the private Kaggle dataset ishaangupta14/muonmem-vultr-results.
set -u
ENVF=${1:-/root/.env}
set -a; . "$ENVF"; set +a
W=/root/mm; mkdir -p $W && cd $W

# ---------- software + code + data (idempotent) ----------
if [ ! -f .deps_ok ]; then
  apt-get install -y python3-pip >/dev/null 2>&1 || true
  pip3 install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
  pip3 install -q numpy tiktoken scikit-learn kaggle
  python3 -c "import torch;assert torch.cuda.device_count()==8, torch.cuda.device_count();print('GPUs ok')" && touch .deps_ok || exit 1
fi
export PATH=$PATH:/root/.local/bin
[ -f code/train.py ] || kaggle datasets download ishaangupta14/muonmem-code --unzip -p code
if [ ! -f data/train.bin ]; then
  mkdir -p dl data
  kaggle kernels output ishaangupta14/muonmem-data -p dl --file-pattern 'data/(train|val|heldout)\.bin$'
  for f in train val heldout; do mv "$(find dl -name $f.bin | head -1)" data/; done
fi
cd code
for s in 5000 2000; do
  [ -f ../data/canaries_$s.pt ] || python3 canaries.py --heldout ../data/heldout.bin --n_per_group 500 --total_steps $s --out ../data/canaries_$s.pt
done

# ---------- the 8 jobs (complement the pilot + Modal runs; see PAPER_PLAN in RESULTS_PILOT.md) ----------
# batch/accum match modal_app.py exactly (same data stream as the Modal baselines). On 40GB GPUs use --batch 16 --accum 32.
M124="--n_layer 12 --n_head 12 --d_model 768 --batch 32 --accum 16 --seq 1024 --eval_every 250 --ckpt_fracs 0.5,1.0 --compile"
M350="--n_layer 24 --n_head 16 --d_model 1024 --batch 8 --accum 64 --seq 1024 --eval_every 250 --ckpt_fracs 0.5,1.0 --compile"
JOBS=(
  "m350_adamw_lr1e-3|--opt adamw --lr 1e-3 --steps 2000 $M350"          # scale: ~400M params, 1.05B tokens
  "m350_muon_lr1e-3|--opt muon --lr 1e-3 --steps 2000 $M350"
  "m124_adamw_lr3e-3|--opt adamw --lr 3e-3 --steps 5000 $M124"          # lr robustness at 124M
  "m124_muon_lr3e-3|--opt muon --lr 3e-3 --steps 5000 $M124"
  "m124_adamw_lr1.5e-3_seed1|--opt adamw --lr 1.5e-3 --steps 5000 --seed 1 $M124"   # seed replicate at 124M
  "m124_muon_lr1.5e-3_seed1|--opt muon --lr 1.5e-3 --steps 5000 --seed 1 $M124"
  "m124_muon_attn_only|--opt muon --lr 1.5e-3 --steps 5000 --muon_on attn $M124"     # mechanism at 124M
  "m124_muon_p0.5|--opt muon --lr 1.5e-3 --steps 5000 --spectral_p 0.5 $M124"
)
mkdir -p ../runs
for i in "${!JOBS[@]}"; do
  name=${JOBS[$i]%%|*}; args=${JOBS[$i]#*|}; out=../runs/$name; mkdir -p $out
  s=$(echo "$args" | sed -E 's/.*--steps ([0-9]+).*/\1/')
  ( if [ ! -f $out/DONE ]; then
      CUDA_VISIBLE_DEVICES=$i python3 train.py --data ../data --canaries ../data/canaries_$s.pt --out $out --resume --save_every_min 15 --time_limit_h 20 $args >> $out/train.log 2>&1
    fi
    if [ -f $out/DONE ] && [ ! -f $out/mem_final.json ]; then
      CUDA_VISIBLE_DEVICES=$i python3 eval_mem.py --ckpt $out/ckpt_$s.pt --canaries ../data/canaries_$s.pt --out $out/mem_final.json --per_canary $out/per_canary.npz > $out/eval.log 2>&1
    fi ) &
done

# ---------- uploader: small files only, every 30 min, and once at the end ----------
upload() {
  U=../upload; rm -rf $U; mkdir -p $U
  for d in ../runs/*/; do n=$(basename $d); mkdir -p $U/$n
    cp $d/{train_log.json,mem_final.json,per_canary.npz,DONE,INCOMPLETE} $U/$n/ 2>/dev/null
    tail -n 30 $d/train.log > $U/$n/train_tail.log 2>/dev/null; done
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv > $U/gpu_status.csv
  date -u > $U/updated_at.txt
  echo '{"title":"muonmem-vultr-results","id":"ishaangupta14/muonmem-vultr-results","licenses":[{"name":"CC0-1.0"}]}' > $U/dataset-metadata.json
  kaggle datasets version -p $U -m "update $(date -u +%H:%M)" --dir-mode zip >/dev/null 2>&1 || kaggle datasets create -p $U --dir-mode zip >/dev/null 2>&1
}
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do sleep 1800; upload; done
wait; upload
touch /root/mm/ALL_DONE
echo "ALL JOBS FINISHED"
