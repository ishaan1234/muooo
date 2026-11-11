#!/bin/bash
# Account 2 (ishaangupta1410): data prep, then GPU mechanism controls + TPU 124M high-frequency pair.
cd /home/user/muon-memorization
export KAGGLE_USER=ishaangupta1410
export KAGGLE_CONFIG_DIR=/tmp/claude-0/-home-user/88e4ac7a-d847-588c-9a6f-637574b2d6d4/scratchpad/kcfg2
PY=/usr/local/bin/python3
st=$(kaggle kernels status $KAGGLE_USER/muonmem-data 2>&1)
if ! echo "$st" | grep -q COMPLETE; then
  $PY -u kaggle_driver.py data || { echo "DATA FAILED"; exit 1; }
fi
kaggle kernels status $KAGGLE_USER/muonmem-data | grep -q COMPLETE || { echo "DATA NOT COMPLETE"; exit 1; }
G="--batch 8 --accum 32 --seq 1024 --n_layer 6 --n_head 8 --d_model 512 --eval_every 100 --ckpt_fracs 0.5,1.0 --steps 2000 --lr 2e-3"
$PY -u kaggle_driver.py pair --tag a2-mech3 --jobs "[[\"muon_svd_p0\", \"--opt muon --spectral_p 1e-6 $G\"], [\"muon_p0.1\", \"--opt muon --spectral_p 0.1 $G\"]]" > a2_gpu_mech3.log 2>&1 &
T="--steps 5000 --batch 32 --accum 16 --chunk 8 --seq 1024 --n_layer 12 --n_head 12 --d_model 768 --eval_every 250 --ckpt_fracs 0.5,1.0 --lr 1.5e-3 --seed 1 --canary_freqs 0,1,2,4,8,16,32,64,128"
$PY -u kaggle_driver.py tpuseq --tag a2-hf --jobs "[[\"adamw_s1_hf\", \"--opt adamw $T\"], [\"muon_s1_hf\", \"--opt muon $T\"]]" > a2_tpu_hf.log 2>&1 &
wait
echo "ACCT2 CHAIN DONE"
