#!/bin/bash
# Waits for the Kaggle data kernel, then runs pilot session 1 (AdamW vs Muon, one per T4).
cd /home/user/muon-memorization
until kaggle kernels status ishaangupta14/muonmem-data 2>&1 | grep -q -i -E "complete|error|cancel"; do sleep 60; done
kaggle kernels status ishaangupta14/muonmem-data
kaggle kernels status ishaangupta14/muonmem-data | grep -q -i complete || { echo "DATA KERNEL FAILED"; exit 1; }
M="--batch 8 --accum 32 --seq 1024 --n_layer 6 --n_head 8 --d_model 512 --steps 2000 --eval_every 100 --ckpt_fracs 0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0"
python3 -u kaggle_driver.py pair --tag pilot-lr2e-3 --jobs "[[\"adamw_lr2e-3\", \"--opt adamw --lr 2e-3 $M\"], [\"muon_lr2e-3\", \"--opt muon --lr 2e-3 $M\"]]"
echo "PILOT S1 DRIVER EXIT $?"
