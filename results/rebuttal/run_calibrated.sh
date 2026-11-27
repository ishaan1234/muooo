#!/bin/bash
# Stronger membership attacks on every comparison (needs scores_self.npz in each run and the reference scores).
cd "$(dirname "$0")/../.."
R=results/hpg/runs; N=results/rebuttal/runs; REF=$N/ref_hf405/scores_ref.npz; O=results/rebuttal/detail
run() { python analyze_calibrated.py "$2" "$3" "$REF" --boot 500 --json "$O/cal_$1.json" > "$O/cal_$1.txt" 2>&1; }
for s in 162 405 840 1600; do run eq_$s $R/adamw_hf$s $R/muon_hf$s & run eq_${s}_seed1 $R/adamw_hf${s}_seed1 $R/muon_hf${s}_seed1 & wait; done
run long_405 $R/adamw_hf405_eqd $R/muon_hf405 & run long_840 $R/adamw_hf840_eqd $R/muon_hf840 & run long_1600 $R/adamw_hf1600_eqd $R/muon_hf1600 & wait
run short_405 $R/adamw_hf405 $R/muon_hf405_s4000 & run short_405_seed1 $R/adamw_hf405_seed1 $R/muon_hf405_s4000_seed1 & run short_840 $R/adamw_hf840 $R/muon_hf840_s3900 & wait
run short_840_seed1 $R/adamw_hf840_seed1 $R/muon_hf840_s3900_seed1 & run short_1600 $R/adamw_hf1600 $R/muon_hf1600_s3600 & wait
run exact_405 $R/adamw_hf405 $N/muon_hf405_exact & run lion_405 $R/adamw_hf405 $N/lion_hf405_m0.1 & wait
echo done
