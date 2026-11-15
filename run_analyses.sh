#!/bin/bash
# Every analysis behind the paper's tables and figures, from per-run results (CPU only, a few hours on one core; the commands are independent and can run in parallel).
#   R=results/hpg/runs OUT=results/detail bash run_analyses.sh      then:  cd paper && python make_tables.py && python make_figs.py
set -euo pipefail
R=${R:-results/hpg/runs}; OUT=${OUT:-results/detail}; mkdir -p "$OUT"
run() { name=$1; shift; python analyze_detail.py "$@" --json "$OUT/$name.json" > "$OUT/$name.txt"; echo "done $name"; }
# equal steps, both seeds; constant learning rate at 5,000 steps; 15,000 steps
for s in 162 405 840 1600; do run eq_$s $R/adamw_hf$s $R/muon_hf$s; run eq_${s}_seed1 $R/adamw_hf${s}_seed1 $R/muon_hf${s}_seed1; done
run const_405 $R/adamw_hf405_const $R/muon_hf405_const --file nat_5000.npz
run const_840 $R/adamw_hf840_const $R/muon_hf840_const --file nat_5000.npz
run const_1600 $R/adamw_hf1600_const $R/muon_hf1600_const
run long_405 $R/adamw_hf405_long $R/muon_hf405_long
run eq_405_unseen $R/adamw_hf405 $R/muon_hf405 --nonmembers unseen_nll --no_overlap
run eq_1600_unseen $R/adamw_hf1600 $R/muon_hf1600 --nonmembers unseen_nll --no_overlap
# 405M variants (learning rate, spectral power, attention / MLP only) and the near-equal-loss pair
for v in p0.5 p0.25 attn mlp lr5e-4 lr2e-3; do run v405_$v $R/adamw_hf405 $R/muon_hf405_$v --no_overlap; done
for v in p0.5 p0.25 lr5e-4; do run v405_${v}_seed1 $R/adamw_hf405_seed1 $R/muon_hf405_${v}_seed1 --no_overlap; done
run nearloss $R/muon_hf405_p0.5 $R/muon_hf405_lr5e-4 --no_overlap
run nearloss_seed1 $R/muon_hf405_p0.5_seed1 $R/muon_hf405_lr5e-4_seed1 --no_overlap
# real checkpoints at nearby loss: Muon shortened, AdamW lengthened
run short_162 $R/adamw_hf162 $R/muon_hf162_s4250
run short_405 $R/adamw_hf405 $R/muon_hf405_s4000
run short_405_seed1 $R/adamw_hf405_seed1 $R/muon_hf405_s4000_seed1
run short_840 $R/adamw_hf840 $R/muon_hf840_s3900
run short_840_seed1 $R/adamw_hf840_seed1 $R/muon_hf840_s3900_seed1
run short_1600 $R/adamw_hf1600 $R/muon_hf1600_s3600
run long_adamw_405 $R/adamw_hf405_eqd $R/muon_hf405
run long_adamw_840 $R/adamw_hf840_eqd $R/muon_hf840
run long_adamw_1600 $R/adamw_hf1600_eqd $R/muon_hf1600
# constant learning rate: exact matched loss
for s in 405 840 1600; do for sc in val unseen; do
  python analyze_trajectory.py $R/adamw_hf${s}_const $R/muon_hf${s}_const --score $sc --json "$OUT/traj_${s}_$sc.json" > "$OUT/traj_${s}_$sc.txt"
done; done
# planted passages and secrets
python analyze_extraction.py \
 "$R/adamw_hf162:$R/muon_hf162:A162:M162" "$R/adamw_hf162_seed1:$R/muon_hf162_seed1:A162s1:M162s1" \
 "$R/adamw_hf405:$R/muon_hf405:A405:M405" "$R/adamw_hf405_seed1:$R/muon_hf405_seed1:A405s1:M405s1" \
 "$R/adamw_hf840:$R/muon_hf840:A840:M840" "$R/adamw_hf840_seed1:$R/muon_hf840_seed1:A840s1:M840s1" \
 "$R/adamw_hf1600:$R/muon_hf1600:A1600:M1600" "$R/adamw_hf1600_seed1:$R/muon_hf1600_seed1:A1600s1:M1600s1" \
 "$R/adamw_hf405:$R/muon_hf405_s4000:A405:M405short" "$R/adamw_hf405_seed1:$R/muon_hf405_s4000_seed1:A405s1:M405shorts1" \
 "$R/adamw_hf840:$R/muon_hf840_s3900:A840:M840short" "$R/adamw_hf840_seed1:$R/muon_hf840_s3900_seed1:A840s1:M840shorts1" \
 "$R/adamw_hf1600:$R/muon_hf1600_s3600:A1600:M1600short" \
 "$R/adamw_hf405_eqd:$R/muon_hf405:A405long:M405" "$R/adamw_hf840_eqd:$R/muon_hf840:A840long:M840" "$R/adamw_hf1600_eqd:$R/muon_hf1600:A1600long:M1600" \
 "$R/adamw_hf405_long:$R/muon_hf405_long:A405_15k:M405_15k" \
 "$R/adamw_hf405_s4000:$R/muon_hf405_s4000:A405_4k:M405_4k" "$R/adamw_hf840_s3900:$R/muon_hf840_s3900:A840_39:M840_39" \
 "$R/adamw_hf1600_s3600:$R/muon_hf1600_s3600:A1600_36:M1600_36" "$R/adamw_hf162_s4250:$R/muon_hf162_s4250:A162_4250:M162_4250" \
 --json "$OUT/extraction.json" > "$OUT/extraction.txt"
for s in 162 405 840 1600; do for sd in "" _seed1; do
  python analyze_pair.py $R/adamw_hf$s$sd/per_canary.npz $R/muon_hf$s$sd/per_canary.npz > "$OUT/canary_$s$sd.txt"; done; done
python analyze_interaction.py $R/adamw_hf405 $R/muon_hf405_attn $R/muon_hf405_mlp $R/muon_hf405 > "$OUT/interaction_405.txt"
[ -f results/data_audit.json ] && python analyze_contamination.py results/data_audit.json "$OUT/extraction.json" --json "$OUT/contamination.json" > "$OUT/contamination.txt"
echo "all analyses written to $OUT"
