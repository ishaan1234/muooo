#!/bin/bash
# Submits the scale and learning-rate controls (hpg_scale2.sbatch), the longer training file they need
# (hpg_bigdata.sbatch) and the pending follow-up (hpg_rebuttal2.sbatch). Run from /blue/gaitor_club/$USER/muonmem.
set -euo pipefail
cd "${ROOT:-/blue/gaitor_club/$USER/muonmem}"
P=$(sbatch --parsable code/hpg_bigdata.sbatch)
A=$(sbatch --parsable --array=0-11%3 code/hpg_scale2.sbatch)
B=$(sbatch --parsable --array=12-21%4 --dependency=afterok:"$P" code/hpg_scale2.sbatch)
C=$(sbatch --parsable code/hpg_rebuttal2.sbatch)
echo "data job $P | learning-rate sweeps $A (tasks 0-11, 3 at a time) | tokens-per-parameter series $B (tasks 12-21, 4 at a time, after $P) | follow-up $C"
