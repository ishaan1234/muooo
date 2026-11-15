#!/bin/bash
# Data audit (CPU only, about 30 minutes): SHA-256 of the data files, and a search of train.bin for natural copies
# of the planted passages and secret prefixes. Writes runs/data_audit.json and uploads it with the results.
#   sbatch code/hpg_audit.sbatch          (from /blue/gaitor_club/$USER/muonmem)
#SBATCH --job-name=muonmem-audit
#SBATCH --account=gaitor_club
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out

set -uo pipefail
ROOT=${ROOT:-/blue/gaitor_club/$USER/muonmem}
cd "$ROOT"
module load python >/dev/null 2>&1 || true
source env/bin/activate
mkdir -p runs logs
cd code
python audit_data.py --data "$ROOT/data" --canaries "$ROOT/data/canaries_5000_f0-128.pt" --out "$ROOT/runs/data_audit.json" \
  --show 323,753,1048,1080,1782,1889,2360,2472
bash "$ROOT/code/push_results.sh" "data audit" || echo "!! upload failed (runs/data_audit.json is on disk)"
