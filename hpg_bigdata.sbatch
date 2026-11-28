#!/bin/bash
# Longer training file for the fixed tokens-per-parameter series (CPU only, a few hours).
# Runs the unchanged prepare_data.py with --train_tokens 9.0e9 into data_big/. prepare_data.py writes held-out,
# validation and training text in stream order, so data_big/heldout.bin and val.bin, and the first 2.7B tokens of
# data_big/train.bin, should be byte-identical to data/. That is checked and written to data_big/VERIFY.json; the
# series uses data_big/ for every size, so it is internally consistent either way.
#   sbatch code/hpg_bigdata.sbatch          (from /blue/gaitor_club/$USER/muonmem; hpg_scale2_submit.sh does this)
#SBATCH --job-name=muonmem-data
#SBATCH --account=gaitor_club
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
ROOT=${ROOT:-/blue/gaitor_club/$USER/muonmem}
cd "$ROOT"
module load python >/dev/null 2>&1 || true
source env/bin/activate
mkdir -p logs data_big
TOK=${TOK:-9000000000}
if [ -f data_big/READY ]; then echo "data_big already prepared"; cat data_big/VERIFY.json; exit 0; fi
if [ -n "${TEST_TINY:-}" ]; then   # local smoke test: extend the tiny training file instead of downloading
  cp data/heldout.bin data/val.bin data_big/
  python - "$TOK" <<'PY'
import sys, numpy as np
old = np.fromfile("data/train.bin", dtype=np.uint16); n = int(sys.argv[1])
extra = np.random.default_rng(5).integers(0, 50000, n - len(old)).astype(np.uint16)
np.concatenate([old, extra]).tofile("data_big/train.bin")
PY
else
  python -c "import datasets" 2>/dev/null || pip install -q datasets
  python code/prepare_data.py --out data_big --train_tokens "$TOK" --workers 8
fi
python - <<'PY'
import hashlib, json, os
import numpy as np
def sha(path, nbytes=None):
    h = hashlib.sha256(); left = nbytes if nbytes is not None else os.path.getsize(path)
    with open(path, "rb") as f:
        while left > 0:
            b = f.read(min(1 << 24, left))
            if not b: break
            h.update(b); left -= len(b)
    return h.hexdigest()
r = {}
for fn in ("heldout.bin", "val.bin"):
    r[fn] = sha(f"data/{fn}") == sha(f"data_big/{fn}")
n_old = os.path.getsize("data/train.bin")
r["train.bin first 2.7B tokens"] = sha("data/train.bin") == sha("data_big/train.bin", n_old)
r["data_big train tokens"] = os.path.getsize("data_big/train.bin") // 2
json.dump(r, open("data_big/VERIFY.json", "w"), indent=1)
print(json.dumps(r, indent=1))
if not all(v for k, v in r.items() if isinstance(v, bool)):
    print("!! data_big does not reproduce data/: the series is still self-consistent (all sizes use data_big), "
          "but it is not on the same text as the submitted runs")
PY
touch data_big/READY
echo "FINISHED data_big"
