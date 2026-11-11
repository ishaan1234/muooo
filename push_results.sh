#!/bin/bash
# Upload all small result files (no checkpoints) to the private Kaggle dataset ishaangupta14/muonmem-hpg-results.
# Serialised with a lock so parallel array tasks never version the dataset at the same time.
# Needs: $ROOT/kenv (Python 3.12 venv with a current kaggle client) and ~/.kaggle/access_token.
ROOT=${ROOT:-/blue/gaitor_club/$USER/muonmem}
MSG=${1:-update}
K="$ROOT/kenv/bin/kaggle"
[ -x "$K" ] || { echo "push_results: $K missing (create kenv first)"; exit 1; }
[ -n "${KAGGLE_API_TOKEN:-}" ] || export KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token 2>/dev/null)
(
  flock -w 1800 9 || { echo "push_results: lock timeout"; exit 1; }
  U="$ROOT/upload"; rm -rf "$U"; mkdir -p "$U"
  cd "$ROOT" && find runs logs -type f ! -name '*.pt' -exec cp --parents {} "$U/" \; 2>/dev/null
  [ -f run.log ] && cp run.log "$U/"
  echo '{"title": "muonmem-hpg-results", "id": "ishaangupta14/muonmem-hpg-results", "licenses": [{"name": "CC0-1.0"}]}' > "$U/dataset-metadata.json"
  for i in 1 2 3; do
    "$K" datasets version -p "$U" -m "$MSG" --dir-mode zip >/dev/null 2>&1 && { echo "uploaded ($MSG)"; exit 0; }
    "$K" datasets create -p "$U" --dir-mode zip >/dev/null 2>&1 && { echo "created dataset ($MSG)"; exit 0; }
    sleep 30
  done
  echo "push_results: upload failed"; exit 1
) 9>"$ROOT/.push.lock"
