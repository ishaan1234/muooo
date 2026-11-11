#!/bin/bash
# Runs ON the node (called by the watchdog when all queues finish or the budget deadline hits):
# builds the paper tables, uploads all small result files to Kaggle dataset ishaangupta14/muonmem-results,
# then destroys this node via the Vultr API so billing stops.
cd /root/code
set -a; source /root/code/.env; set +a
exec >> /root/finalize.log 2>&1
echo "finalize start $(date -u)"
pkill -f run_queue.py || true; pkill -f train.py || true; pkill -f eval_mem.py || true
python3 make_tables.py --runs /root/runs --out /root/runs/RESULTS_FULL.md || echo "make_tables failed"
U=/root/upload; rm -rf $U; mkdir -p $U
rsync -a --exclude '*.pt' --exclude 'state.pt*' /root/runs/ $U/runs/
cp /root/runs/RESULTS_FULL.md /root/runs/RESULTS_FULL_summary.json $U/ 2>/dev/null || true
cp /root/queue.out /root/watchdog.log $U/ 2>/dev/null || true
echo '{"title":"muonmem-results","id":"ishaangupta14/muonmem-results","licenses":[{"name":"CC0-1.0"}]}' > $U/dataset-metadata.json
for i in 1 2 3; do
  (kaggle datasets create -p $U --dir-mode zip || kaggle datasets version -p $U -m "results $(date -u +%F_%H%M)" --dir-mode zip) && break
  sleep 30
done
echo "upload done $(date -u)"
ID=$(python3 -c "import json;print(json.load(open('vultr_node.json'))['id'])")
curl -sS -X DELETE -H "Authorization: Bearer $VULTR_API_KEY" "https://api.vultr.com/v2/bare-metals/$ID"
echo "destroy requested for $ID $(date -u)"
