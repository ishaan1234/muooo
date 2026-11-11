#!/bin/bash
# Runs ON the Vultr node as root, from /root/code (code + .env + vultr_node.json copied there).
#   bash setup_node.sh drivers   -> installs NVIDIA driver + fabric manager, then REBOOTS
#   bash setup_node.sh start     -> python deps, data, budget watchdog, launches run_queue.py in background
set -euo pipefail
cd /root/code
sed -i "s/\r$//" /root/code/*.sh /root/code/.env /root/code/*.py 2>/dev/null || true
export DEBIAN_FRONTEND=noninteractive
set -a; source /root/code/.env; set +a

if [ "${1:-}" = "drivers" ]; then
  apt-get update -y
  apt-get install -y nvidia-driver-550-server nvidia-fabricmanager-550 build-essential python3-dev python3-pip python3-venv jq curl rsync
  systemctl enable nvidia-fabricmanager
  echo "drivers installed; rebooting"; (sleep 2; reboot) &
  exit 0
fi

if [ "${1:-}" = "start" ]; then
  systemctl start nvidia-fabricmanager || true
  nvidia-smi
  python3 -c "import sys; print(sys.version)"
  pip3 install -q torch==2.8.0 numpy tiktoken scikit-learn kaggle
  python3 -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0))"
  mkdir -p /root/data /root/dl
  if [ ! -f /root/data/train.bin ]; then
    kaggle kernels output ishaangupta14/muonmem-data -p /root/dl --file-pattern 'data/(train|val|heldout)\.bin$'
    find /root/dl -name '*.bin' -exec mv {} /root/data/ \;
  fi
  ls -la /root/data
  # budget watchdog: at the deadline, finalize (tables + upload results) and destroy the node
  DEADLINE=$(python3 -c "import json,datetime;print(int(datetime.datetime.fromisoformat(json.load(open('vultr_node.json'))['deadline']).timestamp()))")
  nohup bash -c "while [ \$(date +%s) -lt $DEADLINE ] && [ ! -f /root/runs/ALL_DONE ]; do sleep 60; done; bash /root/code/finalize.sh" > /root/watchdog.log 2>&1 &
  nohup python3 run_queue.py --data /root/data --out /root/runs > /root/queue.out 2>&1 &
  sleep 20; tail -n 20 /root/runs/queue.log || true
  echo "LAUNCHED. Watchdog deadline (UTC): $(date -u -d @$DEADLINE)"
  exit 0
fi
echo "usage: setup_node.sh drivers|start"; exit 1
