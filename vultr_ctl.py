"""Vultr 8-GPU bare-metal control (stdlib only). Reads VULTR_API_KEY from .env next to this file.

  python vultr_ctl.py up --ssh-pub PATH      # deploy 8xH100 if in stock, else 8xA100; waits until active
  python vultr_ctl.py status
  python vultr_ctl.py destroy
State is kept in vultr_node.json (id, ip, plan, hourly cost, budget deadline).
"""
import json, os, sys, time, urllib.request, urllib.error
from datetime import datetime, timezone, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "vultr_node.json")
PLANS = ["vbm-112c-2048gb-8-h100-gpu", "vbm-112c-2048gb-8-a100-gpu"]  # preference order
UBUNTU_2204 = 1743
BUDGET_USD = 240.0  # of the $250 credit; leaves margin


def env(k):
    if os.environ.get(k):
        return os.environ[k]
    f = os.path.join(HERE, ".env")
    if os.path.exists(f):
        for line in open(f, encoding="utf-8"):
            if line.strip().startswith(k + "="):
                return line.split("=", 1)[1].strip()
    sys.exit(f"{k} not set (add it to .env)")


def api(method, path, body=None):
    req = urllib.request.Request("https://api.vultr.com/v2" + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": "Bearer " + env("VULTR_API_KEY"),
                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            t = r.read().decode()
            return json.loads(t) if t else {}
    except urllib.error.HTTPError as e:
        sys.exit(f"Vultr API {method} {path} -> {e.code}: {e.read().decode()}")


def up(ssh_pub):
    if os.path.exists(STATE):
        sys.exit(f"{STATE} exists: a node may already be running (use status/destroy)")
    plans = {p["id"]: p for p in api("GET", "/plans-metal?per_page=500")["plans_metal"]}
    choice = next(((p, plans[p]["locations"][0]) for p in PLANS if plans.get(p, {}).get("locations")), None)
    if not choice:
        sys.exit("No 8xH100 or 8xA100 bare-metal node in stock right now.")
    plan, region = choice
    hourly = float(plans[plan]["hourly_cost"])
    print(f"Deploying {plan} in {region} at ${hourly}/h")
    key = api("POST", "/ssh-keys", {"name": f"muonmem-{int(time.time())}", "ssh_key": open(ssh_pub).read().strip()})
    bm = api("POST", "/bare-metals", {"region": region, "plan": plan, "os_id": UBUNTU_2204,
                                      "sshkey_id": [key["ssh_key"]["id"]], "label": "muonmem",
                                      "hostname": "muonmem"})["bare_metal"]
    created = datetime.now(timezone.utc)
    deadline = created + timedelta(hours=BUDGET_USD / hourly)
    st = dict(id=bm["id"], plan=plan, region=region, hourly=hourly, created=created.isoformat(),
              deadline=deadline.isoformat(), ssh_key_id=key["ssh_key"]["id"])
    json.dump(st, open(STATE, "w"), indent=1)
    print("Created", bm["id"], "- waiting for it to become active (bare metal can take 10-30 min)...")
    while True:
        b = api("GET", f"/bare-metals/{bm['id']}")["bare_metal"]
        if b["status"] == "active" and b["main_ip"] not in ("", "0.0.0.0"):
            st["ip"] = b["main_ip"]; json.dump(st, open(STATE, "w"), indent=1)
            print(json.dumps(st, indent=1)); return
        print(time.strftime("%H:%M:%S"), b["status"], b.get("server_status"), flush=True)
        time.sleep(30)


def status():
    st = json.load(open(STATE))
    b = api("GET", f"/bare-metals/{st['id']}")["bare_metal"]
    st.update(status=b["status"], ip=b["main_ip"])
    print(json.dumps(st, indent=1))


def destroy():
    st = json.load(open(STATE))
    api("DELETE", f"/bare-metals/{st['id']}")
    api("DELETE", f"/ssh-keys/{st['ssh_key_id']}")
    os.rename(STATE, STATE + ".destroyed")
    print("Destroyed", st["id"])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "up":
        up(sys.argv[sys.argv.index("--ssh-pub") + 1])
    elif cmd == "status":
        status()
    elif cmd == "destroy":
        destroy()
    else:
        sys.exit(__doc__)
