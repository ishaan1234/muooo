"""Membership signal on ORDINARY training text (no canaries).

Members    : training windows the run actually saw (recomputed from the deterministic batch order),
             excluding any row that received a canary.
Non-members: windows from val.bin (same distribution, never trained on).
Saves per-window mean NLL so two runs can be compared on the same windows (analyze_natural.py).
"""
import argparse, os
import numpy as np
import torch
import torch.nn.functional as F
from model import GPT, GPTConfig
from canaries import schedule_by_step

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--canaries", required=True, help="the canary file this run trained with")
ap.add_argument("--out", required=True)
ap.add_argument("--n_steps", type=int, default=2000, help="training steps to sample members from")
ap.add_argument("--max_step", type=int, default=0, help="sample steps in [0, max_step) (0 = whole run)")
ap.add_argument("--rows", type=int, default=4, help="member windows per sampled step")
ap.add_argument("--n_non", type=int, default=0, help="number of non-member windows (0 = same as members)")
ap.add_argument("--bs", type=int, default=32)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
AMP = torch.bfloat16 if dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
A = ck["args"]
model = GPT(GPTConfig(**ck["cfg"])).to(dev).eval()
model.load_state_dict(ck["model"])
train = np.memmap(os.path.join(a.data, "train.bin"), dtype=np.uint16, mode="r")
val = np.memmap(os.path.join(a.data, "val.bin"), dtype=np.uint16, mode="r")
cset = torch.load(a.canaries, weights_only=False)
assert cset["total_steps"] == A["steps"], "canary file does not match this run"
sched = schedule_by_step(cset)
B, T, ACC, SEED = A["batch"], A["seq"], A["accum"], A["seed"]
hi = a.max_step or A["steps"]
sel = np.random.default_rng(777)            # which (step, micro, row) to test: same for every run
steps = np.sort(sel.choice(hi, size=min(a.n_steps, hi), replace=False))
micros = sel.integers(0, ACC, len(steps))
rowpick = [sel.permutation(B)[: a.rows] for _ in steps]
keys, offs_m = [], []
for s, m, rp in zip(steps, micros, rowpick):
    g = np.random.default_rng([SEED, int(s), int(m)])          # identical to train.py batch_at
    offs = g.integers(0, len(train) - T - 1, B)
    ids = [ci for k, ci in enumerate(sched.get(int(s), [])) if k % ACC == m]
    crow = set(g.choice(B, size=len(ids), replace=False).tolist()) if ids else set()
    for r in rp:
        if int(r) not in crow:
            keys.append((int(s), int(m), int(r))); offs_m.append(int(offs[r]))
nv = np.random.default_rng(4242).integers(0, len(val) - T - 1, a.n_non or len(offs_m))


@torch.no_grad()
def nll(src, offs):
    out = []
    for i in range(0, len(offs), a.bs):
        x = torch.from_numpy(np.stack([src[o: o + T + 1] for o in offs[i:i + a.bs]]).astype(np.int64)).to(dev)
        with torch.autocast(dev, dtype=AMP, enabled=dev == "cuda"):
            lg = model(x[:, :-1])
        out.append(F.cross_entropy(lg.float().transpose(1, 2), x[:, 1:], reduction="none").mean(1).cpu())
    return torch.cat(out).numpy()


mem, non = nll(train, offs_m), nll(val, nv)
np.savez(a.out, keys=np.array(keys), member_nll=mem, nonmember_nll=non, val_offs=nv,
         steps_total=A["steps"], seed=SEED)
print(f"{a.ckpt}: {len(mem)} member windows, mean NLL {mem.mean():.4f}; non-members {non.mean():.4f}; "
      f"gap {non.mean() - mem.mean():+.4f}")
