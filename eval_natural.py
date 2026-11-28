"""Membership signal on ORDINARY training text (no canaries).

Members    : training windows the run actually saw (recomputed from the deterministic batch order),
             excluding any row that received a canary.
Non-members: (a) windows from val.bin (never trained on; a different slice of the corpus), and
             (b) with --n_unseen, windows of train.bin that no training window of this run touched
                 (same file as the members, so no distribution shift between members and non-members).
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
ap.add_argument("--n_unseen", type=int, default=0, help="also score this many never-trained-on train.bin windows")
ap.add_argument("--cover_steps", type=int, default=0, help="count windows of steps [0, cover_steps) as seen when "
                "choosing unseen windows (default: this run's steps); runs sharing seed and cover_steps share them")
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
NTRAIN = A.get("train_tokens", 0) or len(train)    # the run drew its windows from train.bin[:NTRAIN]
assert NTRAIN <= len(train), "the run used more of train.bin than this data directory has"
DONE_STEPS = int(ck["step"])            # steps this checkpoint has trained (= the run length for a final checkpoint)
hi = a.max_step or DONE_STEPS
sel = np.random.default_rng(777)            # which (step, micro, row) to test: same for every run
steps = np.sort(sel.choice(hi, size=min(a.n_steps, hi), replace=False))
micros = sel.integers(0, ACC, len(steps))
rowpick = [sel.permutation(B)[: a.rows] for _ in steps]
keys, offs_m = [], []
for s, m, rp in zip(steps, micros, rowpick):
    g = np.random.default_rng([SEED, int(s), int(m)])          # identical to train.py batch_at
    offs = g.integers(0, NTRAIN - T - 1, B)
    ids = [ci for k, ci in enumerate(sched.get(int(s), [])) if k % ACC == m]
    crow = set(g.choice(B, size=len(ids), replace=False).tolist()) if ids else set()
    for r in rp:
        if int(r) not in crow:
            keys.append((int(s), int(m), int(r))); offs_m.append(int(offs[r]))
nv = np.random.default_rng(4242).integers(0, len(val) - T - 1, a.n_non or len(offs_m))

unseen = np.zeros(0, dtype=np.int64)
cover = max(a.cover_steps, A["steps"])
if a.n_unseen:
    # every window start the run drew (and would draw up to cover_steps); a window covers tokens [o, o + T]
    allo = np.sort(np.concatenate([np.random.default_rng([SEED, s, m]).integers(0, NTRAIN - T - 1, B)
                                   for s in range(cover) for m in range(ACC)]))
    first_free = allo[:-1] + T + 1                 # first token after window i
    room = allo[1:] - first_free - (T + 1)         # >= 0: a whole window fits before the next one starts
    ok = np.flatnonzero(room >= 0)
    ur = np.random.default_rng(999)
    pick = np.sort(ur.choice(ok, size=min(a.n_unseen, len(ok)), replace=False))
    unseen = first_free[pick] + ur.integers(0, room[pick] + 1)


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
uns = nll(train, unseen) if len(unseen) else np.zeros(0, dtype=np.float32)
np.savez(a.out, keys=np.array(keys), member_offs=np.array(offs_m), member_nll=mem, nonmember_nll=non, val_offs=nv,
         unseen_offs=unseen, unseen_nll=uns, cover_steps=cover, steps_total=DONE_STEPS, run_steps=A["steps"], seed=SEED, n_train=NTRAIN)
print(f"{a.ckpt}: {len(mem)} member windows, mean NLL {mem.mean():.4f}; non-members {non.mean():.4f}; "
      f"gap {non.mean() - mem.mean():+.4f}" +
      (f"; unseen train windows {len(uns)}, NLL {uns.mean():.4f}, gap {uns.mean() - mem.mean():+.4f}" if len(uns) else ""))
