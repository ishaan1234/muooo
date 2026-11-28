"""Pretrain a GPT with AdamW or Muon on a token stream with scheduled canary insertions.

Data order and canary schedule depend only on --seed, so runs with different optimisers see
byte-identical batches.
"""
import argparse, json, math, os, time
import numpy as np
import torch
from model import GPT, GPTConfig
from optim import build_optimizers
from canaries import schedule_by_step

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="dir with train.bin, val.bin (uint16)")
ap.add_argument("--canaries", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--opt", choices=["adamw", "muon", "lion"], required=True)
ap.add_argument("--lr", type=float, required=True)
ap.add_argument("--wd", type=float, default=0.1)
ap.add_argument("--spectral_p", type=float, default=0.0)
ap.add_argument("--spectral_gram", action="store_true", help="fast Gram-matrix path for 0 < spectral_p < 1")
ap.add_argument("--muon_on", choices=["all", "attn", "mlp"], default="all")
ap.add_argument("--spectral_exact", action="store_true", help="p = 0 by exact polar factor instead of Newton-Schulz")
ap.add_argument("--hidden_lr_mult", type=float, default=1.0, help="Lion: learning-rate multiplier for the block matrices")
ap.add_argument("--train_tokens", type=int, default=0, help="train only on the first N tokens of train.bin (0 = all); "
                "eval_natural.py and analyze_detail.py read it from the checkpoint")
ap.add_argument("--exclude", default="", help=".npy of window starts in train.bin that no training window may overlap "
                "(reference models for calibrated membership inference)")
ap.add_argument("--steps", type=int, required=True)
ap.add_argument("--batch", type=int, default=64, help="sequences per DATA micro-batch (defines data order)")
ap.add_argument("--chunk", type=int, default=0, help="COMPUTE chunk: split each data micro-batch into "
                "pieces of this many sequences (memory only; 0 = no split; data and update unchanged)")
ap.add_argument("--accum", type=int, default=1)
ap.add_argument("--seq", type=int, default=1024)
ap.add_argument("--n_layer", type=int, default=12)
ap.add_argument("--n_head", type=int, default=12)
ap.add_argument("--d_model", type=int, default=768)
ap.add_argument("--warmup_frac", type=float, default=0.02)
ap.add_argument("--decay_frac", type=float, default=0.2, help="WSD: linear decay to 0 over last frac")
ap.add_argument("--eval_every", type=int, default=250)
ap.add_argument("--ckpt_fracs", type=str, default="0.25,0.5,0.75,1.0")
ap.add_argument("--ckpt_steps", type=str, default="", help="extra checkpoint steps, comma-separated")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--compile", action="store_true")
ap.add_argument("--resume", action="store_true", help="continue from <out>/state.pt (or --resume_dir/state.pt)")
ap.add_argument("--resume_dir", default="", help="read-only dir holding a previous session's state.pt")
ap.add_argument("--save_every_min", type=float, default=30.0)
ap.add_argument("--time_limit_h", type=float, default=8.5, help="save + exit cleanly after this long")
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(a.seed)
torch.backends.cuda.matmul.allow_tf32 = True
BF16 = dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8
AMP = torch.bfloat16 if BF16 else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda" and not BF16)  # fp16 on T4/P100
cfg = GPTConfig(seq_len=a.seq, n_layer=a.n_layer, n_head=a.n_head, d_model=a.d_model)
model = GPT(cfg).to(dev)
opts = build_optimizers(model, a.opt, a.lr, a.wd, spectral_p=a.spectral_p, muon_on=a.muon_on,
                        spectral_gram=a.spectral_gram, spectral_exact=a.spectral_exact, hidden_lr_mult=a.hidden_lr_mult)
for o in opts:
    for gr in o.param_groups:
        gr["base_lr"] = gr["lr"]          # the schedule multiplies each group's own base rate
fwd = torch.compile(model) if a.compile else model
train = np.memmap(os.path.join(a.data, "train.bin"), dtype=np.uint16, mode="r")
val = np.memmap(os.path.join(a.data, "val.bin"), dtype=np.uint16, mode="r")
assert a.train_tokens <= len(train), f"--train_tokens {a.train_tokens} exceeds train.bin ({len(train)} tokens)"
NTRAIN = a.train_tokens or len(train)       # windows are drawn from train.bin[:NTRAIN]
cset = torch.load(a.canaries, weights_only=False)
assert cset["total_steps"] == a.steps, "canary schedule built for a different step count"
sched = schedule_by_step(cset)
B, T = a.batch, a.seq
assert a.chunk == 0 or B % a.chunk == 0, "--batch must be divisible by --chunk"
nseq_step = B * a.accum
EXCL = np.sort(np.load(a.exclude)).astype(np.int64) if a.exclude else None


def clash(offs):
    """windows [o, o+T] that overlap any excluded window [e, e+T]"""
    i = np.searchsorted(EXCL, offs - T)
    return (i < len(EXCL)) & (EXCL[np.minimum(i, len(EXCL) - 1)] <= offs + T)


def batch_at(step, micro):
    """Deterministic random windows (same for every optimiser) + canary insertions."""
    g = np.random.default_rng([a.seed, step, micro])
    offs = g.integers(0, NTRAIN - T - 1, B)
    if EXCL is not None:
        bad = clash(offs)
        while bad.any():
            offs[bad] = g.integers(0, NTRAIN - T - 1, int(bad.sum())); bad = clash(offs)
    buf = np.stack([train[o: o + T + 1] for o in offs]).astype(np.int64)
    # canaries for this optimiser step are spread over its micro-batches
    ids = [ci for k, ci in enumerate(sched.get(step, [])) if k % a.accum == micro]
    if len(ids) > B:  # never drop a scheduled insertion silently: it would corrupt the frequency labels
        raise RuntimeError(f"step {step} micro {micro}: {len(ids)} canaries but only {B} rows")
    rows = g.choice(B, size=len(ids), replace=False) if ids else []
    for ci, r in zip(ids, rows):
        tok = cset["canaries"][ci]["tokens"].numpy()
        p = g.integers(0, T + 1 - len(tok))
        buf[r, p: p + len(tok)] = tok
    buf = torch.from_numpy(buf).to(dev)
    return buf[:, :-1], buf[:, 1:]


gv = np.random.default_rng(12345)
val_offs = gv.integers(0, len(val) - T - 1, 32 if dev == "cuda" else 4)


@torch.no_grad()
def val_loss():
    model.eval()
    tot = 0.0
    for i in range(0, len(val_offs), B):
        buf = torch.from_numpy(np.stack([val[o: o + T + 1] for o in val_offs[i:i + B]]).astype(np.int64)).to(dev)
        with torch.autocast(dev, dtype=AMP, enabled=dev == "cuda"):
            _, l = fwd(buf[:, :-1], buf[:, 1:])
        tot += l.item() * len(buf)
    model.train()
    return tot / len(val_offs)


def lr_mult(s):
    w = max(1, int(a.warmup_frac * a.steps)); d0 = int((1 - a.decay_frac) * a.steps)
    if s < w:
        return (s + 1) / w
    if s < d0:
        return 1.0
    return max(0.0, (a.steps - s) / (a.steps - d0))


ckpt_steps = {int(round(float(f) * a.steps)) for f in a.ckpt_fracs.split(",")}
ckpt_steps |= {int(x) for x in a.ckpt_steps.split(",") if x}
log = []
t0 = time.time()
start_step, prev_elapsed = 0, 0.0
STATE = os.path.join(a.out, "state.pt")


def save_state(step_done):
    """Atomic full-state save: model, optimiser moments, step, log. Data order is a pure
    function of (seed, step), so no RNG/loader state is needed for an exact resume."""
    tmp = STATE + ".tmp"
    torch.save(dict(model=model.state_dict(), opts=[o.state_dict() for o in opts], scaler=scaler.state_dict(), step=step_done,
                    log=log, elapsed=prev_elapsed + time.time() - t0, args=vars(a)), tmp)
    os.replace(tmp, STATE)
    print(f"[state saved at step {step_done}]", flush=True)


if a.resume:
    cands = [STATE] + ([os.path.join(a.resume_dir, "state.pt")] if a.resume_dir else [])
    src = next((s for s in cands if os.path.exists(s)), None)
    if src:
        st = torch.load(src, map_location=dev, weights_only=False)
        dflt = dict(muon_on="all", spectral_gram=False, spectral_exact=False, hidden_lr_mult=1.0, exclude="", train_tokens=0)
        for k in ("opt", "lr", "steps", "batch", "accum", "seq", "n_layer", "n_head", "d_model", "seed", "spectral_p",
                  "spectral_gram", "wd", "muon_on", "warmup_frac", "decay_frac", "spectral_exact", "hidden_lr_mult",
                  "exclude", "train_tokens"):
            old = st["args"].get(k, dflt.get(k))
            assert old == vars(a)[k], f"resume mismatch on --{k}: {old} vs {vars(a)[k]}"
        model.load_state_dict(st["model"])
        for o, s in zip(opts, st["opts"]):
            o.load_state_dict(s)
        if st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        start_step, log, prev_elapsed = st["step"], st["log"], st["elapsed"]
        print(f"[resumed from {src} at step {start_step}]", flush=True)
    else:
        print("[resume requested but no state found: starting fresh]", flush=True)
if start_step >= a.steps:
    print("[already complete]"); open(os.path.join(a.out, "DONE"), "w").close(); raise SystemExit(0)
last_save = time.time()
for step in range(start_step, a.steps):
    m = lr_mult(step)
    for o in opts:
        for gr in o.param_groups:
            gr["lr"] = gr.get("base_lr", a.lr) * m
    ch = a.chunk or B
    nch = B // ch
    for micro in range(a.accum):
        x, y = batch_at(step, micro)
        for c in range(nch):
            sl = slice(c * ch, (c + 1) * ch)
            with torch.autocast(dev, dtype=AMP, enabled=dev == "cuda"):
                _, loss = fwd(x[sl], y[sl])
            scaler.scale(loss / (a.accum * nch)).backward()
    for o in opts:
        scaler.unscale_(o)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    for o in opts:
        scaler.step(o)
    scaler.update()
    for o in opts:
        o.zero_grad(set_to_none=True)
    done = step + 1
    if done % a.eval_every == 0 or done == a.steps:
        vl = val_loss()
        rec = dict(step=done, train_loss=loss.item(), val_loss=vl, lr=a.lr * m,
                   tokens=done * nseq_step * T, elapsed=prev_elapsed + time.time() - t0)
        log.append(rec); print(json.dumps(rec), flush=True)
        if not math.isfinite(vl):
            print("diverged"); break
    if done in ckpt_steps:
        torch.save(dict(model=model.state_dict(), cfg=cfg.__dict__, args=vars(a), step=done),
                   os.path.join(a.out, f"ckpt_{done}.pt"))
    if done < a.steps:
        if time.time() - t0 > a.time_limit_h * 3600:
            save_state(done)
            json.dump(dict(args=vars(a), log=log), open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
            open(os.path.join(a.out, "INCOMPLETE"), "w").write(str(done))
            print(f"[time limit reached at step {done}; rerun with --resume]", flush=True)
            raise SystemExit(0)
        if time.time() - last_save > a.save_every_min * 60:
            save_state(done); last_save = time.time()
save_state(a.steps)
json.dump(dict(args=vars(a), log=log), open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
open(os.path.join(a.out, "DONE"), "w").close()
if os.path.exists(os.path.join(a.out, "INCOMPLETE")):
    os.remove(os.path.join(a.out, "INCOMPLETE"))
