"""TPU (PyTorch/XLA, PJRT) version of train.py: same CLI, same data order, same resume format.

One process per TPU device (xmp.spawn). With world size Wd, device r processes micro-batches
micro = r, r+Wd, ... of every optimiser step (requires accum % Wd == 0), so each step consumes
exactly the batches train.py would. Gradients are all-reduced (sum of loss/accum), then every
replica applies the identical optimiser update. Time-limit / periodic-save decisions are
all-reduced so replicas never disagree.
"""
import argparse, json, math, os, sys, time
# Kaggle's TPU VM presets TPU_PROCESS_ADDRESSES=local for single-process use. torch_xla's
# xmp.spawn only *setdefault*s the per-process topology, so the preset survives and every
# process sees 1 address for an 8-process slice ("Expected 8 worker addresses, got 1").
for _k in ("TPU_PROCESS_ADDRESSES", "XRT_TPU_CONFIG"):
    os.environ.pop(_k, None)
if "--single_process" in sys.argv:  # fallback: one process on one chip, no collectives
    os.environ.update(TPU_VISIBLE_CHIPS="0", TPU_CHIPS_PER_PROCESS_BOUNDS="1,1,1", TPU_PROCESS_BOUNDS="1,1,1")
import numpy as np
import torch
import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.distributed.xla_multiprocessing as xmp
import torch_xla.runtime as xr
from model import GPT, GPTConfig
from optim import build_optimizers
from canaries import schedule_by_step

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--canaries", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--opt", choices=["adamw", "muon"], required=True)
ap.add_argument("--lr", type=float, required=True)
ap.add_argument("--wd", type=float, default=0.1)
ap.add_argument("--spectral_p", type=float, default=0.0)
ap.add_argument("--muon_on", choices=["all", "attn", "mlp"], default="all")
ap.add_argument("--steps", type=int, required=True)
ap.add_argument("--batch", type=int, default=32, help="DATA micro-batch (sequences); defines data order")
ap.add_argument("--accum", type=int, default=16, help="DATA micro-batches per step; defines data order")
ap.add_argument("--chunk", type=int, default=8, help="COMPUTE chunk: each data micro-batch is split "
                "into batch/chunk pieces (memory only; does not change the data or the update)")
ap.add_argument("--single_process", action="store_true")
ap.add_argument("--seq", type=int, default=1024)
ap.add_argument("--n_layer", type=int, default=12)
ap.add_argument("--n_head", type=int, default=12)
ap.add_argument("--d_model", type=int, default=768)
ap.add_argument("--warmup_frac", type=float, default=0.02)
ap.add_argument("--decay_frac", type=float, default=0.2)
ap.add_argument("--eval_every", type=int, default=250)
ap.add_argument("--ckpt_fracs", type=str, default="0.25,0.5,0.75,1.0")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--compile", action="store_true", help="ignored on TPU (XLA compiles anyway)")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--resume_dir", default="")
ap.add_argument("--save_every_min", type=float, default=30.0)
ap.add_argument("--time_limit_h", type=float, default=8.5)
ap.add_argument("--sync_every", type=int, default=25, help="steps between time-flag all-reduces")
a = ap.parse_args()


def _mp_fn(_index):
    dev = torch_xla.device()
    rank, world = xr.global_ordinal(), xr.world_size()
    master = rank == 0
    assert a.accum % world == 0, f"accum {a.accum} must be divisible by world size {world}"
    assert a.batch % a.chunk == 0, "batch must be divisible by chunk"
    if master:
        print(f"[xla] world={world} single_process={a.single_process}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    cfg = GPTConfig(seq_len=a.seq, n_layer=a.n_layer, n_head=a.n_head, d_model=a.d_model)
    model = GPT(cfg)  # identical init on every replica (same seed)
    STATE = os.path.join(a.out, "state.pt")
    start_step, log, prev_elapsed, st = 0, [], 0.0, None
    if a.resume:
        cands = [STATE] + ([os.path.join(a.resume_dir, "state.pt")] if a.resume_dir else [])
        src = next((s for s in cands if os.path.exists(s)), None)
        if src:
            st = torch.load(src, map_location="cpu", weights_only=False)
            for k in ("opt", "lr", "steps", "batch", "accum", "seq", "n_layer", "d_model", "seed", "spectral_p", "wd", "muon_on"):
                assert st["args"].get(k, "all" if k == "muon_on" else None) == vars(a)[k], f"resume mismatch on --{k}"
            model.load_state_dict(st["model"])
            start_step, log, prev_elapsed = st["step"], st["log"], st["elapsed"]
            if master:
                print(f"[resumed from {src} at step {start_step}]", flush=True)
    model = model.to(dev)
    opts = build_optimizers(model, a.opt, a.lr, a.wd, spectral_p=a.spectral_p, xla=True, muon_on=a.muon_on)
    if st is not None:
        for o, s in zip(opts, st["opts"]):
            o.load_state_dict(s)  # moves state to the params' (XLA) device
    if start_step >= a.steps:
        if master:
            open(os.path.join(a.out, "DONE"), "w").close()
        return

    train = np.memmap(os.path.join(a.data, "train.bin"), dtype=np.uint16, mode="r")
    val = np.memmap(os.path.join(a.data, "val.bin"), dtype=np.uint16, mode="r")
    cset = torch.load(a.canaries, weights_only=False)
    assert cset["total_steps"] == a.steps
    sched = schedule_by_step(cset)
    B, T = a.batch, a.seq

    def batch_at(step, micro):  # identical to train.py
        g = np.random.default_rng([a.seed, step, micro])
        offs = g.integers(0, len(train) - T - 1, B)
        buf = np.stack([train[o: o + T + 1] for o in offs]).astype(np.int64)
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
    val_offs = gv.integers(0, len(val) - T - 1, 32)  # same 32 windows as train.py on GPU
    my_val = val_offs[rank::world]

    def val_loss():
        model.eval()
        tot = torch.zeros((), device=dev)
        with torch.no_grad():
            for i in range(0, len(my_val), a.chunk):
                buf = torch.from_numpy(np.stack([val[o: o + T + 1] for o in my_val[i:i + a.chunk]]).astype(np.int64)).to(dev)
                with torch.autocast("xla", dtype=torch.bfloat16):
                    _, l = model(buf[:, :-1], buf[:, 1:])
                tot = tot + l * len(buf)
        tot = xm.all_reduce(xm.REDUCE_SUM, tot)
        model.train()
        return tot.item() / len(val_offs)

    def lr_mult(s):
        w = max(1, int(a.warmup_frac * a.steps)); d0 = int((1 - a.decay_frac) * a.steps)
        if s < w:
            return (s + 1) / w
        if s < d0:
            return 1.0
        return max(0.0, (a.steps - s) / (a.steps - d0))

    def save_state(step_done):
        tmp = STATE + ".tmp"
        xm.save(dict(model=model.state_dict(), opts=[o.state_dict() for o in opts], step=step_done,
                     log=log, elapsed=prev_elapsed + time.time() - t0, args=vars(a)), tmp, master_only=True)
        if master:
            os.replace(tmp, STATE)
            print(f"[state saved at step {step_done}]", flush=True)
        xm.rendezvous("saved")

    ckpt_steps = {int(round(float(f) * a.steps)) for f in a.ckpt_fracs.split(",")}
    params = [p for p in model.parameters()]
    t0 = last_save = time.time()
    for step in range(start_step, a.steps):
        m = lr_mult(step)
        for o in opts:
            for gr in o.param_groups:
                gr["lr"] = a.lr * m
        nch = B // a.chunk
        for micro in range(rank, a.accum, world):
            x, y = batch_at(step, micro)
            for c in range(nch):
                sl = slice(c * a.chunk, (c + 1) * a.chunk)
                with torch.autocast("xla", dtype=torch.bfloat16):
                    _, loss = model(x[sl], y[sl])
                (loss / (a.accum * nch)).backward()
                xm.mark_step()  # one cached fwd/bwd graph per chunk; grads accumulate on device
        grads = [p.grad for p in params if p.grad is not None]
        xm.all_reduce(xm.REDUCE_SUM, grads)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for o in opts:
            o.step(); o.zero_grad(set_to_none=True)
        xm.mark_step()
        done = step + 1
        if done % a.eval_every == 0 or done == a.steps:
            vl = val_loss()
            rec = dict(step=done, train_loss=loss.item(), val_loss=vl, lr=a.lr * m,
                       tokens=done * B * a.accum * T, elapsed=prev_elapsed + time.time() - t0)
            log.append(rec)
            if master:
                print(json.dumps(rec), flush=True)
            if not math.isfinite(vl):
                if master:
                    print("diverged")
                break
        if done in ckpt_steps:
            xm.save(dict(model=model.state_dict(), cfg=cfg.__dict__, args=vars(a), step=done),
                    os.path.join(a.out, f"ckpt_{done}.pt"), master_only=True)
        if done < a.steps and done % a.sync_every == 0:
            now = time.time()
            flags = torch.tensor([float(now - t0 > a.time_limit_h * 3600),
                                  float(now - last_save > a.save_every_min * 60)], device=dev)
            flags = xm.all_reduce(xm.REDUCE_MAX, flags).cpu()
            if flags[0] > 0:
                save_state(done)
                if master:
                    json.dump(dict(args=vars(a), log=log), open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
                    open(os.path.join(a.out, "INCOMPLETE"), "w").write(str(done))
                    print(f"[time limit reached at step {done}; rerun with --resume]", flush=True)
                return
            if flags[1] > 0:
                save_state(done); last_save = time.time()
    save_state(a.steps)
    if master:
        json.dump(dict(args=vars(a), log=log), open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
        open(os.path.join(a.out, "DONE"), "w").close()
        inc = os.path.join(a.out, "INCOMPLETE")
        if os.path.exists(inc):
            os.remove(inc)


if __name__ == "__main__":
    if a.single_process:
        _mp_fn(0)
    else:
        xmp.spawn(_mp_fn, args=())
