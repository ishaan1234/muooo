"""Update spectra and where sequence-specific gradient signal lives (405M checkpoints; GPU, ~10 min per variant).
usage: python probe_spectra.py --data DATA --out OUT.json VARIANT=CKPT[:flags] [...]
  flags: opt=adamw|muon, p=<spectral power>, exact (exact polar factor), gram
  e.g.  adamw=runs/adamw_hf405/ckpt_2500.pt:opt=adamw  muon=runs/muon_hf405/ckpt_2500.pt:opt=muon
        muon_exact=runs/muon_hf405/ckpt_2500.pt:opt=muon,exact  p0.5=runs/muon_hf405_p0.5/ckpt_2500.pt:opt=muon,p=0.5,gram

For each variant, starting from the checkpoint (optimizer state rebuilt from zero):
 1. Realized update. Train --warm steps on the batches that follow the checkpoint at its full learning rate, then record
    the applied update of selected block matrices: Frobenius and spectral norm, RMS, stable rank, effective rank, and
    the singular values relative to the largest at fixed rank quantiles.
 2. Gradient locality. On one batch, take the mean gradient G over the 512 sequences of the step and the gradients
    g_i of 32 single sequences. With G = sum_k sigma_k u_k v_k^T, the sequence-specific part s_i = g_i - G has
    coefficients c_ik = u_k^T s_i v_k. Reported by rank band: the share of sigma_k^2 (shared signal) and of
    mean_i c_ik^2 (sequence-specific signal), and the ratio rms_i(c_ik) / sigma_k. The hypothesis of the paper
    predicts that the specific-to-shared ratio grows toward the small singular directions.
 3. Full subspace energy (this counts all of s_i, not only its components along u_k v_k^T): for the top r singular
    directions of G, the share of ||s_i||^2 in the top-r left subspace and in the top-r x top-r block, against the same
    share for G and for a random matrix (r/m and r^2/(m n)). Also for s_i with its component along G itself removed
    (a sequence that is just a scaled copy of the batch gradient carries no sequence-specific direction).
Windows are drawn exactly as in training (same seed and step), without canary insertions."""
import argparse, json, math, os
import numpy as np
import torch
import torch.nn.functional as F
from model import GPT, GPTConfig
from optim import build_optimizers

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--warm", type=int, default=32)
ap.add_argument("--n_seq", type=int, default=32)
ap.add_argument("--layers", default="0,mid,last")
ap.add_argument("variants", nargs="+")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
AMP = torch.bfloat16 if dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float32
train = np.memmap(os.path.join(a.data, "train.bin"), dtype=np.uint16, mode="r")
BANDS = [(0, .01), (.01, .05), (.05, .1), (.1, .25), (.25, .5), (.5, .75), (.75, 1.0)]
TOPS = [0.01, 0.05, 0.1, 0.25, 0.5]


def batch(seed, step, micro, B, T):
    g = np.random.default_rng([seed, step, micro])
    offs = g.integers(0, len(train) - T - 1, B)
    x = torch.from_numpy(np.stack([train[o: o + T + 1] for o in offs]).astype(np.int64)).to(dev)
    return x[:, :-1], x[:, 1:]


def spectrum_stats(M):
    s = torch.linalg.svdvals(M.float())
    e = s ** 2 / (s ** 2).sum()
    q = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.99]
    return dict(fro=float(M.norm()), spec=float(s[0]), rms=float(M.pow(2).mean().sqrt()), stable_rank=float((s ** 2).sum() / s[0] ** 2),
                eff_rank=float(torch.exp(-(e * torch.log(e + 1e-30)).sum())), rank=len(s),
                rel_sv={str(x): float(s[min(len(s) - 1, int(x * len(s)))] / s[0]) for x in q})


res = {}
for spec in a.variants:
    name, rest = spec.split("=", 1)
    path, _, flags = rest.partition(":")
    fl = dict(f.split("=") if "=" in f else (f, "1") for f in flags.split(",") if f)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    A_ = ck["args"]; cfg = GPTConfig(**ck["cfg"]); T = cfg.seq_len; B, ACC, seed, s0 = A_["batch"], A_["accum"], A_["seed"], ck["step"]
    model = GPT(cfg).to(dev); model.load_state_dict(ck["model"]); model.train()
    nl = cfg.n_layer; L = [0 if x == "0" else nl // 2 if x == "mid" else nl - 1 for x in a.layers.split(",")]
    params = dict(model.named_parameters())
    sel = {f"blocks.{l}.{m}": params[f"blocks.{l}.{m}.weight"] for l in L for m in ("qkv", "proj", "fc", "fc2")}
    opts = build_optimizers(model, fl.get("opt", A_["opt"]), A_["lr"], A_["wd"], spectral_p=float(fl.get("p", 0)),
                            spectral_gram="gram" in fl, spectral_exact="exact" in fl)
    r = dict(ckpt=path, step=s0, flags=fl, matrices=list(sel))

    def grad_step(step, clip=True):
        for micro in range(ACC):
            x, y = batch(seed, step, micro, B, T)
            for c in range(0, B, 8):
                with torch.autocast(dev, dtype=AMP, enabled=dev == "cuda"):
                    _, loss = model(x[c:c + 8], y[c:c + 8])
                (loss / (ACC * B / 8)).backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    # 1. realized update after warming up the optimizer state
    for i in range(a.warm):
        grad_step(s0 + i)
        before = {n: p.detach().clone() for n, p in sel.items()} if i == a.warm - 1 else None
        for o in opts:
            o.step(); o.zero_grad(set_to_none=True)
    lr, wd = A_["lr"], A_["wd"]
    r["update"] = {n: spectrum_stats((p.detach() - before[n] * (1 - lr * wd)) / lr) for n, p in sel.items()}
    # 2. gradient locality on the next step's batch (model as left by the warm-up)
    model.zero_grad(set_to_none=True); grad_step(s0 + a.warm, clip=False)
    G = {n: p.grad.detach().float().clone() for n, p in sel.items()}
    svd = {n: torch.linalg.svd(g, full_matrices=False) for n, g in G.items()}
    coef = {n: [] for n in sel}
    full = {n: {f"{w}:{t}": [] for w in ("s", "s_perp") for t in TOPS} for n in sel}
    full2 = {n: {f"{w}:{t}": [] for w in ("s", "s_perp") for t in TOPS} for n in sel}
    x, y = batch(seed, s0 + a.warm, 0, B, T)
    for i in range(min(a.n_seq, B)):
        model.zero_grad(set_to_none=True)
        with torch.autocast(dev, dtype=AMP, enabled=dev == "cuda"):
            _, loss = model(x[i:i + 1], y[i:i + 1])
        loss.backward()                                       # g_i: one sequence's mean-loss gradient (same scale as G)
        for n, p in sel.items():
            U, S, Vh = svd[n]
            s_i = p.grad.float() - G[n]                       # sequence-specific part: g_i minus the batch mean
            coef[n].append(((U.mT @ s_i) * Vh).sum(-1))         # c_ik = u_k^T s_i v_k
            g = G[n]; s_perp = s_i - (s_i * g).sum() / (g * g).sum() * g
            k = len(S)
            for w, m_ in (("s", s_i), ("s_perp", s_perp)):
                L = U.mT @ m_; tot = (m_ * m_).sum()                   # rows: u_k^T m_
                for t in TOPS:
                    rr = max(1, int(t * k))
                    full[n][f"{w}:{t}"].append(float((L[:rr] ** 2).sum() / tot))
                    full2[n][f"{w}:{t}"].append(float(((L[:rr] @ Vh[:rr].mT) ** 2).sum() / tot))
    loc = {}
    for n in sel:
        S = svd[n][1]; C = torch.stack(coef[n])                 # (n_seq, rank)
        k = len(S); sh = S ** 2 / (S ** 2).sum(); sp = (C ** 2).mean(0); sp = sp / sp.sum()
        ratio = C.pow(2).mean(0).sqrt() / S
        loc[n] = {f"{lo}-{hi}": dict(shared=float(sh[int(lo * k):max(int(lo * k) + 1, int(hi * k))].sum()),
                                      specific=float(sp[int(lo * k):max(int(lo * k) + 1, int(hi * k))].sum()),
                                      ratio=float(ratio[int(lo * k):max(int(lo * k) + 1, int(hi * k))].median()))
                  for lo, hi in BANDS}
    r["locality"] = loc
    fe = {}
    for n in sel:
        S = svd[n][1]; k = len(S); mdim, ndim = G[n].shape; e = (S ** 2).cumsum(0) / (S ** 2).sum()
        fe[n] = {str(t): dict(G=float(e[max(1, int(t * k)) - 1]), random_left=max(1, int(t * k)) / mdim,
                              random_block=max(1, int(t * k)) ** 2 / (mdim * ndim),
                              s_left=float(np.mean(full[n][f"s:{t}"])), s_block=float(np.mean(full2[n][f"s:{t}"])),
                              s_perp_left=float(np.mean(full[n][f"s_perp:{t}"])), s_perp_block=float(np.mean(full2[n][f"s_perp:{t}"])))
                 for t in TOPS}
    r["subspace_energy"] = fe
    res[name] = r
    u = r["update"]; first = next(iter(u))
    print(f"{name}: update of {first}: eff. rank {u[first]['eff_rank']:.0f}/{u[first]['rank']}, stable rank {u[first]['stable_rank']:.1f}, "
          f"RMS {u[first]['rms']:.3g}; specific/shared ratio by band (top 1% ... bottom 25%): "
          + " ".join(f"{loc[first][f'{lo}-{hi}']['ratio']:.2g}" for lo, hi in BANDS), flush=True)
    del model, opts
    if dev == "cuda": torch.cuda.empty_cache()
json.dump(res, open(a.out, "w"), indent=1)
print("wrote", a.out)
