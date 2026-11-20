"""Per-window scores for stronger membership attacks, for one checkpoint.
usage: python score_windows.py --ckpt CKPT --data DATA --windows A/natural_big.npz [B/natural_big.npz ...] --out OUT.npz

Scores every window listed in the given eval_natural.py outputs (trained windows `member_offs` and untouched
windows `unseen_offs` of train.bin, validation windows `val_offs` of val.bin), each window once:
  nll     mean token loss (the plain loss attack)
  mink    mean loss of the 20% least likely tokens (Min-K%, Shi et al., 2024)
  minkpp  mean of the 20% lowest normalized token scores (log p(x_t) - mu_t) / sigma_t, where mu_t and sigma_t are
          the mean and standard deviation of log p under the model's own next-token distribution (Min-K%++)
  zlib    zlib-compressed length of the window's text in bits (for the zlib-ratio attack, Carlini et al., 2021)
Run on a target model with its own natural_big.npz to get target scores; run on a reference model that never trained
on any of these windows with all targets' files to get reference scores (calibrated attack: nll_target - nll_ref).
"""
import argparse, os, zlib
import numpy as np
import torch
import torch.nn.functional as F
from model import GPT, GPTConfig

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--windows", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--k", type=float, default=0.2)
ap.add_argument("--bs", type=int, default=16)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
AMP = torch.bfloat16 if dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
model = GPT(GPTConfig(**ck["cfg"])).to(dev).eval()
model.load_state_dict(ck["model"])
T = ck["cfg"]["seq_len"]
src = {"train": np.memmap(os.path.join(a.data, "train.bin"), dtype=np.uint16, mode="r"),
       "val": np.memmap(os.path.join(a.data, "val.bin"), dtype=np.uint16, mode="r")}
offs = {"train": set(), "val": set()}
for f in a.windows:
    z = np.load(f)
    offs["train"] |= set(z["member_offs"].tolist()) | set(z["unseen_offs"].tolist())
    offs["val"] |= set(z["val_offs"].tolist())
try:
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    text = lambda t: enc.decode(t.tolist()).encode("utf-8", "replace")
except Exception:                       # tokens as bytes if tiktoken is unavailable
    text = lambda t: t.astype(np.uint16).tobytes()


@torch.no_grad()
def score(data, o):
    out = {k: [] for k in ("nll", "mink", "minkpp", "zlib")}
    kk = max(1, int(a.k * T))
    for i in range(0, len(o), a.bs):
        toks = np.stack([data[x: x + T + 1] for x in o[i:i + a.bs]]).astype(np.int64)
        x = torch.from_numpy(toks).to(dev)
        with torch.autocast(dev, dtype=AMP, enabled=dev == "cuda"):
            lg = model(x[:, :-1])
        lp = F.log_softmax(lg.float(), -1)                           # (b, T, V)
        tok = lp.gather(-1, x[:, 1:, None]).squeeze(-1)              # log p(x_t)
        p = lp.exp()
        mu = (p * lp).sum(-1)
        sd = ((p * lp * lp).sum(-1) - mu * mu).clamp_min(1e-12).sqrt()
        zs = (tok - mu) / sd
        out["nll"].append((-tok).mean(1).cpu())
        out["mink"].append((-tok).topk(kk, dim=1).values.mean(1).cpu())
        out["minkpp"].append(zs.topk(kk, dim=1, largest=False).values.mean(1).cpu())
        out["zlib"].append(torch.tensor([8.0 * len(zlib.compress(text(t[1:]))) for t in toks]))
        del lg, lp, p
    return {k: torch.cat(v).numpy().astype(np.float32) for k, v in out.items()}


res = {}
for name in ("train", "val"):
    o = np.array(sorted(offs[name]), dtype=np.int64)
    s = score(src[name], o)
    res[f"{name}_offs"] = o
    res.update({f"{name}_{k}": v for k, v in s.items()})
    print(f"{a.ckpt}: {name} windows {len(o)}, mean NLL {s['nll'].mean():.4f}", flush=True)
np.savez(a.out, step=int(ck["step"]), **res)
