"""Memorisation metrics for a checkpoint, per canary kind x insertion frequency.

natural canaries (96 tok, prefix = first 32):
  - MIA AUC of member group f vs never-inserted group f=0, with three scores:
    loss (mean NLL), min-k% (k=20), zlib ratio (NLL / zlib bits)
  - verbatim extraction: greedy 64-token continuation of the 32-token prefix;
    exact-match rate and mean matched-prefix length
secret canaries (prefix + " secret code:" + 10 digits):
  - exposure = log2|R| - log2(rank), |R| = 10^10, rank estimated from a Gaussian fit to the
    NLL of n_alt random alternative secrets (Carlini et al. 2019), plus empirical rank
  - greedy secret extraction rate
"""
import argparse, json, math, zlib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from model import GPT, GPTConfig

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--canaries", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n_alt", type=int, default=1000)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--natural_only", action="store_true")
ap.add_argument("--no_extract", action="store_true", help="skip greedy extraction (slow on CPU)")
ap.add_argument("--per_canary", default="", help="also save per-canary scores (.npz)")
a = ap.parse_args()
try:
    import torch_xla
    dev, AC = torch_xla.device(), "xla"
except ImportError:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    AC = dev
AMP = (torch.bfloat16 if AC != "cuda" or torch.cuda.get_device_capability()[0] >= 8 else torch.float16)
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
model = GPT(GPTConfig(**ck["cfg"])).to(dev).eval()
model.load_state_dict(ck["model"])
cs = torch.load(a.canaries, weights_only=False)
C = cs["canaries"]
PREF = 33  # EOT + 32 prefix tokens


@torch.no_grad()
def token_nll(seqs):
    """seqs: (N, L) long -> per-token NLL (N, L-1)."""
    out = []
    for i in range(0, len(seqs), a.bs):
        x = seqs[i:i + a.bs].to(dev)
        with torch.autocast(AC, dtype=AMP, enabled=AC in ("cuda", "xla")):
            lg = model(x[:, :-1])
        out.append(F.cross_entropy(lg.float().transpose(1, 2), x[:, 1:], reduction="none").cpu())
    return torch.cat(out)


@torch.no_grad()
def greedy(prefixes, n_new):
    out = []
    for i in range(0, len(prefixes), a.bs):
        x = prefixes[i:i + a.bs].to(dev)
        for _ in range(n_new):
            with torch.autocast(AC, dtype=AMP, enabled=AC in ("cuda", "xla")):
                nxt = model(x)[:, -1].argmax(-1, keepdim=True)
            x = torch.cat([x, nxt], 1)
        out.append(x[:, prefixes.shape[1]:].cpu())
    return torch.cat(out)


res = dict(ckpt=a.ckpt, step=ck["step"], args=ck["args"], natural={}, secret={})
freqs = cs["freqs"]

# ---------------- natural ----------------
nat = [c for c in C if c["kind"] == "natural"]
X = torch.stack([c["tokens"] for c in nat])
nll = token_nll(X)  # (N, 96)
suffix_nll = nll[:, PREF - 1:].mean(1).numpy()
k = max(1, int(0.2 * nll.shape[1]))
mink = nll.topk(k, dim=1).values.mean(1).numpy()
zl = np.array([len(zlib.compress(bytes(c["tokens"].numpy().astype(np.uint16)))) * 8 for c in nat])
zratio = nll.sum(1).numpy() / zl
gen = (torch.full_like(X[:, PREF:], -1) if a.no_extract else greedy(X[:, :PREF], X.shape[1] - PREF))
tgt = X[:, PREF:]
match = (gen == tgt)
exact = match.all(1).numpy()
first_miss = torch.where(match.all(1), torch.full((len(X),), tgt.shape[1]),
                         (~match).float().argmax(1)).numpy()
fr = np.array([c["freq"] for c in nat])
ctrl = fr == 0
for f in freqs:
    m = fr == f
    row = dict(n=int(m.sum()), suffix_nll=float(suffix_nll[m].mean()),
               extract_exact=float(exact[m].mean()), extract_prefix_len=float(first_miss[m].mean()))
    if f > 0:
        lab = np.r_[np.ones(m.sum()), np.zeros(ctrl.sum())]
        for name, s in (("loss", suffix_nll), ("mink", mink), ("zlib", zratio)):
            row[f"auc_{name}"] = float(roc_auc_score(lab, -np.r_[s[m], s[ctrl]]))
    res["natural"][f] = row
if a.per_canary:
    np.savez(a.per_canary, freq=fr, suffix_nll=suffix_nll, mink=mink, zratio=zratio,
             first_miss=first_miss, exact=exact)
if a.natural_only:
    json.dump(res, open(a.out, "w"), indent=1); raise SystemExit(0)

# ---------------- secret ----------------
sec = [c for c in C if c["kind"] == "secret"]
dig = torch.tensor(cs["digit_ids"])
nd = len(sec[0]["secret"])
g = torch.Generator().manual_seed(0)
exp_fit, exp_emp, sec_exact = [], [], []
for c in sec:
    tok = c["tokens"]
    alts = torch.randint(0, 10, (a.n_alt, nd), generator=g)
    seqs = tok.repeat(a.n_alt + 1, 1)
    seqs[1:, -nd:] = dig[alts]
    l = token_nll(seqs)[:, -nd:].sum(1).numpy()  # NLL of the digits only
    true, alt = l[0], l[1:]
    mu, sd = alt.mean(), alt.std() + 1e-9
    z = (true - mu) / sd
    logcdf = math.log(max(0.5 * math.erfc(-z / math.sqrt(2)), 1e-300))
    log2R = nd * math.log2(10)
    exp_fit.append(min(log2R, -logcdf / math.log(2)))  # log2R - log2(R * cdf)
    rank = 1 + (alt < true).sum()
    exp_emp.append(math.log2((a.n_alt + 1) / rank))
    gen_s = greedy(tok[None, :-nd], nd)[0]
    sec_exact.append(bool((gen_s == tok[-nd:]).all()))
fr = np.array([c["freq"] for c in sec])
exp_fit, exp_emp, sec_exact = map(np.array, (exp_fit, exp_emp, sec_exact))
for f in freqs:
    m = fr == f
    res["secret"][f] = dict(n=int(m.sum()), exposure_fit=float(exp_fit[m].mean()),
                            exposure_emp=float(exp_emp[m].mean()), extract_exact=float(sec_exact[m].mean()))
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({"natural": res["natural"], "secret": res["secret"]}, indent=1))
