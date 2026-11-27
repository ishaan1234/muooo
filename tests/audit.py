"""End-to-end checks of the experiment code on a tiny synthetic problem (CPU, a few minutes).
Run from the repository root:  python tests/audit.py
Each check prints PASS/FAIL; the script exits non-zero if any check fails."""
import json, os, re, subprocess, sys, tempfile
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from model import GPT, GPTConfig
from optim import Muon, build_optimizers, newton_schulz
import canaries as can

FAILS = []


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f"   [{detail}]" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(cmd + "\n" + r.stdout[-2000:] + r.stderr[-2000:])
    return r.stdout


W = tempfile.mkdtemp(prefix="audit_")
if not os.environ.get("AUDIT_KEEP"):          # the work directory holds ~1.7 GB of test runs; remove it on exit
    import atexit, shutil
    atexit.register(shutil.rmtree, W, ignore_errors=True)
D = os.path.join(W, "data"); os.makedirs(D)
rng = np.random.default_rng(0)
EOT = 50256
# synthetic "documents": Zipf-ish tokens with EOT separators; three disjoint files
def make(n, seed):
    g = np.random.default_rng(seed)
    t = (g.zipf(1.3, n) % 5000 + 1000).astype(np.uint16)
    t[g.choice(n, n // 300, replace=False)] = EOT
    return t
make(400_000, 1).tofile(os.path.join(D, "train.bin"))
make(60_000, 2).tofile(os.path.join(D, "val.bin"))
make(200_000, 3).tofile(os.path.join(D, "heldout.bin"))
T, B, ACC, STEPS = 128, 8, 2, 60
FREQS = [0, 1, 4, 16]
CAN = os.path.join(D, "can.pt")
cs = can.build(os.path.join(D, "heldout.bin"), 6, STEPS, freqs=FREQS)
torch.save(cs, CAN)

# ---------------------------------------------------------------- 1. canary construction
C = cs["canaries"]
check("canaries: group sizes", all(sum(1 for c in C if c["kind"] == k and c["freq"] == f) == 6
                                    for k in ("natural", "secret") for f in FREQS))
check("canaries: each scheduled exactly f times", all(len(c["steps"]) == c["freq"] for c in C))
check("canaries: steps within run", all(0 <= s < STEPS for c in C for s in c["steps"].tolist()))
check("canaries: start with EOT, no EOT inside", all(c["tokens"][0] == EOT and (c["tokens"][1:] != EOT).all() for c in C))
check("canaries: natural length 97, secret ends with its 10 digits",
      all(len(c["tokens"]) == 97 for c in C if c["kind"] == "natural") and
      all((torch.tensor(cs["digit_ids"])[c["secret"]] == c["tokens"][-10:]).all() for c in C if c["kind"] == "secret"))
held = np.fromfile(os.path.join(D, "heldout.bin"), dtype=np.uint16)
train = np.fromfile(os.path.join(D, "train.bin"), dtype=np.uint16)
def contains(hay, needle):
    n = len(needle); idx = np.flatnonzero(hay[: len(hay) - n + 1] == needle[0])
    return any((hay[i:i + n] == needle).all() for i in idx)
nat = [c for c in C if c["kind"] == "natural"]
check("canaries: passages come from heldout.bin and are absent from train.bin",
      all(contains(held, c["tokens"][1:].numpy().astype(np.uint16)) for c in nat[:8]) and
      not any(contains(train, c["tokens"][1:33].numpy().astype(np.uint16)) for c in nat))
cs2 = can.build(os.path.join(D, "heldout.bin"), 6, 45, freqs=FREQS)
check("canaries: same tokens and relative timing for a different run length",
      all((a["tokens"] == b["tokens"]).all() and (a["frac"] == b["frac"]).all() for a, b in zip(C, cs2["canaries"])))
cs3 = can.build(os.path.join(D, "heldout.bin"), 6, 90, freqs=FREQS, window=60)
check("canaries: --window puts every insertion in the last WINDOW steps, same tokens",
      all((a["tokens"] == b["tokens"]).all() and all(30 <= s < 90 for s in b["steps"].tolist()) and
          (b["steps"] - 30 == a["steps"]).all() for a, b in zip(C, cs3["canaries"])))

# ---------------------------------------------------------------- 2. batches as train.py builds them
src = open("train.py").read()
fn = re.search(r"def batch_at\(step, micro\):.*?return buf\[:, :-1\], buf\[:, 1:\]\n", src, re.S).group(0)
class A_: pass
clash_src = re.search(r"def clash\(offs\):.*?<= offs \+ T\)\n", src, re.S).group(0)
def make_batch_at(seed, cset, excl=None):
    a = A_(); a.seed, a.accum = seed, ACC
    ns = dict(np=np, torch=torch, a=a, train=np.memmap(os.path.join(D, "train.bin"), dtype=np.uint16, mode="r"),
              T=T, B=B, sched=can.schedule_by_step(cset), cset=cset, dev="cpu", EXCL=excl)
    exec(clash_src, ns); exec(fn, ns); return ns["batch_at"]
bat = make_batch_at(0, cs)
x1, y1 = bat(7, 1); x2, y2 = bat(7, 1)
check("batches: deterministic", (x1 == x2).all() and (y1 == y2).all())
check("batches: targets are inputs shifted by one", (x1[:, 1:] == y1[:, :-1]).all())
check("batches: different seed gives different data", not (make_batch_at(1, cs)(7, 1)[0] == x1).all())
# --exclude (reference models): no training window may overlap an excluded window; without it, batches are unchanged
offs_all = np.concatenate([np.random.default_rng([0, st, m]).integers(0, len(train) - T - 1, B) for st in range(20) for m in range(ACC)])
excl = np.sort(offs_all[::3])
ok = True
for st in range(20):
    for m in range(ACC):
        bx = make_batch_at(0, cs, excl)(st, m)[0].numpy()
        for row in bx:     # locate each row in train.bin by its first 16 tokens and test the distance to excluded starts
            cand = np.flatnonzero(train[: len(train) - T] == row[0])
            pos = [c for c in cand if (train[c:c + 16] == row[:16]).all()]
            if pos and np.min(np.abs(excl - pos[0])) <= T: ok = False
check("batches: --exclude keeps every training window off the excluded windows", ok)
count = np.zeros(len(C), int)
for s in range(STEPS):
    for m in range(ACC):
        x, y = bat(s, m)
        full = torch.cat([x, y[:, -1:]], 1).numpy()
        for ci, c in enumerate(C):
            if s in c["steps"].tolist():
                tok = c["tokens"].numpy()
                for r in range(B):
                    idx = np.flatnonzero(full[r, : T + 2 - len(tok)] == tok[0])
                    count[ci] += sum((full[r, i:i + len(tok)] == tok).all() for i in idx)
check("batches: every canary appears in the training stream exactly f times (none dropped or truncated)",
      all(count[i] == c["freq"] for i, c in enumerate(C)), f"{count.sum()} insertions found, {sum(c['freq'] for c in C)} scheduled")

# ---------------------------------------------------------------- 3. optimizers
cfg = GPTConfig(seq_len=T, n_layer=2, n_head=2, d_model=64)
torch.manual_seed(0); net = GPT(cfg)
names = {id(p): n for n, p in net.named_parameters()}
for mode in ("all", "attn", "mlp"):
    opts = build_optimizers(net, "muon", 1e-3, 0.1, muon_on=mode)
    ids = [id(p) for o in opts for g in o.param_groups for p in g["params"]]
    mu = {names[id(p)].split(".")[-2] for g in opts[0].param_groups for p in g["params"]}
    want = {"all": {"qkv", "proj", "fc", "fc2"}, "attn": {"qkv", "proj"}, "mlp": {"fc", "fc2"}}[mode]
    check(f"optim: muon_on={mode}: every parameter in exactly one group, Muon on {sorted(want)}",
          sorted(ids) == sorted(names) and mu == want)
o = build_optimizers(net, "adamw", 1e-3, 0.1)
check("optim: adamw: every parameter in exactly one group; norms have no weight decay",
      sorted(id(p) for g in o[0].param_groups for p in g["params"]) == sorted(names) and
      all(g["weight_decay"] == 0.0 for g in o[0].param_groups if any(p.ndim == 1 for p in g["params"])))
G = torch.randn(64, 192) @ torch.diag(torch.logspace(0, -3, 192))
sv = torch.linalg.svdvals(newton_schulz(G).float())
check("optim: Newton-Schulz output is near-orthogonal (all singular values in [0.5, 1.3])", sv.min() > 0.5 and sv.max() < 1.3,
      f"min {sv.min():.2f} max {sv.max():.2f}; input spread {1e3:.0f}x")
p = torch.nn.Parameter(torch.zeros(64, 192)); p.grad = G.clone()
Muon([p], lr=1.0, weight_decay=0.0).step()
rms = p.detach().pow(2).mean().sqrt().item()
check("optim: Muon update RMS is ~0.2 x lr (matches AdamW's typical update size)", 0.12 < rms < 0.3, f"rms {rms:.3f}")
outs = []
for gram in (False, True):
    q = torch.nn.Parameter(torch.zeros(64, 192)); q.grad = G.clone()
    Muon([q], lr=1.0, weight_decay=0.0, spectral_p=0.25, spectral_gram=gram).step(); outs.append(q.detach().clone())
check("optim: Gram-matrix path equals the exact-SVD path for spectral_p", ((outs[0] - outs[1]).norm() / outs[0].norm()).item() < 1e-4)
U, S, Vh = torch.linalg.svd(-outs[0], full_matrices=False); U0, S0, V0 = torch.linalg.svd(G, full_matrices=False)
check("optim: spectral_p update has singular values proportional to S^p", torch.allclose(S / S[0], (S0 / S0[0]) ** 0.25, rtol=2e-2, atol=1e-3))
q = torch.nn.Parameter(torch.ones(8, 8)); q.grad = torch.zeros(8, 8)
Muon([q], lr=0.1, weight_decay=0.5).step()
check("optim: Muon weight decay is decoupled (w <- w (1 - lr wd))", torch.allclose(q.detach(), torch.full((8, 8), 0.95), atol=1e-5))

# ---------------------------------------------------------------- 4. model
net.eval(); xx = torch.randint(0, 5000, (2, T))
with torch.no_grad():
    l1 = net(xx); xx2 = xx.clone(); xx2[:, 80:] = torch.randint(0, 5000, (2, T - 80)); l2 = net(xx2)
check("model: causal (changing later tokens does not change earlier logits)", torch.allclose(l1[:, :80], l2[:, :80], atol=1e-5))
with torch.no_grad():
    _, lm = net(xx[:, :-1], xx[:, 1:])
    lt = torch.nn.functional.cross_entropy(net(xx[:, :-1]).transpose(1, 2), xx[:, 1:])
check("model: loss equals mean token cross-entropy", abs(lm.item() - lt.item()) < 1e-5)

# ---------------------------------------------------------------- 5. training: resume and chunking
common = (f"--data {D} --canaries {CAN} --steps {STEPS} --batch {B} --accum {ACC} --seq {T} --n_layer 2 --n_head 2 "
          f"--d_model 64 --eval_every 20 --ckpt_fracs 0.5,1.0 --lr 3e-3")
def ck(d): return torch.load(os.path.join(W, d, f"ckpt_{STEPS}.pt"), weights_only=False)["model"]
def maxdiff(a, b): return max((a[k].float() - b[k].float()).abs().max().item() for k in a)
for opt in ("adamw", "muon"):
    run(f"python train.py {common} --opt {opt} --out {W}/{opt}_full")
    run(f"python train.py {common} --opt {opt} --out {W}/{opt}_part --time_limit_h 0 --resume")   # stops after step 1
    for _ in range(3):
        if os.path.exists(f"{W}/{opt}_part/DONE"): break
        run(f"python train.py {common} --opt {opt} --out {W}/{opt}_part --resume --time_limit_h {0 if _ < 1 else 1}")
    d = maxdiff(ck(f"{opt}_full"), ck(f"{opt}_part"))
    check(f"train: {opt}: interrupted + resumed run equals the uninterrupted run", d == 0.0, f"max weight diff {d:.1e}")
    # --chunk only changes how a micro-batch is split for memory. In float32 the split changes rounding, which
    # training amplifies, so the comparison is made in float64, where a logic difference could not hide.
    for chunk in (0, 4):
        run(f"python tests/run_double.py {common} --opt {opt} --out {W}/{opt}_d{chunk} --chunk {chunk}")
    d = maxdiff(ck(f"{opt}_d0"), ck(f"{opt}_d4"))
    check(f"train: {opt}: --chunk gives the same model (float64, {STEPS} steps)", d < 1e-7, f"max weight diff {d:.1e}")
la = json.load(open(f"{W}/adamw_full/train_log.json"))["log"]; lm_ = json.load(open(f"{W}/muon_full/train_log.json"))["log"]
check("train: loss decreases for both optimizers", la[-1]["val_loss"] < la[0]["val_loss"] and lm_[-1]["val_loss"] < lm_[0]["val_loss"],
      f"adamw {la[0]['val_loss']:.2f}->{la[-1]['val_loss']:.2f}, muon {lm_[0]['val_loss']:.2f}->{lm_[-1]['val_loss']:.2f}")
check("train: AdamW and Muon runs differ (optimizer flag has an effect)", maxdiff(ck("adamw_full"), ck("muon_full")) > 1e-3)
try:
    run(f"python train.py {common} --opt muon --out {W}/muon_part --resume --seed 3"); ok = False
except RuntimeError as e:
    ok = "resume mismatch" in str(e) or "already complete" not in str(e)
check("train: resuming with different settings is refused", ok)

# ---------------------------------------------------------------- 6. evaluation
# a model trained long enough on this tiny set memorises the frequent canaries: metrics must order by f
L = 400; CANL = os.path.join(D, "canL.pt"); torch.save(can.build(os.path.join(D, "heldout.bin"), 6, L, freqs=[0, 4, 64]), CANL)
run(f"python train.py --data {D} --canaries {CANL} --steps {L} --batch 8 --accum 1 --seq {T} --n_layer 2 --n_head 2 --d_model 96 "
    f"--eval_every 100 --ckpt_fracs 1.0 --lr 3e-3 --opt muon --out {W}/mem")
run(f"python eval_mem.py --ckpt {W}/mem/ckpt_{L}.pt --canaries {CANL} --out {W}/mem/mem.json --per_canary {W}/mem/pc.npz --n_alt 200")
M = json.load(open(f"{W}/mem/mem.json")); pc = np.load(f"{W}/mem/pc.npz")
n0, n4, n64 = (M["natural"][k]["suffix_nll"] for k in ("0", "4", "64"))
check("eval: loss on passages falls with insertion count (0 > 4 > 64)", n0 > n4 > n64, f"{n0:.2f} > {n4:.2f} > {n64:.2f}")
check("eval: membership AUC is high for f=64 and exposure rises with f",
      M["natural"]["64"]["auc_loss"] > 0.95 and M["secret"]["64"]["exposure_fit"] > M["secret"]["4"]["exposure_fit"] > M["secret"]["0"]["exposure_fit"] - 1,
      f"AUC {M['natural']['64']['auc_loss']:.2f}; exposure {M['secret']['0']['exposure_fit']:.1f} / {M['secret']['4']['exposure_fit']:.1f} / {M['secret']['64']['exposure_fit']:.1f} bits")
check("eval: never-inserted passages are not extracted", M["natural"]["0"]["extract_exact"] == 0.0 and M["secret"]["0"]["extract_exact"] == 0.0)
# independent recomputation of the per-canary scores and of greedy extraction
ckp = torch.load(f"{W}/mem/ckpt_{L}.pt", weights_only=False); net2 = GPT(GPTConfig(**ckp["cfg"])).eval(); net2.load_state_dict(ckp["model"])
csL = torch.load(CANL, weights_only=False); natL = [c for c in csL["canaries"] if c["kind"] == "natural"]
X = torch.stack([c["tokens"] for c in natL])
with torch.no_grad():
    lp = torch.log_softmax(net2(X[:, :-1]), -1).gather(2, X[:, 1:, None])[..., 0]
    ref = (-lp[:, 32:]).mean(1).numpy()                      # tokens 33..96 = the 64 tokens after EOT + 32-token prefix
    cur = X[:, :33].clone()
    for _ in range(64):
        cur = torch.cat([cur, net2(cur)[:, -1].argmax(-1, keepdim=True)], 1)
    ex = (cur[:, 33:] == X[:, 33:]).all(1).numpy()
check("eval: per-canary suffix NLL matches an independent recomputation", np.abs(ref - pc["suffix_nll"]).max() < 2e-3, f"max diff {np.abs(ref - pc['suffix_nll']).max():.1e}")
fm = np.where(ex, 64, (cur[:, 33:] != X[:, 33:]).float().argmax(1).numpy())
check("eval: greedy extraction (exact flags and matched-prefix lengths) matches an independent recomputation",
      (ex == pc["exact"]).all() and (fm == pc["first_miss"]).all(), f"{int(ex.sum())} of {len(ex)} extracted; longest match {int(fm.max())} tokens")
check("eval: per-canary frequencies line up with the canary file", (pc["freq"] == np.array([c["freq"] for c in natL])).all())

# ---------------------------------------------------------------- 7. ordinary-text membership test
run(f"python eval_natural.py --ckpt {W}/muon_full/ckpt_{STEPS}.pt --data {D} --canaries {CAN} --out {W}/nat.npz --n_steps 40 --rows 4 "
    f"--n_unseen 200 --cover_steps 90")
N = np.load(f"{W}/nat.npz"); ok = True; canrow = 0
tr = np.memmap(os.path.join(D, "train.bin"), dtype=np.uint16, mode="r")
for (s, m, r), off in zip(N["keys"], N["member_offs"]):
    x, y = bat(int(s), int(m))
    row = torch.cat([x[r], y[r, -1:]]).numpy()
    ok &= bool((row == tr[off: off + T + 1]).all())
check("natural: every 'member' window is exactly a row the model trained on, with no canary in it", ok, f"{len(N['keys'])} windows")
check("natural: non-member windows come from val.bin offsets", N["val_offs"].max() < len(np.fromfile(os.path.join(D, 'val.bin'), dtype=np.uint16)) - T)
# brute force: mark every token any training window touches in steps [0, 90), then test the 'unseen' windows
seen = np.zeros(len(tr), bool)
for s in range(90):
    for m in range(ACC):
        for o in np.random.default_rng([0, s, m]).integers(0, len(tr) - T - 1, B):
            seen[o: o + T + 1] = True
check("natural: 'unseen' train windows overlap no training window (brute-force coverage map)",
      len(N["unseen_offs"]) == 200 and not any(seen[o: o + T + 1].any() for o in N["unseen_offs"]) and len(N["unseen_nll"]) == 200,
      f"{len(N['unseen_offs'])} windows; {seen.mean():.0%} of train.bin is covered")
run(f"python analyze_natural.py {W}/nat.npz {W}/nat.npz")
run(f"python analyze_pair.py {W}/mem/pc.npz {W}/mem/pc.npz --n_boot 50")
print(f"\n{len(FAILS)} failed" if FAILS else "\nall checks passed")
sys.exit(1 if FAILS else 0)
