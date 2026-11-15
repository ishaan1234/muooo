"""Data audit: file hashes, and a search of train.bin for natural copies of the planted text.
usage: python audit_data.py --data DATA_DIR --canaries CANARY_FILE [--out audit.json]

* SHA-256 and token counts of train.bin, val.bin, heldout.bin and the canary file.
* Every 32-token window of every natural passage (96 tokens; 65 windows each) and the 32-token prefix of every
  secret are hashed and looked up among all 32-token windows of train.bin (rolling hash, every hit verified
  token by token). For each canary we record whether any 32-token piece occurs in the training file, and whether
  the full 64-token continuation that extraction asks for occurs there in place.
Canaries come from held-out documents (a document-level split), so hits can only be text that FineWeb-Edu itself
repeats across documents (boilerplate, quotations, licences)."""
import argparse, hashlib, json, os
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--canaries", required=True)
ap.add_argument("--out", default="data_audit.json")
ap.add_argument("--chunk", type=int, default=50_000_000)
ap.add_argument("--show", default="", help="comma-separated canary indices whose text to print")
a = ap.parse_args()
K = 32
P = np.uint64(0x9E3779B97F4A7C15)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def hashes(t):
    """hash of every K-token window of uint array t (len(t) - K + 1 values), Horner's rule mod 2^64."""
    t = t.astype(np.uint64); L = len(t) - K + 1; h = np.zeros(L, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(K):
            h = h * P + t[j: j + L]
    return h


files = {}
for fn in ("train.bin", "val.bin", "heldout.bin"):
    p = os.path.join(a.data, fn)
    files[fn] = dict(sha256=sha(p), tokens=os.path.getsize(p) // 2)
    print(fn, files[fn], flush=True)
files[os.path.basename(a.canaries)] = dict(sha256=sha(a.canaries))
cs = torch.load(a.canaries, weights_only=False)
C = cs["canaries"]
body = [c["tokens"].numpy()[1:].astype(np.uint16) for c in C]          # drop the leading end-of-text token
targets = {}                                                            # hash -> list of (canary, offset)
for i, (c, b) in enumerate(zip(C, body)):
    offs = range(len(b) - K + 1) if c["kind"] == "natural" else [0]     # secrets: the 32-token prefix only
    hb = hashes(b)
    for k in offs:
        targets.setdefault(int(hb[k]), []).append((i, k))
keys = np.array(sorted(targets), dtype=np.uint64)
train = np.memmap(os.path.join(a.data, "train.bin"), dtype=np.uint16, mode="r")
hits = {}                                                               # canary -> set of aligned start positions
for s in range(0, len(train) - K + 1, a.chunk):
    t = np.asarray(train[s: min(len(train), s + a.chunk + K - 1)])
    h = hashes(t)
    j = np.searchsorted(keys, h); j[j == len(keys)] = 0
    for p in np.flatnonzero(keys[j] == h):
        for i, k in targets[int(h[p])]:
            q = s + int(p)
            if np.array_equal(train[q: q + K], body[i][k: k + K]):
                hits.setdefault(i, set()).add(q - k)
    print(f"scanned {min(len(train), s + a.chunk):,} tokens, canaries with hits so far: {len(hits)}", flush=True)

per = []
for i, c in enumerate(C):
    starts = sorted(hits.get(i, ()))
    full_cont = full_body = False
    for st in starts:
        if st < 0 or st + len(body[i]) > len(train): continue
        seg = np.asarray(train[st: st + len(body[i])])
        if c["kind"] == "natural":
            full_cont |= bool(np.array_equal(seg[32:], body[i][32:]))
            full_body |= bool(np.array_equal(seg, body[i]))
    per.append(dict(idx=i, kind=c["kind"], freq=int(c["freq"]), any32=bool(starts), n_places=len(starts),
                    continuation_in_train=full_cont, passage_in_train=full_body))
summary = {}
for kind in ("natural", "secret"):
    for f in sorted({p["freq"] for p in per}):
        g = [p for p in per if p["kind"] == kind and p["freq"] == f]
        summary[f"{kind} f={f}"] = dict(n=len(g), any32=sum(p["any32"] for p in g),
                                        continuation_in_train=sum(p["continuation_in_train"] for p in g),
                                        passage_in_train=sum(p["passage_in_train"] for p in g))
        print(kind, f, summary[f"{kind} f={f}"])
shown = {}
if a.show:
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    for i in [int(x) for x in a.show.split(",")]:
        shown[i] = dict(freq=int(C[i]["freq"]), kind=C[i]["kind"], text=enc.decode(body[i].tolist()), **{k: per[i][k] for k in
                        ("any32", "n_places", "continuation_in_train", "passage_in_train")})
        print(i, shown[i])
json.dump(dict(files=files, summary=summary, shown=shown, canaries=per), open(a.out, "w"), indent=1)
print("wrote", a.out)
