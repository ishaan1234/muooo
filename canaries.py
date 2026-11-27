"""Build canaries from a HELD-OUT token pool (documents not in train.bin) and an insertion schedule.
Text that FineWeb-Edu repeats across documents can still occur in train.bin; audit_data.py checks for it.

Two kinds, each split into frequency groups FREQS (f = 0 is the never-inserted control group):
  natural : 96-token passages of real held-out text  -> MIA AUC, verbatim extraction
  secret  : 32-token natural prefix + " secret code:" + 10 random space-separated digits
            -> exposure (Carlini et al. Secret Sharer), greedy secret extraction
Every canary starts with EOT. In training it is pasted at a random position of a row, so text before it is in the
context (attention is not reset at EOT); at evaluation the prompt starts with that EOT.
"""
import argparse
import numpy as np
import torch
import tiktoken

FREQS = [0, 1, 2, 4, 8, 16]
EOT = 50256


def doc_starts(tokens):
    return np.flatnonzero(tokens == EOT) + 1


def build(heldout_bin, n_per_group, total_steps, seed=0, nat_len=96, sec_prefix=32, n_digits=10, freqs=None, window=0):
    freqs = list(freqs or FREQS)
    rng = np.random.default_rng(seed)
    enc = tiktoken.get_encoding("gpt2")
    toks = np.memmap(heldout_bin, dtype=np.uint16, mode="r")
    starts = doc_starts(np.asarray(toks[: min(len(toks), 200_000_000)]))
    starts = starts[starts + nat_len + 1 < len(toks)]
    rng.shuffle(starts)
    need = 2 * n_per_group * len(freqs)
    good = []
    for s in starts:  # one passage per document, no EOT inside
        seg = np.asarray(toks[s: s + nat_len])
        if (seg == EOT).any():
            continue
        good.append(seg.astype(np.int64))
        if len(good) >= need:
            break
    assert len(good) >= need, f"only {len(good)} usable held-out docs, need {need}"
    digit_ids = [enc.encode(f" {d}")[0] for d in range(10)]
    assert all(len(enc.encode(f" {d}")) == 1 for d in range(10))
    marker = enc.encode(" secret code:")
    canaries = []
    i = 0
    for kind in ("natural", "secret"):
        for f in freqs:
            for _ in range(n_per_group):
                seg = good[i]; i += 1
                if kind == "natural":
                    body = seg
                    secret = None
                else:
                    secret = rng.integers(0, 10, n_digits)
                    body = np.concatenate([seg[:sec_prefix], marker, [digit_ids[d] for d in secret]])
                tok = np.concatenate([[EOT], body]).astype(np.int64)
                canaries.append(dict(kind=kind, freq=f, tokens=torch.tensor(tok),
                                     secret=None if secret is None else torch.tensor(secret),
                                     frac=torch.tensor(np.sort(rng.random(f)))))
    # schedule as fractions of training -> same canaries & relative timing for any run length
    # window > 0: all insertions fall in the LAST `window` steps (same per-step density as a run of
    # `window` steps), so a longer run can be compared at equal insertion density.
    window = window or total_steps
    assert 0 < window <= total_steps
    for c in canaries:
        c["steps"] = ((total_steps - window) + c["frac"] * window).long().clamp_(max=total_steps - 1)
    return dict(window=window, canaries=canaries, digit_ids=digit_ids, marker=marker, sec_prefix=sec_prefix,
                total_steps=total_steps, freqs=freqs)


def schedule_by_step(cset):
    by = {}
    for ci, c in enumerate(cset["canaries"]):
        for s in c["steps"].tolist():
            by.setdefault(s, []).append(ci)
    return by


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--n_per_group", type=int, default=500)
    ap.add_argument("--total_steps", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=0, help="insert only in the last WINDOW steps (0 = whole run)")
    ap.add_argument("--freqs", default="", help="comma-separated insertion counts (default 0,1,2,4,8,16)")
    a = ap.parse_args()
    fq = [int(x) for x in a.freqs.split(",")] if a.freqs else None
    cs = build(a.heldout, a.n_per_group, a.total_steps, a.seed, freqs=fq, window=a.window)
    torch.save(cs, a.out)
    n_ins = sum(len(c["steps"]) for c in cs["canaries"])
    print(f"{len(cs['canaries'])} canaries, {n_ins} insertions -> {a.out}")
