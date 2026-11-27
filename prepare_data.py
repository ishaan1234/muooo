"""Tokenise FineWeb-Edu (sample-10BT) with GPT-2 BPE into uint16 .bin files.

Document-level split, in stream order (no document is split across files; the last document of each file is cut):
  heldout.bin : first --heldout_tokens tokens (canary source pool)
  val.bin     : next --val_tokens
  train.bin   : next --train_tokens
FineWeb-Edu repeats some text across documents, so a held-out passage can still occur in train.bin
(audit_data.py finds the 64-token continuation of 3.9% of the planted passages there).
"""
import argparse, os
import numpy as np
import tiktoken
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--train_tokens", type=float, default=2.7e9)
ap.add_argument("--val_tokens", type=float, default=2e7)
ap.add_argument("--heldout_tokens", type=float, default=3e7)
ap.add_argument("--workers", type=int, default=16)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
enc = tiktoken.get_encoding("gpt2")
ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

targets = [("heldout.bin", int(a.heldout_tokens)), ("val.bin", int(a.val_tokens)), ("train.bin", int(a.train_tokens))]
it = iter(ds)
BATCH = 2048
for fn, n in targets:
    path = os.path.join(a.out, fn)
    mm = np.memmap(path, dtype=np.uint16, mode="w+", shape=(n,))
    pos = 0
    while pos < n:
        texts = [next(it)["text"] for _ in range(BATCH)]
        for ids in enc.encode_ordinary_batch(texts, num_threads=a.workers):
            ids = ids + [enc.eot_token]
            k = min(len(ids), n - pos)
            mm[pos: pos + k] = ids[:k]
            pos += k
            if pos >= n:
                break
    mm.flush()
    print(fn, pos, flush=True)

os._exit(0)  # HF streaming iterator threads can keep the process alive
