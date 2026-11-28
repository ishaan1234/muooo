"""Build the anonymized supplementary-material zip for the paper (code, run configurations, per-run results).

    python paper/make_supplementary.py            # writes paper/supplementary.zip

Everything is copied from this repository. Absolute paths and any account-specific strings are removed from the
result files, and the per-window score files are stored compactly (same fields and values the analysis scripts use).
"""
import glob, io, json, os, re, shutil, sys, tempfile, zipfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_ZIP = os.path.join(ROOT, "paper", "supplementary.zip")
B = tempfile.mkdtemp(prefix="supp_", dir=os.environ.get("SUPP_TMP"))
S = os.path.join(B, "supplementary")
CODE = ["model.py", "optim.py", "canaries.py", "prepare_data.py", "train.py", "eval_mem.py", "eval_natural.py",
        "analyze_pair.py", "analyze_extraction.py", "analyze_natural.py", "analyze_trajectory.py", "analyze_detail.py",
        "analyze_interaction.py", "audit_data.py", "analyze_contamination.py"]
FORBIDDEN = re.compile(r"ishaan|gupta|gaitor|/blue/|hipergator|kaggle|KGAT_|ufl\.edu|github\.com/|/home/|/kaggle/|modal", re.I)


def w(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(text)


def scrub_args(a, name):
    a = dict(a)
    for k in ("data",):
        if k in a: a[k] = "data"
    if "canaries" in a: a["canaries"] = "data/" + os.path.basename(a["canaries"])
    if "out" in a: a["out"] = "runs/" + name
    if "resume_dir" in a: a["resume_dir"] = ""
    return a


def copy_run(src, dst, name, natural=True):
    os.makedirs(dst, exist_ok=True)
    if os.path.exists(f"{src}/train_log.json"):
        J = json.load(open(f"{src}/train_log.json")); J["args"] = scrub_args(J["args"], name)
        json.dump(J, open(f"{dst}/train_log.json", "w"), indent=1)
    if os.path.exists(f"{src}/mem_final.json"):
        M = json.load(open(f"{src}/mem_final.json"))
        M["ckpt"] = f"runs/{name}/" + os.path.basename(M["ckpt"]); M["args"] = scrub_args(M["args"], name)
        json.dump(M, open(f"{dst}/mem_final.json", "w"), indent=1)
    if os.path.exists(f"{src}/per_canary.npz"):
        shutil.copy(f"{src}/per_canary.npz", f"{dst}/per_canary.npz")
    if not natural:
        return
    for f in sorted(glob.glob(f"{src}/natural_big.npz") + glob.glob(f"{src}/nat_*.npz")):
        z = np.load(f)
        # offsets fit in uint32 only for a training file shorter than 2^32 tokens (the longer-file runs need uint64)
        off_t = np.uint32 if max(int(z["member_offs"].max()), int(z["unseen_offs"].max() if len(z["unseen_offs"]) else 0)) < 2**32 else np.uint64
        np.savez_compressed(os.path.join(dst, os.path.basename(f)),
                            keys=z["keys"].astype(np.int32), member_offs=z["member_offs"].astype(off_t),
                            member_nll=z["member_nll"].astype(np.float32),
                            nonmember_nll=z["nonmember_nll"].astype(np.float32), val_offs=z["val_offs"].astype(np.uint32),
                            unseen_nll=z["unseen_nll"].astype(np.float32), unseen_offs=z["unseen_offs"].astype(off_t),
                            cover_steps=z["cover_steps"], steps_total=z["steps_total"], seed=z["seed"],
                            **({"n_train": z["n_train"]} if "n_train" in z.files else {}))


# ------------------------------------------------------------------ code
for f in CODE:
    shutil.copy(os.path.join(ROOT, f), os.path.join(S, f) if os.path.isdir(S) else (os.makedirs(S) or os.path.join(S, f)))
os.makedirs(os.path.join(S, "tests"))
for f in ("tests/audit.py", "tests/run_double.py"):
    shutil.copy(os.path.join(ROOT, f), os.path.join(S, f))
for f in ("make_figs.py", "make_tables.py"):
    w(os.path.join(S, "paper", f), open(os.path.join(ROOT, "paper", f)).read().replace("results/hpg/runs", "results/runs"))
w(os.path.join(S, "run_analyses.sh"), open(os.path.join(ROOT, "run_analyses.sh")).read().replace("results/hpg/runs", "results/runs"))
os.chmod(os.path.join(S, "run_analyses.sh"), 0o755)
w(os.path.join(S, "results", "data_audit.json"), open(os.path.join(ROOT, "results", "data_audit.json")).read())
for f in sorted(glob.glob(os.path.join(ROOT, "results", "detail", "*"))):
    w(os.path.join(S, "results", "detail", os.path.basename(f)), open(f).read().replace("results/hpg/runs", "results/runs"))
w(os.path.join(S, "requirements.txt"), "torch>=2.3\nnumpy\ntiktoken\ndatasets\nscikit-learn\nmatplotlib\n")

# ------------------------------------------------------------------ results and run table
rows = []
hpg = sorted(glob.glob(os.path.join(ROOT, "results", "hpg", "runs", "*")))
for d in hpg:
    name = os.path.basename(d)
    if not os.path.exists(f"{d}/mem_final.json"):
        continue
    copy_run(d, os.path.join(S, "results", "runs", name), name)
    a = json.load(open(f"{d}/train_log.json"))["args"]
    parts = [f"--opt {a['opt']}", f"--lr {a['lr']:g}", f"--n_layer {a['n_layer']}", f"--n_head {a['n_head']}",
             f"--d_model {a['d_model']}", f"--batch {a['batch']}", f"--accum {a['accum']}", f"--seq {a['seq']}"]
    if a.get("chunk"): parts.append(f"--chunk {a['chunk']}")
    if a.get("seed", 0): parts.append(f"--seed {a['seed']}")
    if a.get("spectral_p", 0): parts.append(f"--spectral_p {a['spectral_p']:g}")
    if a.get("spectral_gram"): parts.append("--spectral_gram")
    if a.get("muon_on", "all") != "all": parts.append(f"--muon_on {a['muon_on']}")
    if a.get("decay_frac", 0.2) != 0.2: parts.append(f"--decay_frac {a['decay_frac']:g}")
    window = 5000 if name.endswith("_eqd") else 0
    cks = sorted(int(re.search(r"nat_(\d+)\.npz", f).group(1)) for f in glob.glob(f"{d}/nat_*.npz"))
    rows.append((name, a["steps"], window, ",".join(map(str, cks + [a["steps"]])) if cks else str(a["steps"]), " ".join(parts)))
w(os.path.join(S, "experiments.tsv"), "name\tsteps\tcanary_window\tscored_checkpoints\ttrain_args\n" +
  "".join("\t".join(map(str, r)) + "\n" for r in rows))
small = sorted(glob.glob(os.path.join(ROOT, "results", "*", "run", "*", "mem_final.json")))
for f in small:
    d = os.path.dirname(f); name = os.path.basename(d)
    if "/hpg/" in d:
        continue
    copy_run(d, os.path.join(S, "results", "small", name), name, natural=False)

# ------------------------------------------------------------------ runner and README
w(os.path.join(S, "run_experiment.sh"), r'''#!/bin/bash
# Run one row of experiments.tsv end to end: canaries, training (resumable), evaluation.
#   bash run_experiment.sh ROW            (ROW = 1 for the first data row; e.g. a SLURM array index)
# Expects data/{train,val,heldout}.bin from prepare_data.py. Writes runs/<name>/. Re-running resumes.
# Extra training flags can be passed in TRAIN_EXTRA (default: --compile). For a quick CPU smoke test use small
# FREQS, NPG, COVER, N_NON and N_UNSEEN values.
set -euo pipefail
cd "$(dirname "$0")"
ROW=${1:?row number}
IFS=$'\t' read -r NAME STEPS WIN CKS ARGS < <(sed -n "$((ROW + 1))p" experiments.tsv)
D=data; OUT=runs/$NAME; mkdir -p "$OUT"
FREQS=${FREQS:-0,1,2,4,8,16,32,64,128}; NPG=${NPG:-500}; COVER=${COVER:-7200}
if [ "$WIN" -gt 0 ]; then CAN=$D/canaries_${STEPS}_w${WIN}.pt; else CAN=$D/canaries_${STEPS}.pt; fi
[ -f "$CAN" ] || python canaries.py --heldout $D/heldout.bin --n_per_group "$NPG" --total_steps "$STEPS" \
                   --freqs $FREQS --window "$WIN" --out "$CAN"
EXTRA_CK=""; [ "$CKS" != "$STEPS" ] && EXTRA_CK="--ckpt_steps $CKS"
if [ ! -f "$OUT/DONE" ]; then
  python train.py --data $D --canaries "$CAN" --out "$OUT" --steps "$STEPS" $ARGS --ckpt_fracs 1.0 $EXTRA_CK \
    --eval_every 250 --save_every_min 10 --resume ${TRAIN_EXTRA:---compile}
fi
[ -f "$OUT/DONE" ] || { echo "training stopped before the end; run again to resume"; exit 0; }
[ -f "$OUT/mem_final.json" ] || python eval_mem.py --ckpt "$OUT/ckpt_$STEPS.pt" --canaries "$CAN" \
                                  --out "$OUT/mem_final.json" --per_canary "$OUT/per_canary.npz"
ROWS=8; [ "$CKS" != "$STEPS" ] && ROWS=16
for s in ${CKS//,/ }; do
  o=$OUT/nat_$s.npz; [ "$s" = "$STEPS" ] && o=$OUT/natural_big.npz
  [ -f "$o" ] || python eval_natural.py --ckpt "$OUT/ckpt_$s.pt" --data $D --canaries "$CAN" --out "$o" \
                   --n_steps 100000 --rows $ROWS --n_non "${N_NON:-16000}" --n_unseen "${N_UNSEEN:-16000}" --cover_steps "$COVER"
done
echo "FINISHED $NAME"
''')
os.chmod(os.path.join(S, "run_experiment.sh"), 0o755)
w(os.path.join(S, "reproduce_numbers.sh"), r'''#!/bin/bash
# Recompute every number, table and figure of the paper from the included per-run results (CPU only, a few hours on one core).
# Writes results/detail/ (the analysis outputs quoted in the paper), paper/tables/*.tex and paper/figs/*.pdf.
set -euo pipefail
cd "$(dirname "$0")"
R=results/runs OUT=results/detail bash run_analyses.sh
cd paper && python make_tables.py && python make_figs.py
''')
os.chmod(os.path.join(S, "reproduce_numbers.sh"), 0o755)
n_big = len(glob.glob(os.path.join(S, "results", "runs", "*")))
n_small = len(glob.glob(os.path.join(S, "results", "small", "*")))
w(os.path.join(S, "README.md"), f"""# Supplementary material: Muon Remembers

Code, exact run configurations and per-run results for all experiments in the paper.

## Contents
| Path | Contents |
|---|---|
| `model.py` | GPT model (pre-norm, rotary embeddings, untied head). |
| `optim.py` | Muon (RMS-matched to AdamW) with the spectral-power dial `--spectral_p` (U Σ^p Vᵀ) and `--muon_on attn/mlp`; optimizer grouping. |
| `canaries.py` | Natural-passage and secret canaries from held-out documents; insertion schedule (`--freqs`, `--window`). |
| `prepare_data.py` | Tokenizes FineWeb-Edu sample-10BT into `data/train.bin`, `val.bin`, `heldout.bin`. |
| `train.py` | Training. Batches are a pure function of (seed, step, micro-batch), so both optimizers see identical bytes; resumes bit-exactly. |
| `eval_mem.py` | Canary evaluation: membership scores, secret exposure, greedy verbatim extraction; per-canary scores. |
| `eval_natural.py` | Membership on ordinary training text: recomputes the exact windows a checkpoint trained on (members) and scores them against held-out windows and never-touched training-file windows. |
| `analyze_*.py` | Analyses: ordinary-text membership with AUROC, low-FPR operating points, block bootstrap and repeat-aware ages (`analyze_detail.py`); constant-LR matched loss (`analyze_trajectory.py`); extraction and secrets (`analyze_extraction.py`); canary membership (`analyze_pair.py`); attention × MLP interaction (`analyze_interaction.py`). |
| `audit_data.py` | Data audit: file hashes and a search of `train.bin` for natural copies of the planted text; output in `results/data_audit.json`. `analyze_contamination.py` repeats the extraction comparisons without those passages. |
| `run_analyses.sh` | Runs every analysis behind the paper into `results/detail/`. |
| `experiments.tsv` | One row per run in the paper: name, steps, canary window, scored checkpoints and the exact training arguments ({len(rows)} runs). |
| `run_experiment.sh` | Runs one row end to end (canaries, training, all evaluations). |
| `reproduce_numbers.sh` | Recomputes every number, table and figure of the paper from the included results (CPU). |
| `results/detail/` | The analysis outputs quoted in the paper (JSON and text). |
| `results/runs/<name>/` | 162M–1.6B runs ({n_big}): `train_log.json`, `mem_final.json`, `per_canary.npz`, `natural_big.npz` (ordinary-text scores of the final checkpoint), `nat_<step>.npz` (intermediate checkpoints of constant-LR runs). |
| `results/small/<name>/` | 70M and 104M runs ({n_small}): `train_log.json`, `mem_final.json`, `per_canary.npz`. Run names containing `hf` use canary repetition counts 0–128, the others 0–16. |
| `tests/audit.py` | End-to-end checks of the pipeline on a tiny synthetic problem (`python tests/audit.py`, CPU, ~15 min). |
| `paper/make_figs.py`, `paper/make_tables.py` | Figures and appendix tables of the paper, from `results/detail/`. |

## Run names
`<optimizer>_hf<size>` is the 5,000-step run at that size (162, 405, 840, 1600 = 162M, 405M, 840M, 1.6B parameters).
Suffixes: `_seed1` second seed; `_s<N>` shortened to N steps (matched loss or equal density); `_eqd` AdamW lengthened with
all canary insertions in its last 5,000 steps; `_const` constant learning rate, scored every 500 steps; `_long` 15,000 steps;
`_lr<x>` learning-rate sweep; `_p0.5`, `_p0.25` partial orthogonalization; `_attn`, `_mlp` Muon on part of each block.

## Reproducing
```bash
pip install -r requirements.txt
python prepare_data.py --out data          # ~2.7B training tokens
bash run_experiment.sh 1                   # row 1 of experiments.tsv; one GPU (80 GB+ for 840M/1.6B)
bash reproduce_numbers.sh                  # every number, table and figure from the included results, no GPU
python tests/audit.py
```
Per-window files store member windows by (step, micro-batch, row) and their offsets in `train.bin`; all other training windows are recomputed from the seed.
""")

# ------------------------------------------------------------------ anonymity check and zip
bad = []
for root, _, files in os.walk(S):
    for fn in files:
        p = os.path.join(root, fn)
        if fn.endswith(".npz"):
            for k, v in np.load(p).items():
                if v.dtype.kind in "SUO" and FORBIDDEN.search(str(v)): bad.append((p, k))
            continue
        if FORBIDDEN.search(open(p, errors="ignore").read()): bad.append((p, FORBIDDEN.search(open(p, errors="ignore").read()).group(0)))
if bad:
    sys.exit(f"anonymity check failed: {bad[:10]}")
if os.path.exists(OUT_ZIP):
    os.remove(OUT_ZIP)
with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for root, _, files in os.walk(S):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            z.write(p, os.path.relpath(p, B))
print(f"{OUT_ZIP}: {os.path.getsize(OUT_ZIP) / 2**20:.1f} MB, {len(rows)} large runs, {n_small} small runs; built in {B}")
