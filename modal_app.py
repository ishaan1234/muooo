"""Modal launcher: 124M AdamW vs Muon memorisation runs on H100s, all jobs in parallel.

  KAGGLE_API_TOKEN=... modal run modal_app.py
Data (already tokenised) is pulled once from the Kaggle data kernel output into a Modal volume.
Each job trains, evaluates, and returns its small result files, which are written to results/modal/.
"""
import json, os, subprocess
import modal

app = modal.App("muon-memorization")
vol = modal.Volume.from_name("muonmem", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.8.0", "numpy", "tiktoken", "scikit-learn", "kaggle")
         .add_local_dir(os.path.dirname(os.path.abspath(__file__)), "/code",
                        ignore=["*.pt", "*.bin", "*.npz", "__pycache__", "results", "*.log", ".env"]))
def _load_dotenv():
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(f):
        for line in open(f):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()


def _kaggle_token():
    t = os.environ.get("KAGGLE_API_TOKEN")
    f = os.path.join(os.path.expanduser("~"), ".kaggle", "access_token")
    if not t and os.path.exists(f):
        t = open(f).read().strip()
    return t or ""


kaggle_secret = modal.Secret.from_dict({"KAGGLE_API_TOKEN": _kaggle_token()})

M124 = ("--batch 32 --accum 16 --seq 1024 --n_layer 12 --n_head 12 --d_model 768 "
        "--eval_every 250 --ckpt_fracs 0.5,1.0 --compile")
JOBS = [  # sized for a ~$30 budget: ~1.5 H100-h each incl. compile + eval
    ("adamw_lr1.5e-3", "--opt adamw --lr 1.5e-3 --steps 5000"),
    ("muon_lr1.5e-3", "--opt muon --lr 1.5e-3 --steps 5000"),
    ("muon_lr1.5e-3_s4250", "--opt muon --lr 1.5e-3 --steps 4250"),   # matched-loss Muon
    ("adamw_lr1.5e-3_s4250", "--opt adamw --lr 1.5e-3 --steps 4250"),  # density control
]


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd="/code")


@app.function(image=image, cpu=8, memory=32768, volumes={"/vol": vol}, secrets=[kaggle_secret], timeout=3 * 3600)
def prepare():
    d = "/vol/data"
    if not os.path.exists(f"{d}/train.bin"):
        os.makedirs("/vol/tmp", exist_ok=True)
        sh("kaggle kernels output ishaangupta14/muonmem-data -p /vol/tmp --file-pattern 'data/(train|val|heldout)\\.bin$'")
        os.makedirs(d, exist_ok=True)
        for f in ("train.bin", "val.bin", "heldout.bin"):
            src = next(os.path.join(r, f) for r, _, fs in os.walk("/vol/tmp") if f in fs)
            os.replace(src, f"{d}/{f}")
    for s in sorted({a.split("--steps ")[1].split()[0] for _, a in JOBS}):
        if not os.path.exists(f"{d}/canaries_{s}.pt"):
            sh(f"python canaries.py --heldout {d}/heldout.bin --n_per_group 500 --total_steps {s} --out {d}/canaries_{s}.pt")
    vol.commit()
    print({f: os.path.getsize(f"{d}/{f}") for f in os.listdir(d)})


@app.function(image=image, gpu="H100", cpu=8, memory=65536, volumes={"/vol": vol}, timeout=6 * 3600)
def run(name: str, args: str):
    """Resumable: train.py saves state every 10 min; a background thread commits the volume, so if the
    account stops (credit cap) the next `modal run` resumes from the last commit."""
    import threading, time
    vol.reload()
    stop = threading.Event()

    def committer():
        while not stop.wait(600):
            try:
                vol.commit()
            except Exception as e:
                print("commit failed:", e, flush=True)
    threading.Thread(target=committer, daemon=True).start()
    s = args.split("--steps ")[1].split()[0]
    out = f"/vol/runs124/{name}"
    can = f"/vol/data/canaries_{s}.pt"
    if not os.path.exists(f"{out}/DONE"):
        sh(f"python train.py --data /vol/data --canaries {can} --out {out} --resume --save_every_min 10 {args} {M124}")
        vol.commit()
    if not os.path.exists(f"{out}/mem_final.json"):
        sh(f"python eval_mem.py --ckpt {out}/ckpt_{s}.pt --canaries {can} --out {out}/mem_final.json "
           f"--per_canary {out}/per_canary.npz")
        vol.commit()
    stop.set()
    return name, {f: open(f"{out}/{f}", "rb").read()
                  for f in ("train_log.json", "mem_final.json", "per_canary.npz") if os.path.exists(f"{out}/{f}")}


@app.local_entrypoint()
def main():
    prepare.remote()
    dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "modal")
    for res in run.starmap(JOBS, return_exceptions=True):
        if isinstance(res, BaseException):
            print("JOB FAILED:", repr(res), flush=True)
            continue
        name, files = res
        os.makedirs(f"{dst}/{name}", exist_ok=True)
        for f, b in files.items():
            open(f"{dst}/{name}/{f}", "wb").write(b)
        log = json.loads(files["train_log.json"])["log"]
        print(f"DONE {name}: val {log[-1]['val_loss']:.3f}", flush=True)
