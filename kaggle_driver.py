"""Drive multi-session training on Kaggle (9 h session cap) from this machine.

Each training run is a chain of Kaggle script kernels that ping-pong between two kernel slugs
(<tag>-a, <tag>-b). Session i attaches the previous session's output as an input, copies it into
/kaggle/working/run, and calls train.py --resume. When train.py writes DONE, the same session runs
eval_mem.py. Data comes from a one-off data kernel (muonmem-data).

  KAGGLE_API_TOKEN=... python kaggle_driver.py data
  KAGGLE_API_TOKEN=... python kaggle_driver.py run --tag adamw_lr1.2e-3 -- --opt adamw --lr 1.2e-3 --steps 5000

The code files are embedded into the kernel script, so no code dataset is needed.
"""
import argparse, json, os, subprocess, sys, tempfile, time

USER = os.environ.get("KAGGLE_USER", "ishaangupta14")
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = ["model.py", "optim.py", "canaries.py", "train.py", "train_tpu.py", "eval_mem.py", "prepare_data.py"]
DATA_SLUG = "muonmem-data"
ACCEL = os.environ.get("KAGGLE_ACCEL", "tpu")  # tpu | gpu


def sh(cmd, check=True):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"{cmd}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def bootstrap(body):
    files = {f: open(os.path.join(HERE, f)).read() for f in CODE}
    return (f"import os, subprocess, sys\nFILES = {json.dumps(files)}\n"
            "os.makedirs('/kaggle/working/code', exist_ok=True)\n"
            "for k, v in FILES.items(): open('/kaggle/working/code/' + k, 'w').write(v)\n"
            "os.chdir('/kaggle/working/code')\n"
            "def sh(c):\n    print('+', c, flush=True); subprocess.run(c, shell=True, check=True)\n"
            "import glob\n"
            "def inp(slug, sub):\n"
            "    hits = sorted(glob.glob(f'/kaggle/input/**/{slug}/{sub}', recursive=True))\n"
            "    print('input', slug, sub, '->', hits[:1], flush=True)\n"
            "    return hits[0] if hits else None\n"
            + body)


def push(slug, script, sources, accel):
    d = tempfile.mkdtemp()
    open(os.path.join(d, "main.py"), "w").write(script)
    meta = {"id": f"{USER}/{slug}", "title": slug, "code_file": "main.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_internet": True,
            "enable_gpu": accel == "gpu", "enable_tpu": accel == "tpu",
            "dataset_sources": [], "competition_sources": [], "kernel_sources": sources}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"))
    print(sh(f"kaggle kernels push -p {d}").strip(), flush=True)


def wait(slug, poll=60):
    while True:
        s = sh(f"kaggle kernels status {USER}/{slug}", check=False)
        if any(k in s.lower() for k in ("complete", "error", "cancel")):
            return s.strip()
        time.sleep(poll)


def fetch_log(slug):
    d = tempfile.mkdtemp()
    # small files only: the log + markers (state/ckpts stay on Kaggle)
    sh(f"kaggle kernels output {USER}/{slug} -p {d} --file-pattern '.*(log|DONE|INCOMPLETE|json)$'", check=False)
    return d


def cmd_data(_):
    body = ("sh('pip -q install tiktoken datasets')\n"
            "sh('python prepare_data.py --out /kaggle/working/data --workers 4')\n"
            "for s in (5000, 2500, 3500):\n"
            "    sh(f'python canaries.py --heldout /kaggle/working/data/heldout.bin --n_per_group 500 "
            "--total_steps {s} --out /kaggle/working/data/canaries_{s}.pt')\n")
    push(DATA_SLUG, bootstrap(body), [], "none")
    print(wait(DATA_SLUG))


def cmd_run(a, train_args):
    steps = train_args[train_args.index("--steps") + 1]
    data = "{DATA}"
    for i in range(a.max_sessions):
        slug, prev = f"{a.tag}-{'ab'[i % 2]}".lower().replace(".", "p")[:50], None
        if i or a.continue_from:
            prev = a.continue_from or f"{a.tag}-{'ab'[(i - 1) % 2]}".lower().replace(".", "p")[:50]
        body = f"DATA = inp('{DATA_SLUG}', 'data')\nassert DATA, 'data kernel output not attached'\n"
        if prev:
            body += (f"P = inp('{prev}', 'run')\n"
                     "if P: sh(f'mkdir -p /kaggle/working/run && cp -r {P}/. /kaggle/working/run/')\n")
        trainer = "train_tpu.py" if ACCEL == "tpu" else "train.py"
        body += (f"sh(f'python {trainer} --data {data} --canaries {data}/canaries_{steps}.pt "
                 f"--out /kaggle/working/run --resume --time_limit_h {a.time_limit_h} {' '.join(train_args)}')\n"
                 f"if os.path.exists('/kaggle/working/run/DONE'):\n"
                 f"    sh(f'python eval_mem.py --ckpt /kaggle/working/run/ckpt_{steps}.pt "
                 f"--canaries {data}/canaries_{steps}.pt --out /kaggle/working/run/mem_final.json')\n"
                 f"    sh('rm -f /kaggle/working/run/state.pt')\n")
        srcs = [f"{USER}/{DATA_SLUG}"] + ([f"{USER}/{prev}"] if prev else [])
        print(f"[session {i}] {slug} <- {prev}", flush=True)
        push(slug, bootstrap(body), srcs, ACCEL)
        st = wait(slug)
        d = fetch_log(slug)
        print(f"[session {i}] {st}; files: {sorted(os.listdir(os.path.join(d, 'run')) if os.path.isdir(os.path.join(d, 'run')) else os.listdir(d))}", flush=True)
        if os.path.exists(os.path.join(d, "run", "mem_final.json")):
            print(open(os.path.join(d, "run", "mem_final.json")).read()[:4000])
            return
        if "error" in st.lower() and not os.path.exists(os.path.join(d, "run", "INCOMPLETE")):
            sys.exit(f"session {i} failed; see https://www.kaggle.com/code/{USER}/{slug}")
    sys.exit("max sessions reached")


def cmd_pair(a, jobs):
    """Run several jobs concurrently in one GPU session, one per GPU (Kaggle: 2x T4).
    jobs: list of (name, train-arg string). All jobs share --steps (one canary file)."""
    for i in range(a.max_sessions):
        slug = f"{a.tag}-{'ab'[i % 2]}".lower().replace(".", "p")[:50]
        prev = (a.continue_from or f"{a.tag}-{'ab'[(i - 1) % 2]}".lower().replace(".", "p")[:50]) if (i or a.continue_from) else None
        body = (f"DATA = inp('{DATA_SLUG}', 'data')\nassert DATA\nsh('pip -q install tiktoken')\n"
                "os.makedirs('/kaggle/working/run', exist_ok=True)\n")
        if prev:
            body += (f"P = inp('{prev}', 'run')\n"
                     "if P: sh(f'cp -r {P}/. /kaggle/working/run/')\n")
        body += (f"JOBS = {json.dumps(jobs)}\n"
                 "def can_for(args):\n"
                 "    s = args.split('--steps')[1].split()[0]\n"
                 "    fq = args.split('--canary_freqs')[1].split()[0] if '--canary_freqs' in args else ''\n"
                 "    c = f'/kaggle/working/run/canaries_{s}' + (f'_f{fq.replace(\",\", \"-\")}' if fq else '') + '.pt'\n"
                 f"    if not os.path.exists(c): sh(f'python canaries.py --heldout {{DATA}}/heldout.bin --n_per_group {a.npg} --total_steps {{s}} --out {{c}}' + (f' --freqs {{fq}}' if fq else ''))\n"
                 "    return c, s\n"
                 "def targs(args):\n"
                 "    t = args.split()\n"
                 "    if '--canary_freqs' in t: i = t.index('--canary_freqs'); del t[i:i + 2]\n"
                 "    return ' '.join(t)\n"
                 "procs = []\n"
                 "for g, (name, args) in enumerate(JOBS):\n"
                 "    out = f'/kaggle/working/run/{name}'\n"
                 "    if os.path.exists(out + '/DONE'): continue\n"
                 "    os.makedirs(out, exist_ok=True)\n"
                 "    CAN, _ = can_for(args)\n"
                 f"    cmd = f'CUDA_VISIBLE_DEVICES={{g}} python train.py --data {{DATA}} --canaries {{CAN}} --out {{out}} --resume --time_limit_h {a.time_limit_h} {{targs(args)}} >> {{out}}/train.log 2>&1'\n"
                 "    print('+', cmd, flush=True); procs.append(subprocess.Popen(cmd, shell=True))\n"
                 "for p in procs: p.wait()\n"
                 "procs = []\n"
                 "for g, (name, args) in enumerate(JOBS):\n"
                 "    out = f'/kaggle/working/run/{name}'\n"
                 "    if os.path.exists(out + '/DONE') and not os.path.exists(out + '/mem_final.json'):\n"
                 "        CAN, s = can_for(args)\n"
                 f"        cmd = f'CUDA_VISIBLE_DEVICES={{g}} python eval_mem.py --ckpt {{out}}/ckpt_{{s}}.pt --canaries {{CAN}} --out {{out}}/mem_final.json --per_canary {{out}}/per_canary.npz > {{out}}/eval.log 2>&1'\n"
                 "        print('+', cmd, flush=True); procs.append(subprocess.Popen(cmd, shell=True))\n"
                 "for p in procs: p.wait()\n"
                 "for name, _ in JOBS:\n"
                 "    out = f'/kaggle/working/run/{name}'\n"
                 "    sh(f'tail -n 4 {out}/train.log; ls {out}')\n"
                 "    if os.path.exists(out + '/mem_final.json'): sh(f'rm -f {out}/state.pt')\n")
        srcs = [f"{USER}/{DATA_SLUG}"] + ([f"{USER}/{prev}"] if prev else [])
        print(f"[session {i}] {slug} <- {prev}", flush=True)
        push(slug, bootstrap(body), srcs, "gpu")
        st = wait(slug)
        dd = fetch_log(slug)
        done = all(os.path.exists(os.path.join(dd, "run", n, "mem_final.json")) for n, _ in jobs)
        print(f"[session {i}] {st}; all done: {done}", flush=True)
        for n, _ in jobs:
            f = os.path.join(dd, "run", n, "mem_final.json")
            if os.path.exists(f):
                print(n, open(f).read()[:3000], flush=True)
        if done:
            return
        incomplete = any(os.path.exists(os.path.join(dd, "run", n, "INCOMPLETE")) for n, _ in jobs)
        if "error" in st.lower() and not incomplete:
            sys.exit(f"session {i} failed; see https://www.kaggle.com/code/{USER}/{slug}")
    sys.exit("max sessions reached")


def cmd_tpuseq(a, jobs):
    """Run jobs sequentially on one TPU VM session (all 8 chips per job), resumable across sessions.
    Each job gets the session time that is left; an unfinished job resumes in the next session."""
    for i in range(a.max_sessions):
        slug = f"{a.tag}-{'ab'[i % 2]}".lower().replace(".", "p")[:50]
        prev = (a.continue_from or f"{a.tag}-{'ab'[(i - 1) % 2]}".lower().replace(".", "p")[:50]) if (i or a.continue_from) else None
        body = ("import time\nT0 = time.time()\n"
                f"DATA = inp('{DATA_SLUG}', 'data')\nassert DATA\nsh('pip -q install tiktoken')\n"
                "os.makedirs('/kaggle/working/run', exist_ok=True)\n")
        if prev:
            body += (f"P = inp('{prev}', 'run')\n"
                     "if P: sh(f'cp -r {P}/. /kaggle/working/run/')\n")
        body += (f"JOBS = {json.dumps(jobs)}\n"
                 f"BUDGET_H = {a.session_h}\n"
                 "def left_h(): return BUDGET_H - (time.time() - T0) / 3600\n"
                 "def can_for(args):\n"
                 "    s = args.split('--steps')[1].split()[0]\n"
                 "    fq = args.split('--canary_freqs')[1].split()[0] if '--canary_freqs' in args else ''\n"
                 "    c = f'/kaggle/working/run/canaries_{s}' + (f'_f{fq.replace(\",\", \"-\")}' if fq else '') + '.pt'\n"
                 f"    if not os.path.exists(c): sh(f'python canaries.py --heldout {{DATA}}/heldout.bin --n_per_group {a.npg} --total_steps {{s}} --out {{c}}' + (f' --freqs {{fq}}' if fq else ''))\n"
                 "    return c, s\n"
                 "def targs(args):\n"
                 "    t = args.split()\n"
                 "    if '--canary_freqs' in t: i = t.index('--canary_freqs'); del t[i:i + 2]\n"
                 "    return ' '.join(t)\n"
                 # 8-chip smoke test of collectives / sync-free optimisers before the real runs
                 "MODE = '/kaggle/working/run/TPU_MODE'\n"
                 "if not os.path.exists(MODE):\n"
                 "    c, _ = can_for('--steps 16')\n"
                 "    smoke = f'python train_tpu.py --data {DATA} --canaries {c} --out /kaggle/working/smoke --opt muon --lr 2e-3 --steps 16 --batch 16 --accum 16 --chunk 8 --seq 256 --n_layer 2 --n_head 4 --d_model 128 --eval_every 8 --sync_every 4'\n"
                 "    mode = ''\n"
                 "    for flag in ('', '--single_process'):\n"
                 "        sh('rm -rf /kaggle/working/smoke')\n"
                 "        r = subprocess.run(smoke + ' ' + flag, shell=True)\n"
                 "        print('smoke', repr(flag), 'rc', r.returncode, flush=True)\n"
                 "        if r.returncode == 0 and os.path.exists('/kaggle/working/smoke/DONE'):\n"
                 "            mode = flag or 'multi'; break\n"
                 "    assert mode, 'TPU smoke failed in both multi-process and single-process mode'\n"
                 "    open(MODE, 'w').write(mode); sh('rm -rf /kaggle/working/smoke')\n"
                 "TPU_FLAG = '' if open(MODE).read() == 'multi' else '--single_process'\n"
                 "print('TPU mode:', open(MODE).read(), flush=True)\n"
                 "for name, args in JOBS:\n"
                 "    out = f'/kaggle/working/run/{name}'\n"
                 "    os.makedirs(out, exist_ok=True)\n"
                 "    CAN, s = can_for(args)\n"
                 "    if not os.path.exists(out + '/DONE'):\n"
                 "        if left_h() < 0.4: break\n"
                 "        sh(f'python train_tpu.py --data {DATA} --canaries {CAN} --out {out} --resume --time_limit_h {left_h() - 0.3:.2f} {TPU_FLAG} {targs(args)} 2>&1 | tee -a {out}/train.log | grep -E \"step|resumed|saved|limit|Error|error\"')\n"
                 "        if not os.path.exists(out + '/DONE'): break\n"
                 "    if not os.path.exists(out + '/mem_final.json'):\n"
                 "        if left_h() < 0.5: break\n"
                 "        sh(f'python eval_mem.py --ckpt {out}/ckpt_{s}.pt --canaries {CAN} --out {out}/mem_final.json --per_canary {out}/per_canary.npz > {out}/eval.log 2>&1')\n"
                 "        sh(f'rm -f {out}/state.pt')\n"
                 "for name, _ in JOBS:\n"
                 "    sh(f'ls /kaggle/working/run/{name}; tail -n 2 /kaggle/working/run/{name}/train.log || true')\n")
        srcs = [f"{USER}/{DATA_SLUG}"] + ([f"{USER}/{prev}"] if prev else [])
        print(f"[session {i}] {slug} <- {prev}", flush=True)
        push(slug, bootstrap(body), srcs, "tpu")
        st = wait(slug)
        dd = fetch_log(slug)
        done = all(os.path.exists(os.path.join(dd, "run", n, "mem_final.json")) for n, _ in jobs)
        print(f"[session {i}] {st}; all done: {done}", flush=True)
        if done:
            return
        if "error" in st.lower():
            sys.exit(f"session {i} errored; see https://www.kaggle.com/code/{USER}/{slug}")
    sys.exit("max sessions reached")


if __name__ == "__main__":
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[: argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data")
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--max_sessions", type=int, default=10)
    r.add_argument("--time_limit_h", type=float, default=8.3)
    r.add_argument("--continue_from", default="", help="kernel slug of a finished session to resume from")
    pr = sub.add_parser("pair")
    pr.add_argument("--tag", required=True)
    pr.add_argument("--jobs", required=True, help='JSON list of [name, "train args"]')
    pr.add_argument("--max_sessions", type=int, default=6)
    pr.add_argument("--time_limit_h", type=float, default=8.0)
    pr.add_argument("--npg", type=int, default=500)
    pr.add_argument("--continue_from", default="")
    ts = sub.add_parser("tpuseq")
    ts.add_argument("--tag", required=True)
    ts.add_argument("--jobs", required=True)
    ts.add_argument("--max_sessions", type=int, default=6)
    ts.add_argument("--session_h", type=float, default=8.6)
    ts.add_argument("--npg", type=int, default=500)
    ts.add_argument("--continue_from", default="")
    a = ap.parse_args(argv)
    if a.cmd == "tpuseq":
        cmd_tpuseq(a, json.loads(a.jobs)); sys.exit(0)
    if a.cmd == "data":
        cmd_data(a)
    elif a.cmd == "run":
        cmd_run(a, extra)
    else:
        cmd_pair(a, json.loads(a.jobs))
