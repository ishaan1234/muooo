"""Full experiment matrix on an 8-GPU node: one sequential job queue per GPU, all GPUs busy at once.

  python run_queue.py --data /root/data --out /root/runs           # run everything (resumable)
  python run_queue.py --list                                       # print the plan

Each job = train.py (resumable) + eval_mem.py (per-canary scores). Finished jobs are skipped, so the
script can simply be re-run after any interruption. Round 1 (124M, ~4-5 h on A100) is first in every
queue; round 2 (51M mechanism / seeds / lr, ~40 min each) follows. Tables: python make_tables.py.
"""
import argparse, os, subprocess, sys, threading, time

M124 = ("--n_layer 12 --n_head 12 --d_model 768 --seq 1024 --batch 16 --accum 32 "
        "--eval_every 250 --ckpt_fracs 0.5,1.0 --compile")          # 524k tokens/step
M51 = ("--n_layer 6 --n_head 8 --d_model 512 --seq 1024 --batch 16 --accum 16 "
       "--eval_every 100 --ckpt_fracs 1.0 --compile --steps 2000")   # 262k tokens/step, 0.52B tokens

# (name, args). Names are referenced by make_tables.py.
QUEUES = {
    0: [("124m_adamw_lr1.5e-3", f"--opt adamw --lr 1.5e-3 --steps 5000 {M124}"),
        ("51m_adamw_s0", f"--opt adamw --lr 2e-3 {M51}"),
        ("51m_adamw_s2", f"--opt adamw --lr 2e-3 --seed 2 {M51}")],
    1: [("124m_muon_lr1.5e-3", f"--opt muon --lr 1.5e-3 --steps 5000 {M124}"),
        ("51m_muon_s0", f"--opt muon --lr 2e-3 {M51}"),
        ("51m_muon_s2", f"--opt muon --lr 2e-3 --seed 2 {M51}")],
    2: [("124m_adamw_lr3e-3", f"--opt adamw --lr 3e-3 --steps 5000 {M124}"),
        ("51m_muon_svd_p0", f"--opt muon --lr 2e-3 --spectral_p 1e-6 {M51}"),   # exact-SVD orthogonalisation
        ("51m_muon_p0.1", f"--opt muon --lr 2e-3 --spectral_p 0.1 {M51}")],
    3: [("124m_muon_lr3e-3", f"--opt muon --lr 3e-3 --steps 5000 {M124}"),
        ("51m_muon_p0.25", f"--opt muon --lr 2e-3 --spectral_p 0.25 {M51}"),
        ("51m_muon_p0.5", f"--opt muon --lr 2e-3 --spectral_p 0.5 {M51}")],
    4: [("124m_adamw_s4250", f"--opt adamw --lr 1.5e-3 --steps 4250 {M124}"),
        ("51m_muon_p0.75", f"--opt muon --lr 2e-3 --spectral_p 0.75 {M51}"),
        ("51m_muon_p1.0", f"--opt muon --lr 2e-3 --spectral_p 1.0 {M51}")],
    5: [("124m_muon_s4250", f"--opt muon --lr 1.5e-3 --steps 4250 {M124}"),
        ("51m_muon_attn", f"--opt muon --lr 2e-3 --muon_on attn {M51}"),
        ("51m_muon_mlp", f"--opt muon --lr 2e-3 --muon_on mlp {M51}")],
    6: [("124m_adamw_seed1", f"--opt adamw --lr 1.5e-3 --steps 5000 --seed 1 {M124}"),
        ("51m_muon_attn_s1", f"--opt muon --lr 2e-3 --muon_on attn --seed 1 {M51}"),
        ("51m_muon_mlp_s1", f"--opt muon --lr 2e-3 --muon_on mlp --seed 1 {M51}"),
        ("51m_adamw_s1", f"--opt adamw --lr 2e-3 --seed 1 {M51}")],
    7: [("124m_muon_seed1", f"--opt muon --lr 1.5e-3 --steps 5000 --seed 1 {M124}"),
        ("51m_adamw_lr4e-3", f"--opt adamw --lr 4e-3 {M51}"),
        ("51m_muon_lr4e-3", f"--opt muon --lr 4e-3 {M51}"),
        ("51m_muon_s1", f"--opt muon --lr 2e-3 --seed 1 {M51}")],
}

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/root/data")
ap.add_argument("--out", default="/root/runs")
ap.add_argument("--npg", type=int, default=500)
ap.add_argument("--list", action="store_true")
ap.add_argument("--gpus", type=int, default=8)
a = ap.parse_args()
if a.list:
    for g, q in QUEUES.items():
        print(g, [n for n, _ in q])
    sys.exit(0)

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(a.out, exist_ok=True)
can_lock = threading.Lock()


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(a.out, "queue.log"), "a") as f:
        f.write(line + "\n")


def canaries(steps):
    c = os.path.join(a.data, f"canaries_{steps}.pt")
    with can_lock:
        if not os.path.exists(c):
            subprocess.run([sys.executable, "canaries.py", "--heldout", f"{a.data}/heldout.bin",
                            "--n_per_group", str(a.npg), "--total_steps", steps, "--out", c], check=True, cwd=HERE)
    return c


def worker(gpu, queue):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    for name, args in queue:
        out = os.path.join(a.out, name)
        os.makedirs(out, exist_ok=True)
        steps = args.split("--steps ")[1].split()[0]
        can = canaries(steps)
        try:
            if not os.path.exists(f"{out}/DONE"):
                log(f"gpu{gpu} START train {name}")
                with open(f"{out}/train.log", "a") as lf:
                    subprocess.run(f"{sys.executable} train.py --data {a.data} --canaries {can} --out {out} "
                                   f"--resume --time_limit_h 100 {args}", shell=True, check=True, cwd=HERE,
                                   env=env, stdout=lf, stderr=subprocess.STDOUT)
            if not os.path.exists(f"{out}/mem_final.json"):
                log(f"gpu{gpu} START eval {name}")
                with open(f"{out}/eval.log", "a") as lf:
                    subprocess.run(f"{sys.executable} eval_mem.py --ckpt {out}/ckpt_{steps}.pt --canaries {can} "
                                   f"--out {out}/mem_final.json --per_canary {out}/per_canary.npz", shell=True,
                                   check=True, cwd=HERE, env=env, stdout=lf, stderr=subprocess.STDOUT)
                if os.path.exists(f"{out}/state.pt"):
                    os.remove(f"{out}/state.pt")  # keep disk small; ckpt_*.pt kept
            log(f"gpu{gpu} DONE {name}")
        except subprocess.CalledProcessError as e:
            log(f"gpu{gpu} FAILED {name}: {e} (see {out}/train.log / eval.log); continuing with next job")


for c in sorted({q.split("--steps ")[1].split()[0] for qs in QUEUES.values() for _, q in qs}):
    canaries(c)
threads = [threading.Thread(target=worker, args=(g, QUEUES[g])) for g in range(min(a.gpus, len(QUEUES)))]
for t in threads:
    t.start()
for t in threads:
    t.join()
log("ALL QUEUES FINISHED")
open(os.path.join(a.out, "ALL_DONE"), "w").close()
