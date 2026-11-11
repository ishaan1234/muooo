# Does Muon make language models leak more training data?

Controlled pretraining experiments comparing the **Muon** optimizer with **AdamW** on memorization and training-data leakage in GPT-style language models (70M–1.6B parameters, FineWeb-Edu). Canary passages and random-digit secrets are inserted into training a fixed number of times (0–128). Leakage is measured three ways:
- **Membership inference:** AUC and loss gap against never-inserted controls.
- **Secret exposure:** the Secret Sharer metric.
- **Greedy verbatim extraction.**

Full results with confidence intervals: [`docs/RESULTS.md`](docs/RESULTS.md).

## Main findings
- **Muon leaks far more verbatim training text.** On the same data, Muon-trained models reproduce many more inserted passages word for word.
  - **Model sizes:** the gap holds at every size tested (70M, 103M, 162M, 405M, 840M, 1.6B), with two seeds at 70M and 162M.
  - **Matched validation loss:** the gap survives at 70M, 103M and 162M.
  - **Asymmetry:** almost every extracted passage is extracted by Muon only. At 162M with 128 insertions it is 256 passages extracted by Muon only vs 0 by AdamW only.
- **The threshold moves to fewer repetitions as models grow.** Verbatim extraction, AdamW → Muon, same 2.6B tokens, equal steps:

| Model | Seen 16× | 32× | 64× | 128× |
|---|---|---|---|---|
| 162M | 0% → 0% | 0% → 0% | 0% → 9.8% | 0.6% → 51.8% |
| 405M | 0% → 0% | 0% → 14.0% | 5.2% → 55.2% | 33.2% → 81.4% |
| 840M | 0% → 3.4% | 3.6% → 36.8% | 32.2% → 77.2% | 75.2% → 92.6% |
| 1.6B | 0% → 10.6% | 10.6% → 48.6% | 43.6% → 81.4% | 81.2% → 94.8% |

- **Membership inference on rarely seen passages (inserted 4–16×)** gives a Muon / AdamW loss-gap ratio that grows with size: 1.02 (162M), 1.26 (405M), 1.44 (840M), 1.50 (1.6B). At 1.6B it is significant even for passages seen twice.
- **Mechanism:** the effect comes from orthogonalized (spectrally flat) updates.
  - **Dose-response:** update ∝ U S^p Vᵀ, and leakage rises steeply as p → 0 (S^0.5 ≈ AdamW, S^0 = Muon).
  - **Exact vs approximate:** exact-SVD orthogonalization matches Newton-Schulz.
  - **Where it acts:** applying Muon to only the attention or only the MLP matrices gives a small part of the effect; both together give all of it.
- **Caveats:**
  - The scaling runs compare at equal steps (Muon ends at 0.03–0.07 lower loss).
  - The larger models are under-trained (all sizes use 2.6B tokens).
  - Learning rates were set per size, not tuned per optimizer.
  - Part of the matched-loss gap comes from denser canary insertion in the shorter runs.

  Details are in `docs/RESULTS.md`.

## Repository layout
| Path | Contents |
|---|---|
| `model.py`, `optim.py` | GPT (pre-LN, RoPE, untied head). Muon is RMS-matched to AdamW (Moonlight), with `--spectral_p` and `--muon_on` ablations. |
| `canaries.py` | Builds natural-passage and secret canaries from held-out text, with insertion schedules (`--freqs`). |
| `train.py` / `train_tpu.py` | GPU (CUDA/CPU) and TPU (PyTorch/XLA) trainers. Batches are deterministic, so different optimizers see byte-identical data. Resumable; `--chunk` splits compute without changing the data. |
| `eval_mem.py` | MIA scores, secret exposure, greedy extraction; per-canary outputs (`per_canary.npz`). |
| `analyze_pair.py`, `analyze_extraction.py` | Paired bootstrap comparisons between two runs. |
| `prepare_data.py` | Tokenizes FineWeb-Edu (sample-10BT) into uint16 `train/val/heldout.bin`. |
| `kaggle_driver.py` | Chains resumable Kaggle sessions (2× T4 pairs; TPU v5e-8). |
| `modal_app.py` | Modal H100 launcher (162M runs in `docs/EXPERIMENT_REPORT_124M.md`). |
| `hpg_run.sh`, `hpg_scale.sbatch`, `push_results.sh` | SLURM (B200) scripts used for the 162M–1.6B runs; results auto-upload to Kaggle. |
| `results/` | All run outputs: `train_log.json`, `mem_final.json`, `per_canary.npz`, logs. `results/hpg/` holds the 162M–1.6B runs. |
| `logs/` | Launcher and driver logs. |
| `docs/` | `RESULTS.md` (all tables), `PROPOSAL.md`, `EXPERIMENT_REPORT_124M.md` (Modal 162M runs). |
| `parareal/` | An earlier, negative investigation of parallel-in-time (Parareal) training on a noisy quadratic model (`parareal/FINDINGS.md`). |

## Reproducing a run
```bash
pip install torch numpy tiktoken scikit-learn datasets
python prepare_data.py --out data            # FineWeb-Edu -> data/{train,val,heldout}.bin
python canaries.py --heldout data/heldout.bin --n_per_group 500 --total_steps 5000 \
    --freqs 0,1,2,4,8,16,32,64,128 --out data/canaries_5000_f0-128.pt
python train.py --data data --canaries data/canaries_5000_f0-128.pt --out runs/muon_162m \
    --opt muon --lr 1.5e-3 --steps 5000 --batch 32 --accum 16 --seq 1024 \
    --n_layer 12 --n_head 12 --d_model 768 --resume --compile
python eval_mem.py --ckpt runs/muon_162m/ckpt_5000.pt --canaries data/canaries_5000_f0-128.pt \
    --out runs/muon_162m/mem_final.json --per_canary runs/muon_162m/per_canary.npz
python analyze_extraction.py "runs/adamw_162m:runs/muon_162m:AdamW:Muon"
```
