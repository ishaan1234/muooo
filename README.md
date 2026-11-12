# Does Muon make language models leak more training data?

Controlled pretraining experiments comparing the **Muon** optimizer with **AdamW** on memorization and training-data leakage in GPT-style language models (70M–1.6B parameters, FineWeb-Edu). Canary passages and random-digit secrets are inserted into training a fixed number of times (0–128). Leakage is measured three ways:
- **Membership inference:** AUC and loss gap against never-inserted controls.
- **Secret exposure:** the Secret Sharer metric.
- **Greedy verbatim extraction.**

**Paper draft:** [`paper/main.pdf`](paper/main.pdf) (LaTeX source in `paper/main.tex`, figures from `paper/make_figs.py`).

Full results with confidence intervals: [`docs/RESULTS.md`](docs/RESULTS.md).

## Main findings
- **At matched validation loss, Muon leaks more training data at every size from 405M to 1.6B.**
  - Membership inference on passages seen 4–16 times: Muon / AdamW loss-gap ratio 1.67 (405M; partly density, 1.17 at equal density), 1.50 (840M), 1.48 (1.6B), all CIs well above 1.
  - Verbatim extraction of passages seen 32 times: 0% → 48% (405M), 3.6% → 30% (840M), 10.6% → 36% (1.6B). At 1.6B Muon reproduces 8.8% of passages seen only 16 times; AdamW none.
- **The effect survives the controls:**
  - *Equal steps and equal insertion density:* Muon still leaks more on rarely repeated text at every size ≥ 405M (MIA 1.17–1.35×).
  - *Learning rate (405M):* across AdamW 5e-4–3e-3 and Muon 5e-4–2e-3, every Muon run memorizes more than every AdamW run. 1e-3 is AdamW's loss-optimal rate.
  - *Longer training (405M, 7.9B tokens):* the gap persists (f = 128 verbatim 9% → 43%; MIA 1.13–1.20×).
- **Mechanism (70M):** the effect comes from orthogonalized (spectrally flat) updates.
  - Dose-response: update ∝ U S^p Vᵀ; leakage rises steeply as p → 0 (S^0.5 ≈ AdamW, S^0 = Muon).
  - Exact-SVD orthogonalization matches Newton-Schulz.
  - Muon on only attention or only MLP matrices gives a small part of the effect; both together give all of it.
- **Where it does not hold:**
  - The effect grows with model size, so the smallest models show little of it: at 162M the optimizer effect is small once insertion density is controlled (MIA 1.03; the matched-loss extraction gap at this size is a density effect).
  - For heavily repeated text (64–128×) at 1.6B both optimizers saturate, and at equal steps and density AdamW extracts slightly more (94% vs 88%).
- **Insertion density matters:** packing the same repetitions into fewer steps raises AdamW's memorization 1.11–1.42× at every size. It raises Muon's 1.33× at 405M but hardly at 840M (1.04×) or 1.6B (0.98×), so the matched-loss ratios at 840M and 1.6B are essentially free of density, while part of the 405M one (1.67) is density (equal-density: 1.17).

Equal-steps scaling (same 2.6B tokens; verbatim extraction, AdamW → Muon):

| Model | Seen 16× | 32× | 64× | 128× |
|---|---|---|---|---|
| 162M | 0% → 0% | 0% → 0% | 0% → 9.8% | 0.6% → 51.8% |
| 405M | 0% → 0% | 0% → 14.0% | 5.2% → 55.2% | 33.2% → 81.4% |
| 840M | 0% → 3.4% | 3.6% → 36.8% | 32.2% → 77.2% | 75.2% → 92.6% |
| 1.6B | 0% → 10.6% | 10.6% → 48.6% | 43.6% → 81.4% | 81.2% → 94.8% |

Caveats: one seed above 162M; 840M and 1.6B use 2.6B tokens (under-trained); the learning-rate sweep is at 405M only. Details and all tables: `docs/RESULTS.md`.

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
| `hpg_run.sh`, `hpg_scale.sbatch`, `hpg_round2.sbatch`, `push_results.sh` | SLURM (B200) scripts used for the 162M–1.6B runs; results auto-upload to Kaggle. |
| `results/` | All run outputs: `train_log.json`, `mem_final.json`, `per_canary.npz`, logs. `results/hpg/` holds the 162M–1.6B runs, including round 2. |
| `logs/` | Launcher and driver logs. |
| `docs/` | `RESULTS.md` (all tables), `PROPOSAL.md`, `EXPERIMENT_REPORT_124M.md` (Modal 162M runs). |
| `paper/` | Paper draft: `main.tex`, `main.pdf`, figure script and figure PDFs. |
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
