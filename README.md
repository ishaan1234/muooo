# Does Muon make language models leak more training data?

Controlled pretraining experiments comparing the **Muon** optimizer with **AdamW** on memorization and training-data leakage in GPT-style language models (70M–1.6B parameters, FineWeb-Edu). Canary passages and random-digit secrets are inserted into training a fixed number of times (0–128). Leakage is measured three ways:
- **Membership inference:** AUC and loss gap against never-inserted controls.
- **Secret exposure:** the Secret Sharer metric.
- **Greedy verbatim extraction.**

**Paper:** [`paper/main.pdf`](paper/main.pdf), TMLR format (source `paper/main.tex`, bibliography `paper/references.bib`, figures from `paper/make_figs.py`). An ICML-format version is in [`paper/icml/`](paper/icml/main.pdf).

Full results with confidence intervals: [`docs/RESULTS.md`](docs/RESULTS.md).

## Main findings
- **Ordinary training text (no planted passages).** The membership signal, how much lower a model's loss is on text it trained on than on text it never saw, is larger under Muon and grows with model size. Muon / AdamW ratio at equal steps: 1.08 (162M), 1.21 (405M), 1.29 (840M), 1.43 (1.6B). A second seed gives 1.10, 1.22, 1.30, 1.40; a constant learning rate gives 1.19, 1.27, 1.40 (405M–1.6B).
- **At matched held-out loss** a smaller excess remains: 1.05–1.10 (405M), 1.06–1.14 (840M), 1.13–1.15 (1.6B), none at 162M. Three designs agree: shortening the Muon run, lengthening the AdamW run, and exact interpolation along constant-learning-rate runs. The excess is concentrated in text seen in the last 500–1,000 steps (1.1–1.4×), also without a decay phase; older text is about equal. Runs of different length are compared over text of the same age.
- **Planted passages.** Muon-trained models reproduce inserted passages word for word far more often, in every comparison and both seeds. Equal steps, same 2.6B tokens, AdamW → Muon:

| Model | Seen 16× | 32× | 64× | 128× |
|---|---|---|---|---|
| 162M | 0% → 0% | 0% → 0% | 0% → 9.8% | 0.6% → 51.8% |
| 405M | 0% → 0% | 0% → 14.0% | 5.2% → 55.2% | 33.2% → 81.4% |
| 840M | 0% → 3.4% | 3.6% → 36.8% | 32.2% → 77.2% | 75.2% → 92.6% |
| 1.6B | 0% → 10.6% | 10.6% → 48.6% | 43.6% → 81.4% | 81.2% → 94.8% |

- **Controls.** The gap survives a learning-rate sweep at 405M (every Muon run above every AdamW run; 1e-3 is AdamW's loss-optimal rate) and 3× longer training (ordinary-text ratio 1.11).
- **Mechanism.** Leakage rises as the update spectrum is flattened (update ∝ U S^p Vᵀ): on ordinary text at 405M, 1.07 / 1.06 (S^0.5), 1.14 / 1.15 (S^0.25), 1.21 / 1.22 (Muon) in two seeds. Two 405M models with the same held-out loss and identical training windows differ by 1.11 / 1.12× (fully vs half flattened). Exact-SVD orthogonalization matches Newton-Schulz (70M).
- **What is not robust.**
  - The membership ratio measured on planted passages depends on the matching design: 1.35–1.67 with Muon shortened, 1.02–1.09 with AdamW lengthened and late insertions.
  - AdamW's memorization of planted passages varies widely between seeds (405M, passages seen 128×: 33% and 66% extracted), so single-run differences between run lengths cannot be attributed to insertion density.
- **Where it does not hold.** At 162M the effect is small (1.08–1.10 at equal steps, not significant at matched loss). For heavily repeated passages at 1.6B both optimizers saturate.

Caveats: one seed for the learning-rate sweep, long run, AdamW-lengthened and constant-rate runs; the loss-threshold attack is weak in absolute terms (AUC 0.55–0.66); 840M and 1.6B models see only 2.6B tokens. Details and all tables: `docs/RESULTS.md`. The pipeline is checked end to end by `python tests/audit.py`.

## Repository layout
| Path | Contents |
|---|---|
| `model.py`, `optim.py` | GPT (pre-LN, RoPE, untied head). Muon is RMS-matched to AdamW (Moonlight), with `--spectral_p` and `--muon_on` ablations. |
| `canaries.py` | Builds natural-passage and secret canaries from held-out text, with insertion schedules (`--freqs`). |
| `train.py` / `train_tpu.py` | GPU (CUDA/CPU) and TPU (PyTorch/XLA) trainers. Batches are deterministic, so different optimizers see byte-identical data. Resumable; `--chunk` splits compute without changing the data. |
| `eval_mem.py` | MIA scores, secret exposure, greedy extraction; per-canary outputs (`per_canary.npz`). |
| `eval_natural.py`, `analyze_natural.py`, `analyze_trajectory.py` | Membership test on ordinary training text (members recomputed from the deterministic batch order). |
| `tests/audit.py` | End-to-end checks of the pipeline on a tiny synthetic problem. |
| `analyze_pair.py`, `analyze_extraction.py` | Paired bootstrap comparisons between two runs. |
| `prepare_data.py` | Tokenizes FineWeb-Edu (sample-10BT) into uint16 `train/val/heldout.bin`. |
| `kaggle_driver.py` | Chains resumable Kaggle sessions (2× T4 pairs; TPU v5e-8). |
| `modal_app.py` | Modal H100 launcher (162M runs in `docs/EXPERIMENT_REPORT_124M.md`). |
| `hpg_run.sh`, `hpg_scale.sbatch`, `hpg_round2.sbatch`, `hpg_round3.sbatch`, `hpg_round4.sbatch`, `hpg_final.sbatch`, `push_results.sh` | SLURM (B200) scripts used for the 162M–1.6B runs; results auto-upload to Kaggle. |
| `results/` | All run outputs: `train_log.json`, `mem_final.json`, `per_canary.npz`, logs. `results/hpg/` holds the 162M–1.6B runs, including round 2. |
| `logs/` | Launcher and driver logs. |
| `docs/` | `RESULTS.md` (all tables), `PROPOSAL.md`, `EXPERIMENT_REPORT_124M.md` (Modal 162M runs). |
| `paper/` | Paper (TMLR format), ICML-format version in `paper/icml/`, figure script and figure PDFs. |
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
