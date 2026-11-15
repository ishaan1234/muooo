# Muon Remembers

Orthogonalized updates make language models leak more of their training data. Controlled pretraining of GPT-style models (70M–1.6B parameters, FineWeb-Edu) with AdamW and Muon on byte-identical batches, measuring membership inference on the ordinary training corpus, verbatim extraction of planted passages and secret exposure.

**Paper:** [`paper/main.pdf`](paper/main.pdf) (TMLR format; ICML format in [`paper/icml/`](paper/icml/main.pdf)). **All numbers:** [`docs/RESULTS.md`](docs/RESULTS.md).

## Findings
- **Muon leaks more, and more with scale.** Membership signal on training text, Muon ÷ AdamW after identical training: 1.08 (162M), 1.21 (405M), 1.29 (840M), 1.43 (1.6B). A second seed gives 1.10, 1.22, 1.30, 1.40; a constant learning rate gives 1.19, 1.27, 1.40.
- **At equal quality, Muon still leaks more of what it saw recently.** At exactly matched held-out loss, text seen in the last 500 steps carries 1.12–1.33× the AdamW signal. All three ways of matching quality put the excess on recently seen text; over all text of the same age the ratio is 1.01–1.17 depending on design and size.
- **Muon gives text back.** At 1.6B, Muon reproduces 10.6% and 11.4% (two seeds) of passages seen 16 times; AdamW none. At 405M and matched loss, 48% of passages seen 32 times against 0% (242 passages extracted by Muon only, 0 by AdamW only).

  | Model | Seen 16× | 32× | 64× | 128× |
  |---|---|---|---|---|
  | 162M | 0% → 0% | 0% → 0% | 0% → 9.8% | 0.6% → 51.8% |
  | 405M | 0% → 0% | 0% → 14.0% | 5.2% → 55.2% | 33.2% → 81.4% |
  | 840M | 0% → 3.4% | 3.6% → 36.8% | 32.2% → 77.2% | 75.2% → 92.6% |
  | 1.6B | 0% → 10.6% | 10.6% → 48.6% | 43.6% → 81.4% | 81.2% → 94.8% |

- **Not a tuning artifact.** Every Muon model in a 405M learning-rate sweep leaks more than every AdamW model; AdamW's rate is its loss-optimal one. The gap persists with 3× longer training (ratio 1.11).
- **Spectral flatness is the cause.** Interpolating the update as U Σ^p Vᵀ at 405M: 1.07 (p = 1/2), 1.14 (p = 1/4), 1.21 (Muon), replicated across seeds. A fully orthogonalized model carries 1.11–1.12× the signal of a half-flattened one trained on the same data to the same loss.

## Repository layout
| Path | Contents |
|---|---|
| `model.py`, `optim.py` | GPT (pre-norm, rotary embeddings, untied head); Muon RMS-matched to AdamW, with the spectral-power dial `--spectral_p` and `--muon_on attn/mlp`. |
| `canaries.py` | Natural-passage and secret canaries from held-out documents; insertion schedules (`--freqs`, `--window`). |
| `prepare_data.py` | Tokenizes FineWeb-Edu sample-10BT into `train/val/heldout.bin`. |
| `train.py` | Training with deterministic batches (identical data for both optimizers), bit-exact resume, `--chunk` for memory. |
| `eval_mem.py` | Canary evaluation: membership scores, secret exposure, greedy extraction. |
| `eval_natural.py` | Membership on ordinary training text, with members recomputed from the batch order. |
| `analyze_*.py` | Paired bootstrap analyses: canaries, extraction, ordinary text, constant-LR matched-loss trajectories. |
| `tests/audit.py` | End-to-end checks of the pipeline on a tiny synthetic problem. |
| `hpg_*.sbatch`, `hpg_run.sh` | SLURM job scripts for the 162M–1.6B runs. `kaggle_driver.py`, `modal_app.py`, `train_tpu.py`: launchers for the 70M–162M runs. |
| `results/` | Per-run outputs: `train_log.json`, `mem_final.json`, `per_canary.npz`, `natural_big.npz`, `nat_<step>.npz`. `results/hpg/runs/` holds the 162M–1.6B runs. |
| `paper/` | Paper source, figures, `make_figs.py`, and `make_supplementary.py`, which builds the anonymized `supplementary.zip`. |
| `parareal/` | A separate study of parallel-in-time (Parareal) training on a noisy quadratic model; not part of the paper. |

## Reproducing
The supplementary material (`paper/supplementary.zip`) contains `experiments.tsv` with the exact arguments of every run, `run_experiment.sh` to run any of them end to end, and `reproduce_numbers.sh` to recompute the paper's numbers from the included results.

```bash
pip install torch numpy tiktoken scikit-learn datasets matplotlib
python prepare_data.py --out data
python canaries.py --heldout data/heldout.bin --n_per_group 500 --total_steps 5000 \
    --freqs 0,1,2,4,8,16,32,64,128 --out data/canaries_5000.pt
python train.py --data data --canaries data/canaries_5000.pt --out runs/muon_hf405 --opt muon --lr 1e-3 \
    --steps 5000 --batch 32 --accum 16 --seq 1024 --n_layer 24 --n_head 16 --d_model 1024 --ckpt_fracs 1.0 --resume --compile
python eval_mem.py --ckpt runs/muon_hf405/ckpt_5000.pt --canaries data/canaries_5000.pt \
    --out runs/muon_hf405/mem_final.json --per_canary runs/muon_hf405/per_canary.npz
python eval_natural.py --ckpt runs/muon_hf405/ckpt_5000.pt --data data --canaries data/canaries_5000.pt \
    --out runs/muon_hf405/natural_big.npz --n_steps 100000 --rows 8 --n_non 16000 --n_unseen 16000 --cover_steps 7200
python analyze_natural.py runs/adamw_hf405/natural_big.npz runs/muon_hf405/natural_big.npz
python tests/audit.py
```
