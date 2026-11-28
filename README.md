# Muon Remembers

Orthogonalized updates increase memorization in language-model pretraining. Controlled pretraining of GPT-style models (70M–1.6B parameters, FineWeb-Edu, a fixed 2.6B-token budget at 162M–1.6B) with AdamW and Muon on byte-identical batches, measuring prompted extraction of planted passages, secret recovery, and membership on the ordinary training corpus.

**Research report (full project record, including mistakes and fixes):** [`docs/REPORT.pdf`](docs/REPORT.pdf) ([Markdown](docs/REPORT.md)). **Paper:** [`paper/main.pdf`](paper/main.pdf) (TMLR format; ICML format in [`paper/icml/`](paper/icml/main.pdf), built from the same source). **All numbers:** [`docs/RESULTS.md`](docs/RESULTS.md).

## Findings
- **Muon reproduces planted passages from a known prefix at far lower repetition counts.** After equal training, at 1.6B, the 64-token continuation of 53 and 57 of 500 passages inserted 16 times comes back exactly from a 32-token prompt (two seeds); AdamW: none. Half as many insertions under Muon often sufficed to match AdamW (Muon higher in 14 of 24 adjacent grid cells, equal in 6, lower in 4).

  | Model | Inserted 16× | 32× | 64× | 128× |
  |---|---|---|---|---|
  | 162M | 0% → 0% | 0% → 0% | 0% → 9.8% | 0.6% → 51.8% |
  | 405M | 0% → 0% | 0% → 14.0% | 5.2% → 55.2% | 33.2% → 81.4% |
  | 840M | 0% → 3.4% | 3.6% → 36.8% | 32.2% → 77.2% | 75.2% → 92.6% |
  | 1.6B | 0% → 10.6% | 10.6% → 48.6% | 43.6% → 81.4% | 81.2% → 94.8% |

- **Muon fits its training text better relative to unseen text.** Mean loss gap between trained and unseen windows, Muon ÷ AdamW after identical training: 1.08 (162M), 1.21 (405M), 1.29 (840M), 1.43 (1.6B); second seed 1.10, 1.22, 1.30, 1.40; constant learning rate 1.19, 1.28, 1.42. Membership AUROC at 1.6B: 0.613 → 0.657. A plain loss threshold stays near chance at low false-positive rates under both optimizers.
- **At equal held-out loss the excess is most consistent on recently trained text.** With AdamW interpolated to exactly Muon's loss, text from the last 500 steps carries 1.12–1.33× the AdamW gap; at older ages estimates vary by checkpoint and sometimes favour AdamW. Real checkpoint pairs at nearby loss agree (last 1,000 steps: 1.15–1.33×). With AdamW lengthened and insertion timing matched, Muon still extracts more passages inserted 32 times at every size; at 64–128 insertions the 1.6B AdamW model catches up, and with 3,600 steps each it reproduces more passages inserted 128 times than Muon (94.2% vs 88.2%) despite higher held-out loss.
- **Learning rate and length.** Every Muon model in a 405M learning-rate sweep has a larger gap than every AdamW model (1.15× at each optimizer's best tested rate); at 15,000 steps the ratio is 1.11.
- **Update flattening contributes.** Interpolating the update as U Σ^p Vᵀ at 405M: 1.07 (p = 1/2), 1.14 (p = 1/4), 1.21 (Muon), in two seeds.

## Repository layout
| Path | Contents |
|---|---|
| `model.py`, `optim.py` | GPT (pre-norm, rotary embeddings, untied head); Muon RMS-matched to AdamW, with the spectral-power dial `--spectral_p` and `--muon_on attn/mlp`. |
| `canaries.py` | Natural-passage and secret canaries from held-out documents; insertion schedules (`--freqs`, `--window`). |
| `prepare_data.py` | Tokenizes FineWeb-Edu sample-10BT into `train/val/heldout.bin`. |
| `train.py` | Training with deterministic batches (identical data for both optimizers), bit-exact resume, `--chunk` for memory. |
| `eval_mem.py` | Canary evaluation: membership scores, secret exposure, greedy extraction. |
| `eval_natural.py` | Membership on ordinary training text, with members recomputed from the batch order. |
| `analyze_*.py` | Analyses: ordinary-text membership with AUROC, low-FPR operating points, block bootstrap and repeat-aware ages (`analyze_detail.py`); constant-LR matched loss (`analyze_trajectory.py`); extraction and secrets (`analyze_extraction.py`); canary membership (`analyze_pair.py`); attention × MLP interaction (`analyze_interaction.py`). `run_analyses.sh` runs all of them into `results/detail/`. |
| `audit_data.py` | Data audit: file hashes and a search of `train.bin` for natural copies of the planted text (`hpg_audit.sbatch`). |
| `tests/audit.py` | End-to-end checks of the pipeline on a tiny synthetic problem. |
| `hpg_*.sbatch`, `hpg_run.sh` | SLURM job scripts for the 162M–1.6B runs. `kaggle_driver.py`, `modal_app.py`, `train_tpu.py`: launchers for the 70M–162M runs. |
| `results/` | Per-run outputs: `train_log.json`, `mem_final.json`, `per_canary.npz`, `natural_big.npz`, `nat_<step>.npz`. `results/hpg/runs/` holds the 162M–1.6B runs. |
| `paper/` | Paper source; `make_tables.py` and `make_figs.py` build every appendix table and figure from `results/detail/`; `icml/build_from_tmlr.py` builds the ICML version; `make_supplementary.py` builds the anonymized `supplementary.zip`. |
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
python analyze_detail.py runs/adamw_hf405 runs/muon_hf405
python tests/audit.py
```
With the full results in `results/hpg/runs/`: `bash run_analyses.sh && cd paper && python make_tables.py && python make_figs.py`.
