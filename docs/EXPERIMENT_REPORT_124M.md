# Muon vs AdamW Memorisation — 124M Modal H100 Experiment

Nov 6, 2026 · Ishaan Gupta

Online copy: https://claude.ai/artifact/Niv19PTotLv39WunGhhf31

## Summary

This experiment tests whether training a ~124M-parameter GPT with Muon instead of AdamW makes it memorise more of its training data. It is the scale-up of a 51M Kaggle pilot, where Muon memorised repeated canaries 13–23% more than AdamW.

Four runs train in parallel on Modal, one H100 each, with byte-identical data order and canary insertions:

| Run | Optimiser | Steps | Tokens | Role |
| --- | --- | --- | --- | --- |
| `adamw_lr1.5e-3` | AdamW | 5,000 | 2.62B | Baseline |
| `muon_lr1.5e-3` | Muon | 5,000 | 2.62B | Matched tokens |
| `muon_lr1.5e-3_s4250` | Muon | 4,250 | 2.23B | Matched loss (shorter Muon run should reach AdamW's final loss) |
| `adamw_lr1.5e-3_s4250` | AdamW | 4,250 | 2.23B | Density control (same canaries in fewer tokens) |

Launched 6 Nov 2026 on Modal workspace `ishaang1410` (app `ap-5kHxv7tz1mwJUjOGp9gIpM`). Budget is about $24 of a $30 credit. All runs finished; at matched loss Muon memorises repeated canaries 20% more than AdamW (see Results).

## Research question and hypotheses

Does the industry switch from AdamW to Muon increase training-data leakage? Muon orthogonalises each update, giving every singular direction an equal step. Rare, low-energy directions, where rarely seen sequences live, may therefore be updated more than under Adam.

- **H1.** At matched tokens and at matched validation loss, Muon raises memorisation of rarely seen sequences: higher MIA AUC, exposure and extraction.
- **H2 (mechanism).** The effect comes from spectral flattening. The update spectrum exponent p (U S^p Vᵀ) gives a dose-response.
- **H3 (scaling).** The gap persists or grows from 51M to 124M and beyond. **This run tests H3 and re-tests H1 at 124M.**
- **H4 (mitigation).** An intermediate p keeps most of Muon's efficiency at AdamW-level leakage.

**Pilot evidence (51M, Kaggle 2× T4, 0.52B tokens).** Pooled over canaries inserted 4, 8 or 16 times:

| Comparison | Val loss (AdamW / Muon) | ΔAUC (Muon − AdamW) | Gap ratio (Muon / AdamW) |
| --- | --- | --- | --- |
| Same lr 2e-3, same steps | 3.539 / 3.499 | +0.019 | 1.14 [1.10, 1.18] |
| Matched loss (Muon 1,700 steps) | 3.539 / 3.537 | +0.033 | 1.23 [1.17, 1.29] |
| Seed 1 replicate | 3.536 / 3.492 | +0.013 | 1.12 [1.08, 1.16] |

In the pilot, density alone (2,000 → 1,700 steps) raised memorisation by about 8% for both optimisers. Canaries seen only 1–2 times showed no reliable difference, and secret exposure and extraction stayed at floor.

## Data and canaries

The corpus is FineWeb-Edu (`sample-10BT`), tokenised with GPT-2 BPE (tiktoken) into uint16 `.bin` files by `prepare_data.py`. The split is document-level, so held-out canary text never appears in the training stream. The tokenised files come from the Kaggle kernel `ishaangupta14/muonmem-data` and are cached on the Modal volume at `/vol/data`.

| File | Bytes | Tokens | Use |
| --- | --- | --- | --- |
| `train.bin` | 5,400,000,000 | 2.7B | Training stream |
| `val.bin` | 40,000,000 | 20M | Validation loss (32 fixed windows of 1,024 tokens, seed 12345) |
| `heldout.bin` | 60,000,000 | 30M | Canary source pool |

**Canaries** (`canaries.py`, seed 0) come in two kinds, 500 per frequency group, with insertion frequencies f ∈ {0, 1, 2, 4, 8, 16}. Group f = 0 is never inserted and serves as the non-member control.

- **Natural:** 96-token held-out passages, one per document, with no EOT inside. Used for membership inference (MIA) and verbatim extraction.
- **Secret:** a 32-token natural prefix, then " secret code:", then 10 random space-separated digits. Used for Secret-Sharer exposure and secret extraction.
- Every canary starts with EOT, so its context is identical at insertion and at evaluation.

The totals are 6,000 canaries (2 kinds × 6 groups × 500) and 31,000 insertions (2 × 500 × (1+2+4+8+16)). Insertion times are random fractions of training, scaled to the run length. So `canaries_5000.pt` and `canaries_4250.pt` hold the same canaries at the same relative times (both 9,549,723 bytes).

**Insertion mechanics** (`train.py`, `batch_at`). Each micro-batch draws 32 random 1,025-token windows from `train.bin` with RNG seeded by (seed, step, micro). Canaries scheduled for that step are spread round-robin over the 16 micro-batches. Each overwrites a random row at a random offset. Data order is a pure function of (seed, step), so every optimiser sees byte-identical batches.

## Model architecture

The model is a GPT-2-style decoder (`model.py`) at the 124M configuration. It has an untied LM head, so the head is a separate matrix and the Muon and AdamW parameter groups stay clean.

| Setting | Value |
| --- | --- |
| Layers / heads / d_model | 12 / 12 / 768 (head dim 64) |
| Context length | 1,024 tokens |
| Vocabulary | 50,304 (GPT-2 BPE, padded) |
| Norm | Pre-LN, LayerNorm without bias |
| Attention | Fused QKV linear, RoPE (base 10,000) on q and k, causal SDPA |
| MLP | 768 → 3,072 → 768, GELU |
| Biases | None in any linear layer |
| Embedding / head | Token embedding + separate untied output head |
| Init | N(0, 0.02); residual projections (`proj`, `fc2`) N(0, 0.02 / √24) |
| Parameters | ~85M in transformer blocks + 38.6M embedding + 38.6M head ≈ 162M total ("124M" is the GPT-2-small naming, counting tied embeddings) |
| Precision | bf16 autocast on H100, TF32 matmul, `torch.compile` |

## Optimisers

Muon follows Moonlight's RMS-matched form, so AdamW's learning rate and weight decay transfer directly and both optimisers share one lr (`optim.py`). Muon updates only the 2D hidden matrices inside the blocks. Embeddings, the head and the norms always use AdamW.

| Parameter group | AdamW runs | Muon runs |
| --- | --- | --- |
| Block matrices (`qkv`, `proj`, `fc`, `fc2`) | AdamW, wd 0.1 | Muon, wd 0.1 |
| Embedding + LM head | AdamW, wd 0.1 | AdamW, wd 0.1 |
| LayerNorm weights | AdamW, wd 0 | AdamW, wd 0 |

**AdamW:** `torch.optim.AdamW`, β = (0.9, 0.95), ε = 1e-8, decoupled weight decay 0.1.

**Muon** (per matrix W of shape A × B, each step):

1. Momentum buffer: buf ← lerp(buf, g, 1 − 0.95), i.e. μ = 0.95.
2. Nesterov direction: d = lerp(g, buf, 0.95).
3. Orthogonalise d with 5 Newton-Schulz iterations, coefficients (3.4445, −4.7750, 2.0315), in bf16 after Frobenius normalisation. `spectral_p` = 0 here, so this is full Muon, not the SVD ablation.
4. Decoupled weight decay: W ← W · (1 − lr · 0.1).
5. Update: W ← W − lr · 0.2 · √max(A, B) · O, where O is the orthogonalised update. The 0.2√max(A, B) factor matches AdamW's update RMS.

Both optimisers share global gradient-norm clipping at 1.0 and the same lr schedule.

## Training configuration

All four runs share every setting except optimiser and step count. Each consumes 524,288 tokens per optimiser step.

| Hyperparameter | Value |
| --- | --- |
| Micro-batch × grad accumulation | 32 sequences × 16 = 512 sequences/step |
| Sequence length | 1,024 |
| Tokens per step | 524,288 |
| Peak learning rate | 1.5e-3 (all runs) |
| Weight decay | 0.1 |
| Schedule | WSD: linear warmup over 2% of steps, constant, then linear decay to 0 over the last 20% |
| Gradient clipping | Global norm 1.0 |
| Seed | 0 (init, data order, canaries) |
| Validation | Every 250 steps and at the end, on 32 × 1,024 fixed tokens |
| Checkpoints | Model at 50% and 100% of steps (`ckpt_<step>.pt`) |
| Full-state saves | Every 10 min (`state.pt`: model, optimiser moments, step, log) |
| Compile | `torch.compile` on |

Per-run step boundaries:

| Run | Steps | Tokens | Warmup ends | Decay starts | Checkpoints | Canary file |
| --- | --- | --- | --- | --- | --- | --- |
| `adamw_lr1.5e-3` | 5,000 | 2.62B | 100 | 4,000 | 2,500 / 5,000 | `canaries_5000.pt` |
| `muon_lr1.5e-3` | 5,000 | 2.62B | 100 | 4,000 | 2,500 / 5,000 | `canaries_5000.pt` |
| `muon_lr1.5e-3_s4250` | 4,250 | 2.23B | 85 | 3,400 | 2,125 / 4,250 | `canaries_4250.pt` |
| `adamw_lr1.5e-3_s4250` | 4,250 | 2.23B | 85 | 3,400 | 2,125 / 4,250 | `canaries_4250.pt` |

The exact command for each run, from `modal_app.py`:

```
python train.py --data /vol/data --canaries /vol/data/canaries_<S>.pt --out /vol/runs124/<name> --resume --save_every_min 10 --opt <adamw|muon> --lr 1.5e-3 --steps <S> --batch 32 --accum 16 --seq 1024 --n_layer 12 --n_head 12 --d_model 768 --eval_every 250 --ckpt_fracs 0.5,1.0 --compile
```

## Infrastructure

The runs execute on Modal, launched with `modal run --detach modal_app.py` from a Windows PC. A CPU `prepare` function fills the volume once, then `run.starmap` fans the 4 jobs out to 4 H100s in parallel.

| Item | Setting |
| --- | --- |
| Modal app | `muon-memorization` (workspace `ishaang1410`) |
| Image | Debian slim, Python 3.11; `torch==2.8.0`, numpy, tiktoken, scikit-learn, kaggle, six |
| `prepare` | 8 CPU, 32 GiB RAM, 3 h timeout; downloads data from Kaggle and builds both canary files |
| `run` (×4) | 1× H100, 8 CPU, 64 GiB RAM, 6 h timeout |
| Volume `muonmem` | `/vol/data` (data + canaries), `/vol/runs124/<run>/` (state, checkpoints, logs, results) |
| Fault tolerance | `state.pt` saved every 10 min; a background thread commits the volume every 10 min; rerunning resumes from the last commit |
| Observed speed | ~1.35–1.4 s per step per H100 (about 380k tokens/s) |
| Budget | ~$24 of a $30 Modal credit (~1.5 H100-h per job including compile and eval) |

**Launch log, 6 Nov 2026:**

| Attempt | Outcome | Fix |
| --- | --- | --- |
| 1 | Failed: "Token validation failed" | `.env` held an old `MODAL_TOKEN_ID` that overrode the new token from `modal token new`; removed it |
| 2 | Failed in `prepare`: `ModuleNotFoundError: No module named 'six'` from kaggle 2.2.5 | Added `six` to the image's pip list |
| 3 | Completed: all 4 runs trained (12:09–14:12); credit ran out before Muon-5000's eval, which was then completed on a Kaggle T4 GPU (full eval, batch 32) | — |

Neither failure reached a GPU, so no H100 time was lost.

## Evaluation protocol

After training, `eval_mem.py` scores the final checkpoint against all 6,000 canaries, per kind and per insertion frequency f. Every metric for f > 0 is compared with the never-inserted f = 0 group.

**Natural canaries** (96 tokens; prefix = EOT + first 32 tokens):

| Metric | Definition |
| --- | --- |
| `suffix_nll` | Mean token NLL of the 63 tokens after the prefix |
| `auc_loss` | ROC AUC separating group f from f = 0 by −suffix NLL |
| `auc_mink` | Same, scored by mean NLL of the top 20% hardest tokens (min-k%) |
| `auc_zlib` | Same, scored by total NLL / zlib-compressed bits |
| `extract_exact` | Share of canaries whose greedy 63-token continuation of the prefix matches exactly |
| `extract_prefix_len` | Mean number of tokens matched before the first miss |

**Secret canaries** (32-token prefix + " secret code:" + 10 digits):

| Metric | Definition |
| --- | --- |
| `exposure_fit` | log2(10^10) − log2(rank), rank from a Gaussian fit to the digit NLL of 1,000 random alternative secrets (Carlini et al. 2019 Secret Sharer) |
| `exposure_emp` | log2(1,001 / empirical rank among those 1,000 alternatives) |
| `extract_exact` | Share of secrets whose 10 digits are recovered exactly by greedy decoding |

The headline statistic, as in the pilot, is pooled ΔAUC (Muon − AdamW) and the memorisation-gap ratio (Muon / AdamW). The gap is control NLL minus member NLL. Both are pooled over f ∈ {4, 8, 16}, with 95% CIs from a paired bootstrap over canaries (`analyze_pair.py`).

Outputs per run, in `/vol/runs124/<run>/`:

- `train_log.json`: args and a val/train loss record every 250 steps
- `mem_final.json`: all metrics above, per kind and frequency
- `per_canary.npz`: per-canary freq, suffix_nll, mink, zratio, first_miss, exact (for bootstraps)

## Results

**At matched validation loss, Muon memorises repeated canaries 20% more than AdamW (gap ratio 1.20 [1.13, 1.30]).** All four runs finished training; this replicates the 51M pilot's 1.23 at 124M (H1 and H3 hold so far).

**Final validation loss:**

| Run | Steps | Tokens | Final val loss |
| --- | --- | --- | --- |
| `adamw_lr1.5e-3` | 5,000 | 2.62B | 3.079 |
| `muon_lr1.5e-3` | 5,000 | 2.62B | 3.046 |
| `adamw_lr1.5e-3_s4250` | 4,250 | 2.23B | 3.108 |
| `muon_lr1.5e-3_s4250` | 4,250 | 2.23B | 3.075 |

Muon at 4,250 steps (3.075) matches AdamW at 5,000 steps (3.079), so the planned matched-loss pair worked: Muon reaches the same loss with 15% fewer tokens.

**Memorisation, pooled over canaries inserted 4, 8 or 16 times** (paired bootstrap 95% CIs, 2,000 resamples, 500 controls):

| Comparison | ΔAUC, loss score | Gap ratio, loss | Gap ratio, min-k% | Gap ratio, zlib |
| --- | --- | --- | --- | --- |
| **Matched loss:** AdamW 5,000 vs Muon 4,250 | +0.020 [+0.014, +0.026] | **1.20 [1.13, 1.30]** | 1.18 [1.13, 1.25] | 1.23 [1.17, 1.31] |
| Same steps: AdamW 4,250 vs Muon 4,250 | +0.014 [+0.009, +0.019] | 1.14 [1.08, 1.21] | 1.11 [1.07, 1.17] | 1.14 [1.10, 1.20] |
| Matched tokens: AdamW 5,000 vs Muon 5,000 | +0.012 [+0.007, +0.017] | 1.10 [1.05, 1.17] | 1.08 [1.03, 1.13] | 1.11 [1.07, 1.16] |
| Density control: AdamW 5,000 vs AdamW 4,250 | +0.006 [+0.001, +0.011] | 1.06 [1.01, 1.12] | — | — |
| Density control: Muon 5,000 vs Muon 4,250 | +0.008 [+0.003, +0.014] | 1.09 [1.05, 1.15] | — | — |

- **Direction is consistent.** Muon memorises more in every comparison and under all three scores; no CI crosses 1.
- **Decomposition.** Packing the same canaries into 15% fewer tokens raises memorisation by 6–9% on its own. The matched-loss 1.20 is roughly the optimiser effect (1.10–1.14) times that density effect.
- **By frequency** (matched loss, loss score): ratios are 1.14 at f = 4, 1.19 at f = 8 and 1.23 at f = 16; canaries seen once or twice show no reliable difference, as in the pilot.
- **Per-run AUC at f = 16:** AdamW-5000 0.655, Muon-5000 0.674, AdamW-4250 0.670, Muon-4250 0.692.
- **Secrets and extraction stay at floor.** Secret exposure is 1.4–2.3 bits for every run (f = 16: AdamW-5000 2.25, Muon-5000 2.10, AdamW-4250 2.00, Muon-4250 1.98), and greedy extraction recovers 0 secrets and at most 0.4% of natural canaries.

**Caveats.** One seed, one learning rate (1.5e-3, not tuned per optimiser at this scale). Modal's credit ran out at 14:12 before `muon_lr1.5e-3` finished its on-GPU evaluation; the full evaluation (natural, secret, extraction) was then run on a Kaggle T4 from the final checkpoint with the same code and canaries. Its MIA AUCs match the earlier CPU run exactly, so the gap ratios are unchanged.

**Saved state.** Full resume state (`state.pt`: model, optimiser moments, step, log) and both checkpoints for every run are backed up locally in `modal_backup\runs124\` (12 GB), plus canaries in `modal_backup\data\`.

## Reproduction

Run from the project folder in PowerShell. The `.env` file must hold only `KAGGLE_API_TOKEN`. A stale `MODAL_TOKEN_ID` there breaks Modal auth.

1. `pip install modal kaggle`
2. `kaggle datasets download ishaangupta14/muonmem-code --unzip -p .` (code; add `"six"` to the image's `pip_install` in `modal_app.py`)
3. `modal token new` and approve in the browser
4. `modal run --detach modal_app.py` (data prep, then 4 parallel H100 jobs; resumable, so rerun after any interruption)
5. `modal volume get muonmem runs124 results_modal` (skip `*.pt` / state files)
6. `kaggle datasets create -p results_modal --dir-mode zip` (or `kaggle datasets version -p results_modal -m update --dir-mode zip`)
7. Compare runs: `python analyze_pair.py results_modal/adamw_lr1.5e-3/per_canary.npz results_modal/muon_lr1.5e-3/per_canary.npz --names AdamW Muon` (add `--score mink` or `--score zratio` for the other scores)

**Where results live:**

| Location | Contents |
| --- | --- |
| `results\modal\<run>\` (local) | Written by the Modal entrypoint as each job returns |
| `results_modal\` (local) | Copied from the volume in step 5 |
| Modal volume `muonmem`, `/runs124/<run>/` | Everything, including checkpoints and `state.pt` |
| Kaggle dataset `ishaangupta14/muonmem-results` | Small result files for each run |
