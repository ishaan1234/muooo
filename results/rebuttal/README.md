# Experiments prepared for review

Runs from `hpg_rebuttal.sbatch` (and `hpg_rebuttal2.sbatch`), kept apart from `results/hpg/runs/` so the submitted
paper's tables and supplementary are unchanged. `runs/` holds the new runs; `scores_self.npz` of the 24 existing
target runs sit in `results/hpg/runs/<run>/`. Analyses: `detail/` (`run_calibrated.sh` reproduces the `cal_*` files).

## Replications (405M)
- **Third seed** (`*_hf405_seed2`): held-out loss 2.980 / 2.933, mean loss gap 0.0853 → 0.1011, ρ = 1.19 [1.17, 1.20]
  (seeds 0 and 1: 1.21, 1.22). Extraction, inserted 32 / 64 / 128 times: 1.0 → 8.0%, 20.6 → 43.6%, 63.2 → 77.6%.
- **Constant learning rate, seed 1** (`*_hf405_const_seed1`): at exactly matched loss, text from the last 500 steps
  carries 1.10–1.23× the AdamW gap (seed 0: 1.12–1.26); all text of the last 2,500 steps 1.03–1.11× (seed 0:
  1.05–1.10); older text mixed, as in seed 0. `detail/traj_405_seed1_val.json`.

## Exact polar factor instead of Newton–Schulz (`muon_hf405_exact`)
Held-out loss 2.931, gap 0.1044: ρ = 1.21 against AdamW and 1.001 [0.997, 1.005] against Newton–Schulz Muon.
Extraction is somewhat higher than Newton–Schulz Muon for heavily repeated passages (64 insertions: 67.8 vs 55.2%;
128: 90.2 vs 81.4%).

## Realized update spectra (`probe_spectra.json`, step-2,500 checkpoints, median over 12 block matrices)
| Update | σ at 50% of rank / σ₁ | σ at 99% / σ₁ | effective rank / rank | update RMS (÷ lr) | ρ |
|---|---|---|---|---|---|
| AdamW | 0.063 | 0.022 | 0.32 | 0.150 | 1.00 |
| p = ½ | 0.151 | 0.085 | 0.71 | 0.200 | 1.07 |
| p = ¼ | 0.316 | 0.230 | 0.92 | 0.200 | 1.14 |
| Muon, Newton–Schulz | 0.714 | 0.519 | 0.93 | 0.174 | 1.21 |
| Muon, exact | 1.000 | 1.000 | 1.00 | 0.200 | 1.21 |

Leakage orders with flatness; Newton–Schulz Muon is not exactly flat (its singular values span about 0.5–1 of the
largest), yet exact flattening adds nothing to the gap. The partially flattened updates are larger than Newton–Schulz
Muon's and still leak less, so update size does not explain the dose–response.

## Where sequence-specific gradient signal sits (`probe_spectra2.json`, full subspace energy)
For a sequence's gradient minus the batch mean (s), the share of its energy in the top-r left singular subspace of the
batch gradient G, against the share of G's own energy there (median over 12 block matrices, step-2,500 checkpoints):

| top r of directions | G, AdamW | s, AdamW | G, Muon | s, Muon | random matrix |
|---|---|---|---|---|---|
| 1% | 0.805 | 0.042 | 0.955 | 0.043 | 0.007 |
| 10% | 0.908 | 0.290 | 0.980 | 0.226 | 0.066 |
| 25% | 0.955 | 0.430 | 0.993 | 0.402 | 0.167 |
| 50% | 0.986 | 0.639 | 0.999 | 0.639 | 0.333 |

The shared gradient sits in its top directions, while 71–77% of a sequence's own signal lies outside the top 10% of
directions, where the shared gradient is small; removing the component of s along G changes these shares by at most
0.007. This supports the premise of the paper's hypothesis (Figure 2). The first probe (`probe_spectra.json`) counted
only the components c_k = u_kᵀ s v_k, which miss most of the energy (it sits in u_j v_kᵀ with j ≠ k), and its reading
that the premise was not supported was wrong.

## Stronger membership attacks (`detail/cal_*.json`; validation non-members)
- **Reference-free attacks agree with the paper and strengthen it at low false-positive rate.** Min-K%++, equal steps:
  AUROC 0.676 → 0.706 (405M), 0.719 → 0.759 (840M), 0.751 → 0.809 (1.6B); members caught at 1% FPR among text of the
  last fifth of training 7.4 → 9.9%, 9.9 → 14.8%, 12.5 → 23.1% (1.6B seed 1: 13.2 → 22.3%). With AdamW lengthened to
  Muon's loss, 1% FPR on recent text: 6.7 → 9.9%, 8.2 → 14.8%, 12.0 → 23.1%. Min-K% agrees.
- **Reference-calibrated attack: Muon higher on average, not at 1% FPR.** With two 405M references trained on the same
  data with the scored windows held out (AdamW `ref_hf405`, held-out loss 2.978; Muon `ref_muon_hf405`, 2.933), AUROC is
  higher for Muon at every size and seed under every reference choice (each target on its own optimizer's reference:
  0.867 → 0.888 at 405M, 0.889 → 0.912 at 840M, 0.902 → 0.927 at 1.6B). The share of recent members caught at 1% FPR
  depends on the reference: own-optimizer references give Muon ahead at 162M and 405M and level at 840M and 1.6B
  (1.6B: 77.0 vs 77.2%); the Muon reference for both gives AdamW ahead at 840M and 1.6B (89.0 vs 80.8%, 86.3 vs 77.2%);
  the AdamW reference for both gives AdamW ahead from 405M up. Do not claim a Muon advantage at low FPR for this attack.
  `detail/matched_reference/`.

## Lion (`lion_hf405_m0.1`, `lion_hf405_m0.3`)
Inconclusive. At block-matrix learning rate 3e-4 the run diverged (final loss 5.57). At 1e-4 it trained but ended at
held-out loss 3.044 (AdamW 2.985) with ρ = 0.90 and almost no extraction (0.6% at 128 insertions). An under-tuned
optimizer at a worse loss does not answer whether entry-wise flattening matters; do not cite these runs.

## Corrections for the revised manuscript and supplementary
From checking the submitted code and the new results. None changes a reported number.
- Section 2 / Figure 2: the full-subspace probe now measures the premise (71–77% of a sequence's own gradient signal
  lies outside the top 10% of singular directions, which hold 91–98% of the shared gradient); the sentence "we do not
  measure where individual passages sit in the spectrum" can be replaced by this measurement.
- Section 2: the partially flattened updates are rescaled to the norm of U Vᵀ, about 15% larger than Newton–Schulz
  Muon's update (RMS 0.200 vs 0.174); the exact-polar run (RMS 0.200, ρ = 1.001 against Newton–Schulz) shows the size
  difference does not matter. "The dial varies only spectral flatness" should say this.
- Appendix A: Muon orthogonalizes the fused QKV matrix as one 3d × d matrix (some implementations treat q, k and v
  separately); state it. The update RMS is the same either way.
- Appendix A: the 16,000 validation windows are drawn with replacement (15,994 distinct).
- Appendix A: the canary set contains repeated texts, because the held-out pool has duplicate documents: canaries
  1048, 1080 and 1782 (a presentation-sharing footer; inserted 2, 2 and 4 times) and 1889 and 2472 (a stock header;
  4 and 8 times) are identical. All are among the 353 passages that occur naturally in train.bin, removing which
  changes no extraction rate by more than 1.7 points and no canary membership ratio by more than 0.016. Only the
  passages shown by the audit were compared, so other repeats are possible; a check over all canaries needs the
  canary file on HiPerGator.
- Supplementary code: docstrings of `prepare_data.py` (file order; "never appear in training") and `canaries.py`
  ("never in the training stream"; "context identical at insertion and evaluation") were wrong and are corrected in the
  repository; the submitted zip still has the old text.
