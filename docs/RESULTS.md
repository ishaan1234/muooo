# Pilot results: Muon vs AdamW memorization (Kaggle 2× T4)

## Setup
- GPT, 6 layers, d=512: 70.4M parameters in total (18.9M in transformer blocks, 51.5M in the token embedding plus the untied output head). FineWeb-Edu, 2,000 steps × 262k tokens = 0.52B tokens. WSD schedule with the last 20% decaying.
- 3,000 natural held-out passages of 96 tokens, inserted 0/1/2/4/8/16 times (500 per group; f=0 are controls). Data order and insertions are identical across runs.
- Metric: membership AUC (members vs controls) and the memorization gap (NLL of controls minus NLL of members), scored with suffix NLL, min-k% and zlib ratio. 95% CIs come from a paired bootstrap over canaries.

## Results
The pooled column covers canaries inserted 4, 8 or 16 times. ΔAUC is Muon − AdamW, and the gap ratio is Muon / AdamW.

| Comparison | Val loss (AdamW / Muon) | Pooled ΔAUC | Gap ratio |
|---|---|---|---|
| Same lr 2e-3, same steps | 3.539 / 3.499 | +0.019 [+0.014, +0.025] | 1.14 [1.10, 1.18] |
| Same lr 4e-3, same steps | 3.605 / 3.481 | +0.029 [+0.023, +0.035] | 1.22 [1.16, 1.29] |
| Best vs best (AdamW 2e-3, Muon 4e-3) | 3.539 / 3.481 | +0.018 [+0.013, +0.023] | 1.13 [1.09, 1.18] |
| **Matched loss** (Muon run for 1,700 steps) | 3.539 / 3.537 | **+0.033 [+0.027, +0.039]** | **1.23 [1.17, 1.29]** |
| Muon 1,500 steps (higher loss than AdamW) | 3.539 / 3.557 | +0.045 [+0.039, +0.052] | 1.31 [1.25, 1.39] |

- The direction holds for every comparison and all three scoring methods. At matched loss, min-k% gives a ratio of 1.17 [1.13, 1.21] and zlib gives 1.22 [1.18, 1.27].
- Canaries inserted only 1–2 times show no reliable difference at this scale.
- Learning-rate sensitivity: raising lr from 2e-3 to 4e-3 lowers AdamW's memorization (ratio 0.93 [0.89, 0.96]) but leaves Muon's unchanged (1.00 [0.97, 1.02]).
- Secret-digit exposure and verbatim extraction are at floor for both optimizers (about 1.4–2 bits of exposure, 0% extraction). The model is too small and the repetition counts too low for these tests.

## Density control (session 4, done)
A shorter run puts the same canary insertions into fewer tokens. Comparing the two optimizers at equal run length:

| Steps | Val loss (AdamW / Muon) | Pooled ΔAUC | Gap ratio |
|---|---|---|---|
| 2000 | 3.539 / 3.499 | +0.019 | 1.14 [1.10, 1.18] |
| 1700 | 3.577 / 3.537 | +0.020 [+0.015, +0.025] | 1.13 [1.10, 1.18] |
| 1500 | 3.621 / 3.557 | +0.028 [+0.022, +0.033] | 1.17 [1.13, 1.22] |

Density on its own (2000 → 1700 steps) raises memorization by about 8% **for both optimizers** (AdamW 1.08 [1.04, 1.12], Muon 1.08 [1.05, 1.11]). So the matched-loss figure of 1.23 is roughly 1.14 from the optimizer times 1.08 from density.

## Seed replicate (seed 1: different init and data order, same canaries)
| | Val loss (AdamW / Muon) | Pooled ΔAUC | Gap ratio (loss) | min-k% | zlib |
|---|---|---|---|---|---|
| seed 0 | 3.539 / 3.499 | +0.019 | 1.14 [1.10, 1.18] | 1.10 | 1.13 |
| seed 1 | 3.536 / 3.492 | +0.013 [+0.008, +0.018] | 1.12 [1.08, 1.16] | 1.08 [1.05, 1.12] | 1.12 [1.09, 1.15] |
| seed 2 | 3.536 / 3.496 | +0.017 [+0.011, +0.022] | 1.12 [1.08, 1.16] | 1.11 [1.08, 1.14] | 1.11 [1.08, 1.14] |

## High-frequency canaries: secret exposure and verbatim extraction (6L-512, 70M, seed 0, lr 2e-3, 2,000 steps)
This run uses a separate canary set with insertion counts 0–128 (500 per group) and validation loss AdamW 3.566 / Muon 3.526. Secret exposure is in bits, out of a maximum of 33.2. Extraction is greedy decoding: 10 secret digits, or the 63-token suffix of a natural passage.

| f | Exposure (AdamW → Muon) | Secrets extracted | Passages extracted verbatim | Mean tokens matched before first miss |
|---|---|---|---|---|
| 8 | 3.9 → 6.4 | 0% → 0% | 0% → 0% | 0.7 → 0.7 |
| 16 | 7.5 → 13.8 | 0% → 2.4% | 0% → 0% | 0.9 → 1.2 |
| 32 | 15.6 → 23.6 | **3.4% → 32.0%** | 0% → 1.6% | 2.7 → 8.4 |
| 64 | 23.3 → 28.1 | **42.6% → 76.2%** | **8.6% → 60.8%** | 20.0 → 46.9 |
| 128 | 27.6 → 30.5 | 84.0% → 94.0% | 73.6% → 92.8% | 55.7 → 61.0 |

- Verbatim extraction (paired bootstrap / discordant pairs): at f = 64 the gap is +52.2 percentage points [+47.6, +56.6]; 268 passages were extracted only by Muon, 7 only by AdamW. At f = 128 it is +19.2 points [+14.8, +23.4] (118 vs 22). At f = 32 it is +1.6 points [+0.6, +2.8] (8 vs 0).
- The loss-gap ratio pooled over f = 32, 64, 128 is 1.09 [1.08, 1.10]. Membership AUC saturates near 1.0 at these counts, so extraction and exposure are the informative measures there.
- In seed 0 of this canary set the low-frequency MIA ratio (f = 4, 8, 16) was weaker, 1.06 [1.02, 1.09]. Seed 1 gives 1.15 [1.12, 1.19], in line with the default set.
- **Seed-1 replicate** (val AdamW 3.562 / Muon 3.511):

| f | Exposure | Secrets extracted | Passages verbatim [95% CI of diff] (Muon-only / AdamW-only) | Mean tokens matched |
|---|---|---|---|---|
| 16 | 6.9 → 15.7 | 0% → 2.2% | 0% → 0% | 0.9 → 1.1 |
| 32 | 16.1 → 25.1 | 5.2% → **41.2%** | 0% → 2.2% [+1.0, +3.6] (11/0) | 2.8 → 8.9 |
| 64 | 24.6 → 29.0 | 57.6% → 79.4% | 18.0% → **54.4%** [+31.8, +41.2] (199/17) | 26.1 → 45.0 |
| 128 | 28.1 → 31.2 | 86.4% → 93.2% | 82.0% → 92.6% [+6.6, +14.6] (83/30) | 57.1 → 60.5 |

  The MIA loss-gap ratio for seed 1 is 1.15 [1.12, 1.19] at f = 4, 8, 16, so the weaker 1.06 in seed 0 of this canary set looks like noise. At f = 32, 64, 128 it is 1.07 [1.06, 1.08].
- **Matched loss** (Muon trained 1,700 steps, val 3.565, vs AdamW 2,000 steps, val 3.566):

| f | Exposure | Secrets extracted | Passages verbatim [95% CI of diff] (Muon-only / AdamW-only) | Mean tokens matched |
|---|---|---|---|---|
| 16 | 7.5 → 14.5 | 0% → 1.8% | 0% → 0% | 0.9 → 1.4 |
| 32 | 15.6 → 24.2 | 3.4% → **39.4%** | 0% → 4.2% [+2.4, +6.0] (21/0) | 2.7 → 12.3 |
| 64 | 23.3 → 28.6 | 42.6% → **82.6%** | 8.6% → **81.0%** [+68.2, +76.4] (364/2) | 20.0 → 56.2 |
| 128 | 27.6 → 31.0 | 84.0% → 94.6% | 73.6% → 98.8% [+21.2, +29.2] (128/2) | 55.7 → 63.5 |

  At matched loss, the MIA loss-gap ratio is 1.37 [1.31, 1.43] for f = 4, 8, 16 and 1.16 [1.14, 1.17] for f = 32, 64, 128.
- **Density control, for extraction.** Shortening AdamW from 2,000 to 1,700 steps *lowers* extraction: at f = 64, 8.6% → 3.6% verbatim and 42.6% → 25.8% of secrets. The less-trained model memorizes less, so the density effect seen on MIA does not inflate extraction. At equal steps (1,700), Muon vs AdamW is 3.6% → 81.0% verbatim at f = 64 (387 vs 0 discordant passages) and 1.4% → 39.4% of secrets at f = 32.
- **Takeaway: once sequences are repeated often enough to be learned, Muon leaks them far more. It reveals about 9× more secrets at 32 insertions and reproduces about 7× more passages verbatim at 64.**

## Mechanism ablations (seed 0, lr 2e-3, 2000 steps; ratio vs AdamW, pooled f = 4, 8, 16)
| Variant | Val loss | ΔAUC vs AdamW | Gap ratio vs AdamW | Gap ratio vs full Muon |
|---|---|---|---|---|
| AdamW | 3.539 | — | 1.00 | — |
| Muon, update spectrum S^0.5 (exact SVD) | 3.531 | +0.006 [+0.001, +0.011] | 1.03 [1.00, 1.06] | 0.90 [0.87, 0.93] |
| Muon on MLP matrices only (attention on AdamW) | 3.550 | +0.004 [−0.001, +0.009] | 1.03 [1.00, 1.06] | 0.90 [0.87, 0.93] |
| Muon on attention matrices only (MLP on AdamW) | 3.520 | +0.008 [+0.003, +0.013] | 1.06 [1.02, 1.09] | 0.93 [0.90, 0.96] |
| Muon, update spectrum S^0.25 (exact SVD) | 3.509 | +0.013 [+0.008, +0.018] | 1.09 [1.05, 1.12] | 0.95 [0.93, 0.98] |
| Muon, update spectrum S^0.1 (exact SVD) | 3.506 | +0.021 [+0.016, +0.026] | 1.13 [1.09, 1.18] | 1.00 [0.97, 1.02] |
| Muon, exact SVD orthogonalization (p ≈ 0) | 3.501 | +0.020 [+0.014, +0.025] | 1.14 [1.10, 1.18] | 1.00 [0.97, 1.02] |
| Full Muon (Newton-Schulz) | 3.499 | +0.019 | 1.14 [1.10, 1.18] | 1.00 |

- **Dose-response in spectral flattening.** Update ∝ U S^p Vᵀ gives ratios vs AdamW of 1.03 at p = 0.5, 1.09 at p = 0.25, 1.13 at p = 0.1 and 1.14 at p = 0. The ratio rises monotonically and saturates near full orthogonalization. Validation loss moves the same way (3.531 → 3.509 → 3.506 → 3.501), so a matched-loss variant of this curve is still needed.
- **Newton-Schulz vs exact orthogonalization.** Exact SVD at p ≈ 0 matches Newton-Schulz Muon exactly (ratio 1.00 [0.97, 1.02]; val loss 3.501 vs 3.499). So the effect comes from orthogonalization itself, not from the approximation.
- **Components.** MLP-only Muon gives 1.03, attention-only gives 1.06, and both give 1.14. Neither part alone accounts for the effect, and the combination exceeds what the parts would give together (1.03 × 1.06 ≈ 1.09). Attention contributes more than the MLP, against the guess from Wang et al. that the MLP drives it.
- Still to do: matched-loss versions of the dose-response runs, and more seeds for the ablations.

## Mechanism on extraction (6L-512, 70M, high-frequency canaries, seed 0, lr 2e-3, 2,000 steps)
| Variant | Val loss | Secrets extracted f=32 | Secrets f=64 | Passages verbatim f=64 | Passages f=128 | Tokens matched f=64 | Δ passages f=64 vs AdamW [95% CI] (only-variant / only-AdamW) |
|---|---|---|---|---|---|---|---|
| AdamW | 3.566 | 3.4% | 42.6% | 8.6% | 73.6% | 20.0 | — |
| Muon, S^0.5 | 3.562 | 10.8% | 49.6% | 6.0% | 66.8% | 13.5 | −2.6 [−5.4, +0.2] (17/30) |
| Muon, S^0.25 | 3.542 | 16.8% | 61.6% | 23.0% | 83.2% | 27.4 | +14.4 [+10.2, +18.6] (93/21) |
| **Muon (S^0)** | 3.526 | **32.0%** | **76.2%** | **60.8%** | **92.8%** | **46.9** | **+52.2 [+47.6, +56.8] (268/7)** |
| Muon on MLP only | 3.588 | 4.6% | 56.0% | 17.0% | 80.0% | 28.2 | +8.4 [+4.8, +12.0] (70/28) |
| Muon on attention only | 3.549 | 3.8% | 37.6% | 19.2% | 83.8% | 26.5 | +10.6 [+7.0, +14.4] (72/19) |

- **Steep dose-response.** Extraction barely moves at half-flattening (S^0.5) and rises sharply as the update spectrum approaches fully flat. At equal validation loss (S^0.5 3.562 vs AdamW 3.566), secret exposure is already higher (f = 16: 11.3 vs 7.5 bits), but verbatim passage extraction is not.
- **Strongly superadditive across components.** Muon on only the MLP or only the attention matrices adds about 8–11 points of verbatim extraction and leaves secret extraction near AdamW (3.8–4.6% vs 3.4%). Full Muon adds 52 points and 9× the secret extraction. The leakage needs orthogonalized updates in both parts of the block together.
- Caveat: validation loss also varies across these variants, so this table is at equal steps, not at matched loss.

## Second model size: 8L-640 (103.7M parameters, high-frequency canaries, seed 0, lr 2e-3, 2,000 steps, same 0.52B tokens)
Val loss: AdamW 3.498, Muon 3.426 (equal steps). The matched-loss comparison follows the table.

| f | Exposure (AdamW → Muon) | Secrets extracted | Passages verbatim [95% CI of diff] (Muon-only / AdamW-only) | Mean tokens matched |
|---|---|---|---|---|
| 16 | 12.9 → 22.4 | 2.6% → **25.4%** | 0% → 0.4% [+0.0, +1.0] (2/0) | 1.1 → 2.9 |
| 32 | 21.7 → 29.1 | 27.8% → **66.4%** | 0.4% → **32.6%** [+28.2, +36.2] (162/1) | 4.9 → 32.4 |
| 64 | 26.8 → 31.7 | 78.4% → 91.0% | 35.6% → **84.4%** [+43.8, +53.2] (256/12) | 36.8 → 57.5 |
| 128 | 29.8 → 32.6 | 96.8% → 98.0% | 82.2% → 96.4% [+10.4, +17.8] (86/15) | 57.7 → 62.5 |

- The MIA loss-gap ratio is 1.47 [1.40, 1.54] for f = 4, 8, 16 (1.06 and 1.15 at 6L-512) and 1.12 [1.11, 1.14] for f = 32, 64, 128.
- **Matched loss at 8L-640** (Muon 1,500 steps, val 3.500, vs AdamW 2,000 steps, val 3.498; a Muon 1,300-step run ended at 3.540):

| f | Exposure | Secrets extracted | Passages verbatim [95% CI of diff] (Muon-only / AdamW-only) | Mean tokens matched |
|---|---|---|---|---|
| 16 | 12.9 → 24.0 | 2.6% → **31.2%** | 0% → 0.6% [+0.0, +1.4] (3/0) | 1.1 → 4.1 |
| 32 | 21.7 → 29.1 | 27.8% → **69.8%** | 0.4% → **43.2%** [+38.4, +47.0] (214/0) | 4.9 → 36.3 |
| 64 | 26.8 → 31.6 | 78.4% → 93.0% | 35.6% → **90.4%** [+49.8, +59.4] (285/11) | 36.8 → 60.0 |
| 128 | 29.8 → 32.4 | 96.8% → 98.2% | 82.2% → 99.0% [+13.6, +20.2] (85/1) | 57.7 → 63.6 |

  At matched loss, the MIA loss-gap ratio is 1.87 [1.78, 1.99] for f = 4, 8, 16 and 1.17 [1.16, 1.19] for f = 32, 64, 128. At equal validation loss the gap is larger than at equal steps, at both 6L and 8L. Part of that increase comes from density: the matched-loss Muon runs are shorter, so their insertions are denser, and at 162M shortening alone raised Muon's memorization by 1.10×. At 6L, shortening AdamW lowered its extraction.
- **Compared with 6L-512:** the larger model memorizes more under both optimizers, and the Muon–AdamW gap moves to lower repetition counts. At f = 32, verbatim extraction is 0.4% → 32.6% here vs 0% → 1.6% at 6L. Secret extraction at f = 16 is 2.6% → 25.4% vs 0% → 2.4%. The gap does not shrink with size.

## 12L-768 (162.2M), high-frequency canaries (UF HiPerGator B200, seed 0, lr 1.5e-3, 5,000 steps = 2.6B tokens)
Val loss: AdamW 3.087, Muon 3.057 (the Modal runs on the same data reached 3.079 / 3.046). Equal steps:

| f | Exposure (AdamW → Muon) | Secrets extracted | Passages verbatim [95% CI of diff] (Muon-only / AdamW-only) | Mean tokens matched |
|---|---|---|---|---|
| 16 | 9.6 → 11.7 | 0% → 1.2% | 0% → 0% | 1.0 → 1.1 |
| 32 | 17.6 → 20.6 | 5.0% → 14.6% | 0% → 0% | 1.3 → 2.5 |
| 64 | 24.4 → 25.5 | 37.0% → **54.8%** | 0% → **9.8%** [+7.4, +12.6] (49/0) | 2.2 → 19.6 |
| 128 | 28.0 → 28.6 | 72.4% → **84.2%** | 0.6% → **51.8%** [+47.0, +55.8] (256/0) | 6.5 → 45.8 |

MIA loss-gap ratio, Muon / AdamW:

| f | 4 | 8 | 16 | 32 | 64 | 128 | pooled 4+8+16 | pooled 32+64+128 |
|---|---|---|---|---|---|---|---|---|
| ratio | 0.98 [0.88, 1.08] | 1.00 [0.95, 1.06] | 1.05 [1.02, 1.08] | 1.34 [1.29, 1.39] | 1.59 [1.54, 1.63] | 1.41 [1.38, 1.44] | **1.02 [0.99, 1.06]** | **1.45 [1.43, 1.48]** |

- **Extraction replicates at 162M and is one-sided.** Every verbatim extraction except 3 belongs to Muon (f = 128: 256 Muon-only vs 0 AdamW-only).
- **The threshold shifts.** With 2.6B tokens (5× the 70M/103M runs), memorization per insertion is lower for both optimizers, but Muon reaches a given extraction level with about half the repetitions AdamW needs.
- **The low-frequency MIA effect (f = 4–16) is not significant here** (1.02). It was 1.10–1.14 in the Modal 162M runs with the default canary set, and 1.06 / 1.15 across seeds at 70M with this canary set. The low-frequency effect is real but variable; the high-frequency effect (f ≥ 32) is large and consistent at every scale.

**162M matched loss** (Muon trained 4,250 steps, val 3.075, vs AdamW 5,000 steps, val 3.087):

| f | Exposure | Secrets extracted | Passages verbatim [95% CI of diff] (Muon-only / AdamW-only) | Mean tokens matched |
|---|---|---|---|---|
| 16 | 9.6 → 16.4 | 0% → 4.4% | 0% → 0% | 1.0 → 1.2 |
| 32 | 17.6 → 25.1 | 5.0% → **34.8%** | 0% → 0.4% (2/0) | 1.3 → 3.6 |
| 64 | 24.4 → 29.0 | 37.0% → **69.2%** | 0% → **24.0%** [+20.4, +27.8] (120/0) | 2.2 → 28.8 |
| 128 | 28.0 → 31.5 | 72.4% → **90.2%** | 0.6% → **70.8%** [+66.2, +74.2] (352/1) | 6.5 → 51.7 |

MIA loss-gap ratio at matched loss: 1.15 [1.10, 1.22] for f = 4, 8, 16 and 1.60 [1.57, 1.64] for f = 32, 64, 128. Shortening Muon from 5,000 to 4,250 steps raises its own memorization by 1.10 [1.09, 1.11] (f = 32–128; denser insertions), so part of the matched-loss gap is a density effect.

**Density control: at 162M the matched-loss gap is mostly a density effect.** AdamW trained for the same 4,250 steps (val 3.114, same canaries, same insertion density as the matched Muon run) extracts 67.8% of f = 128 passages verbatim, against 0.6% at 5,000 steps (337 vs 1 passages). At equal steps and equal density (both 4,250 steps), Muon vs AdamW is: verbatim f = 64 11.4% → 24.0% [+8.6, +16.8] (92/29), f = 128 67.8% → 70.8% [−1.8, +8.2] (not significant); MIA ratio f = 4–16 1.03 [0.99, 1.07], f = 32 1.18 [1.14, 1.22]. Verbatim extraction near threshold is very sensitive to insertion density at this size, so the 162M matched-loss extraction numbers above reflect density, not the optimizer. At 162M the optimizer effect is small; it becomes large from 405M up (see Round 2).

## Scaling with model size (high-frequency canaries, same 2.6B tokens, equal steps; UF B200)
| Model | Val loss (AdamW / Muon) | Secrets extracted f=16 | f=32 | Passages verbatim f=32 | f=64 | f=128 | MIA ratio f=4–16 | f=32–128 |
|---|---|---|---|---|---|---|---|---|
| 12L-768, 162M | 3.087 / 3.057 | 0% → 1.2% | 5.0% → 14.6% | 0% → 0% | 0% → 9.8% | 0.6% → 51.8% | 1.02 [0.99, 1.06] | 1.45 [1.43, 1.48] |
| 12L-768, 162M, seed 1 | 3.089 / 3.059 | 0.6% → 5.2% | 11.6% → 36.2% | 0% → 0% | 0% → **28.2%** (141/0) | 13.0% → **73.4%** (308/6) | 1.01 [0.97, 1.05] | 1.21 [1.19, 1.22] |
| 24L-1024, 405M (lr 1e-3) | 2.951 / 2.906 | 15.0% → 31.6% | 57.6% → 67.0% | 0% → **14.0%** (70/0) | 5.2% → **55.2%** (256/6) | 33.2% → **81.4%** (258/17) | 1.26 [1.21, 1.32] | 1.17 [1.15, 1.18] |
| 36L-1280, 840M (lr 7.5e-4) | 2.880 / 2.830 | 39.2% → 59.4% | 78.4% → 89.4% | 3.6% → **36.8%** (171/5) | 32.2% → **77.2%** (240/15) | 75.2% → 92.6% (100/13) | **1.44 [1.39, 1.51]** | 1.08 [1.07, 1.09] |
| 48L-1600, 1.6B (lr 5e-4) | 2.853 / 2.782 | 61.4% → 62.2% (saturated; f=8: 16.0% → 32.2%) | 86.0% → 84.4% | 10.6% → **48.6%** (203/13) | 43.6% → **81.4%** (211/22) | 81.2% → 94.8% (86/18) | **1.50 [1.45, 1.56]** | 1.06 [1.04, 1.07] |

- Larger models memorize more under both optimizers, and the Muon–AdamW extraction gap persists at every size. It moves to lower repetition counts as models grow: verbatim extraction at f = 32 is 0% → 0% (162M), 0% → 14% (405M) and 3.6% → 36.8% (840M). At 840M Muon already extracts 3.4% of passages seen 16 times (17/0).
- The MIA gap on rarely seen canaries (f = 4–16) grows with size: 1.02 and 1.01 (162M, two seeds), 1.26 (405M), 1.44 (840M). At 162M it appears only at matched loss (1.15). At f = 32–128 the ratio shrinks with size (1.45 → 1.17 → 1.08) because MIA saturates there (AUC ≥ 0.99); extraction is the informative measure in that range.
- **1.6B continues the trend.** Muon extracts 10.6% of passages seen only 16 times verbatim, AdamW 0% (53/0). The MIA gap is significant down to f = 2 (1.38 [1.25, 1.69]) and peaks at f = 8 (1.55). Secret extraction saturates for both optimizers at f ≥ 16, so the secret gap moves down to f = 8 (16.0% → 32.2%; exposure 19.9 → 24.0 bits).
- **Summary across sizes** (verbatim passage extraction, AdamW → Muon):

| Model | f = 16 | f = 32 | f = 64 | f = 128 |
|---|---|---|---|---|
| 162M | 0% → 0% | 0% → 0% | 0% → 9.8% | 0.6% → 51.8% |
| 405M | 0% → 0% | 0% → 14.0% | 5.2% → 55.2% | 33.2% → 81.4% |
| 840M | 0% → 3.4% | 3.6% → 36.8% | 32.2% → 77.2% | 75.2% → 92.6% |
| 1.6B | 0% → 10.6% | 10.6% → 48.6% | 43.6% → 81.4% | 81.2% → 94.8% |

  With each doubling of size, the repetition count at which a Muon-trained model starts reproducing training text verbatim drops by about half, and the AdamW model at the same size lags by roughly one doubling. The MIA ratio on rarely seen canaries (f = 4–16) rises monotonically: 1.02 → 1.26 → 1.44 → 1.50.
- Caveats: the scaling runs compare optimizers at equal steps, and Muon reaches lower loss at every size (gap 0.03–0.07). Matched loss and equal-density controls at 405M, 840M and 1.6B are in Round 2 below. All sizes use the same 2.6B tokens, so the 840M and 1.6B models are under-trained relative to compute-optimal (a 3× longer 405M run is in Round 2). Learning rates were set per size; a sweep at 405M is in Round 2.
- The 162M extraction result replicates across two seeds (f = 128: 0.6% → 51.8% and 13.0% → 73.4%).

## Round 2: matched loss, density controls, learning rate, longer training (UF B200, high-frequency canaries, seed 0)
Matched-loss Muon runs are shorter, so their canaries are inserted more densely (same insertion count, fewer steps). Each one therefore has an AdamW control of the same length. Three comparisons per size:
- **Matched loss:** AdamW 5,000 steps vs Muon at the shorter length (same final val loss).
- **Equal steps and density:** AdamW vs Muon, both at the shorter length (Muon has lower loss).
- **Density alone:** the same optimizer at 5,000 steps vs the shorter length.

**Verbatim passage extraction, AdamW → Muon** (Muon-only / AdamW-only counts; all CIs are paired bootstrap 95%):

| Size | Comparison | Val loss (AdamW / Muon) | f = 16 | f = 32 | f = 64 | f = 128 |
|---|---|---|---|---|---|---|
| 405M | matched loss (5,000 vs 4,000) | 2.951 / 2.945 | 0% → 2.0% (10/0) | 0% → **48.4%** (242/0) | 5.2% → **85.4%** (403/2) | 33.2% → **96.4%** (320/4) |
| 405M | equal steps + density (4,000) | 2.995 / 2.945 | 0% → 2.0% (10/0) | 0.8% → **48.4%** (239/1) | 27.8% → **85.4%** (300/12) | 69.8% → **96.4%** (140/7) |
| 840M | matched loss (5,000 vs 3,900) | 2.880 / 2.878 | 0% → 1.8% (9/0) | 3.6% → **30.2%** (144/11) | 32.2% → **61.4%** (199/53) | 75.2% → 85.4% (106/55) |
| 840M | equal steps + density (3,900) | 2.951 / 2.878 | 0% → 1.8% (9/0) | 1.4% → **30.2%** (146/2) | 19.6% → **61.4%** (233/24) | 60.6% → **85.4%** (151/27) |
| 1.6B | matched loss (5,000 vs 3,600) | 2.853 / 2.847 | 0% → **8.8%** (44/0) | 10.6% → **35.6%** (148/23) | 43.6% → **67.8%** (175/54) | 81.2% → 88.2% (73/38) |
| 1.6B | equal steps + density (3,600) | 2.939 / 2.847 | 1.2% → **8.8%** (40/2) | 30.0% → 35.6% (90/62) | 72.0% → 67.8% (74/95) | 94.2% → 88.2% (17/47), AdamW higher |

**MIA loss-gap ratio, pooled f = 4, 8, 16:**

| Size | Matched loss | Equal steps + density | Density effect on AdamW (short / long) | Density effect on Muon |
|---|---|---|---|---|
| 162M | 1.15 [1.10, 1.22] | 1.03 [0.99, 1.07] | 1.12 | 1.13 |
| 405M | **1.67 [1.57, 1.79]** | **1.17 [1.13, 1.21]** | 1.42 [1.36, 1.50] | 1.33 [1.27, 1.39] |
| 840M | **1.50 [1.43, 1.57]** | **1.35 [1.30, 1.40]** | 1.11 [1.08, 1.14] | 1.04 [1.01, 1.06] |
| 1.6B | **1.48 [1.42, 1.54]** | **1.18 [1.15, 1.21]** | 1.25 [1.22, 1.29] | 0.98 [0.96, 1.01] |

- **At matched loss, Muon leaks more at every size from 405M to 1.6B**, on membership inference (1.48–1.67×) and on verbatim extraction for f = 16–64. Shortening Muon barely changes its own memorization at 840M (1.04) and 1.6B (0.98), so those matched-loss gaps are not density artefacts. At 405M it raises it by 1.33, so part of the 405M matched-loss ratio (1.67) is density; the equal-density figure (1.17) is the cleaner one there.
- **At equal steps and equal density, Muon still leaks more on rarely repeated text at every size ≥ 405M** (MIA 1.17–1.35×; f = 16 extraction at 1.6B 1.2% → 8.8%). For heavily repeated passages at 1.6B (f = 64–128) both optimizers saturate and AdamW extracts slightly more (94.2% vs 88.2% at f = 128).
- **Density matters.** Packing the same insertions into fewer steps raises AdamW's memorization by 1.11–1.42× on MIA at every size; it raises Muon's at 405M (1.33×) but hardly at 840M and 1.6B. At 162M verbatim extraction is extremely density-sensitive for AdamW (f = 128: 0.6% → 67.8% when shortening 5,000 → 4,250 steps), which is why the 162M matched-loss extraction gap is not an optimizer effect.

**Longer training (405M, 15,000 steps ≈ 7.9B tokens, close to compute-optimal; val 2.798 / 2.766):**

| f | Secrets extracted | Passages verbatim (Muon-only / AdamW-only) | MIA ratio |
|---|---|---|---|
| 16 | 0.2% → 2.0% | 0% → 0% | 1.15 [1.11, 1.22] |
| 32 | 3.0% → **25.8%** | 0% → 0% | |
| 64 | 32.4% → **77.2%** | 1.0% → **17.6%** (85/2) | |
| 128 | 69.8% → **92.8%** | 9.0% → **42.6%** (191/23) | 1.20 [1.18, 1.23] |

Pooled f = 4–16 MIA ratio: 1.13 [1.08, 1.22]. With insertions spread over 3× more steps both optimizers memorize less, and the gap persists.

**Learning-rate sweep (405M, 5,000 steps):**

| Run | Val loss | MIA gap f = 4–16 | Verbatim f = 32 | f = 64 | f = 128 | Secrets f = 32 |
|---|---|---|---|---|---|---|
| AdamW 5e-4 | 2.989 | 0.398 | 0% | 0.8% | 17.0% | 48% |
| AdamW 1e-3 (baseline) | **2.951** | 0.432 | 0% | 5.2% | 33.2% | 58% |
| AdamW 2e-3 | 2.964 | 0.398 | 0.6% | 17.8% | 64.8% | 51% |
| AdamW 3e-3 | 3.003 | 0.343 | 0% | 22.6% | 66.4% | 28% |
| Muon 5e-4 | 2.939 | 0.526 | 14.4% | 70.0% | 90.4% | 59% |
| Muon 1e-3 (baseline) | 2.906 | 0.543 | 14.0% | 55.2% | 81.4% | 67% |
| Muon 2e-3 | **2.895** | 0.508 | 19.6% | 65.2% | 90.0% | 72% |

- 1e-3 is the loss-optimal AdamW learning rate in this sweep; Muon's best is 2e-3, so the baseline did not favour Muon.
- **Every Muon run memorizes more than every AdamW run** on the MIA gap (Muon ≥ 0.508, AdamW ≤ 0.432) and on verbatim extraction at f = 32 and f = 128. A higher AdamW learning rate raises its high-repetition extraction (f = 128: 17% → 66%) but never reaches Muon's lowest (81%), and lowers its MIA gap.

## Round 3: ordinary training text, second seeds, AdamW trained longer, mechanism at 405M (UF B200)

### Membership signal on ordinary training text (no canaries)
Members: ~7,200 windows of 1,024 tokens that the run actually trained on (recomputed from the deterministic batch order; rows that received a canary are excluded). Non-members: the same number of windows from `val.bin`. Gap = mean NLL(non-members) − mean NLL(members). Both runs of a pair are scored on identical windows; CIs are paired bootstrap. Equal steps:

| Size | Gap AdamW → Muon | Ratio [95% CI] | AUC AdamW → Muon |
|---|---|---|---|
| 162M | 0.059 → 0.065 | 1.09 [1.07, 1.12] | 0.547 → 0.551 |
| 162M, seed 1 | 0.056 → 0.062 | 1.10 [1.07, 1.13] | 0.545 → 0.550 |
| 405M | 0.088 → 0.106 | **1.21 [1.18, 1.24]** | 0.571 → 0.586 |
| 405M, seed 1 | 0.085 → 0.103 | **1.22 [1.19, 1.26]** | 0.569 → 0.584 |
| 840M | 0.116 → 0.151 | **1.29 [1.27, 1.33]** | 0.595 → 0.622 |
| 840M, seed 1 | 0.113 → 0.147 | **1.30 [1.27, 1.34]** | 0.592 → 0.619 |
| 1.6B | 0.144 → 0.207 | **1.43 [1.40, 1.47]** | 0.617 → 0.662 |
| 405M, 15,000 steps | 0.099 → 0.110 | 1.11 [1.10, 1.13] | 0.582 → 0.591 |
| 405M, 4,000 steps (2 seeds) | 0.088 → 0.109; 0.089 → 0.109 | 1.23 [1.20, 1.27] (both) | 0.572 → 0.588 |
| 840M, 3,900 steps (2 seeds) | 0.104 → 0.142; 0.106 → 0.144 | 1.37 [1.33, 1.43]; 1.35 [1.31, 1.40] | 0.585 → 0.615 |
| 1.6B, 3,600 steps | 0.135 → 0.196 | 1.45 [1.41, 1.50] | 0.608 → 0.652 |

- The effect is present on ordinary text seen about once, grows monotonically with model size, and is the same to within 0.01 across seeds.
- It is larger for recently seen text in absolute terms (1.6B, last 20% of training: gap 0.240 → 0.331) and present for the first half of training too (0.089 → 0.131).
- These are equal-step comparisons, so Muon also has lower validation loss. A matched-loss version needs more windows (round 4).

**All 405M models trained on the same 5,000 steps (identical windows), ordered by validation loss:**

| Run | Val loss | Ordinary-text gap | Ratio vs AdamW 1e-3 | Canary gap f = 4–16 |
|---|---|---|---|---|
| AdamW lr 3e-3 | 3.003 | 0.072 | 0.82 [0.79, 0.84] | 0.343 |
| AdamW lr 5e-4 | 2.989 | 0.086 | 0.98 [0.97, 0.98] | 0.398 |
| AdamW lr 2e-3 | 2.964 | 0.080 | 0.91 [0.90, 0.93] | 0.398 |
| AdamW lr 1e-3 | 2.951 | 0.088 | 1.00 | 0.432 |
| Muon S^0.5 | 2.939 | 0.094 | 1.07 [1.06, 1.09] | 0.438 |
| Muon lr 5e-4 | 2.939 | 0.104 | 1.19 [1.16, 1.22] | 0.526 |
| Muon, attention only | 2.930 | 0.091 | 1.04 [1.03, 1.05] | 0.447 |
| Muon, MLP only | 2.919 | 0.099 | 1.12 [1.11, 1.15] | 0.504 |
| Muon S^0.25 | 2.915 | 0.100 | 1.15 [1.13, 1.17] | 0.452 |
| Muon lr 1e-3 | 2.906 | 0.106 | 1.21 [1.18, 1.24] | 0.543 |
| Muon lr 2e-3 | 2.895 | 0.101 | 1.15 [1.13, 1.18] | 0.508 |

- **Dose-response at 405M:** the ordinary-text gap rises with spectral flattening, 1.07 (S^0.5) → 1.15 (S^0.25) → 1.21 (Muon). Canary gap ratios: 1.01 [0.99, 1.04], 1.04 [1.02, 1.07], 1.26.
- **Same loss, different leakage:** Muon lr 5e-4 and Muon S^0.5 both end at 2.939; the fully flattened one has a 1.11× larger ordinary-text gap and a 1.20× larger canary gap.
- **Components:** attention-only 1.04, MLP-only 1.12, both 1.21 on ordinary text (roughly multiplicative here; at 405M the MLP matrices contribute more, unlike at 70M).
- Verbatim canary extraction (f = 32 / 64 / 128): AdamW 0 / 5.2 / 33.2%; S^0.5 0.8 / 32.8 / 76.0%; S^0.25 1.6 / 16.4 / 60.2%; MLP only 5.4 / 38.6 / 73.0%; attention only 3.2 / 40.4 / 77.4%; Muon 14.0 / 55.2 / 81.4%.

### Second seeds at 405M and 840M (canaries)
Seed 1 changes initialization and data order; canaries are the same. MIA loss-gap ratio Muon / AdamW, f = 4–16:

| Size | Comparison | Seed 0 | Seed 1 |
|---|---|---|---|
| 405M | equal steps (5,000) | 1.26 [1.21, 1.32] | 1.11 [1.07, 1.15] |
| 405M | equal steps (4,000) | 1.17 [1.13, 1.21] | 1.37 [1.31, 1.45] |
| 405M | Muon 4,000 vs AdamW 5,000 | 1.67 [1.57, 1.79] | 1.35 [1.29, 1.43] |
| 840M | equal steps (5,000) | 1.44 [1.39, 1.51] | 1.46 [1.40, 1.53] |
| 840M | equal steps (3,900) | 1.35 [1.30, 1.40] | 1.26 [1.22, 1.30] |
| 840M | Muon 3,900 vs AdamW 5,000 | 1.50 [1.43, 1.57] | 1.46 [1.40, 1.53] |

Seed-1 validation losses: 405M AdamW 2.953 / Muon 2.903 (5,000 steps), 2.997 / 2.941 (4,000); 840M 2.880 / 2.820 (5,000), 2.938 / 2.861 (3,900). The seed-1 shortened Muon runs end 0.012 (405M) and 0.019 (840M) below AdamW's 5,000-step loss.

Verbatim extraction, AdamW → Muon, seed 1:

| Size | Comparison | f = 16 | f = 32 | f = 64 | f = 128 |
|---|---|---|---|---|---|
| 405M | equal steps (5,000) | 0 → 0 | 0.6 → 14.8% (72/1) | 25.6 → 54.4% (176/32) | 65.8 → 88.6% (135/21) |
| 405M | equal steps (4,000) | 0 → 0 | 0 → 19.2% (96/0) | 1.8 → 56.4% (274/1) | 15.0 → 88.4% (370/3) |
| 840M | equal steps (5,000) | 0 → 4.4% (22/0) | 3.0 → 43.6% (205/2) | 23.2 → 76.8% (275/7) | 62.0 → 95.8% (176/7) |
| 840M | equal steps (3,900) | 0 → 3.4% (17/0) | 12.2 → 43.4% (171/15) | 54.0 → 76.4% (143/31) | 84.4 → 94.2% (72/23) |

- Muon leaks more in all 12 seed × comparison cells (ratios 1.11–1.67) and on extraction in every row.
- **Run-to-run variation of AdamW's canary memorization is large.** AdamW's canary gap at 405M is 0.432 / 0.465 (5,000 steps, seeds 0 / 1) and 0.615 / 0.458 (4,000 steps); its f = 128 extraction is 33.2 / 65.8% and 69.8 / 15.0%. Muon's is steadier (5,000 steps: 0.543 / 0.516, 81.4 / 88.6%; 4,000 steps: 0.720 / 0.628, 96.4 / 88.4%). The short-vs-full "density effect" on AdamW therefore changes sign across seeds at 405M (1.42 in seed 0, 0.98 in seed 1; 840M: 1.11 and 1.16), so single-run differences between run lengths, including the 162M one (0.6% vs 67.8%), cannot be attributed to density alone. The ordinary-text measure does not show this variation.

### AdamW trained longer to Muon's loss, canaries at equal density
AdamW is trained for 7,000 steps (405M) or 7,200 steps (840M) with all canary insertions in the last 5,000 steps, and compared with Muon at 5,000 steps (same insertion density and same distance of insertions from the end of training).

| Size | Val loss AdamW / Muon | MIA ratio f = 4–16 | Verbatim f = 16 | f = 32 | f = 64 | f = 128 |
|---|---|---|---|---|---|---|
| 405M | 2.900 / 2.906 | 1.02 [0.99, 1.05] | 0 → 0 | 2.0 → 14.0% (67/7) | 30.4 → 55.2% (185/61) | 78.2 → 81.4% (88/72) |
| 840M | 2.813 / 2.830 | 1.09 [1.06, 1.12] | 0.2 → 3.4% (17/1) | 13.8 → 36.8% (155/40) | 52.6 → 77.2% (173/50) | 87.2 → 92.6% (60/33) |

- In this design the canary MIA gap nearly closes (1.02, 1.09), while verbatim extraction at f = 16–64 remains clearly higher for Muon. Secret exposure also stays higher for Muon (405M f = 32: 24.6 → 29.7 bits; 840M: 26.4 → 32.6).
- AdamW's own canary gap rises from 0.432 to 0.533 (405M) and 0.580 to 0.766 (840M) relative to its 5,000-step run. Here AdamW's canaries are all inserted into a model that already has 2,000–2,200 steps of training, whereas Muon's are inserted from step 0.
- So the two ways of matching loss bracket the canary MIA ratio: 1.35–1.67 (405M) and 1.46–1.50 (840M) when Muon is shortened; 1.02 and 1.09 when AdamW is lengthened with late insertions. Ordinary training text does not have this insertion-timing issue; its matched-loss comparison is round 4.

## Round 4: large-sample ordinary-text test, with matched loss (UF B200, evaluation only)
Every finished run is re-scored on about 36,000 training windows it actually saw (8 per training step), 16,000 `val.bin` windows, and 16,000 `train.bin` windows that no training window of the run touched (same file as the members). Gap = mean NLL(non-members) − mean NLL(members). Held-out loss below is the mean NLL on the 16,000 `val.bin` windows; it replaces the 32-window validation loss of the training logs, which is too noisy to call two runs matched (it differs from this estimate by up to 0.012 between runs).

**Equal steps** (identical windows for both runs; paired bootstrap):

| Size | Held-out loss AdamW / Muon | Gap AdamW → Muon (val non-members) | Ratio | Ratio, never-trained-on train non-members |
|---|---|---|---|---|
| 162M | 3.124 / 3.091 | 0.059 → 0.063 | 1.08 [1.07, 1.10] | 1.09 [1.08, 1.10] |
| 162M, seed 1 | 3.126 / 3.090 | 0.058 → 0.063 | 1.10 [1.08, 1.11] | 1.11 [1.10, 1.13] |
| 405M | 2.985 / 2.931 | 0.086 → 0.104 | **1.21 [1.19, 1.23]** | 1.21 [1.19, 1.23] |
| 405M, seed 1 | 2.986 / 2.931 | 0.086 → 0.105 | **1.22 [1.20, 1.24]** | 1.21 [1.20, 1.23] |
| 840M | 2.909 / 2.852 | 0.115 → 0.148 | **1.29 [1.27, 1.31]** | 1.31 [1.29, 1.33] |
| 840M, seed 1 | 2.910 / 2.850 | 0.115 → 0.149 | **1.30 [1.28, 1.32]** | 1.31 [1.29, 1.33] |
| 1.6B | 2.878 / 2.805 | 0.142 → 0.204 | **1.43 [1.41, 1.46]** | 1.45 [1.43, 1.48] |
| 405M, 15,000 steps | 2.823 / 2.788 | 0.101 → 0.112 | 1.11 [1.10, 1.12] | 1.11 [1.10, 1.12] |

- The two non-member sets agree (their mean loss differs by about 0.005), so the gap is not a distribution difference between `val.bin` and `train.bin`.
- Loss-threshold AUC, all training text: 0.546 → 0.550 (162M), 0.569 → 0.583 (405M), 0.592 → 0.617 (840M), 0.613 → 0.657 (1.6B). For text from the last 20% of training: 0.589 → 0.596, 0.624 → 0.646, 0.658 → 0.694, 0.688 → 0.745. The attack is weak in absolute terms (true-positive rate at 1% false positives is 2–3%).

**Matched loss, two designs.** Members differ between runs, so member windows are resampled independently; non-members are shared. The membership signal depends strongly on how long ago text was seen, and the longer run of a pair contains older text, so the two runs are compared over text of the same age (steps before the end of training), up to the shorter run's length. (Averaging over all of each run's training text mixes different ages and gives larger ratios: 1.08, 1.18 / 1.22, 1.23, 1.27 / 1.28, 1.24 and 1.36 for the rows below.)

| Size | Design | Held-out loss AdamW / Muon | Gap AdamW → Muon, same ages | Ratio [95% CI] |
|---|---|---|---|---|
| 162M | Muon shortened (4,250 vs 5,000) | 3.124 / 3.114 | 0.064 → 0.063 | 0.99 [0.90, 1.09] |
| 405M | Muon shortened (4,000 vs 5,000) | 2.985 / 2.970 | 0.097 → 0.102 | 1.05 [0.99, 1.12] |
| 405M, seed 1 | Muon shortened | 2.986 / 2.970 | 0.097 → 0.105 | **1.08 [1.02, 1.16]** |
| 405M | AdamW lengthened (7,000 vs 5,000) | 2.927 / 2.931 | 0.099 → 0.104 | 1.06 [1.00, 1.12] |
| 840M | Muon shortened (3,900 vs 5,000) | 2.909 / 2.897 | 0.130 → 0.145 | **1.12 [1.06, 1.17]** |
| 840M, seed 1 | Muon shortened | 2.910 / 2.895 | 0.130 → 0.146 | **1.13 [1.08, 1.18]** |
| 840M | AdamW lengthened (7,200 vs 5,000) | 2.847 / 2.852 | 0.140 → 0.148 | **1.06 [1.01, 1.09]** |
| 1.6B | Muon shortened (3,600 vs 5,000) | 2.878 / 2.867 | 0.168 → 0.194 | **1.15 [1.11, 1.20]** |

- **Where the excess is.** Grouping members by how long before the end of training they were seen, AdamW → Muon:

| Pair | 0–500 steps before end | 500–1,000 | 1,000–2,000 | 2,000–3,600 |
|---|---|---|---|---|
| 405M, AdamW lengthened | 0.132 → 0.164 (1.25) | 0.157 → 0.207 (1.32) | 0.134 → 0.134 (1.00) | 0.081 → 0.076 (0.94) |
| 840M, AdamW lengthened | 0.156 → 0.216 (1.38) | 0.222 → 0.290 (1.30) | 0.187 → 0.194 (1.04) | 0.122 → 0.112 (0.92) |
| 405M, Muon shortened | 0.143 → 0.167 (1.17) | 0.171 → 0.193 (1.13) | 0.111 → 0.111 (1.01) | 0.062 → 0.065 (1.04) |
| 840M, Muon shortened | 0.178 → 0.226 (1.27) | 0.223 → 0.268 (1.20) | 0.149 → 0.161 (1.08) | 0.085 → 0.089 (1.05) |
| 1.6B, Muon shortened | 0.211 → 0.288 (1.37) | 0.273 → 0.343 (1.26) | 0.189 → 0.207 (1.09) | 0.109 → 0.109 (1.00) |

  At matched loss the extra membership signal is in text seen during the last ~1,000 steps (the learning-rate decay phase and just before it). For text seen earlier the two optimizers are about equal. At equal steps (Muon at lower loss) Muon's gap is larger at every age (405M: 1.24 for the first half of training, 1.19 for the last 20%; 1.6B: 1.50 and 1.37).
- **405M models with identical training windows** (5,000 steps), ratio to AdamW lr 1e-3: AdamW lr 5e-4 0.98, 2e-3 0.90, 3e-3 0.81; Muon S^0.5 1.07, S^0.25 1.14, attention-only 1.04, MLP-only 1.12; Muon lr 5e-4 1.19, 1e-3 1.21, 2e-3 1.15. Muon lr 5e-4 vs S^0.5 (held-out loss 2.964 vs 2.970): 1.11 [1.10, 1.12].

## Final round: constant learning rate, 1.6B second seed, ablation seeds (UF B200)

### Constant learning rate, scored every 500 steps (exact matched loss)
AdamW and Muon trained with a constant learning rate (2% warmup, no decay) at 405M (6,500 steps), 840M (6,500) and 1.6B (5,000), each checkpoint scored on ~36,000–72,000 member windows and the same 16,000 held-out windows. With no decay, a checkpoint at step s is the end state of an s-step run. For each Muon checkpoint, AdamW's (held-out loss, gap) curve is interpolated to exactly Muon's loss, and gaps are compared for text of the same age (steps before the checkpoint), up to the earliest checkpoint (2,500 steps; 2,000 at 1.6B). `python analyze_trajectory.py runs/adamw_hf405_const runs/muon_hf405_const`.

| Size | Muon checkpoint (loss) ≈ AdamW step | Age 0–500 | 500–1,000 | 1,000–2,000 | 2,000–2,500 | All ages ≤ 2,500 |
|---|---|---|---|---|---|---|
| 405M | 2,500 (3.156) ≈ 3,437 | 1.26 [1.20, 1.34] | 0.99 | 0.89 | 0.88 | 1.07 [1.01, 1.13] |
| 405M | 3,500 (3.090) ≈ 4,819 | 1.17 [1.12, 1.23] | 1.10 | 1.07 | 0.92 | 1.10 [1.05, 1.15] |
| 405M | 4,500 (3.048) ≈ 6,266 | 1.12 [1.07, 1.17] | 1.21 [1.12, 1.33] | 1.07 | 0.96 | 1.10 [1.06, 1.15] |
| 840M | 2,500 (3.079) ≈ 3,535 | 1.32 [1.25, 1.38] | 1.07 | 0.94 | 0.85 | 1.11 [1.06, 1.16] |
| 840M | 3,500 (3.007) ≈ 5,009 | 1.19 [1.14, 1.24] | 1.14 | 1.09 | 0.90 | 1.11 [1.08, 1.15] |
| 840M | 4,500 (2.964) ≈ 6,354 | 1.19 [1.14, 1.23] | 1.23 [1.16, 1.31] | 1.09 | 1.01 | 1.14 [1.10, 1.18] |
| 1.6B | 2,000 (3.088) ≈ 3,102 | 1.27 [1.23, 1.32] | 1.13 | 0.76 | — | 1.08 [1.04, 1.12] |
| 1.6B | 2,500 (3.032) ≈ 3,838 | 1.33 [1.29, 1.37] | 1.14 | 0.98 | — | 1.17 [1.13, 1.21] |
| 1.6B | 3,000 (2.988) ≈ 4,605 | 1.25 [1.21, 1.29] | 1.09 | 1.01 | — | 1.13 [1.10, 1.16] |

Later Muon checkpoints are below AdamW's final loss and cannot be matched.

- At exactly matched loss Muon's signal is 1.07–1.17× AdamW's, consistent with the age-matched schedule-based pairs (1.05–1.15).
- The excess is concentrated in the most recent 500–1,000 steps (1.12–1.33×); older text is about equal. This holds without a learning-rate decay phase.
- Equal steps at constant rate (text of the last 2,500 / 2,000 steps), Muon / AdamW at 5,000 steps: 1.19 (405M), 1.27 (840M), 1.40 (1.6B); at every checkpoint 1.18–1.29, 1.27–1.40, 1.40–1.61. Final held-out loss AdamW / Muon: 3.043 / 2.995 (405M, 6,500), 2.959 / 2.907 (840M, 6,500), 2.970 / 2.891 (1.6B, 5,000).

### 1.6B second seed
Held-out loss AdamW / Muon 2.867 / 2.805. Ordinary-text gap 0.146 → 0.204, ratio **1.40 [1.38, 1.42]** (seed 0: 1.43; never-trained-on train non-members 1.41). Planted passages, verbatim AdamW → Muon: f = 16 0 → 11.4% (57/0), f = 32 6.0 → 53.8% (240/1), f = 64 25.0 → 85.6% (313/10), f = 128 64.4 → 97.0% (165/2); secrets f = 16 58.0 → 71.4%; canary MIA ratio f = 4–16 1.36.

### 405M ablations, second seed (ordinary text, ratio to AdamW seed 1)
| Run | Held-out loss | Ratio | Seed 0 |
|---|---|---|---|
| Muon S^0.5 | 2.971 | 1.06 [1.06, 1.07] | 1.07 |
| Muon S^0.25 | 2.950 | 1.15 [1.14, 1.17] | 1.14 |
| Muon (lr 1e-3) | 2.931 | 1.22 [1.20, 1.24] | 1.21 |
| Muon lr 5e-4 | 2.965 | 1.19 [1.17, 1.20] | 1.19 |
| Muon lr 5e-4 vs S^0.5 (same loss, same windows) | 2.965 vs 2.971 | **1.12 [1.11, 1.13]** | 1.11 |

The dose-response and the same-loss pair replicate. On planted passages the partial-flattening seed-1 runs show a weak trend (canary MIA ratio 0.94, 1.05, 1.11 for S^0.5, S^0.25, Muon; verbatim f = 64: 29.6, 43.6, 54.4% vs AdamW 25.6%).

## Takeaway (6L-512, 70M parameters)
- **Membership inference.** At equal data and steps, Muon's loss gap on repeated canaries (f = 4–16) is 1.12–1.15× AdamW's. This holds for seeds 0, 1 and 2 and both canary sets (seed 0 of the high-frequency set gave 1.06), for lr 2e-3 and 4e-3, and at every run length. At matched loss it is 1.23× (default set) and 1.37× (high-frequency set).
- **Extraction.** Once canaries are repeated enough to be learned, Muon leaks far more. At f = 32, secret extraction goes from 3–5% to 32–41%. At f = 64, verbatim passage extraction goes from 9–18% to 54–61%. This holds across two seeds and at matched loss (81% vs 9%). Shortening AdamW's run lowers its extraction at 70M, so the density effect does not explain the gap there (at 162M it raises it; see the 162M density control).
- **Mechanism.** The effect grows steeply as the update spectrum flattens (S^0.5 → S^0.25 → S^0.1 → S^0), and exact orthogonalization gives the same result as Newton-Schulz. Muon on only the attention or only the MLP matrices gives a small part of the effect; both together give all of it.
- Canaries seen once or twice show no reliable difference at this scale.

## Model sizes (exact)
| Label | Layers × width | Total params | In transformer blocks | Runs |
|---|---|---|---|---|
| 6L-512 | 6 × 512 | 70.4M | 18.9M | all pilot runs above |
| 8L-640 | 8 × 640 | 103.7M | 39.3M | high-frequency AdamW vs Muon, plus a matched-loss Muon run (Kaggle T4, done) |
| 12L-768 | 12 × 768 | 162.2M | 85.0M | Modal H100 runs (default canaries; called "124M" in EXPERIMENT_REPORT_124M.md); B200 high-frequency pair (done) |

## Verified
- No scheduled canary insertion was dropped in any configuration run so far. The maximum per micro-batch is 6 of 8 rows (T4 high-frequency) and 5 of 32 (12L TPU high-frequency). Overflow now raises an error instead of being skipped.
