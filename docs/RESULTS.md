# Results

All numbers behind the paper, organized by question. Intervals are 95% bootstrap intervals, paired whenever two runs share training windows or canaries. Discordant counts are written (Muon-only / AdamW-only).

## Setup
- **Models:** pre-norm GPT with rotary embeddings and untied head, trained on FineWeb-Edu.

  | Label | Layers × width | Parameters | Steps | Tokens | Learning rate |
  |---|---|---|---|---|---|
  | 70M | 6 × 512 | 70.4M | 2,000 | 0.52B | 2e-3 |
  | 104M | 8 × 640 | 103.7M | 2,000 | 0.52B | 2e-3 |
  | 162M | 12 × 768 | 162.2M | 5,000 | 2.6B | 1.5e-3 |
  | 405M | 24 × 1024 | 405M | 5,000 | 2.6B | 1e-3 |
  | 840M | 36 × 1280 | 840M | 5,000 | 2.6B | 7.5e-4 |
  | 1.6B | 48 × 1600 | 1.6B | 5,000 | 2.6B | 5e-4 |

- **Training:** warmup–stable–decay schedule (2% warmup, linear decay over the last 20%) unless marked "constant LR"; weight decay 0.1; same learning rate for both optimizers (Muon's update is RMS-matched to AdamW's). Batches are a pure function of (seed, step, micro-batch); seed 1 changes initialization and data order.
- **Data order:** training windows start at uniformly random positions of the 2.7B-token training file, drawn with replacement. At 5,000 steps (2.62B tokens; 16.2, 6.5, 3.1 and 1.6 tokens per parameter at 162M–1.6B), 86% of trained windows share tokens with another training window and an average token of a trained window is trained 1.97 times; at 15,000 steps, 3.92 times. Windows are dated by the step they were drawn; results are checked against dating by the last exposure of the median token and against windows no other window touched.
- **Access assumptions:** ordinary-text membership uses per-token losses; extraction gives the model the exact 32-token prefix of a repeated planted passage (prompted memorization).
- **Ordinary-text membership:** about 36,000 training windows of 1,024 tokens that each run trained on (8 per step), against 16,000 validation windows and 16,000 never-trained windows of the training file. Gap Δ = mean loss(non-members) − mean loss(members); ratio ρ = Δ(Muon) / Δ(AdamW). Held-out loss is the mean loss on the 16,000 validation windows. Runs of different length are compared over text of the same age (steps before the end of training).
- **Canaries:** 96-token natural passages and secrets (32-token prefix, "secret code:", 10 random digits) from held-out documents, inserted f times (500 per kind and f). Canary sets: f ∈ {0, 1, 2, 4, 8, 16} (70M default set) or {0, …, 128} (all other runs). Extraction = greedy decoding of the 64 tokens after a 32-token prefix, exact match. Exposure in bits (maximum 33.2).

## 1. Membership on ordinary training text

### Equal steps
| Size | Held-out loss AdamW / Muon | Gap AdamW → Muon | ρ (val non-members) | ρ (never-trained train windows) | AUC AdamW → Muon |
|---|---|---|---|---|---|
| 162M | 3.124 / 3.091 | 0.059 → 0.063 | 1.08 [1.07, 1.10] | 1.09 [1.08, 1.10] | 0.546 → 0.550 |
| 162M, seed 1 | 3.126 / 3.090 | 0.058 → 0.063 | 1.10 [1.08, 1.11] | 1.11 [1.10, 1.13] | |
| 405M | 2.985 / 2.931 | 0.086 → 0.104 | **1.21 [1.19, 1.23]** | 1.21 [1.19, 1.23] | 0.569 → 0.583 |
| 405M, seed 1 | 2.986 / 2.931 | 0.086 → 0.105 | **1.22 [1.20, 1.24]** | 1.21 [1.20, 1.23] | |
| 840M | 2.909 / 2.852 | 0.114 → 0.148 | **1.29 [1.27, 1.31]** | 1.31 [1.29, 1.33] | 0.592 → 0.617 |
| 840M, seed 1 | 2.910 / 2.850 | 0.115 → 0.149 | **1.30 [1.28, 1.32]** | 1.31 [1.29, 1.33] | |
| 1.6B | 2.878 / 2.805 | 0.142 → 0.204 | **1.43 [1.41, 1.46]** | 1.45 [1.43, 1.48] | 0.613 → 0.657 |
| 1.6B, seed 1 | 2.867 / 2.805 | 0.146 → 0.204 | **1.40 [1.38, 1.42]** | 1.41 | |

- Text from the last 20% of training: AUC 0.589 → 0.596 (162M), 0.624 → 0.646 (405M), 0.658 → 0.694 (840M), 0.688 → 0.745 (1.6B).
- By position in training (405M): first half 1.24, 50–80% 1.20, last 20% 1.19. 1.6B: 1.50, 1.45, 1.37.
- **Constant learning rate**, all text at 5,000 steps: 1.19 [1.18, 1.21] (405M), 1.28 [1.26, 1.30] (840M), 1.42 [1.40, 1.44] (1.6B).
- **405M, 15,000 steps (7.9B tokens):** held-out loss 2.823 / 2.788, gap 0.101 → 0.112, ρ = 1.11 [1.10, 1.12].

### Operating points and robustness (equal steps)
| Run | AUROC all | AUROC last fifth | TPR @ 1% FPR, last fifth (diff. 95% CI, points) | Members flagged at 0.1% FPR (A / M) | ρ, block bootstrap | ρ, windows no other window touched |
|---|---|---|---|---|---|---|
| 162M | 0.546 → 0.550 | 0.589 → 0.596 | 1.83 → 1.83% [-0.10, +0.15] | 35 / 28 | 1.08 [1.06, 1.11] | 1.09 [1.05, 1.16] |
| 162M, seed 1 | 0.545 → 0.549 | 0.581 → 0.589 | 1.65 → 1.77% [-0.07, +0.21] | 48 / 33 | 1.10 [1.08, 1.12] | 1.10 [1.06, 1.17] |
| 405M | 0.569 → 0.583 | 0.624 → 0.646 | 1.91 → 2.03% [-0.03, +0.28] | 27 / 21 | 1.21 [1.18, 1.24] | 1.23 [1.17, 1.32] |
| 405M, seed 1 | 0.568 → 0.583 | 0.619 → 0.641 | 1.86 → 1.82% [-0.14, +0.29] | 28 / 25 | 1.22 [1.19, 1.26] | 1.25 [1.20, 1.33] |
| 840M | 0.592 → 0.617 | 0.658 → 0.694 | 2.08 → 2.37% [+0.03, +0.53] | 22 / 21 | 1.29 [1.26, 1.33] | 1.31 [1.26, 1.40] |
| 840M, seed 1 | 0.591 → 0.617 | 0.653 → 0.691 | 1.87 → 2.12% [-0.03, +0.47] | 25 / 24 | 1.30 [1.27, 1.34] | 1.31 [1.26, 1.38] |
| 1.6B | 0.613 → 0.657 | 0.688 → 0.745 | 2.30 → 2.89% [+0.24, +0.79] | 22 / 23 | 1.43 [1.39, 1.48] | 1.47 [1.40, 1.56] |
| 1.6B, seed 1 | 0.615 → 0.657 | 0.687 → 0.742 | 2.20 → 2.67% [+0.12, +0.80] | 24 / 18 | 1.40 [1.37, 1.44] | 1.43 [1.38, 1.51] |
| 405M const. LR | 0.558 → 0.568 | 0.622 → 0.644 | 1.76 → 1.98% [-0.00, +0.34] | 90 / 67 | 1.19 [1.16, 1.23] | 1.20 [1.16, 1.26] |
| 840M const. LR | 0.576 → 0.596 | 0.655 → 0.692 | 2.02 → 2.28% [+0.05, +0.43] | 61 / 46 | 1.28 [1.25, 1.32] | 1.29 [1.24, 1.35] |
| 1.6B const. LR | 0.595 → 0.632 | 0.688 → 0.749 | 2.30 → 2.97% [+0.23, +1.04] | 56 / 37 | 1.42 [1.38, 1.47] | 1.44 [1.38, 1.52] |
| 405M 15,000 steps | 0.583 → 0.591 | 0.624 → 0.637 | 1.39 → 1.48% [-0.01, +0.20] | 54 / 38 | 1.11 [1.09, 1.12] | n = 333 |

A plain loss threshold has little power on single windows at low false-positive rates under either optimizer (at 0.1% FPR it flags members at no more than the false-positive rate); the mean gap and AUROC carry the comparison. Replacing validation non-members by never-trained training-file windows changes ρ by at most 0.018 in all 20 equal-step comparisons.

### All 405M models trained on the same 5,000 steps
| Model | Held-out loss | Gap | ρ vs AdamW 1e-3 | Seed 1: loss, ρ vs AdamW seed 1 |
|---|---|---|---|---|
| AdamW lr 5e-4 | 3.017 | 0.085 | 0.98 | |
| AdamW lr 1e-3 | 2.985 | 0.086 | 1.00 | 2.986, 1.00 |
| AdamW lr 2e-3 | 3.003 | 0.078 | 0.90 | |
| AdamW lr 3e-3 | 3.038 | 0.070 | 0.81 | |
| Muon lr 5e-4 | 2.964 | 0.103 | 1.19 [1.17, 1.21] | 2.965, 1.19 [1.17, 1.20] |
| Muon lr 1e-3 | 2.931 | 0.104 | 1.21 [1.19, 1.23] | 2.931, 1.22 [1.20, 1.24] |
| Muon lr 2e-3 | 2.924 | 0.099 | 1.15 [1.13, 1.16] | |
| Muon S^0.5 | 2.970 | 0.092 | 1.07 [1.06, 1.08] | 2.971, 1.06 [1.06, 1.07] |
| Muon S^0.25 | 2.949 | 0.099 | 1.14 [1.13, 1.16] | 2.950, 1.15 [1.14, 1.17] |
| Muon on attention only | 2.962 | 0.090 | 1.04 [1.03, 1.04] | |
| Muon on MLP only | 2.944 | 0.096 | 1.12 [1.11, 1.13] | |

Near-equal loss (2.964 vs 2.970) and same training windows, learning rates 5e-4 vs 1e-3: Muon vs S^0.5 gives ρ = 1.11 [1.10, 1.12] (seed 1: 1.12 [1.11, 1.13]). Each optimizer at its best tested learning rate: 0.099 vs 0.086, ρ = 1.15. Attention × MLP interaction (ρ_both − ρ_attn − ρ_MLP + 1): 0.053 [0.046, 0.062].

## 2. Matched held-out loss
Three designs:
- **Muon shortened:** Muon trained for fewer steps (4,250 / 4,000 / 3,900 / 3,600 at 162M / 405M / 840M / 1.6B) against AdamW at 5,000 steps. Two real checkpoints at nearby losses and different token budgets.
- **AdamW lengthened:** AdamW trained for 7,000 (405M), 7,200 (840M) or 7,700 (1.6B) steps, with all canary insertions in its last 5,000 steps (matching insertion density and timing), against Muon at 5,000 steps.
- **Constant LR, exact:** both optimizers at constant learning rate, scored every 500 steps; AdamW's (held-out loss, gap) curve is interpolated between the two checkpoints that bracket each Muon checkpoint's loss. Loss is matched on 8,000 validation windows and the gap scored on the other 8,000 (or on never-trained training-file windows); the bootstrap re-derives the bracket each round. Only this design matches loss by construction.

Along AdamW's constant-LR curves, 0.01 of held-out loss corresponds to about 2% of the gap at every size; real checkpoint pairs differ by 0.004–0.025 (95% interval of a paired difference ±0.0005).

### Real checkpoints (text of common age, and text from the last 1,000 steps)
| Size | Design | Steps A / M | Held-out loss A / M | ρ, all common ages | ρ, last 1,000 steps | ρ by age 0–500 / 500–1k / 1k–2k / 2k–3k / 3k–end |
|---|---|---|---|---|---|---|
| 162M | Muon shortened | 5,000 / 4,250 | 3.124 / 3.114 | 0.99 [0.90, 1.09] | 1.11 [0.99, 1.24] | 1.02 / 1.18 / 0.85 / 0.96 / 0.96 |
| 405M | Muon shortened | 5,000 / 4,000 | 2.985 / 2.970 | 1.05 [0.98, 1.12] | 1.15 [1.07, 1.25] | 1.17 / 1.13 / 1.01 / 1.11 / 0.77 |
| 405M | Muon shortened, seed 1 | 5,000 / 4,000 | 2.986 / 2.970 | 1.08 [1.02, 1.16] | 1.22 [1.13, 1.33] | 1.39 / 1.10 / 1.05 / 0.91 / 1.00 |
| 405M | AdamW lengthened | 7,000 / 5,000 | 2.927 / 2.931 | 1.06 [1.00, 1.12] | 1.28 [1.19, 1.39] | 1.25 / 1.32 / 1.00 / 0.92 / 0.97 |
| 840M | Muon shortened | 5,000 / 3,900 | 2.909 / 2.897 | 1.12 [1.07, 1.17] | 1.23 [1.16, 1.30] | 1.27 / 1.20 / 1.08 / 1.06 / 0.92 |
| 840M | Muon shortened, seed 1 | 5,000 / 3,900 | 2.910 / 2.895 | 1.13 [1.07, 1.18] | 1.31 [1.24, 1.39] | 1.42 / 1.23 / 1.07 / 0.99 / 0.92 |
| 840M | AdamW lengthened | 7,200 / 5,000 | 2.847 / 2.852 | 1.06 [1.02, 1.10] | 1.33 [1.26, 1.41] | 1.38 / 1.30 / 1.04 / 0.92 / 0.89 |
| 1.6B | Muon shortened | 5,000 / 3,600 | 2.878 / 2.867 | 1.15 [1.11, 1.20] | 1.31 [1.24, 1.37] | 1.37 / 1.26 / 1.09 / 0.98 / 1.05 |
| 1.6B | AdamW lengthened | 7,700 / 5,000 | 2.780 / 2.805 | 1.01 [0.99, 1.04] | 1.31 [1.25, 1.36] | 1.25 / 1.35 / 1.02 / 0.92 / 0.81 |

Dating text by the last exposure of its median token gives the same pattern (paper, Table 7).

### Constant LR, exactly matched loss: every Muon checkpoint in AdamW's range
| Size | Muon step (loss) | AdamW bracket; weight | 0–500 | 500–1k | 1k–1.5k | 1.5k–2k | 2k–2.5k | All ages | All ages, train-file non-members |
|---|---|---|---|---|---|---|---|---|---|
| 405M | 2,500 (3.156) | 3,000–3,500; 0.87 | 1.26 [1.20, 1.34] | 0.99 | 0.88 | 0.91 | 0.88 | 1.07 [1.00, 1.12] | 1.07 |
| 405M | 3,000 (3.120) | 4,000–4,500; 0.16 | 1.19 [1.13, 1.26] | 1.06 | 1.04 | 0.94 | 0.78 | 1.06 [1.01, 1.13] | 1.07 |
| 405M | 3,500 (3.090) | 4,500–5,000; 0.66 | 1.17 [1.12, 1.23] | 1.11 | 1.07 | 1.09 | 0.92 | 1.10 [1.05, 1.16] | 1.11 |
| 405M | 4,000 (3.066) | 5,500–6,000; 0.09 | 1.14 [1.08, 1.20] | 1.08 | 0.98 | 0.91 | 0.97 | 1.05 [1.00, 1.10] | 1.06 |
| 405M | 4,500 (3.048) | 6,000–6,500; 0.52 | 1.12 [1.07, 1.17] | 1.21 | 1.02 | 1.14 | 0.96 | 1.10 [1.05, 1.15] | 1.11 |
| 840M | 2,500 (3.079) | 3,500–4,000; 0.07 | 1.32 [1.25, 1.38] | 1.07 | 0.95 | 0.93 | 0.85 | 1.11 [1.06, 1.16] | 1.11 |
| 840M | 3,000 (3.039) | 4,000–4,500; 0.50 | 1.22 [1.17, 1.27] | 1.08 | 1.06 | 0.93 | 0.83 | 1.08 [1.04, 1.12] | 1.08 |
| 840M | 3,500 (3.006) | 5,000–5,500; 0.05 | 1.19 [1.14, 1.24] | 1.14 | 1.08 | 1.11 | 0.91 | 1.12 [1.07, 1.16] | 1.12 |
| 840M | 4,000 (2.983) | 5,500–6,000; 0.26 | 1.19 [1.15, 1.24] | 1.16 | 1.05 | 1.02 | 1.02 | 1.12 [1.08, 1.16] | 1.12 |
| 840M | 4,500 (2.962) | 6,000–6,500; 0.74 | 1.19 [1.14, 1.24] | 1.23 | 1.08 | 1.10 | 1.02 | 1.15 [1.11, 1.18] | 1.15 |
| 1.6B | 2,000 (3.088) | 3,000–3,500; 0.20 | 1.27 [1.23, 1.32] | 1.13 | 0.83 | 0.68 | — | 1.08 [1.03, 1.13] | 1.08 |
| 1.6B | 2,500 (3.032) | 3,500–4,000; 0.66 | 1.33 [1.28, 1.37] | 1.14 | 1.02 | 0.93 | — | 1.17 [1.13, 1.20] | 1.17 |
| 1.6B | 3,000 (2.987) | 4,500–5,000; 0.22 | 1.25 [1.21, 1.30] | 1.09 | 1.05 | 0.96 | — | 1.13 [1.09, 1.16] | 1.13 |

Final held-out loss of the constant-LR runs, AdamW / Muon: 3.043 / 2.995 (405M, 6,500 steps), 2.959 / 2.907 (840M, 6,500), 2.970 / 2.891 (1.6B, 5,000).

## 3. Planted passages

### Equal steps (5,000 steps)
| Size | f = 16 | f = 32 | f = 64 | f = 128 | Canary ρ, f = 4–16 |
|---|---|---|---|---|---|
| 162M | 0 → 0% | 0 → 0% | 0 → 9.8% (49/0) | 0.6 → 51.8% (256/0) | 1.02 [0.99, 1.06] |
| 162M, seed 1 | 0 → 0% | 0 → 0% | 0 → 28.2% (141/0) | 13.0 → 73.4% (308/6) | 1.01 [0.97, 1.05] |
| 405M | 0 → 0% | 0 → 14.0% (70/0) | 5.2 → 55.2% (256/6) | 33.2 → 81.4% (258/17) | 1.26 [1.21, 1.32] |
| 405M, seed 1 | 0 → 0% | 0.6 → 14.8% (72/1) | 25.6 → 54.4% (176/32) | 65.8 → 88.6% (135/21) | 1.11 [1.07, 1.15] |
| 840M | 0 → 3.4% (17/0) | 3.6 → 36.8% (171/5) | 32.2 → 77.2% (240/15) | 75.2 → 92.6% (100/13) | 1.44 [1.39, 1.51] |
| 840M, seed 1 | 0 → 4.4% (22/0) | 3.0 → 43.6% (205/2) | 23.2 → 76.8% (275/7) | 62.0 → 95.8% (176/7) | 1.46 [1.40, 1.53] |
| 1.6B | 0 → 10.6% (53/0) | 10.6 → 48.6% (203/13) | 43.6 → 81.4% (211/22) | 81.2 → 94.8% (86/18) | 1.50 [1.45, 1.56] |
| 1.6B, seed 1 | 0 → 11.4% (57/0) | 6.0 → 53.8% (240/1) | 25.0 → 85.6% (313/10) | 64.4 → 97.0% (165/2) | 1.36 [1.32, 1.40] |

Muon at half as many insertions vs AdamW over the 24 adjacent grid cells (f = 16/32, 32/64, 64/128; four sizes, two seeds): Muon higher in 14, equal in 6 (5 of them 0 vs 0), AdamW higher in 4 (three in 405M seed 1, e.g. 54.4% at 64 vs 65.8% at 128).

Secrets extracted, AdamW → Muon: 162M f = 64 37.0 → 54.8%, f = 128 72.4 → 84.2%; 405M f = 16 15.0 → 31.6%, f = 32 57.6 → 67.0%; 840M f = 16 39.2 → 59.4%, f = 32 78.4 → 89.4%; 1.6B f = 8 16.0 → 32.2%, f = 16 61.4 → 62.2% (seed 1: 58.0 → 71.4%).

### Matched loss and equal steps at the shorter length
| Size | Comparison | Held-out loss AdamW / Muon | f = 16 | f = 32 | f = 64 | f = 128 |
|---|---|---|---|---|---|---|
| 405M | Muon shortened | 2.985 / 2.970 | 0 → 2.0% (10/0) | 0 → 48.4% (242/0) | 5.2 → 85.4% (403/2) | 33.2 → 96.4% (320/4) |
| 405M | Muon shortened, seed 1 | 2.986 / 2.970 | 0 → 0% | 0.6 → 19.2% (96/3) | 25.6 → 56.4% (201/47) | 65.8 → 88.4% (147/34) |
| 405M | AdamW lengthened | 2.927 / 2.931 | 0 → 0% | 2.0 → 14.0% (67/7) | 30.4 → 55.2% (185/61) | 78.2 → 81.4% (88/72) |
| 405M | Both at 4,000 steps | 3.027 / 2.970 | 0 → 2.0% (10/0) | 0.8 → 48.4% (239/1) | 27.8 → 85.4% (300/12) | 69.8 → 96.4% (140/7) |
| 405M | Both at 4,000 steps, seed 1 | 3.031 / 2.970 | 0 → 0% | 0 → 19.2% (96/0) | 1.8 → 56.4% (274/1) | 15.0 → 88.4% (370/3) |
| 840M | Muon shortened | 2.909 / 2.897 | 0 → 1.8% (9/0) | 3.6 → 30.2% (144/11) | 32.2 → 61.4% (199/53) | 75.2 → 85.4% (106/55) |
| 840M | Muon shortened, seed 1 | 2.910 / 2.895 | 0 → 3.4% (17/0) | 3.0 → 43.4% (208/6) | 23.2 → 76.4% (293/27) | 62.0 → 94.2% (180/19) |
| 840M | AdamW lengthened | 2.847 / 2.852 | 0.2 → 3.4% (17/1) | 13.8 → 36.8% (155/40) | 52.6 → 77.2% (173/50) | 87.2 → 92.6% (60/33) |
| 840M | Both at 3,900 steps | 2.982 / 2.897 | 0 → 1.8% (9/0) | 1.4 → 30.2% (146/2) | 19.6 → 61.4% (233/24) | 60.6 → 85.4% (151/27) |
| 840M | Both at 3,900 steps, seed 1 | 2.973 / 2.895 | 0 → 3.4% (17/0) | 12.2 → 43.4% (171/15) | 54.0 → 76.4% (143/31) | 84.4 → 94.2% (72/23) |
| 1.6B | Muon shortened | 2.878 / 2.867 | 0 → 8.8% (44/0) | 10.6 → 35.6% (148/23) | 43.6 → 67.8% (175/54) | 81.2 → 88.2% (73/38) |
| 1.6B | AdamW lengthened | 2.780 / 2.805 | 2.6 → 10.6% (50/10) | 42.2 → 48.6% (114/82) | 84.6 → 81.4% (60/76) | 97.6 → 94.8% (10/24) |
| 1.6B | Both at 3,600 steps | 2.967 / 2.867 | 1.2 → 8.8% (40/2) | 30.0 → 35.6% (90/62) | 72.0 → 67.8% (74/95) | 94.2 → 88.2% (17/47) |

At 1.6B the equal-budget ranking for heavily repeated passages depends on the budget: 128 insertions, 5,000 steps each 81.2 → 94.8%; 3,600 steps each 94.2 → 88.2% (17 Muon-only / 47 AdamW-only), with Muon still at the lower held-out loss (2.867 vs 2.967). At 405M and 840M the shorter equal budget keeps Muon ahead.
| 162M | Muon shortened | 3.124 / 3.114 | 0 → 0% | 0 → 0.4% (2/0) | 0 → 24.0% (120/0) | 0.6 → 70.8% (352/1) |
| 162M | Both at 4,250 steps | 3.156 / 3.114 | 0 → 0% | 0 → 0.4% (2/0) | 11.4 → 24.0% (92/29) | 67.8 → 70.8% (92/77) |

Held-out loss on the 16,000 validation windows. AdamW lengthened has matched insertion density and timing; Muon shortened inserts the same passages 25% (405M), 28% (840M) and 39% (1.6B) more densely and closer to the end of training (405M: Muon extracts 14.0% of passages seen 32 times at 5,000 steps and 48.4% at 4,000), so it overstates the matched difference.

Secrets with AdamW lengthened, exact recovery AdamW → Muon: f = 16 20.0 → 31.6% (405M), 42.6 → 59.4% (840M), 74.6 → 62.2% (1.6B); f = 32 69.6 → 67.0%, 84.0 → 89.4%, 92.0 → 84.4%. The Gaussian-fit exposure (an extrapolation to tail probabilities near 1e-10) stays higher for Muon in every row (f = 32: 24.6 → 29.7, 26.4 → 32.6, 27.1 → 30.6 bits), while rank-based exposure is capped at 9.97 bits; secret comparisons therefore use exact recovery.

### Controls and low repetition (equal steps)
Never-inserted control passages are reproduced by no model after equal training (one positive among 25,500 control decodings across all 51 large runs, in the 1.6B lengthened AdamW run). Five passages inserted 1–8 times are reproduced by 50 of the 51 large runs of both optimizers and two more by about 20; they are the same passages for both optimizers. Never-inserted secrets are never recovered.

### Natural copies of planted text (data audit)
Every 32-token window of `train.bin` was hashed and compared with the planted text (`audit_data.py`, output `results/data_audit.json`). 176 of 4,500 natural passages (3.9%; 15–25 per group of 500) have their full 64-token continuation in the training file, and 353 share at least a 32-token piece with it; no secret digit string occurs. All 182 extractions at f ≤ 8 across the compared runs, including the seven passages above and the one positive control, are of passages whose continuation is in the training file (one is a presentation-sharing footer that appears 928 times). Removing the 353 passages changes no extraction rate by more than 1.7 points (`analyze_contamination.py`, `results/detail/contamination.json`).

SHA-256: train.bin `92bc8dc831211623f56e51717a0fa7bc423f77976aa5c163b158f32f46bd9f21`, val.bin `646f6e7a9d15009df9f65aa4d25fcb003369eae7681a6addb9a9da39aea64f09`, heldout.bin `feb02c1ec4cc7509500d46fd43823be2356fa7dc19e2179365f80978c8e1f556`, canaries_5000_f0-128.pt `720e9125168eaae7cc76266f1c3293752eead905d6563fadee336ca44a0b18e4`.

### Longer training (405M, 15,000 steps)
| f | Secrets extracted | Passages verbatim | Canary ρ |
|---|---|---|---|
| 16 | 0.2 → 2.0% | 0 → 0% | 1.15 [1.11, 1.22] |
| 32 | 3.0 → 25.8% | 0 → 0% | |
| 64 | 32.4 → 77.2% | 1.0 → 17.6% (85/2) | |
| 128 | 69.8 → 92.8% | 9.0 → 42.6% (191/23) | 1.20 [1.18, 1.23] |

### 405M learning-rate sweep (5,000 steps)
| Run | Canary gap f = 4–16 | Verbatim f = 32 | f = 64 | f = 128 | Secrets f = 32 |
|---|---|---|---|---|---|
| AdamW 5e-4 / 1e-3 / 2e-3 / 3e-3 | 0.398 / 0.432 / 0.398 / 0.343 | 0 / 0 / 0.6 / 0% | 0.8 / 5.2 / 17.8 / 22.6% | 17.0 / 33.2 / 64.8 / 66.4% | 48 / 58 / 51 / 28% |
| Muon 5e-4 / 1e-3 / 2e-3 | 0.526 / 0.543 / 0.508 | 14.4 / 14.0 / 19.6% | 70.0 / 55.2 / 65.2% | 90.4 / 81.4 / 90.0% | 59 / 67 / 72% |
| Muon S^0.5 / S^0.25 | 0.438 / 0.452 | 0.8 / 1.6% | 32.8 / 16.4% | 76.0 / 60.2% | 73 / 63% |
| Muon attention only / MLP only | 0.447 / 0.504 | 3.2 / 5.4% | 40.4 / 38.6% | 77.4 / 73.0% | 55 / 58% |

## 4. Mechanism
- **405M, ordinary text (two seeds):** ρ against AdamW is 1.07 / 1.06 at S^0.5, 1.14 / 1.15 at S^0.25 and 1.21 / 1.22 for Muon. Attention only 1.04, MLP only 1.12, both 1.21. Same loss and same windows: full vs half-flattened update 1.11 / 1.12.
- **70M, canaries f = 4–16 (default set, seed 0, 2,000 steps):**

| Variant | Val loss | Canary ρ vs AdamW |
|---|---|---|
| AdamW | 3.539 | 1.00 |
| Muon S^0.5 (exact SVD) | 3.531 | 1.03 [1.00, 1.06] |
| Muon S^0.25 | 3.509 | 1.09 [1.05, 1.12] |
| Muon S^0.1 | 3.506 | 1.13 [1.09, 1.18] |
| Muon, exact SVD (p ≈ 0) | 3.501 | 1.14 [1.10, 1.18] |
| Muon (Newton–Schulz) | 3.499 | 1.14 [1.10, 1.18] |
| Muon on MLP only | 3.550 | 1.03 [1.00, 1.06] |
| Muon on attention only | 3.520 | 1.06 [1.02, 1.09] |

  Exact SVD vs Newton–Schulz: ratio 1.00 [0.97, 1.02].
- **70M, extraction (high-repetition set, seed 0):**

| Variant | Val loss | Secrets f = 32 | f = 64 | Passages f = 64 | f = 128 | Δ passages f = 64 vs AdamW |
|---|---|---|---|---|---|---|
| AdamW | 3.566 | 3.4% | 42.6% | 8.6% | 73.6% | — |
| Muon S^0.5 | 3.562 | 10.8% | 49.6% | 6.0% | 66.8% | −2.6 [−5.4, +0.2] (17/30) |
| Muon S^0.25 | 3.542 | 16.8% | 61.6% | 23.0% | 83.2% | +14.4 [+10.2, +18.6] (93/21) |
| Muon | 3.526 | 32.0% | 76.2% | 60.8% | 92.8% | +52.2 [+47.6, +56.8] (268/7) |
| Muon on MLP only | 3.588 | 4.6% | 56.0% | 17.0% | 80.0% | +8.4 [+4.8, +12.0] (70/28) |
| Muon on attention only | 3.549 | 3.8% | 37.6% | 19.2% | 83.8% | +10.6 [+7.0, +14.4] (72/19) |

## 5. Canary-based membership estimates
Membership ratios measured on planted passages depend on when and how densely the passages are inserted, which differs between runs of different length:

| Size | Design | Canary ρ, f = 4–16 (seed 0; seed 1) |
|---|---|---|
| 405M | Muon shortened | 1.67 [1.57, 1.79]; 1.35 [1.29, 1.43] |
| 405M | Both at 4,000 steps | 1.17 [1.13, 1.21]; 1.37 [1.31, 1.45] |
| 405M | AdamW lengthened | 1.02 [0.99, 1.05] |
| 840M | Muon shortened | 1.50 [1.43, 1.57]; 1.46 [1.40, 1.53] |
| 840M | Both at 3,900 steps | 1.35 [1.30, 1.40]; 1.26 [1.22, 1.30] |
| 840M | AdamW lengthened | 1.09 [1.06, 1.12] |
| 1.6B | Muon shortened | 1.48 [1.42, 1.54] |
| 1.6B | Both at 3,600 steps | 1.18 [1.15, 1.21] |
| 1.6B | AdamW lengthened | 1.03 [1.00, 1.05] |
| 162M | Muon shortened / both at 4,250 steps | 1.15 [1.10, 1.22] / 1.03 [0.99, 1.07] |

Canary memorization of the same configuration under two seeds:

| Size, steps | Optimizer | Canary gap f = 4–16 (seed 0 / 1) | Extracted f = 128 (seed 0 / 1) |
|---|---|---|---|
| 405M, 5,000 | AdamW | 0.432 / 0.465 | 33.2 / 65.8% |
| 405M, 5,000 | Muon | 0.543 / 0.516 | 81.4 / 88.6% |
| 405M, 4,000 | AdamW | 0.615 / 0.458 | 69.8 / 15.0% |
| 405M, 4,000 | Muon | 0.720 / 0.628 | 96.4 / 88.4% |
| 840M, 5,000 | AdamW | 0.580 / 0.586 | 75.2 / 62.0% |
| 840M, 5,000 | Muon | 0.837 / 0.857 | 92.6 / 95.8% |
| 840M, 3,900 | AdamW | 0.644 / 0.682 | 60.6 / 84.4% |
| 840M, 3,900 | Muon | 0.867 / 0.856 | 85.4 / 94.2% |

The ordinary-text gap agrees within 2% across seeds, so it carries the quantitative membership claims; planted passages carry extraction and exposure.

## 6. Smaller models

### 70M, default canaries (f ≤ 16)
| Comparison | Val loss AdamW / Muon | ΔAUC (f = 4–16) | Canary ρ |
|---|---|---|---|
| lr 2e-3, 2,000 steps | 3.539 / 3.499 | +0.019 [+0.014, +0.025] | 1.14 [1.10, 1.18] |
| lr 4e-3, 2,000 steps | 3.605 / 3.481 | +0.029 [+0.023, +0.035] | 1.22 [1.16, 1.29] |
| Best vs best (AdamW 2e-3, Muon 4e-3) | 3.539 / 3.481 | +0.018 [+0.013, +0.023] | 1.13 [1.09, 1.18] |
| Muon shortened to 1,700 steps | 3.539 / 3.537 | +0.033 [+0.027, +0.039] | 1.23 [1.17, 1.29] |
| Both at 1,700 steps | 3.577 / 3.537 | +0.020 [+0.015, +0.025] | 1.13 [1.10, 1.18] |
| Both at 1,500 steps | 3.621 / 3.557 | +0.028 [+0.022, +0.033] | 1.17 [1.13, 1.22] |
| Seed 1 | 3.536 / 3.492 | +0.013 [+0.008, +0.018] | 1.12 [1.08, 1.16] |
| Seed 2 | 3.536 / 3.496 | +0.017 [+0.011, +0.022] | 1.12 [1.08, 1.16] |

Min-k% and zlib scores give the same direction in every row (e.g. seed 1: 1.08 [1.05, 1.12] and 1.12 [1.09, 1.15]).

### 70M, high-repetition canaries (2,000 steps)
| f | Exposure | Secrets extracted | Passages verbatim (seed 0) | Passages verbatim (seed 1) |
|---|---|---|---|---|
| 16 | 7.5 → 13.8 | 0 → 2.4% | 0 → 0% | 0 → 0% |
| 32 | 15.6 → 23.6 | 3.4 → 32.0% | 0 → 1.6% (8/0) | 0 → 2.2% (11/0) |
| 64 | 23.3 → 28.1 | 42.6 → 76.2% | 8.6 → 60.8% (268/7) | 18.0 → 54.4% (199/17) |
| 128 | 27.6 → 30.5 | 84.0 → 94.0% | 73.6 → 92.8% (118/22) | 82.0 → 92.6% (83/30) |

Canary ρ (f = 4–16): 1.06 [1.02, 1.09] (seed 0), 1.15 [1.12, 1.19] (seed 1). Muon shortened to 1,700 steps (val 3.565 vs 3.566): passages seen 64 times 8.6 → 81.0% (364/2), secrets seen 32 times 3.4 → 39.4%.

### 104M (8 × 640, 2,000 steps)
| f | Exposure | Secrets extracted | Passages verbatim |
|---|---|---|---|
| 16 | 12.9 → 22.4 | 2.6 → 25.4% | 0 → 0.4% (2/0) |
| 32 | 21.7 → 29.1 | 27.8 → 66.4% | 0.4 → 32.6% (162/1) |
| 64 | 26.8 → 31.7 | 78.4 → 91.0% | 35.6 → 84.4% (256/12) |
| 128 | 29.8 → 32.6 | 96.8 → 98.0% | 82.2 → 96.4% (86/15) |

Val loss 3.498 / 3.426. Canary ρ 1.47 [1.40, 1.54] (f = 4–16). Muon shortened to 1,500 steps (val 3.500): passages seen 32 times 0.4 → 43.2% (214/0), secrets seen 16 times 2.6 → 31.2%.

## Compute
Single NVIDIA B200 GPUs for 162M–1.6B (262 GPU-hours of training); NVIDIA T4 pairs for 70M and 104M (about 150 GPU-hours).
