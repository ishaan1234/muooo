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
| 840M | 2.909 / 2.852 | 0.115 → 0.148 | **1.29 [1.27, 1.31]** | 1.31 [1.29, 1.33] | 0.592 → 0.617 |
| 840M, seed 1 | 2.910 / 2.850 | 0.115 → 0.149 | **1.30 [1.28, 1.32]** | 1.31 [1.29, 1.33] | |
| 1.6B | 2.878 / 2.805 | 0.142 → 0.204 | **1.43 [1.41, 1.46]** | 1.45 [1.43, 1.48] | 0.613 → 0.657 |
| 1.6B, seed 1 | 2.867 / 2.805 | 0.146 → 0.204 | **1.40 [1.38, 1.42]** | 1.41 | |

- Text from the last 20% of training: AUC 0.589 → 0.596 (162M), 0.624 → 0.646 (405M), 0.658 → 0.694 (840M), 0.688 → 0.745 (1.6B).
- By position in training (405M): first half 1.24, 50–80% 1.20, last 20% 1.19. 1.6B: 1.50, 1.45, 1.37.
- **Constant learning rate** (text of the last 2,500 steps; 2,000 at 1.6B), ratio at 5,000 steps: 1.19 (405M), 1.27 (840M), 1.40 (1.6B); across all checkpoints 1.18–1.29, 1.27–1.40, 1.40–1.61.
- **405M, 15,000 steps (7.9B tokens):** held-out loss 2.823 / 2.788, gap 0.101 → 0.112, ρ = 1.11 [1.10, 1.12].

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

Same loss and same training windows: Muon lr 5e-4 vs S^0.5 gives ρ = 1.11 [1.10, 1.12] (seed 1: 1.12 [1.11, 1.13]).

## 2. Matched held-out loss
Three designs, comparing text of the same age:
- **Muon shortened:** Muon trained for fewer steps (4,250 / 4,000 / 3,900 / 3,600 at 162M / 405M / 840M / 1.6B) against AdamW at 5,000 steps.
- **AdamW lengthened:** AdamW trained for 7,000 (405M), 7,200 (840M) or 7,700 (1.6B) steps, with all canary insertions in its last 5,000 steps, against Muon at 5,000 steps.
- **Constant LR, exact:** both optimizers at constant learning rate, scored every 500 steps; AdamW's (held-out loss, gap) curve is interpolated to exactly Muon's loss, and text of the same age before each checkpoint is compared.

| Size | Design | Held-out loss AdamW / Muon | Gap AdamW → Muon | ρ [95% CI] |
|---|---|---|---|---|
| 162M | Muon shortened | 3.124 / 3.114 | 0.064 → 0.063 | 0.99 [0.90, 1.09] |
| 405M | Muon shortened | 2.985 / 2.970 | 0.097 → 0.102 | 1.05 [0.99, 1.12] |
| 405M, seed 1 | Muon shortened | 2.986 / 2.970 | 0.097 → 0.105 | **1.08 [1.02, 1.16]** |
| 405M | AdamW lengthened | 2.927 / 2.931 | 0.099 → 0.104 | 1.06 [1.00, 1.12] |
| 405M | Constant LR (Muon step 4,500) | 3.048 / 3.048 | 0.108 → 0.119 | **1.10 [1.06, 1.15]** |
| 840M | Muon shortened | 2.909 / 2.897 | 0.130 → 0.145 | **1.12 [1.06, 1.17]** |
| 840M, seed 1 | Muon shortened | 2.910 / 2.895 | 0.130 → 0.146 | **1.13 [1.08, 1.18]** |
| 840M | AdamW lengthened | 2.847 / 2.852 | 0.140 → 0.148 | **1.06 [1.01, 1.09]** |
| 840M | Constant LR (Muon step 4,500) | 2.964 / 2.964 | 0.145 → 0.166 | **1.14 [1.10, 1.18]** |
| 1.6B | Muon shortened | 2.878 / 2.867 | 0.168 → 0.194 | **1.15 [1.11, 1.20]** |
| 1.6B | AdamW lengthened (AdamW 0.024 lower loss) | 2.780 / 2.805 | 0.201 → 0.204 | 1.01 [0.99, 1.04] |
| 1.6B | Constant LR (Muon step 3,000) | 2.988 / 2.988 | 0.179 → 0.202 | **1.13 [1.10, 1.16]** |

### By age of the text (constant LR, exactly matched loss)
| Size | Muon checkpoint (loss) ≈ AdamW step | Age 0–500 | 500–1,000 | 1,000–2,000 | 2,000–2,500 | All ages |
|---|---|---|---|---|---|---|
| 405M | 2,500 (3.156) ≈ 3,437 | 1.26 [1.20, 1.34] | 0.99 | 0.89 | 0.88 | 1.07 [1.01, 1.13] |
| 405M | 3,000 (3.120) ≈ 4,086 | 1.19 [1.13, 1.26] | 1.06 | 1.00 | 0.79 | 1.06 [1.01, 1.13] |
| 405M | 3,500 (3.090) ≈ 4,819 | 1.17 [1.12, 1.23] | 1.10 | 1.07 | 0.92 | 1.10 [1.05, 1.15] |
| 405M | 4,000 (3.067) ≈ 5,541 | 1.14 [1.08, 1.20] | 1.08 | 0.95 | 0.97 | 1.05 [1.00, 1.10] |
| 405M | 4,500 (3.048) ≈ 6,266 | 1.12 [1.07, 1.17] | 1.21 [1.12, 1.33] | 1.07 | 0.96 | 1.10 [1.06, 1.15] |
| 840M | 2,500 (3.079) ≈ 3,535 | 1.32 [1.25, 1.38] | 1.07 | 0.94 | 0.85 | 1.11 [1.06, 1.16] |
| 840M | 3,000 (3.040) ≈ 4,246 | 1.22 [1.17, 1.27] | 1.08 | 1.00 | 0.82 | 1.08 [1.04, 1.12] |
| 840M | 3,500 (3.007) ≈ 5,009 | 1.19 [1.14, 1.24] | 1.14 | 1.09 | 0.90 | 1.11 [1.08, 1.15] |
| 840M | 4,000 (2.985) ≈ 5,616 | 1.19 [1.15, 1.24] | 1.16 | 1.03 | 1.01 | 1.11 [1.08, 1.15] |
| 840M | 4,500 (2.964) ≈ 6,354 | 1.19 [1.14, 1.23] | 1.23 [1.16, 1.31] | 1.09 | 1.01 | 1.14 [1.10, 1.18] |
| 1.6B | 2,000 (3.088) ≈ 3,102 | 1.27 [1.23, 1.32] | 1.13 | 0.76 | — | 1.08 [1.04, 1.12] |
| 1.6B | 2,500 (3.032) ≈ 3,838 | 1.33 [1.29, 1.37] | 1.14 | 0.98 | — | 1.17 [1.13, 1.21] |
| 1.6B | 3,000 (2.988) ≈ 4,605 | 1.25 [1.21, 1.29] | 1.09 | 1.01 | — | 1.13 [1.10, 1.16] |

Final held-out loss of the constant-LR runs, AdamW / Muon: 3.043 / 2.995 (405M, 6,500 steps), 2.959 / 2.907 (840M, 6,500), 2.970 / 2.891 (1.6B, 5,000).

### By age of the text (schedule-based designs)
| Pair | 0–500 steps before end | 500–1,000 | 1,000–2,000 | 2,000–3,600 |
|---|---|---|---|---|
| 405M, AdamW lengthened | 1.25 | 1.32 | 1.00 | 0.94 |
| 840M, AdamW lengthened | 1.38 | 1.30 | 1.04 | 0.92 |
| 1.6B, AdamW lengthened | 1.25 [1.16, 1.35] | 1.35 [1.28, 1.42] | 1.02 | 0.86 (2,000–5,000) |
| 405M, Muon shortened | 1.17 | 1.13 | 1.01 | 1.04 |
| 840M, Muon shortened | 1.27 | 1.20 | 1.08 | 1.05 |
| 1.6B, Muon shortened | 1.37 | 1.26 | 1.09 | 1.00 |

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
| 1.6B, seed 1 | 0 → 11.4% (57/0) | 6.0 → 53.8% (240/1) | 25.0 → 85.6% (313/10) | 64.4 → 97.0% (165/2) | 1.36 |

Secrets extracted, AdamW → Muon: 162M f = 64 37.0 → 54.8%, f = 128 72.4 → 84.2%; 405M f = 16 15.0 → 31.6%, f = 32 57.6 → 67.0%; 840M f = 16 39.2 → 59.4%, f = 32 78.4 → 89.4%; 1.6B f = 8 16.0 → 32.2%, f = 16 61.4 → 62.2% (seed 1: 58.0 → 71.4%).

### Matched loss and equal steps at the shorter length
| Size | Comparison | Held-out loss* AdamW / Muon | f = 16 | f = 32 | f = 64 | f = 128 |
|---|---|---|---|---|---|---|
| 405M | Muon shortened | 2.951 / 2.945 | 0 → 2.0% (10/0) | 0 → 48.4% (242/0) | 5.2 → 85.4% (403/2) | 33.2 → 96.4% (320/4) |
| 405M | Muon shortened, seed 1 | 2.953 / 2.941 | 0 → 0% | 0.6 → 19.2% (96/3) | 25.6 → 56.4% (201/47) | 65.8 → 88.4% (147/34) |
| 405M | AdamW lengthened | 2.900 / 2.906 | 0 → 0% | 2.0 → 14.0% (67/7) | 30.4 → 55.2% (185/61) | 78.2 → 81.4% (88/72) |
| 405M | Both at 4,000 steps | 2.995 / 2.945 | 0 → 2.0% (10/0) | 0.8 → 48.4% (239/1) | 27.8 → 85.4% (300/12) | 69.8 → 96.4% (140/7) |
| 405M | Both at 4,000 steps, seed 1 | 2.997 / 2.941 | 0 → 0% | 0 → 19.2% (96/0) | 1.8 → 56.4% (274/1) | 15.0 → 88.4% (370/3) |
| 840M | Muon shortened | 2.880 / 2.878 | 0 → 1.8% (9/0) | 3.6 → 30.2% (144/11) | 32.2 → 61.4% (199/53) | 75.2 → 85.4% (106/55) |
| 840M | Muon shortened, seed 1 | 2.880 / 2.861 | 0 → 3.4% (17/0) | 3.0 → 43.4% (208/6) | 23.2 → 76.4% (293/27) | 62.0 → 94.2% (180/19) |
| 840M | AdamW lengthened | 2.813 / 2.830 | 0.2 → 3.4% (17/1) | 13.8 → 36.8% (155/40) | 52.6 → 77.2% (173/50) | 87.2 → 92.6% (60/33) |
| 840M | Both at 3,900 steps | 2.951 / 2.878 | 0 → 1.8% (9/0) | 1.4 → 30.2% (146/2) | 19.6 → 61.4% (233/24) | 60.6 → 85.4% (151/27) |
| 840M | Both at 3,900 steps, seed 1 | 2.938 / 2.861 | 0 → 3.4% (17/0) | 12.2 → 43.4% (171/15) | 54.0 → 76.4% (143/31) | 84.4 → 94.2% (72/23) |
| 1.6B | Muon shortened | 2.853 / 2.847 | 0 → 8.8% (44/0) | 10.6 → 35.6% (148/23) | 43.6 → 67.8% (175/54) | 81.2 → 88.2% (73/38) |
| 1.6B | AdamW lengthened | 2.749 / 2.782 | 2.6 → 10.6% (50/10) | 42.2 → 48.6% (114/82) | 84.6 → 81.4% (60/76) | 97.6 → 94.8% (10/24) |
| 1.6B | Both at 3,600 steps | 2.939 / 2.847 | 1.2 → 8.8% (40/2) | 30.0 → 35.6% (90/62) | 72.0 → 67.8% (74/95) | 94.2 → 88.2% (17/47) |
| 162M | Muon shortened | 3.087 / 3.075 | 0 → 0% | 0 → 0.4% (2/0) | 0 → 24.0% (120/0) | 0.6 → 70.8% (352/1) |
| 162M | Both at 4,250 steps | 3.114 / 3.075 | 0 → 0% | 0 → 0.4% (2/0) | 11.4 → 24.0% (92/29) | 67.8 → 70.8% (92/77) |

\*Validation loss on 32 fixed windows (training log).

Secret exposure, AdamW lengthened vs Muon, f = 32: 24.6 → 29.7 bits (405M), 26.4 → 32.6 bits (840M), 27.1 → 30.6 bits (1.6B).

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
Single NVIDIA B200 GPUs for 162M–1.6B (about 260 GPU-hours of training); NVIDIA T4 pairs for 70M and 104M (about 150 GPU-hours).
