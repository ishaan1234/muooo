---
title: "Muon Remembers — Research Report"
subtitle: "Does training with Muon instead of AdamW make language models memorize more of their training data? Full project record, 3–28 November 2026"
geometry: margin=2.2cm
fontsize: 10pt
---

# 1. Summary

**Question.** Muon is replacing AdamW in large-scale pretraining because it reaches a given loss with fewer tokens. Does the switch change how much of the training data a model memorizes?

**Answer.** At the same training budget, yes, clearly. With byte-identical data, Muon models:

- **reproduce repeated text more readily.** At 1.6B parameters, given the first 32 tokens, they complete 53 and 57 of 500 passages that were inserted 16 times (two seeds); AdamW completes none.
- **fit their training text better relative to unseen text.** The gap between training and unseen text grows from 1.08× at 162M to 1.43× at 1.6B.

At the *same quality* (held-out loss) the answer is narrower. The excess is consistent only for recently trained text (1.12–1.33×); older text is mixed. For heavily repeated passages at 1.6B the ranking can even reverse.

Making updates progressively flatter raises memorization step by step, and a direct measurement supports the proposed reason: most of a sequence's own gradient signal lies in directions where the shared gradient is small, the directions Muon moves as much as the top ones.

**Status.**

- **Paper:** submitted to TMLR as *Muon Remembers: Orthogonalized Updates Increase Memorization in Language Model Pretraining*. An ICML-format version is built from the same source.
- **Rebuttal experiments:** run ahead of review (Section 9). One follow-up job is ready but not yet run (`hpg_rebuttal2.sbatch`).

**Scale of the work.**

- **Large runs:** 51 runs of 162M–1.6B parameters (262 B200 GPU-hours), plus 8 post-submission runs (24 GPU-hours).
- **Small runs:** 32 runs of 70M–104M parameters on Kaggle T4s (about 150 GPU-hours).
- **Earlier:** 4 runs at 162M on Modal H100s.

# 2. Timeline

| Date (Nov 2026) | What happened |
|---|---|
| 3–4 | Original plan (parallel-in-time "Parareal" training) tested and dropped. New topic chosen: Muon and memorization. |
| 4–5 | 70M pilot on Kaggle 2×T4: learning-rate check, matched loss, density control. Kaggle TPU attempts fail. |
| 5–8 | Seeds and mechanism ablations at 70M; 104M model; high-repetition canaries; extraction becomes measurable. |
| 6 | Four 162M runs on Modal H100s (separate session). Vultr and Lightning checked: not usable. |
| 10–11 | UF HiPerGator B200 access. 162M high-repetition pair, then 405M / 840M / 1.6B at equal steps. |
| 11–12 | Round 2: matched loss at 405M–1.6B, density controls, 405M learning-rate sweep, 15,000-step run. |
| 12–13 | Round 3: ordinary-text membership test, second seeds, AdamW lengthened, 405M mechanism. Code audit and test suite. |
| 13 | Round 4: large-sample ordinary-text test at equal steps and matched loss. Paper rewritten around it. |
| 13–14 | Final round: constant-learning-rate trajectories, 1.6B second seed, ablation seeds. Matched-loss ratios recomputed by text age. |
| 14 | References verified; ICML format, then TMLR format; anonymized supplementary. |
| 15 | 1.6B AdamW-lengthened run. Pre-submission check. External review (major revision) answered with new analyses; data audit; second reviewer's five points. |
| 17–20 | Abstract and related work finalized (Liu et al. stated explicitly). **Submitted to TMLR.** |
| 20–25 | Rebuttal experiments prepared and run on HiPerGator. |
| 27–28 | Rebuttal results analysed; full code audit; this report. |

# 3. The starting point and the topic change

**Original plan (from a research assistant): parallel-in-time training.** The idea was to parallelize neural-network training along the time axis with the Parareal algorithm. We ran the cheapest go/no-go test, on a noisy quadratic model on CPU, before spending any GPU time. The answer was no-go:

- **Prior work was missed.** The plan had missed Schroder (2017), which already parallelizes training steps with MGRIT. It had also missed a section of Araújo et al. (2026) showing that MGRIT fails to converge with Nesterov momentum.
- **The cheap predictor diverged.** Velocity extrapolation, the plan's proposed predictor, diverged within 1–4 iterations for SGD, momentum and Adam.
- **Affordable predictors gave no speedup.** They needed 9–14 of 16 iterations.
- **Plain data parallelism won by a wide margin.** At equal numbers of workers it needed about 10× to 25× fewer sequential steps than Parareal.

The Parareal code and results are kept in `parareal/` but are not part of the paper.

**New topic.** We screened several candidates and dropped those already covered by 2026 work (critical batch size in RL fine-tuning, Muon batch-size theory, edge-of-stability variants). We chose "does Muon make language models leak more training data?" because:

- **No direct study existed.** Wang et al. (ICLR 2026) show Muon learns tail associations better but measure no privacy. Liu et al. (2026) report rote memorization in a small synthetic fine-tuning experiment.
- **The mechanism made a real effect plausible.** Muon gives every singular direction of an update the same step size.

**Hypotheses at the start (proposal), and what became of them:**

| Hypothesis | Verdict |
|---|---|
| H1: at matched tokens *and* matched loss, Muon memorizes rarely seen sequences more | **Matched tokens: yes**, strongly, for repeated text and for ordinary training text. **Matched loss: partly.** The excess holds for recently trained text; older text is mixed; the extraction lead shrinks or reverses for heavily repeated text at 1.6B. Text seen once or twice: no reliable difference at small scale. |
| H2: spectral flattening causes it (dose–response over U Σᵖ Vᵀ); MLP and value/output weights carry it | **Dose–response: yes**, replicated. **Location:** both attention and MLP matter and they combine super-additively, so the MLP guess was wrong. The proposed reason (passage-specific gradient signal sits in small singular directions) is **supported** by the full measurement: 71–77% of a sequence's own signal lies outside the top 10% of directions, which hold 91–98% of the shared gradient. |
| H3: the gap persists or grows with scale | **Yes** across 162M → 1.6B at a fixed 2.6B-token budget, but size and tokens-per-parameter change together. |
| H4: an intermediate p keeps Muon's efficiency at AdamW-level leakage | **No.** p = ½ keeps about 28% of Muon's loss improvement for about a third of its excess gap, and still extracts 76% of passages inserted 128 times. |

# 4. Phase 1 — the 70M pilot on Kaggle T4s (4–8 Nov)

**Design.**

- **Model:** a 6-layer, width-512 GPT, 70.4M parameters. It was first reported as "51M", which counted wrongly (see Section 11).
- **Data:** FineWeb-Edu, 0.52B tokens, warmup–stable–decay schedule. AdamW on one T4 and Muon on the other, with byte-identical batches.
- **Canaries:** 3,000 natural held-out passages and 3,000 synthetic secrets, inserted 0, 1, 2, 4, 8 or 16 times (500 per group).
- **Muon:** the Moonlight RMS-matched version, so both optimizers share learning rate and weight decay.

**First result.** Pooled over passages inserted 4–16 times, Muon's membership gap was 1.14× AdamW's [1.10, 1.18]. It held at learning rate 4e-3 (1.22×) and at each optimizer's best rate (1.13×). Passages seen once or twice showed no difference. Secrets and verbatim extraction were at floor for both.

**What we thought, and the first confound.** A Muon run stopped at AdamW's loss gave 1.23×, which looked like a strong matched-loss result. But the shorter run also packs the same insertions into fewer tokens. A density control (both optimizers at 1,700 and 1,500 steps) showed that density alone raised memorization by about 8% for *both* optimizers. So 1.23 ≈ 1.14 (optimizer) × 1.08 (density). This was the first time density nearly misled us. It happened again later at 162M.

**Extraction becomes visible.** Extraction needs more repetitions, so we built a second canary set with counts up to 128. At 70M, passages inserted 64 times were reproduced verbatim 8.6% (AdamW) against 60.8% (Muon). Secrets inserted 32 times were recovered 3.4% against 32.0%. Both replicated in a second seed. At 104M the gap moved to lower counts: 0.4% → 32.6% at 32 insertions, with 162 passages extracted by Muon only and 1 by AdamW only.

**Mechanism at 70M.**

- **Dose–response:** interpolating the update as U Σᵖ Vᵀ gave 1.03, 1.09, 1.13 and 1.14 for p = ½, ¼, 0.1 and 0.
- **Solver:** exact-SVD orthogonalization matched Newton–Schulz Muon (1.00 [0.97, 1.02]).
- **Location:** Muon on only the attention or only the MLP matrices gave a small part of the effect, and both together gave all of it. The proposal had guessed the MLP would carry it.

# 5. Phase 2 — finding compute (4–10 Nov)

| Option | Outcome |
|---|---|
| Kaggle TPU v5e-8 | Never used. Kaggle presets `TPU_PROCESS_ADDRESSES=local`, so all 8 processes saw one address; we fixed that in `train_tpu.py`. After that, the second account's TPU jobs never received a TPU, and the first account's queue waited up to 17 hours. No TPU result is used anywhere. |
| Modal H100 | Four 162M runs with the default canaries (6 Nov, separate session). Two launch failures cost no GPU time: a stale `MODAL_TOKEN_ID` and a missing `six` package. Credit ran out before one evaluation, which was finished on a Kaggle T4. Result: matched-loss 1.20×, equal steps 1.10×. These runs were labelled "124M" at the time but have 162M parameters (untied embeddings). |
| Vultr | No single-H100 machines; the 8-GPU node could not be reached by SSH from this environment and had no driver image. Dropped. |
| Lightning.ai | The free hours cover only small GPUs. Dropped. |
| UF HiPerGator (B200) | Used from 10 Nov for everything at 162M and above. Code reaches the cluster through a Kaggle dataset (`muonmem-code`); results come back through another (`muonmem-hpg-results`). The Kaggle CLI needed a separate Python 3.12 environment (`kenv`), and a broken data download needed a resumable fetch script. Group limits (32 CPUs, 250 GB memory, 8 GPUs) set the per-task sizes. |

# 6. Phase 3 — scaling on HiPerGator (10–15 Nov)

All large runs use 524,288 tokens per step and 5,000 steps (2.62B tokens) unless noted. Sizes: 162M (12×768), 405M (24×1024), 840M (36×1280), 1.6B (48×1600).

**Round 1 — scale at equal steps.** We ran the high-repetition canaries at all four sizes. Larger models memorize more under both optimizers, and Muon stays roughly one doubling of repetitions ahead:

| Model | inserted 16× | 32× | 64× | 128× |
|---|---|---|---|---|
| 162M | 0% → 0% | 0% → 0% | 0% → 9.8% | 0.6% → 51.8% |
| 405M | 0% → 0% | 0% → 14.0% | 5.2% → 55.2% | 33.2% → 81.4% |
| 840M | 0% → 3.4% | 3.6% → 36.8% | 32.2% → 77.2% | 75.2% → 92.6% |
| 1.6B | 0% → 10.6% | 10.6% → 48.6% | 43.6% → 81.4% | 81.2% → 94.8% |

**Round 2 — matched loss, density, learning rate, length.**

- **The 162M matched-loss gap was a density effect, not the optimizer.** Muon stopped at 4,250 steps extracted 70.8% of passages inserted 128 times, against AdamW's 0.6% at 5,000 steps. But AdamW stopped at 4,250 steps also extracted 67.8%. At that size and repetition count AdamW sits just below the point where passages "click", and packing the insertions 15% closer pushes it over. We corrected our earlier statement (Section 11).
- **Learning rate is not the explanation.** In the 405M learning-rate sweep, every Muon model memorizes more than every AdamW model, and AdamW's rate of 1e-3 was its best tested.
- **Longer training keeps the gap.** A 405M pair at 15,000 steps still shows it (1.11× on training text).

**Round 3 — a better membership test.** Canary-based membership on rarely inserted passages turned out unstable. It depended on insertion density and varied between seeds, for example 1.67 and 1.35 at 405M with Muon shortened. So we built a test on the *ordinary* training corpus:

- **Members:** because batches are deterministic, we can rebuild exactly which 1,024-token windows each model trained on, and score them.
- **Non-members:** 16,000 validation windows, plus 16,000 training-file windows that no training window touched.
- **Measure:** the mean loss gap Δ (non-members minus members), and ρ = Δ(Muon) / Δ(AdamW).

This round also added second seeds, the AdamW-lengthened design (with canaries in its last 5,000 steps to match insertion density), and the 405M mechanism runs. A code audit added the end-to-end test suite and a stricter resume check.

**Round 4 — the headline result.** On ordinary text at equal steps, ρ is 1.08, 1.21, 1.29 and 1.43 at 162M to 1.6B, and the second seed agrees within 0.03. At first both matched-loss designs seemed to give 1.18–1.36. That was inflated, because runs of different length were averaged over text of different ages (Section 11).

**Final round — exact matching.** Constant-learning-rate runs scored every 500 steps give each optimizer a curve of loss against gap, so AdamW can be interpolated to exactly Muon's loss. Results:

- **Recent text:** text trained in the last 500 steps carries 1.12–1.26× (405M), 1.19–1.32× (840M) and 1.25–1.33× (1.6B) the AdamW gap.
- **All text:** over all text of the same age, 1.05–1.17×.
- **Other runs this round:** a 1.6B second seed (1.40) and second seeds for the dial (1.06, 1.15, 1.22).

**Extra run.** A 1.6B AdamW run of 7,700 steps completed the AdamW-lengthened design at the largest size. With matched insertion timing, Muon still extracts more passages inserted 16–32 times, but AdamW matches or beats it at 64–128.

# 7. Phase 4 — writing and submission (12–17 Nov)

**Drafts.** The first draft was written early (12 Nov) and rewritten after round 4 around the ordinary-text result.

**Venue.** We targeted ICML, then switched to TMLR to avoid waiting until May. TMLR judges whether claims match evidence rather than how novel they are. An ICML-format version is kept and is now generated from the TMLR source (`paper/icml/build_from_tmlr.py`).

**References.** All were checked against the actual papers. Three entries were corrected, and Liu et al. had been described wrongly.

**Supplementary.** An anonymized zip (67.8 MB) with:

- the code and the exact arguments of every run;
- the per-run results;
- a script that recomputes every table and figure.

**Review before submission.** An external review asked for a major revision. Its core point was that the claims went beyond what was measured. We answered every point with analyses of the existing data, without new training:

- **Membership operating points:**
  - AUROC for every comparison;
  - true-positive rates at 1% and 0.1% false-positive rate (the plain loss attack is near chance at low false-positive rates under both optimizers);
  - a block bootstrap.
- **Repeats and age:**
  - repeat-aware ages;
  - windows trained exactly once;
  - matching on one half of the validation windows and scoring on the other.
- **Planted text:**
  - the uninserted controls;
  - secrets reported by exact recovery, with the fitted exposure labelled as an extrapolation;
  - both 1.6B extraction comparisons in the main text.
- **Writing:**
  - a narrower title and claims;
  - the mechanism stated as one contributor and its premise as a hypothesis;
  - production-scale statements turned into hypotheses.

**Data audit.** We hashed the data files and scanned every 32-token window of the 2.7B-token training file for copies of the planted text. 176 of 4,500 passages (3.9%) have their full continuation in the training file, through text FineWeb-Edu repeats across documents. This explained every reproduction after only 1–8 insertions; one case is a Prezi footer that appears 928 times. Removing these passages changes no extraction rate by more than 1.7 points.

**A second reviewer's five points** were all correct and all adopted:

- a 1.6B equal-budget reversal at 3,600 steps;
- the repetition-grid count (14 of 24 cells favour Muon, 6 tie, 4 favour AdamW);
- softer wording on older text;
- insertion density stated per size;
- the constant-LR checkpoints named.

**Final changes.** A last round stated the finding directly in the abstract and described Liu et al.'s exact-completion experiment, which is closer to ours than our related work had said. The paper was then submitted (by 20 Nov).

# 8. Final results as submitted

**Equal steps (2.62B tokens):**

| Size | Held-out loss A / M | Mean loss gap Δ, A → M | ρ seed 0 | ρ seed 1 | AUROC, all text |
|---|---|---|---|---|---|
| 162M | 3.124 / 3.091 | 0.059 → 0.063 | 1.08 | 1.10 | 0.546 → 0.550 |
| 405M | 2.985 / 2.931 | 0.086 → 0.104 | 1.21 | 1.22 | 0.569 → 0.583 |
| 840M | 2.909 / 2.852 | 0.114 → 0.148 | 1.29 | 1.30 | 0.592 → 0.617 |
| 1.6B | 2.878 / 2.805 | 0.142 → 0.204 | 1.43 | 1.40 | 0.613 → 0.657 |

**Robustness and controls:**

- **Constant learning rate:** 1.19, 1.28 and 1.42 at 405M, 840M and 1.6B (step-5,000 checkpoints).
- **Windows no other window touched:** 1.09, 1.23, 1.31 and 1.47.
- **Same-file non-members:** using never-trained training-file windows changes ρ by at most 0.018.
- **Learning rate:** at each optimizer's best tested rate (405M), 1.15×.
- **Training length:** at 15,000 steps (405M), 1.11×.

**Matched held-out loss** (ρ over text of the same age; "recent" means the last 1,000 steps for real checkpoints and the last 500 for constant LR):

| Design | 405M | 840M | 1.6B |
|---|---|---|---|
| Muon shortened, all / recent | 1.05 (s1 1.08) / 1.15 | 1.12 (1.13) / 1.23 | 1.15 / 1.31 |
| AdamW lengthened, all / recent | 1.06 / 1.28 | 1.06 / 1.33 | 1.01 / 1.31 |
| Constant LR (exact), all / recent | 1.05–1.10 / 1.12–1.26 | 1.08–1.15 / 1.19–1.32 | 1.08–1.17 / 1.25–1.33 |

**Mechanism (405M):**

- **Dial:** gap ratio 1.07 / 1.14 / 1.21 for p = ½ / ¼ / Muon. The second seed gives 1.06 / 1.15 / 1.22.
- **Near-equal loss:** a pair at near-equal loss (2.970 vs 2.964, different learning rates) gives 1.11× and 1.12×.
- **Location:** attention only 1.04×, MLP only 1.12×, both 1.21×. The interaction is 0.053 [0.046, 0.062].

# 9. Phase 5 — experiments prepared for review (20–28 Nov)

We expected to lose GPU access before the rebuttal, so we predicted the likely requests and ran them in one job (`hpg_rebuttal.sbatch`, 11 tasks, about 24 GPU-hours of training). Full numbers are in `results/rebuttal/README.md`.

- **Third seed (405M):** ρ = 1.19 [1.17, 1.20]. Extraction at 32/64/128 insertions: 1.0 → 8.0%, 20.6 → 43.6%, 63.2 → 77.6%.
- **Second seed of the exact matched-loss comparison (405M constant LR):** recent text 1.10–1.23× (seed 0: 1.12–1.26); all text 1.03–1.11×.
- **Exact polar factor instead of Newton–Schulz:** ρ = 1.21, and 1.001 [0.997, 1.005] against standard Muon. The solver does not matter for the gap.
- **Realized update spectra:** leakage lines up with flatness across all five update types. The middle singular value relative to the largest is:
  - AdamW 0.06 (ρ 1.00);
  - p = ½ 0.15 (ρ 1.07);
  - p = ¼ 0.32 (ρ 1.14);
  - Newton–Schulz Muon 0.71 (ρ 1.21);
  - exact Muon 1.00 (ρ 1.21).

  The partially flattened updates are *larger* than Muon's, so update size is not the explanation.
- **Where a sequence's own gradient signal sits:** mostly outside the top singular directions of the batch gradient. The top 10% of directions hold 91% (AdamW) and 98% (Muon) of the shared gradient but only 29% and 23% of a sequence's own signal (a random matrix would have 7%). This supports the premise of Figure 2. A first, narrower probe had suggested the opposite (Section 11, item 22).
- **Stronger attacks:**
  - **Min-K%++ (no reference model)** shows Muon ahead at every size and seed, including at 1% false-positive rate: on recent 1.6B text it catches 12.5% of AdamW's members against 23.1% of Muon's. The lead holds against the lengthened AdamW models.
  - **The reference-model attack** is far stronger (AUROC about 0.9). With references trained by each optimizer, Muon's AUROC is higher at every size under every reference choice (1.6B: 0.902 → 0.927), but the share caught at 1% false-positive rate depends on the reference and is level or favours AdamW at 840M and 1.6B. There is no Muon advantage at low false-positive rates for this attack.
- **Lion:** inconclusive and not to be cited (Section 11).

# 10. What we believe now

**Strongly supported.**

- At a fixed budget on identical data, Muon models reproduce repeated text more readily and fit their training text better relative to unseen text.
- The gap grows across 162M–1.6B.
- The result holds across seeds, learning rates, schedules, training length, choice of non-members, repeat handling and stronger reference-free attacks.

**Supported but narrower.** At equal held-out loss, the excess is consistent for recently trained text. Older text is mixed, and the extraction lead for heavily repeated text can shrink or reverse at 1.6B. One reading is that Muon both writes and overwrites faster.

**Open.**

- **Why flatness increases memorization, fully.** The step-by-step effect is solid and the premise of the proposed explanation is now measured, but the link from that premise to memorization is not shown directly.
- **Whether the size trend continues** beyond 1.6B and at more tokens per parameter.
- **Size versus training length, and tuned learning rates at every size.** Running now (`hpg_scale2.sbatch`): every size at 5 tokens per parameter, 405M for 15,000 steps without repeating data, and learning-rate sweeps at 162M, 840M and 1.6B.

# 11. Mistakes and how we fixed them

These are listed as they happened. None of them reached a submitted number, except where the item says the paper was corrected before submission.

| # | Mistake | How it was found | Fix |
|---|---|---|---|
| 1 | The original Parareal plan missed two directly relevant papers and rested on a predictor that diverges | Literature check and a CPU go/no-go test before any GPU spend | Topic dropped |
| 2 | Model sizes mislabelled: the 70M pilot was called "51M", and the 162M Modal model "124M" (untied embeddings were not counted) | Exact parameter counts | All documents use exact counts |
| 3 | The pilot's matched-loss 1.23× was read as an optimizer effect | Density control at equal run lengths | Decomposed as 1.14 (optimizer) × 1.08 (density) |
| 4 | TPU trainer broke on Kaggle's preset process address | TPU probe output | Fixed in `train_tpu.py`; TPU then never became available, so nothing is used |
| 5 | Modal launch: stale token, missing package; credit ran out before one evaluation | Launch errors | Fixed before any GPU time; evaluation finished on a T4 |
| 6 | 162M matched-loss extraction gap (70.8% vs 0.6%) attributed to Muon | AdamW at the same shorter length extracted 67.8% | Corrected; the shortened design is described as confounded by insertion density |
| 7 | "Density helps AdamW more than Muon" stated as a finding | It did not hold across seeds | Removed |
| 8 | Canary-based membership on rarely inserted passages used for quantitative claims | Large swings between seeds and designs | Replaced by the ordinary-text membership test; canary ratios moved to an appendix |
| 9 | Matched-loss ratios of 1.18–1.36 (round 4) | Runs of different length had been averaged over text of different ages, and memorization depends strongly on age | All different-length comparisons are made over text of the same age: 1.05–1.15 |
| 10 | The 32-window validation loss was used to choose matched-loss pairs | Too noisy at the precision needed | All matching uses the 16,000-window held-out loss |
| 11 | 405M constant-LR matched range reported as 1.07–1.10 | Two checkpoints had been left out | 1.05–1.10 over every matched checkpoint |
| 12 | Liu et al. described as "corrupted labels"; venue/title errors in three references | Reading every cited paper | Corrected; later their exact-completion experiment was described in full |
| 13 | Paper and repository contained progress-log wording ("first we thought…") | User review | Paper and repository state results only; this report is where the history lives |
| 14 | Secrets "follow the same pattern" at matched loss | External review; checked against exact digit recovery, which shows AdamW ahead at 1.6B (74.6% vs 62.2%) | Secrets reported by exact recovery; fitted exposure labelled as an extrapolation |
| 15 | "Half the repetitions at every size and seed", then "one exception" | Two reviews; full count shows 14 of 24 cells favour Muon, 6 tie, 4 favour AdamW | Paper states the count; abstract says "often sufficed" |
| 16 | Constant-LR equal-step ratios 1.27/1.40 computed over the last 2,500 steps while printed next to all-text ratios | Pre-submission recomputation | All-text basis: 1.28 / 1.42 |
| 17 | Coverage of the never-trained windows described as "through step 7,200" | External review | Code covers the run's own final step; the description was corrected |
| 18 | Older-text wording ("level or lower", "none on older text") overclaimed | Second reviewer; some intervals allow a Muon excess | Reworded: estimates vary by checkpoint and sometimes favour AdamW |
| 19 | Reference-model attack used only an AdamW reference | Results swung with how similar each target was to the reference | Muon reference added in `hpg_rebuttal2.sbatch`; attack not cited until both exist |
| 20 | Lion learning rates poorly chosen: the higher one diverged, the lower one under-trained | Training curves | Marked inconclusive; not cited |
| 21 | `analyze_calibrated.py` could not save paired results (numpy bool in JSON) | 10 of 18 files failed to load | Fixed and rerun |
| 22 | The first probe of gradient locality counted only the components of each sequence's gradient along matched singular-direction pairs, which miss most of the energy, and I concluded from it that the paper's hypothesis was not supported; I said so in the rebuttal notes, in this report and to the user | The full-subspace probe of the follow-up job | The full measure supports the hypothesis; the notes and this report are corrected |
| 23 | Docstrings: `prepare_data.py` listed the files in the wrong order; it and `canaries.py` said held-out text "never" appears in training, and that a canary's context is identical in training and evaluation | Code audit and data audit | Corrected in the repository (the submitted zip has the old text) |
| 24 | `tests/audit.py` left a 1.7 GB folder behind on every run, which eventually filled the disk | A test crashed on save | The folder is removed on exit |
| 25 | Canary set contains repeated texts (canaries 1048/1080/1782 and 1889/2472 are identical) | Data audit output | All are among the passages removed in the contamination check; noted for the revision |
| 26 | The rebuttal runs, the stronger-attack score files and the HiPerGator job logs never reached GitHub: the repository's `.gitignore` excludes every `runs/` folder, and new files there are skipped silently | Building this archive; the snapshot lacked them | Force-added and pushed (all 59 run folders, 24 score files, 61 job logs) |
| 27 | Smaller process slips: `git mv -k` silently skipped files; a script was replaced while a test was using it; a tiny test used too few documents | Checks after each step | Redone correctly; no effect on results |

**Things that looked like bugs but were not.**

- **`--chunk` differences:** the test suite flagged a difference with `--chunk`. It was floating-point rounding, confirmed by rerunning in float64.
- **Newton–Schulz flatness:** Muon's update is not exactly flat (its singular values span about half to all of the largest). Exact flattening gives the same gap, so this does not matter.
- **Canary drops:** an old version of `train.py` could have dropped canary insertions in an overfull micro-batch. No schedule ever came close to the limit.

# 12. Compute

| Resource | Runs | Use |
|---|---|---|
| Kaggle 2×T4 (two accounts) | 70M and 104M runs | about 150 GPU-hours |
| Modal H100 | four 162M runs (default canaries) | about 6 H100-hours, about $24 |
| UF HiPerGator B200 | 51 submitted runs, 162M–1.6B | 262 GPU-hours of training, plus evaluation |
| UF HiPerGator B200 | 8 post-submission runs and scoring | 24 GPU-hours of training, plus scoring and the probe |

# 13. Where everything is

- **GitHub:** `ishaan1234/muooo`. It holds the code, all per-run results (`results/`), the analyses (`results/detail/`, `results/rebuttal/`), the paper (`paper/main.pdf`, ICML version in `paper/icml/`), the submitted supplementary zip, `docs/RESULTS.md` (every number by question) and this report.
- **Kaggle:**
  - `ishaangupta14/muonmem-code`: code as run on HiPerGator.
  - `ishaangupta14/muonmem-hpg-results`: raw cluster outputs including job logs.
  - `ishaangupta14/muon-remembers-archive`: everything in one place, plus this report as a PDF and the early pilot documents.
- **Reproducing:** in the supplementary, `reproduce_numbers.sh` recomputes every number, table and figure from the stored results on CPU. `experiments.tsv` and `run_experiment.sh` rerun any training run. In the repository, `run_analyses.sh` then `paper/make_tables.py` and `paper/make_figs.py` do the same from `results/hpg/runs/`.

**Still to run:**

- `hpg_rebuttal2.sbatch`: the Muon reference model and the full-subspace probe, about 4 GPU-hours.
- Optionally, a one-line check for further duplicate canaries on HiPerGator.
