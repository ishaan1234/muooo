# Does Muon make language models leak more training data?

## Pitch
Frontier pretraining is moving from AdamW to Muon (Moonlight, Kimi K2, GLM-4.5), because Muon reaches the same loss with fewer tokens. Nobody has measured what this switch does to **memorization and privacy**: verbatim extraction, membership inference, and canary/PII exposure. There is a mechanistic reason to expect a large effect. Muon's orthogonalized update gives every singular direction equal step size, so rare, low-energy directions, where rare sequences live, are updated much more than under Adam.

## Prior work, and why this is open (checked Nov 2026)
- Wang et al., ICLR 2026, *Muon Outperforms Adam in Tail-End Associative Memory Learning* (arXiv 2509.26030). Muon learns tail classes better, because its update spectrum is more isotropic. It frames this as a *capability* win, with no privacy or memorization measurement.
- Liu, Wang, Zhang 2026, *Optimizer-Model Consistency* (arXiv 2605.06654). In a small synthetic side experiment, Muon memorizes corrupted labels earlier and more, which they use to explain Muon's weaker SFT. There is no pretraining, verbatim, MIA or extraction study.
- Memorization timing and schedule: Bordt et al. 2024 (arXiv 2410.03249); Lesci et al. 2024; 2025 canary-auditing work. These are about *when* data is seen, not which optimizer.
- No controlled study compares optimizers on memorization or privacy in LLM pretraining.

## Hypotheses
- **H1.** At matched tokens **and** at matched validation loss, Muon raises memorization of rarely seen (1–4×) sequences: higher MIA AUC, exposure and extraction. For frequently repeated sequences the gap closes, since both optimizers saturate.
- **H2 (mechanism).** The effect is caused by spectral flattening. The update spectrum exponent p (U S^p Vᵀ; p=0 is Muon, p=1 is momentum) gives a dose-response. Restricting Muon to the attention value/output and MLP matrices reproduces most of the effect, consistent with Wang et al.'s tail-memory parameters.
- **H3 (scaling).** The gap persists or grows from 124M to 1B parameters.
- **H4 (mitigation).** An intermediate p, or Muon with a spectral floor, keeps most of Muon's token efficiency at AdamW-level leakage. This yields a Pareto plot of privacy vs. efficiency.

## Design
- GPT, 124M to 350M to 760M (to 1.3B), FineWeb-Edu, about 20 tokens per parameter, WSD schedule. Identical data order and canary schedule across optimizers.
- 6,000 canaries from held-out documents:
  - natural passages, used for MIA (loss / min-k% / zlib) and verbatim extraction;
  - random-digit secrets, used for Secret-Sharer exposure and extraction.
  - Insertion frequencies are 0, 1, 2, 4, 8 and 16; f = 0 is the non-member control.
- Muon is Moonlight's RMS-matched version, so learning rate and weight decay share one grid. Each optimizer is tuned on validation loss.
- Two comparisons: **matched tokens**, and **matched loss**. For matched loss, a shorter Muon run reaches AdamW's final loss; the canary schedule scales with run length.
- Also measure natural memorization: k-extractability of naturally duplicated training sequences.

## Go/no-go pilot (about 15 H100-hours)
- 124M, 2.6B tokens.
- 3 learning rates × {AdamW, Muon}, then a matched-loss Muon run at 50% or 70% of the steps.
- **Go** if MIA AUC or exposure for f ∈ {1, 2, 4} differs between AdamW and Muon by well over the seed noise **at matched loss**.

## Full study budget (rough)
About 300–600 H100-hours across 4 scales × 2–3 seeds, plus mechanism ablations.

## Outcomes
- **Positive.** "The industry's optimizer switch increases training-data leakage", with mechanism, scaling, and a mitigation. Suitable for ICLR/NeurIPS, or USENIX Security/S&P.
- **Null.** "Muon's efficiency gains come without extra memorization" is still a useful and citable result for practitioners, though a weaker paper.

## Code (this directory)
`model.py`, `optim.py` (Muon with the spectral-p knob), `canaries.py`, `train.py`, `eval_mem.py`, `prepare_data.py`, `modal_app.py`. The code was smoke-tested end to end on CPU.
