# ADR-0002: Weakness analysis uses Emil's metric schema; ADR-0001 becomes the "easy" share

Status: accepted (2026-11-27). Supersedes ADR-0001 for every analysis of inference runs.

## Context

Emil's inference runs (Batch 1 Round 3, Batch 2 DM score) report accuracy as argmax on gold labels, plus mean p_ref, Brier, NLL, ECE and five difficulty classes. ADR-0001 instead used "gold probability > 0.8" as Correct. Comparing checkpoints needs one vocabulary across every run.

## Decision

- Headline metrics: **accuracy** (argmax, gold labels only), **mean p_ref**, **Brier**, **NLL**, **ECE** (15 bins, gold only), **wrong_confident share** (wrong with top probability ≥ 0.8) and **balanced accuracy** where one reference label holds ≥ 70% of a slice.
- Score tasks: exact level, within one level, MAE of the expected level, signed error, RPS and Spearman, always **per task**, never pooled.
- ADR-0001's rule survives as the `easy` difficulty class (p_ref ≥ 0.8). `unsure` matches the old Unsure.
- Teacher-blend and soft targets are not gold. They are reported apart, as KL, JS and top-1 agreement.
- A slice is **weak** if it has ≥ 100 gold questions and any of: accuracy < 0.60 (score: exact < 0.50 or within-one < 0.85), mean p_ref < 0.50, ECE > 0.15, wrong_confident > 0.10, or balanced accuracy < 0.60 on a skewed slice.
- Every weakness gets a cause: a genuine, b imbalance, c unreliable labels, d request format.
- Priority = severity × relevance; label problems are fixed before training.

## Consequences

- `thx_eval.py` reports, which use the 0.8 rule, stay valid for the thx02 runs, but they are not compared with the new ones.
- `weakness.py` implements these rules; `test_weakness.py` checks them.
