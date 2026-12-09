# Correct means Gold probability above 0.8, not argmax

> Superseded by ADR-0002 for the analysis of inference runs (2026-11-27). Still describes the thx02 runs made with `thx_eval.py`.

The HAL-X guide's reference test script counts an answer as right when the Gold option is the most probable one (argmax; `noul >= 0.5`). We instead call an answer Correct only when the Gold probability is above 0.8, and split the rest into Unsure (Gold still most probable) and Wrong (another option most probable). We want weak points for fine-tuning, and an answer the model gets right with 0.55 is a weak point; argmax hides it. The cost is that our accuracy numbers are not directly comparable with the guide's script or the official board; reports also show log-loss, which does not depend on any threshold.

## Considered options

- **Argmax (the guide's script)**: comparable with HAL-X numbers, but treats barely-right answers as solved.
- **Two outcomes at 0.8 (Correct / not)**: simpler, but loses the difference between "unsure" and "confidently wrong", which call for different fine-tuning data.

## Consequences

- Every checkpoint must be scored with the same 0.8 threshold, or comparisons break.
- Rows with only Soft targets have no Gold and are excluded; a one-hot `targets` vector counts as Gold.
