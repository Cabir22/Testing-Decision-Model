# AGENTS.md

Instructions for coding agents (Claude Code, Claude Desktop, chatHAL) working in this repo.

## Project

Evaluate `thx-03-light-base` (api.hal-x.ai) on gold-labelled decision datasets, find weak points,
and export the Weak rows for fine-tuning. Vocabulary: `GLOSSARY.md`. Scoring rule: `docs/adr/0001-*`.

## Layout

- `valen_eval.py` — main entry point: `run <dir>` sends a batch to the API, `report <dir>` scores it.
- `suallar_eval.py` — metrics (`judge`, `summ`, `ece`, `table`, `by`); imported by `valen_eval.py`.
- `thx_eval.py` — API call (`solve`), `.env` reader (`env`), image helper (`data_url`); imported by `valen_eval.py`.
- `test_valen_eval.py` — self-check. Run it after any change to the scoring path.
- `example_batch/` — a working batch in the expected format (`valen_input.jsonl`, `gold.jsonl`,
  `predictions_template.jsonl`, `images/`, `README.txt`).

## Commands

```powershell
.venv\Scripts\python.exe valen_eval.py run    <batch_dir>
.venv\Scripts\python.exe valen_eval.py report <batch_dir>
.venv\Scripts\python.exe test_valen_eval.py
```

## Batch format (one directory per batch)

- `valen_input.jsonl`: `id`, `state`, `images` (relative paths), `questions`.
  Question types: `choice` (criteria = key -> description), `noul` (yes/no), `score` (ordered 1..N).
- `gold.jsonl`: `id`, `gold` (choice key / `yes`|`no` / 1-based score level as string), `meta`
  (`family_id`, `level`, `language`, `scenario_group`, `variant_kind`, `distractor_errors`).
- `predictions_template.jsonl`: one row per question (`id`, `qid`), `probs` filled by `report`.
- `README.txt`: one-line batch description, shown in the report header.

## Scoring (ADR-0001, do not change without an ADR)

- Gold probability: choice/score = probability of the Gold option; noul = `noul` if Gold is yes, else `1 - noul`.
- Correct: Gold probability > 0.8. Unsure: Gold still the most probable, <= 0.8. Wrong: another option more probable.
- Score questions: exact level only; levels-off distance reported separately.
- Rows the API refuses are Skipped with the reason, never Wrong. A 400 batch is bisected to isolate the bad row.
- Gold stays gold: the model's answer never overwrites it.

## Rules

- `HALX_API_KEY` lives in `.env` only. Never print, log, echo or commit it.
- Never send `halx-pii` data or personal data to the API.
- Run everything with `.venv\Scripts\python.exe`; standard library only for HTTP.
- Use the glossary's terms (Gold, Outcome, Weak row, Slice); do not drift to synonyms it avoids.

## Producing a report for the team

After `report`, read `report/weak.jsonl` and `report/questions_scored.jsonl` and write a short
Markdown summary: weakest families and levels, the most frequent error tags, near-chance
family x question cells, and the top confident-wrong examples. Use the Outcome vocabulary from
`GLOSSARY.md`. Do not invent numbers; every figure must come from the report files.
