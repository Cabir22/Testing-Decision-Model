Example inference batch (sample data, v2 format).

valen_input.jsonl          give this to the model: id, state, images, questions (no answers)
images/                    images for the visual items (paths in valen_input are relative)
predictions_template.jsonl one row per question; fill "probs" with the model's probabilities
gold.jsonl                 answers + metadata (level, family, error tag of each wrong option). Do not give to the model.

Run it with:
  python valen_eval.py run    example_batch
  python valen_eval.py report example_batch

Copy this folder's layout for your own batch: valen_input.jsonl + gold.jsonl +
predictions_template.jsonl + images/ + README.txt, all in one directory.
