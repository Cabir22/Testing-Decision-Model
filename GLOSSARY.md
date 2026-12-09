# Decision Model Evaluation

Testing the THX-03 Light base decision model against our own gold-labelled datasets to find its weak points and collect examples for fine-tuning.

## Language

**Gold**:
The verified correct option for one question in a dataset row. The model's answer never replaces it.
_Avoid_: label, ground truth, expected answer

**Soft target**:
A teacher model's probability spread over the options that does not put all weight on one option; it is an opinion, not Gold.
_Avoid_: soft label, teacher gold

**Gold probability**:
The probability the model gives to the Gold option; for a yes/no question with Gold "no", it is one minus the yes probability.
_Avoid_: confidence, score

**Outcome**:
The verdict on one answer to one question: Correct, Unsure or Wrong.
_Avoid_: result, hit

**Correct**:
An Outcome where the Gold probability is above 0.8.
_Avoid_: hit, right

**Unsure**:
An Outcome where the Gold option is still the most probable but its Gold probability is 0.8 or lower.
_Avoid_: low-confidence, borderline

**Wrong**:
An Outcome where an option other than the Gold is the most probable.
_Avoid_: miss, error

**Skipped**:
A row the model never answered (for example refused as too long); counted apart from the Outcomes, never as Wrong.
_Avoid_: failed, dropped

**Weak row**:
A dataset row with at least one Unsure or Wrong answer; the raw material for fine-tuning.
_Avoid_: failure, hard example

**Slice**:
A subset of answers sharing the same dataset, question name, question type, modality, language and (where the dataset has one) category, used to locate weak points.
_Avoid_: segment, bucket, group
