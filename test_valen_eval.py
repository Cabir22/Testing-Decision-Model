"""Self-check: python test_valen_eval.py"""
import suallar_eval as s
import valen_eval as v

NO = {"type": "noul", "instructions": "?", "criteria": {"yes": "yes", "no": "no"}}
SC = {"type": "score", "instructions": "?", "criteria": {"2": "b", "1": "a", "3": "c"}}

assert v.wire(NO)["criteria"] == {"true": "yes", "false": "no"}
assert v.wire(SC)["criteria"] == ["a", "b", "c"]  # 1-based dict -> ordered list

# noul: API 'noul' is P(yes); Gold 'no' with noul 0.1 is Correct
x = s.judge(NO, {"noul": 0.1}, v.canon(NO, "no"))
assert x["outcome"] == "Correct" and v.back(NO, x["top"]) == "no"
# score: API answers 0-based, Gold '3' is index 2
x = s.judge(SC, {"probabilities": {"0": 0.1, "1": 0.1, "2": 0.8}}, v.canon(SC, "3"))
assert x["correct"] and v.back(SC, x["top"]) == "3"
print("ok")
