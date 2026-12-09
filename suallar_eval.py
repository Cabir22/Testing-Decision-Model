"""Shared metrics for the eval scripts: `judge`, `summ`, `ece`, `table`, `by`, `pct`.

`valen_eval.py` imports this module for those functions. The CLI part below (`run`/`report`)
is legacy for the Suallar calibration set and is not used by this template.
"""
import collections, html, json, math, os, subprocess, sys

import thx_eval as t

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
THRESHOLD = 0.8


# ---------- normalize ----------

def gold_of(q, targets):
    """One-hot targets -> canonical Gold: choice key, score level index, noul True/False."""
    if not (isinstance(targets, list) and len(targets) == len(q["criteria"]) and sum(targets) == 1.0):
        return None
    i = targets.index(1.0)
    if q["type"] == "choice":
        return list(q["criteria"])[i]
    if q["type"] == "score":
        return i
    return "True" if i == 0 else "False"


def load(d):
    rows = []
    for f in sorted(os.listdir(d)):
        if not f.endswith(".jsonl"):
            continue
        for line in open(os.path.join(d, f), encoding="utf-8"):
            r = json.loads(line)
            m = r.get("kan21_meta") or {}
            gold = {n: gold_of(q, (r.get("targets") or {}).get(n)) for n, q in r["questions"].items()}
            gold = {n: g for n, g in gold.items() if g is not None}
            if not gold:
                continue
            rows.append({
                "id": f"{f.removesuffix('.jsonl')}:{r['id']}",
                "file": f.removesuffix(".jsonl").split("_")[0].upper(),
                "state": r.get("state"),
                "questions": {n: r["questions"][n] for n in gold},
                "gold": gold,
                "meta": m,
            })
    return rows


# ---------- run ----------

def wire_question(q):
    """The API wants score criteria as an ordered list; these files give a 1-based dict."""
    if q["type"] == "score" and isinstance(q["criteria"], dict):
        q = q | {"criteria": [q["criteria"][k] for k in sorted(q["criteria"], key=int)]}
    return q


def run(d, batch=50):
    out = os.path.join(d, "run", "answers.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["id"] for l in open(out, encoding="utf-8") if (json.loads(l).get("answer") or {}).get("answers")}
    rows = [r for r in load(d) if r["id"] not in done]
    key = t.env("HALX_API_KEY")
    print(f"{len(done)} done, {len(rows)} to go", flush=True)
    with open(out, "a", encoding="utf-8") as fo:
        for i in range(0, len(rows), batch):
            part = rows[i:i + batch]
            res = t.solve(key, part, [{"state": r["state"], "questions": {n: wire_question(q) for n, q in r["questions"].items()}}
                                      for r in part])
            for r, a in zip(part, res):
                fo.write(json.dumps({"id": r["id"], "file": r["file"], "answer": a}, ensure_ascii=False) + "\n")
            fo.flush()
            print(f"  {len(done) + i + len(part)}/{len(done) + len(rows)}", flush=True)


# ---------- score ----------

def judge(q, a, gold):
    if q["type"] == "noul":
        p_true = float(a["noul"])
        probs = {"True": p_true, "False": 1 - p_true}
    else:
        probs = {str(k): float(v) for k, v in a["probabilities"].items()}
    g = str(gold)
    top = max(probs, key=probs.get)
    p = probs.get(g, 0.0)
    outcome = "Correct" if p > THRESHOLD else "Unsure" if top == g else "Wrong"
    r = {"p": p, "top": top, "top_p": probs[top], "correct": top == g, "outcome": outcome,
         "logloss": -math.log(max(p, 1e-15)),
         "brier": sum((v - (1.0 if k == g else 0.0)) ** 2 for k, v in probs.items())}
    if q["type"] == "score":
        exp = sum(int(k) * v for k, v in probs.items())
        r |= {"off": abs(int(top) - gold), "within_one": abs(int(top) - gold) <= 1, "signed": exp - gold}
    if q["type"] == "noul":
        r["says_yes"] = top == "True"
    return r


def score(d):
    src = {r["id"]: r for r in load(d)}
    items, skipped = [], []
    answers = {}
    for line in open(os.path.join(d, "run", "answers.jsonl"), encoding="utf-8"):
        a = json.loads(line)
        prev = answers.get(a["id"])
        if prev is None or not (prev.get("answer") or {}).get("answers"):
            answers[a["id"]] = a  # a resumed run may leave an empty earlier line
    for a in answers.values():
        r = src[a["id"]]
        ans = a["answer"] or {}
        if ans.get("skipped") or not ans.get("answers"):
            skipped.append({"id": a["id"], "reason": str(ans.get("skipped") or ans.get("error") or "no answers")[:200]})
            continue
        for name, g in r["gold"].items():
            q = r["questions"][name]
            got = ans["answers"].get(name)
            if not got:
                skipped.append({"id": a["id"], "reason": f"question {name} missing in answer"})
                continue
            m = r["meta"]
            items.append(judge(q, got, g) | {
                "id": r["id"], "file": r["file"], "qid": name, "type": q["type"], "gold": g,
                "blueprint": m.get("blueprint") or "-", "language": m.get("language") or "-",
                "capability": m.get("capability") or "-",
                "benchmark": m.get("benchmark_like") or m.get("template_type") or m.get("shape") or "-",
                "template": m.get("template") or m.get("template_type") or "-",
                "difficulty": m.get("difficulty_level") if m.get("difficulty_level") is not None else "-",
                "class": m.get("class") or "-",
                "sources": m.get("option_sources"),
                "shape": m.get("shape") or "-",
                "q": q, "state": r["state"],
            })
    return items, skipped


def summ(xs):
    n = len(xs)
    s = {"n": n,
         "acc": sum(x["correct"] for x in xs) / n,
         "p": sum(x["p"] for x in xs) / n,
         "sure": sum(x["p"] > THRESHOLD for x in xs) / n,
         "wc": sum((not x["correct"]) and x["top_p"] >= THRESHOLD for x in xs) / n,
         "logloss": sum(x["logloss"] for x in xs) / n,
         "brier": sum(x["brier"] for x in xs) / n,
         "Correct": sum(x["outcome"] == "Correct" for x in xs) / n,
         "Unsure": sum(x["outcome"] == "Unsure" for x in xs) / n,
         "Wrong": sum(x["outcome"] == "Wrong" for x in xs) / n}
    sc = [x for x in xs if x["type"] == "score"]
    if sc:
        s["w1"] = sum(x["within_one"] for x in sc) / len(sc)
        s["off"] = sum(x["off"] for x in sc) / len(sc)
        s["signed"] = sum(x["signed"] for x in sc) / len(sc)
    nl = [x for x in xs if x["type"] == "noul"]
    if nl:
        s["yes"] = sum(x["says_yes"] for x in nl) / len(nl)
        s["gold_yes"] = sum(x["gold"] in ("True", "yes") for x in nl) / len(nl)
    return s


def ece(items, bins=5):
    """Expected calibration error: bin by the model's confidence (top probability), compare to argmax accuracy."""
    out, e = [], 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        xs = [x for x in items if lo <= x["top_p"] < hi or (i == bins - 1 and x["top_p"] == 1.0)]
        if not xs:
            continue
        conf = sum(x["top_p"] for x in xs) / len(xs)
        acc = sum(x["correct"] for x in xs) / len(xs)
        e += len(xs) / len(items) * abs(acc - conf)
        out.append((lo, hi, len(xs), conf, acc))
    return out, e


def pct(v):
    return "" if v is None else f"{100 * v:.1f}%"


def table(title, groups, extra=()):
    head = "".join(f"<th>{h}</th>" for h in ["Slice", "Q", "Correct", "Unsure", "Wrong", "Accuracy", "Mean p(gold)", "p(gold) &gt; 0.8", "Confident wrong", "Log-loss", *[e[0] for e in extra]])
    body = ""
    for name, xs in groups:
        s = summ(xs)
        cells = [html.escape(str(name)), s["n"], pct(s["Correct"]), pct(s["Unsure"]), pct(s["Wrong"]), pct(s["acc"]),
                 f"{s['p']:.3f}", pct(s["sure"]), pct(s["wc"]), f"{s['logloss']:.3f}"]
        cells += [e[1](s) for e in extra]
        cls = ' class="weak"' if s["acc"] < 0.6 else ""
        body += f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
    return f"<h2>{title}</h2><table><tr>{head}</tr>{body}</table>"


def by(items, key):
    g = collections.defaultdict(list)
    for x in items:
        g[key(x)].append(x)
    return sorted(g.items(), key=lambda kv: summ(kv[1])["acc"])


def big(groups, n=6):
    return [(k, v) for k, v in groups if len(v) >= n]


def observations(items, tot, all_right):
    li = [f"Overall: {pct(tot['Correct'])} Correct, {pct(tot['Unsure'])} Unsure, {pct(tot['Wrong'])} Wrong "
          f"(ADR-0001, Gold probability &gt; 0.8); argmax accuracy {pct(tot['acc'])}; "
          f"{pct(all_right)} of states have every question right."]
    for (f, ty), xs in sorted(by(items, lambda x: (x["file"], x["type"]))):
        s = summ(xs)
        li.append(f"{f} · {ty}: {s['n']} questions, accuracy {pct(s['acc'])}, Correct {pct(s['Correct'])}, "
                  f"confident wrong {pct(s['wc'])}.")
    for f in sorted({x["file"] for x in items}):
        az = [x for x in items if x["file"] == f and x["language"] == "az"]
        en = [x for x in items if x["file"] == f and x["language"] == "en"]
        if az and en:
            a, e = summ(az), summ(en)
            li.append(f"{f} az vs en: accuracy {pct(a['acc'])} vs {pct(e['acc'])}, "
                      f"Correct {pct(a['Correct'])} vs {pct(e['Correct'])}.")
    k1 = [x for x in items if x["file"] == "K1" and x["type"] == "choice" and x["sources"]]
    wrong = [x for x in k1 if not x["correct"]]
    near = 0
    for x in wrong:
        keys = list(x["q"]["criteria"])
        if x["top"] in keys and len(x["sources"]) == len(keys) and x["sources"][keys.index(x["top"])].startswith("near"):
            near += 1
    if wrong:
        li.append(f"K1 arithmetic: {len(wrong)} of {len(k1)} wrong; {near} of them pick a <b>near-miss</b> distractor "
                  f"(a value from a wrong intermediate step), so the model computes but slips.")
    for shape, xs in by([x for x in items if x["file"] == "K2" and x["shape"] != "-"], lambda x: x["shape"]):
        s = summ(xs)
        li.append(f"K2 {shape}: accuracy {pct(s['acc'])}, Correct {pct(s['Correct'])}, confident wrong {pct(s['wc'])}.")
    hov = [x for x in items if x["file"] == "F4" and x["benchmark"] == "HoVer"]
    if hov:
        g = collections.Counter(str(x["gold"]) for x in hov)
        t = collections.Counter(str(x["top"]) for x in hov)
        li.append(f"F4 HoVer: Gold {dict(g)}, model {dict(t)} — the model over-predicts NOT_SUPPORTED.")
    for (f, qid), xs in sorted(by(items, lambda x: (x["file"], x["qid"]))):
        top = collections.Counter(x["top"] for x in xs).most_common(1)[0]
        if len(xs) >= 10 and top[1] / len(xs) >= 0.9:
            li.append(f"{f} <code>{qid}</code>: model answers <b>{html.escape(top[0])}</b> for {pct(top[1] / len(xs))} of items "
                      f"whatever the state, so its {pct(summ(xs)['acc'])} accuracy is the share of that Gold label.")
    return "<h2>Key observations</h2><ul>" + "".join(f"<li>{x}</li>" for x in li) + "</ul>"


def report(d):
    items, skipped = score(d)
    out = os.path.join(d, "report")
    os.makedirs(out, exist_ok=True)
    states = collections.defaultdict(list)
    for x in items:
        states[x["id"]].append(x["correct"])
    all_right = sum(all(v) for v in states.values()) / len(states)
    tot = summ(items)
    bins, e = ece(items)
    w1 = ("Within one", lambda s: pct(s.get("w1")))
    off = ("Levels off", lambda s: "" if "off" not in s else f"{s['off']:.2f}")
    sg = ("Signed", lambda s: "" if "signed" not in s else f"{s['signed']:+.2f}")
    yes = ("Says yes / Gold yes", lambda s: "" if "yes" not in s else f"{pct(s['yes'])} / {pct(s['gold_yes'])}")
    parts = [
        "<h1>Valen-Decision 1.5 2B on the Suallar calibration set</h1>",
        f"<p>Model <code>{t.MODEL}</code> via api.hal-x.ai. {len(states)} states, {len(items)} questions from "
        f"<code>Suallar/*.jsonl</code> (F1–F4, K1–K2; az/en; calibration). Skipped: {len(skipped)}. "
        "Gold comes from the one-hot <code>targets</code>; the model's answer never replaces it.</p>",
        "<p><b>Correct / Unsure / Wrong</b> follow ADR-0001: Correct = Gold probability &gt; 0.8; Unsure = Gold still most probable; "
        "Wrong = another option most probable. <b>Accuracy</b> = argmax. <b>Confident wrong</b> = wrong with top probability ≥ 0.8. "
        "<b>Within one</b> / <b>Levels off</b> / <b>Signed</b> apply to score questions. Rows under 60% accuracy are shaded.</p>",
        f"<div class='kpi'><div><b>{pct(tot['Correct'])}</b>Correct</div><div><b>{pct(tot['Unsure'])}</b>Unsure</div>"
        f"<div><b>{pct(tot['Wrong'])}</b>Wrong</div><div><b>{pct(tot['acc'])}</b>accuracy</div>"
        f"<div><b>{pct(tot['wc'])}</b>confident wrong</div><div><b>{e:.3f}</b>ECE</div>"
        f"<div><b>{pct(all_right)}</b>states all right</div></div>",
        observations(items, tot, all_right),
        table("1. By file", by(items, lambda x: x["file"]), (w1, off, sg, yes)),
        table("2. By template / shape", by(items, lambda x: f"{x['file']} · " + (x["template"] if x["template"] != "-" else x["shape"])), (w1, off, sg, yes)),
        table("3. By language", by(items, lambda x: f"{x['language']} · {x['file']}"), (w1, off, sg, yes)),
        table("4. By question type", by(items, lambda x: x["type"]), (w1, off, sg, yes)),
        table("5. By file and type", by(items, lambda x: f"{x['file']} · {x['type']}"), (w1, off, sg, yes)),
        table("6. By capability", by(items, lambda x: f"{x['file']} · {x['capability']}"), (w1, off, sg, yes)),
        table("7. By benchmark-like / template type (n ≥ 6)", big(by(items, lambda x: f"{x['file']} · {x['benchmark']}")), (w1, off, sg, yes)),
        table("8. By difficulty level", by(items, lambda x: f"{x['file']} · L{x['difficulty']}"), (w1, off, sg, yes)),
        table("9. By question (n ≥ 6)", big(by(items, lambda x: f"{x['file']} · {x['qid']} ({x['type']})")), (w1, off, sg, yes)),
    ]
    cal = "<h2>10. Calibration</h2><table><tr><th>Confidence bin (top probability)</th><th>Q</th><th>Mean confidence</th><th>Accuracy</th><th>Gap</th></tr>"
    for lo, hi, n, conf, acc in bins:
        cal += f"<tr><td>[{lo:.1f}, {hi:.1f})</td><td>{n}</td><td>{conf:.3f}</td><td>{pct(acc)}</td><td>{acc - conf:+.3f}</td></tr>"
    cal += f"</table><p>ECE {e:.3f}, Brier {tot['brier']:.3f}, log-loss {tot['logloss']:.3f}.</p>"
    parts.append(cal)
    wrong = sorted([x for x in items if not x["correct"]], key=lambda x: -x["top_p"])[:12]
    ex = "<h2>11. Most confident wrong answers</h2>"
    for x in wrong:
        opts = x["q"].get("criteria")
        opts = "" if not opts else "<br>Options: " + html.escape(json.dumps(opts, ensure_ascii=False))
        ex += (f"<div class='ex'><b>{html.escape(x['id'])} · {html.escape(x['qid'])}</b> "
               f"({x['type']}, {x['blueprint']}, {x['language']}): Gold <b>{html.escape(str(x['gold']))}</b>, "
               f"model <b>{html.escape(str(x['top']))}</b> with {x['top_p']:.2f}<br>"
               f"<i>{html.escape(x['q']['instructions'])}</i>{opts}"
               f"<pre>{html.escape(json.dumps(x['state'], ensure_ascii=False, indent=1))}</pre></div>")
    parts.append(ex)
    css = ("body{font-family:Segoe UI,Arial;font-size:12px;margin:24px;color:#222}table{border-collapse:collapse;margin:6px 0 14px}"
           "td,th{border:1px solid #ccc;padding:3px 7px;text-align:right}td:first-child,th:first-child{text-align:left}"
           "th{background:#eef}tr.weak td{background:#fde8e8}.kpi{display:flex;gap:12px;flex-wrap:wrap}.kpi div{border:1px solid #ccc;padding:8px 14px}"
           ".kpi b{display:block;font-size:20px}.ex{border-left:3px solid #c44;padding:4px 10px;margin:8px 0;break-inside:avoid}"
           "pre{white-space:pre-wrap;background:#f6f6f6;padding:6px;font-size:11px}h2{break-after:avoid}")
    page = f"<!doctype html><meta charset='utf-8'><title>Suallar calibration eval</title><style>{css}</style>" + "".join(parts)
    h = os.path.join(out, "suallar_report.html")
    open(h, "w", encoding="utf-8").write(page)
    pdf = os.path.join(out, "Valen-1.5-2B_on_Suallar_calibration.pdf")
    subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={os.path.abspath(pdf)}",
                    "file:///" + os.path.abspath(h).replace("\\", "/")], check=True, capture_output=True)
    with open(os.path.join(out, "questions_scored.jsonl"), "w", encoding="utf-8") as fo:
        for x in items:
            fo.write(json.dumps({k: x[k] for k in ["id", "file", "blueprint", "language", "capability", "qid", "type",
                                                    "gold", "top", "top_p", "p", "correct", "outcome"]},
                                ensure_ascii=False) + "\n")
    with open(os.path.join(out, "weak.jsonl"), "w", encoding="utf-8") as fo:
        for x in items:
            if x["outcome"] != "Correct":
                fo.write(json.dumps({k: x[k] for k in ["id", "file", "qid", "type", "gold", "top", "top_p", "p", "outcome", "q", "state"]},
                                    ensure_ascii=False) + "\n")
    print(json.dumps({"states": len(states), "questions": len(items), "skipped": len(skipped), **tot, "all_right": all_right, "ece": e}, indent=1))


if __name__ == "__main__":
    cmd, d = sys.argv[1], sys.argv[2]
    run(d) if cmd == "run" else report(d)
