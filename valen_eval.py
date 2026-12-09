"""Run a thxgen Valen inference batch (valen_input.jsonl + gold.jsonl + images/) through the API and score it.

  .venv\\Scripts\\python.exe valen_eval.py run    valen_batch
  .venv\\Scripts\\python.exe valen_eval.py report valen_batch

Answers go to <dir>/run/answers.jsonl (resumable); report, weak rows and a filled predictions.jsonl
(predictions_template format, for `thxgen score`) go to <dir>/report/.
Metrics reuse suallar_eval (ADR-0001 Outcomes, argmax accuracy, log-loss, Brier, ECE).
"""
import base64, collections, html, json, os, subprocess, sys

import suallar_eval as s
import thx_eval as t

sys.stdout.reconfigure(encoding="utf-8")


def load(d):
    gold = {g["id"]: g for g in map(json.loads, open(os.path.join(d, "gold.jsonl"), encoding="utf-8"))}
    rows = []
    for r in map(json.loads, open(os.path.join(d, "valen_input.jsonl"), encoding="utf-8")):
        g = gold[r["id"]]
        rows.append(r | {"gold": g["gold"], "meta": g["meta"]})
    return rows


def wire(q):
    """thxgen -> API: noul wants true/false keys, score wants an ordered list."""
    if q["type"] == "noul":
        return q | {"criteria": {"true": q["criteria"]["yes"], "false": q["criteria"]["no"]}}
    if q["type"] == "score":
        return q | {"criteria": [q["criteria"][k] for k in sorted(q["criteria"], key=int)]}
    return q


def canon(q, g):
    """thxgen gold -> suallar_eval.judge gold: noul 'True'/'False', score 0-based index."""
    if q["type"] == "noul":
        return "True" if g == "yes" else "False"
    if q["type"] == "score":
        return int(g) - 1
    return g


def back(q, key):
    """API/judge option key -> thxgen option key."""
    if q["type"] == "noul":
        return "yes" if key == "True" else "no"
    if q["type"] == "score":
        return str(int(key) + 1)
    return key


def item(d, r):
    it = {"state": r["state"], "questions": {n: wire(q) for n, q in r["questions"].items()}}
    if r["images"]:
        # ponytail: images are small PNGs (<10 KB), sent as-is; resize via thx_eval.data_url if big ones show up
        it["images"] = ["data:image/png;base64," + base64.b64encode(open(os.path.join(d, p), "rb").read()).decode()
                        for p in r["images"]]
    return it


def run(d, batch=50):
    out = os.path.join(d, "run", "answers.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.exists(out):
        done = {a["id"] for a in map(json.loads, open(out, encoding="utf-8")) if (a.get("answer") or {}).get("answers")}
    rows = [r for r in load(d) if r["id"] not in done]
    key = t.env("HALX_API_KEY")
    print(f"{len(done)} done, {len(rows)} to go", flush=True)
    with open(out, "a", encoding="utf-8") as fo:
        for i in range(0, len(rows), batch):
            part = rows[i:i + batch]
            for r, a in zip(part, t.solve(key, part, [item(d, r) for r in part])):
                fo.write(json.dumps({"id": r["id"], "answer": a}, ensure_ascii=False) + "\n")
            fo.flush()
            print(f"  {len(done) + i + len(part)}/{len(done) + len(rows)}", flush=True)


def score(d):
    src = {r["id"]: r for r in load(d)}
    answers = {}
    for a in map(json.loads, open(os.path.join(d, "run", "answers.jsonl"), encoding="utf-8")):
        if a["id"] not in answers or not (answers[a["id"]].get("answer") or {}).get("answers"):
            answers[a["id"]] = a
    items, skipped = [], []
    for rid, r in src.items():
        ans = (answers.get(rid) or {}).get("answer") or {}
        if not ans.get("answers"):
            skipped.append({"id": rid, "reason": str(ans.get("skipped") or ans.get("error") or "not run")[:200]})
            continue
        m = r["meta"]
        for name, g in r["gold"].items():
            q, got = r["questions"][name], ans["answers"].get(name)
            if not got:
                skipped.append({"id": rid, "reason": f"question {name} missing in answer"})
                continue
            x = s.judge(q, got, canon(q, g))
            top = back(q, x["top"])
            probs = ({"yes": got["noul"], "no": 1 - got["noul"]} if q["type"] == "noul" else
                     {back(q, k): v for k, v in got["probabilities"].items()})
            items.append(x | {
                "id": rid, "qid": name, "type": q["type"], "gold": g, "top": top, "probs": probs,
                "family": m["family_id"].split(".")[0], "level": m["level"], "variant": m["variant_kind"],
                "group": m["scenario_group"], "modality": "image" if r["images"] else "text",
                "error_tag": None if x["correct"] else m["distractor_errors"].get(name, {}).get(top)
                or (f"score_off_by_{x['off']}" if q["type"] == "score" else "untagged"),
                "chance": 1 / len(q["criteria"]),
                "q": q, "state": r["state"], "images": r["images"],
            })
    return items, skipped


def consistency(items):
    """Per scenario group and question: is the model right on base and on each variant?"""
    cell = {(x["group"], x["qid"], x["variant"]): x["correct"] for x in items}
    out = []
    for kind in ("invariant", "contrast"):
        both = flip = n = 0
        per_fam = collections.defaultdict(lambda: [0, 0])
        for (grp, qid, v), ok in cell.items():
            if v != kind or (grp, qid, "base") not in cell:
                continue
            base = cell[(grp, qid, "base")]
            n += 1
            both += base and ok
            flip += base != ok
            fam = grp.split("-")[0]
            per_fam[fam][0] += 1
            per_fam[fam][1] += base != ok
        out.append((kind, n, both, flip, dict(per_fam)))
    return out


def observations(items, tot, cons, tags):
    li = [f"Overall: {s.pct(tot['Correct'])} Correct, {s.pct(tot['Unsure'])} Unsure, {s.pct(tot['Wrong'])} Wrong "
          f"(ADR-0001); argmax accuracy {s.pct(tot['acc'])}; confident wrong {s.pct(tot['wc'])}."]
    fams = s.by(items, lambda x: x["family"])
    li.append("Weakest families (accuracy): " + ", ".join(f"<b>{f}</b> {s.pct(s.summ(v)['acc'])}" for f, v in fams[:3]) +
              "; strongest: " + ", ".join(f"{f} {s.pct(s.summ(v)['acc'])}" for f, v in fams[-2:]) + ".")
    for f, xs in fams:
        lv = {l: s.summ([x for x in xs if x["level"] == l])["acc"] for l in sorted({x["level"] for x in xs})}
        li.append(f"{f}: accuracy by level " + " → ".join(f"L{l} {s.pct(a)}" for l, a in lv.items()) + ".")
    for f, xs in fams:
        top = collections.Counter(x["error_tag"] for x in xs if not x["correct"]).most_common(2)
        if top:
            li.append(f"{f}: most frequent error behind wrong picks: " +
                      ", ".join(f"<code>{html.escape(k)}</code> ({v})" for k, v in top) + ".")
    for kind, n, both, flip, _ in cons:
        if n:
            li.append(f"{kind.capitalize()} pairs: {n}; right on both {s.pct(both / n)}, answer correctness flips in {s.pct(flip / n)}"
                      + (" (surface change only, the answer should not change)." if kind == "invariant" else
                         " (a small change flips the Gold; the model must follow it)."))
    for (f, qid), xs in sorted(s.by(items, lambda x: (x["family"], x["qid"]))):
        acc, ch = s.summ(xs)["acc"], sum(x["chance"] for x in xs) / len(xs)
        if acc - ch < 0.15:
            li.append(f"{f} <code>{qid}</code> ({xs[0]['type']}): accuracy {s.pct(acc)} vs random guess {s.pct(ch)} — "
                      "<b>near chance</b>, the model barely solves this.")
        top = collections.Counter(x["top"] for x in xs).most_common(1)[0]
        if len(xs) >= 20 and top[1] / len(xs) >= 0.85:
            li.append(f"{f} <code>{qid}</code>: answers <b>{html.escape(top[0])}</b> for {s.pct(top[1] / len(xs))} of items "
                      f"(Gold share {s.pct(sum(x['gold'] == top[0] for x in xs) / len(xs))}) — a label prior, not reasoning.")
    return "<h2>Key observations</h2><ul>" + "".join(f"<li>{x}</li>" for x in li) + "</ul>"


def report(d):
    items, skipped = score(d)
    out = os.path.join(d, "report")
    os.makedirs(out, exist_ok=True)
    rows = collections.defaultdict(list)
    for x in items:
        rows[x["id"]].append(x["correct"])
    all_right = sum(all(v) for v in rows.values()) / len(rows)
    tot = s.summ(items)
    bins, e = s.ece(items)
    cons = consistency(items)
    tags = s.by([x for x in items if not x["correct"]], lambda x: f"{x['family']} · {x['error_tag']}")
    w1 = ("Within one", lambda v: s.pct(v.get("w1")))
    off = ("Levels off", lambda v: "" if "off" not in v else f"{v['off']:.2f}")
    yes = ("Says yes / Gold yes", lambda v: "" if "yes" not in v else f"{s.pct(v['yes'])} / {s.pct(v['gold_yes'])}")
    ex = (w1, off, yes)

    fam_lv = sorted({x["family"] for x in items})
    lvls = sorted({x["level"] for x in items})
    hm = "<h2>2. Family × level (argmax accuracy, n)</h2><table><tr><th>Family</th>" + "".join(f"<th>L{l}</th>" for l in lvls) + "</tr>"
    for f in fam_lv:
        hm += f"<tr><td>{f}</td>"
        for l in lvls:
            xs = [x for x in items if x["family"] == f and x["level"] == l]
            if not xs:
                hm += "<td></td>"
                continue
            a = s.summ(xs)["acc"]
            hm += f"<td style='background:hsl({int(120 * a)},70%,85%)'>{s.pct(a)} <small>({len(xs)})</small></td>"
        hm += "</tr>"
    hm += "</table>"

    ct = "<h2>8. Consistency across variants</h2><table><tr><th>Pair</th><th>Pairs</th><th>Right on both</th><th>Correctness flips</th><th>Flips by family</th></tr>"
    for kind, n, both, flip, per in cons:
        if n:
            pf = ", ".join(f"{f} {s.pct(v[1] / v[0])}" for f, v in sorted(per.items(), key=lambda kv: -kv[1][1] / kv[1][0]))
            ct += f"<tr><td>base vs {kind}</td><td>{n}</td><td>{s.pct(both / n)}</td><td>{s.pct(flip / n)}</td><td>{pf}</td></tr>"
    ct += "</table><p>Invariant = same problem with surface changes (names, order); Contrast = minimal edit that changes the Gold.</p>"

    tg = "<h2>9. Which error the model falls for (wrong picks by distractor tag)</h2><table><tr><th>Family · error tag of the picked option</th><th>Wrong picks</th><th>Share of family's wrong</th></tr>"
    fam_wrong = collections.Counter(x["family"] for x in items if not x["correct"])
    for k, xs in sorted(tags, key=lambda kv: -len(kv[1])):
        if len(xs) >= 3:
            tg += f"<tr><td>{html.escape(k)}</td><td>{len(xs)}</td><td>{s.pct(len(xs) / fam_wrong[xs[0]['family']])}</td></tr>"
    tg += "</table><p>Tags come from the generator (<code>distractor_errors</code>): <code>polarity</code> = the opposite yes/no; <code>alt:*</code> = numerically close alternative; other tags name the rule the model ignored.</p>"

    name = os.path.basename(os.path.abspath(d))
    readme = open(os.path.join(d, "README.txt"), encoding="utf-8").readline().strip()
    parts = [
        f"<h1>Valen-1.5-2B on {html.escape(name)}</h1>",
        f"<p><i>{html.escape(readme)}</i></p>",
        f"<p>Model <code>{t.MODEL}</code> via api.hal-x.ai. {len(rows)} rows, {len(items)} questions from "
        f"<code>{html.escape(name)}.zip</code> ({len({x['family'] for x in items})} generator families, "
        f"levels {min(x['level'] for x in items)}–{max(x['level'] for x in items)}, "
        f"variants {' / '.join(sorted({x['variant'] for x in items}))}; "
        f"{len({x['id'] for x in items if x['modality'] == 'image'})} image rows). Skipped: {len(skipped)}. "
        "Gold comes from <code>gold.jsonl</code>; the model's answer never replaces it.</p>",
        "<p><b>Correct / Unsure / Wrong</b> follow ADR-0001 (Gold probability &gt; 0.8 / Gold still most probable / another option most probable). "
        "<b>Accuracy</b> = argmax. <b>Confident wrong</b> = wrong with top probability ≥ 0.8. Rows under 60% accuracy are shaded.</p>",
        f"<div class='kpi'><div><b>{s.pct(tot['Correct'])}</b>Correct</div><div><b>{s.pct(tot['Unsure'])}</b>Unsure</div>"
        f"<div><b>{s.pct(tot['Wrong'])}</b>Wrong</div><div><b>{s.pct(tot['acc'])}</b>accuracy</div>"
        f"<div><b>{s.pct(tot['wc'])}</b>confident wrong</div><div><b>{e:.3f}</b>ECE</div>"
        f"<div><b>{s.pct(all_right)}</b>rows all right</div></div>",
        observations(items, tot, cons, tags),
        s.table("1. By family", s.by(items, lambda x: x["family"]), ex),
        hm,
        s.table("3. By level", sorted(s.by(items, lambda x: f"L{x['level']}")), ex),
        s.table("4. By variant", s.by(items, lambda x: x["variant"]), ex),
        s.table("5. By question type", s.by(items, lambda x: x["type"]), ex),
        s.table("6. By family and question", s.by(items, lambda x: f"{x['family']} · {x['qid']} ({x['type']})"), ex),
        s.table("7. By modality", s.by(items, lambda x: x["modality"]), ex),
        ct, tg,
    ]
    cal = "<h2>10. Calibration</h2><table><tr><th>Confidence bin (top probability)</th><th>Q</th><th>Mean confidence</th><th>Accuracy</th><th>Gap</th></tr>"
    for lo, hi, n, conf, acc in bins:
        cal += f"<tr><td>[{lo:.1f}, {hi:.1f})</td><td>{n}</td><td>{conf:.3f}</td><td>{s.pct(acc)}</td><td>{acc - conf:+.3f}</td></tr>"
    parts.append(cal + f"</table><p>ECE {e:.3f}, Brier {tot['brier']:.3f}, log-loss {tot['logloss']:.3f}.</p>")
    exs = "<h2>11. Most confident wrong answers (one per family)</h2>"
    seen = set()
    for x in sorted([x for x in items if not x["correct"]], key=lambda x: -x["top_p"]):
        if x["family"] in seen:
            continue
        seen.add(x["family"])
        exs += (f"<div class='ex'><b>{html.escape(x['id'])} · {x['qid']}</b> ({x['type']}, L{x['level']}, {x['variant']}): "
                f"Gold <b>{html.escape(str(x['gold']))}</b>, model <b>{html.escape(x['top'])}</b> with {x['top_p']:.2f} "
                f"(error tag <code>{html.escape(str(x['error_tag']))}</code>)<br><i>{html.escape(x['q']['instructions'])}</i>"
                f"<br>Options: {html.escape(json.dumps(x['q']['criteria'], ensure_ascii=False))}"
                + (f"<br>Image: {html.escape(x['images'][0])}" if x["images"] else "")
                + f"<pre>{html.escape(x['state'])}</pre></div>")
    parts.append(exs)
    if skipped:
        parts.append("<h2>Skipped</h2><ul>" + "".join(f"<li>{html.escape(k)}: {v}</li>" for k, v in
                                                       collections.Counter(z["reason"] for z in skipped).most_common()) + "</ul>")
    css = ("body{font-family:Segoe UI,Arial;font-size:12px;margin:24px;color:#222}table{border-collapse:collapse;margin:6px 0 14px}"
           "td,th{border:1px solid #ccc;padding:3px 7px;text-align:right}td:first-child,th:first-child{text-align:left}"
           "th{background:#eef}tr.weak td{background:#fde8e8}.kpi{display:flex;gap:12px;flex-wrap:wrap}.kpi div{border:1px solid #ccc;padding:8px 14px}"
           ".kpi b{display:block;font-size:20px}.ex{border-left:3px solid #c44;padding:4px 10px;margin:8px 0;break-inside:avoid}"
           "pre{white-space:pre-wrap;background:#f6f6f6;padding:6px;font-size:11px}h2{break-after:avoid}")
    h = os.path.join(out, "valen_batch_report.html")
    open(h, "w", encoding="utf-8").write(f"<!doctype html><meta charset='utf-8'><title>{html.escape(name)} eval</title><style>{css}</style>" + "".join(parts))
    pdf = os.path.join(out, f"Valen-1.5-2B_on_{name}.pdf")
    subprocess.run([s.EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={os.path.abspath(pdf)}",
                    "file:///" + os.path.abspath(h).replace("\\", "/")], check=True, capture_output=True)
    by_key = {(x["id"], x["qid"]): x for x in items}
    with open(os.path.join(out, "predictions.jsonl"), "w", encoding="utf-8") as fo:
        for p in map(json.loads, open(os.path.join(d, "predictions_template.jsonl"), encoding="utf-8")):
            x = by_key.get((p["id"], p["qid"]))
            fo.write(json.dumps(p | {"probs": x["probs"] if x else p["probs"]}, ensure_ascii=False) + "\n")
    keep = ["id", "family", "level", "variant", "modality", "qid", "type", "gold", "top", "top_p", "p", "correct", "outcome", "error_tag"]
    with open(os.path.join(out, "questions_scored.jsonl"), "w", encoding="utf-8") as fo:
        for x in items:
            fo.write(json.dumps({k: x[k] for k in keep}, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "weak.jsonl"), "w", encoding="utf-8") as fo:
        for x in items:
            if x["outcome"] != "Correct":
                fo.write(json.dumps({k: x[k] for k in keep + ["probs", "q", "state", "images"]}, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), "questions": len(items), "skipped": len(skipped),
                      **{k: v for k, v in tot.items()}, "all_right": all_right, "ece": e}, indent=1))


if __name__ == "__main__":
    cmd, d = sys.argv[1], sys.argv[2]
    run(d) if cmd == "run" else report(d)
