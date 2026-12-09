"""API client and shared helpers for the eval scripts.

`valen_eval.py` imports this module for `env` (reads .env), `solve` (API call) and
`data_url` (image base64). The `fetch` command below is legacy: it downloads a HAL-X
internal dataset and is not used by this template — remove it before making the repo public.
"""
import argparse, base64, collections, concurrent.futures as cf, datetime, hashlib, heapq, io, json, math, os, re, sys, threading, time
import urllib.error, urllib.request

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
REPO = "mineria-agentic-datasets/thx02-training-data"
FILES = [
    "source_train_splits/di_train.jsonl",
    "round3_targeted_skills/train_round3.jsonl",
    "synthetic/nv_synth_final.jsonl",
    "synthetic/nv_synth_relabeled.jsonl",
    "synthetic/synth_snap/decisions.jsonl",
    "synthetic/synth_snap/emotion.jsonl",
    "synthetic/synth_snap/guard.jsonl",
    "synthetic/synth_snap/routing.jsonl",
    "synthetic/synth_snap/taxonomy.jsonl",
]
MODEL = "thx-03-light-base"
API = "https://api.hal-x.ai/v1/decide/batch"
THRESHOLD = 0.8  # ADR-0001
MAX_BODY = 7_500_000  # API limit is 8 MB


# ---------- secrets ----------

def env(name):
    if os.environ.get(name):
        return os.environ[name]
    p = os.path.join(ROOT, ".env")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8-sig"):
            k, _, v = line.strip().partition("=")
            if k == name and v.strip():
                return v.strip().strip('"').strip("'")
    sys.exit(f"{name} is not set: put it in .env")


def hf_token():
    t = os.environ.get("HF_TOKEN")
    p = os.path.expanduser("~/.cache/huggingface/token")
    return t or (open(p).read().strip() if os.path.exists(p) else None)


def hf_get(path):
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{path}"
    rq = urllib.request.Request(url, headers={"Authorization": f"Bearer {hf_token()}"})
    return urllib.request.urlopen(rq, timeout=300)


# ---------- fetch ----------

def fetch(files):
    for f in files:
        dst = os.path.join(DATA, f)
        if os.path.exists(dst):
            print("have", f)
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        print("downloading", f, flush=True)
        with hf_get(f) as r, open(dst + ".part", "wb") as out:
            while chunk := r.read(1 << 20):
                out.write(chunk)
        os.replace(dst + ".part", dst)


# ---------- normalize ----------

def options(q):
    if q["type"] == "choice":
        return list(q["criteria"])
    if q["type"] == "score":
        return list(range(len(q["criteria"])))
    return ["no", "yes"]


def to_gold(q, g, t):
    """Canonical Gold: choice -> option key, score -> level index, noul -> 'yes'/'no'. None = no Gold."""
    if g is None:
        g = t
    if g is None:
        return None
    opts, kind = options(q), q["type"]
    if isinstance(g, list):  # only a one-hot vector is Gold; anything else is a Soft target
        if len(g) != len(opts) or kind == "noul" or sorted(g)[-1] != 1.0 or sum(g) != 1.0:
            return None
        g = g.index(1.0) if kind == "score" else opts[g.index(1.0)]
    if kind == "noul":
        m = {True: "yes", False: "no", "yes": "yes", "no": "no", "true": "yes", "false": "no"}
        return m.get(g.lower() if isinstance(g, str) else g)
    if kind == "score":
        if isinstance(g, str) and g.isdigit():
            g = int(g)
        return g if type(g) is int and 0 <= g < len(opts) else None
    if isinstance(g, int) and not isinstance(g, bool) and str(g) not in opts and 0 <= g < len(opts):
        return opts[g]
    return str(g) if str(g) in opts else None


def normalize(raw, file, line):
    meta = raw.get("meta") or {}
    gold_src, targets = raw.get("gold") or {}, raw.get("targets") or {}
    gold = {}
    for name, q in raw.get("questions", {}).items():
        g = to_gold(q, gold_src.get(name), targets.get(name))
        if g is not None:
            gold[name] = g
    if not gold:
        return None
    short = file.rsplit("/", 1)[-1].removesuffix(".jsonl")
    rid = raw.get("id") or raw.get("rid") or hashlib.sha1(line.encode()).hexdigest()[:20]
    images = raw.get("images") or []
    state = raw.get("state")
    return {
        "id": f"{short}:{rid}",
        "tags": {
            "file": short,
            "src": raw.get("src") or f"synth_{meta.get('gen', short)}",
            "family": raw.get("family") or meta.get("domain") or "-",  # synthetic meta.group is a batch id, not a category
            "modality": "image" if images else "text",
            "lang": meta.get("lang") or meta.get("language") or meta.get("locale") or "?",
            "domain": meta.get("domain") or "-",
        },
        "state": "" if state in ({}, None) else state,
        "questions": {n: raw["questions"][n] for n in gold},
        "images": [images] if isinstance(images, str) else images,
        "gold": gold,
    }


# ---------- sample ----------

def sample(run_dir, per, modality, files):
    keep = collections.defaultdict(list)  # stratum -> max-heap of (-hash, row)
    for f in files:
        path = os.path.join(DATA, f)
        if not os.path.exists(path):
            sys.exit(f"missing {path}: run `fetch` first")
        for line in open(path, encoding="utf-8"):
            row = normalize(json.loads(line), f, line)
            if not row or (modality != "all" and row["tags"]["modality"] != modality):
                continue
            t = row["tags"]
            h = -int(hashlib.sha1(row["id"].encode()).hexdigest()[:12], 16)
            heap = keep[(t["file"], t["src"], t["family"])]
            item = (h, row["id"], row)
            if len(heap) < per:
                heapq.heappush(heap, item)
            elif h > heap[0][0]:
                heapq.heapreplace(heap, item)
    os.makedirs(run_dir, exist_ok=True)
    n = 0
    with open(os.path.join(run_dir, "requests.jsonl"), "w", encoding="utf-8") as out:
        for k in sorted(keep):
            for _, _, row in sorted(keep[k], key=lambda x: x[1]):
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} rows from {len(keep)} strata -> {run_dir}/requests.jsonl")


# ---------- run ----------

def data_url(path):
    from PIL import Image  # images need Pillow in .venv
    local = os.path.join(DATA, path)
    if not os.path.exists(local):
        os.makedirs(os.path.dirname(local), exist_ok=True)
        with hf_get(path) as r:
            open(local, "wb").write(r.read())
    im = Image.open(local).convert("RGB")
    im.thumbnail((1500, 1500))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def item(row):
    it = {"state": row["state"], "questions": row["questions"]}
    if row["images"]:
        it["images"] = [data_url(p) for p in row["images"]]
    return it


class Fatal(Exception):
    pass


def post(key, items):
    body = json.dumps({"model": MODEL, "items": items}, ensure_ascii=False).encode()
    rq = urllib.request.Request(API, body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(rq, timeout=180) as r:
                return 200, json.loads(r.read())["results"]
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 413):
                return e.code, e.read().decode("utf-8", "replace")[:300]
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(2 ** attempt)  # 5xx, timeout, network: back off and retry
    raise Fatal("gave up after 6 attempts")


def solve(key, rows, items):
    """Results for rows, in order. A refused batch is halved until the bad row is isolated (Skipped)."""
    code, res = post(key, items)
    if code == 200:
        return res
    if code in (401, 403):
        raise Fatal(f"{code}: {res}")
    if len(rows) == 1:
        return [{"skipped": f"{code}: {res}"}]
    m = len(rows) // 2
    return solve(key, rows[:m], items[:m]) + solve(key, rows[m:], items[m:])


def chunks(rows, size):
    batch, nbytes = [], 0
    for row in rows:
        try:
            it = item(row)
        except Exception as e:  # unreadable image etc.
            yield [(row, None, f"input: {e}")]
            continue
        b = len(json.dumps(it, ensure_ascii=False).encode())
        if batch and (len(batch) >= size or nbytes + b > MAX_BODY):
            yield batch
            batch, nbytes = [], 0
        batch.append((row, it, None))
        nbytes += b
    if batch:
        yield batch


def run(run_dir, size, workers):
    key = env("HALX_API_KEY")
    src, dst = os.path.join(run_dir, "requests.jsonl"), os.path.join(run_dir, "answers.jsonl")
    done = set()
    if os.path.exists(dst):
        for line in open(dst, encoding="utf-8"):
            try:
                done.add(json.loads(line)["id"])
            except ValueError:
                pass  # torn last line from an interrupted run
    rows = [r for r in map(json.loads, open(src, encoding="utf-8")) if r["id"] not in done]
    meta_path = os.path.join(run_dir, "meta.json")
    if not os.path.exists(meta_path):
        json.dump({"model": MODEL, "api": API, "date": datetime.date.today().isoformat(), "threshold": THRESHOLD},
                  open(meta_path, "w"), indent=1)
    print(f"{len(done)} done, {len(rows)} to go", flush=True)
    lock, count = threading.Lock(), [0]

    def work(batch):
        out = [(r, None, err) for r, it, err in batch if err]
        live = [(r, it) for r, it, err in batch if not err]
        if live:
            res = solve(key, [r for r, _ in live], [it for _, it in live])
            out += [(r, x, None) for (r, _), x in zip(live, res)]
        with lock, open(dst, "a", encoding="utf-8") as f:
            for r, x, err in out:
                x = x or {}
                skipped = err or x.get("skipped") or (None if x.get("answers") else str(x.get("error") or "no answers"))
                f.write(json.dumps({"id": r["id"], "answers": x.get("answers"), "skipped": skipped}, ensure_ascii=False) + "\n")
            count[0] += len(out)
            print(f"  {count[0]}/{len(rows)}", flush=True)

    with cf.ThreadPoolExecutor(workers) as ex:  # keep only a few batches in memory (images are big)
        pending = set()
        for b in chunks(rows, size):
            pending.add(ex.submit(work, b))
            if len(pending) >= workers * 2:
                finished, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
                for f in finished:
                    f.result()  # surface Fatal
        for f in cf.as_completed(pending):
            f.result()


# ---------- score ----------

def judge(q, a, gold):
    """(Outcome, Gold probability, levels off or None) for one answer. ADR-0001."""
    if q["type"] == "noul":
        p_yes = float(a["noul"])
        probs = {"yes": p_yes, "no": 1 - p_yes}
    else:
        probs = {k: float(v) for k, v in a["probabilities"].items()}
    key = str(gold)
    p = probs.get(key, 0.0)
    outcome = "Correct" if p > THRESHOLD else "Unsure" if p >= max(probs.values()) else "Wrong"
    off = None
    if q["type"] == "score":
        top = max(probs, key=probs.get)
        off = abs(int(top) - gold)
    return outcome, p, off


LANG_ALIASES = {"jp": "ja", "us": "en"}  # ESCI uses market codes (us/es/jp)


def lang(code):
    code = str(code).lower()
    return LANG_ALIASES.get(code, code)


def report(run_dir, min_n):
    reqs = {r["id"]: r for r in map(json.loads, open(os.path.join(run_dir, "requests.jsonl"), encoding="utf-8"))}
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    dims = ["file", "src", "family", "question", "type", "modality", "lang", "domain"]
    stats = collections.defaultdict(lambda: collections.Counter())
    skipped, n_rows = collections.Counter(), 0
    with open(os.path.join(run_dir, "weak.jsonl"), "w", encoding="utf-8") as weak:
        for line in open(os.path.join(run_dir, "answers.jsonl"), encoding="utf-8"):
            try:
                ans = json.loads(line)
            except ValueError:
                continue
            row = reqs[ans["id"]]
            if ans["skipped"]:
                skipped[re.sub(r"\d+", "N", ans["skipped"])[:100]] += 1
                continue
            n_rows += 1
            verdicts = {}
            for name, g in row["gold"].items():
                q = row["questions"][name]
                a = (ans["answers"] or {}).get(name)
                if not a:
                    skipped["question missing in answer"] += 1
                    continue
                outcome, p, off = judge(q, a, g)
                verdicts[name] = {"outcome": outcome, "gold_probability": p, "levels_off": off}
                tags = {**row["tags"], "lang": lang(row["tags"]["lang"]), "question": name, "type": q["type"]}
                keys = [("ALL", "all")] + [(d, tags[d]) for d in dims] + [("slice", " / ".join(tags[d] for d in dims))]
                for k in keys:
                    s = stats[k]
                    s["n"] += 1
                    s[outcome] += 1
                    s["logloss"] += -math.log(max(p, 1e-15))
                    if off is not None:
                        s["off_n"] += 1
                        s["off"] += off
            if any(v["outcome"] != "Correct" for v in verdicts.values()):
                weak.write(json.dumps({**row, "answers": ans["answers"], "verdicts": verdicts}, ensure_ascii=False) + "\n")

    def table(dim, sort_weak=False):
        rows = [(v, s) for (d, v), s in stats.items() if d == dim and s["n"] >= (min_n if dim == "slice" else 1)]
        rows.sort(key=lambda x: (-(x[1]["Unsure"] + x[1]["Wrong"]) / x[1]["n"]) if sort_weak else (-x[1]["n"],))
        out = [f"| {dim} | n | Correct | Unsure | Wrong | log-loss | score levels off |", "|---|--:|--:|--:|--:|--:|--:|"]
        for v, s in rows:
            pct = lambda k: f"{100 * s[k] / s['n']:.1f}%"
            off = f"{s['off'] / s['off_n']:.2f}" if s["off_n"] else ""
            out.append(f"| {v} | {s['n']} | {pct('Correct')} | {pct('Unsure')} | {pct('Wrong')} | {s['logloss'] / s['n']:.3f} | {off} |")
        return "\n".join(out)

    md = [f"# THX-03 Light base weak points: {os.path.basename(os.path.abspath(run_dir))}",
          f"Model `{meta['model']}` on {meta['api']}, run {meta['date']}. Correct = Gold probability > {meta['threshold']} (ADR-0001).",
          f"Rows answered: {n_rows}. Skipped: {sum(skipped.values())}.", "", "## Overall", table("ALL"),
          "", f"## Weakest slices (n >= {min_n}, by Unsure + Wrong)", table("slice", True)]
    for d in dims:
        md += ["", f"## By {d}", table(d, True)]
    if skipped:
        md += ["", "## Skipped", "| reason | rows |", "|---|--:|"] + [f"| {k} | {v} |" for k, v in skipped.most_common()]
    open(os.path.join(run_dir, "report.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md[:6]))
    print(f"-> {run_dir}/report.md, {run_dir}/weak.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch"); p.add_argument("--files", nargs="*", default=FILES)
    p = sub.add_parser("sample"); p.add_argument("run_dir"); p.add_argument("--per", type=int, default=300)
    p.add_argument("--modality", choices=["text", "image", "all"], default="text"); p.add_argument("--files", nargs="*", default=FILES)
    p = sub.add_parser("run"); p.add_argument("run_dir"); p.add_argument("--batch", type=int, default=100); p.add_argument("--workers", type=int, default=3)
    p = sub.add_parser("report"); p.add_argument("run_dir"); p.add_argument("--min-n", type=int, default=30)
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(a.files)
    elif a.cmd == "sample":
        sample(a.run_dir, a.per, a.modality, a.files)
    elif a.cmd == "run":
        try:
            run(a.run_dir, a.batch, a.workers)
        except Fatal as e:
            sys.exit(f"stopped: {e} (re-run to resume)")
    else:
        report(a.run_dir, a.min_n)
