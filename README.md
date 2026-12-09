# Decision Model Eval — komanda üçün şablon

Bu repo `thx-03-light-base` qərar modelini (api.hal-x.ai) **öz gold-labellı datanız** üzərində
yoxlamaq, zəif nöqtələrini tapmaq və Claude ilə hesabat hazırlamaq üçün hazır skriptləri saxlayır.

Əsas axın üç addımdır:

```
öz datanız  ->  valen_eval.py run  ->  valen_eval.py report  ->  Claude ilə təhlil
```

## 1. Quraşdırma

Python 3.10+ lazımdır. Windows-da:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```

`.env` faylına API açarını yazın (bu fayl heç vaxt commit olunmur):

```
HALX_API_KEY=...
```

> Açarı kodda, README-də və ya logda **heç vaxt** yazmayın. `.env` `.gitignore`-dadır.

## 2. Datanızı hazırlayın

`example_batch/` qovluğuna baxın — bu, işlək nümunədir. Öz batch-iniz üçün eyni qovluq
strukturunu yaradın (məsələn `my_batch/`):

| Fayl | Nədir | Modelə verilir? |
|---|---|---|
| `valen_input.jsonl` | `id`, `state`, `images`, `questions` — cavabsız suallar | **Bəli** |
| `images/` | vizual sualların şəkilləri (`valen_input`-da nisbi yol) | Bəli (base64) |
| `gold.jsonl` | `id`, `gold`, `meta` — düzgün cavablar və metadata | **Xeyr** |
| `predictions_template.jsonl` | hər sual üçün bir sətir, `probs` doldurulur | Xeyr (hesabat üçün) |
| `README.txt` | batch-in bir sətirlik təsviri (hesabatın başlığında görünür) | Xeyr |

### `valen_input.jsonl` sətri

```json
{"id": "my_family/g00000/base/en",
 "state": "Tapşırığın mətni / kontekst...",
 "images": [],
 "questions": {
   "decision_1": {"type": "choice", "instructions": "Sual?",
                  "criteria": {"a": "variant A", "b": "variant B", "c": "variant C"}},
   "decision_2": {"type": "noul", "instructions": "Bəli/xeyr sualı?",
                  "criteria": {"yes": "yes", "no": "no"}},
   "decision_3": {"type": "score", "instructions": "Hansı aralıq?",
                  "criteria": {"1": "aşağı", "2": "orta", "3": "yuxarı"}}
 }}
```

Sual tipləri: `choice` (variant seçimi), `noul` (bəli/xeyr), `score` (sıralı şkala, 1-dən başlayır).

### `gold.jsonl` sətri

```json
{"id": "my_family/g00000/base/en",
 "gold": {"decision_1": "c", "decision_2": "yes", "decision_3": "3"},
 "meta": {"family_id": "my.family_v1", "level": 1, "language": "en",
          "scenario_group": "my_family/g00000", "variant_kind": "base",
          "distractor_errors": {"decision_1": {"a": "alt:close", "b": "polarity"}}}}
```

`meta` sahələri hesabatın bölmələrini qurur: `family_id` (`.`-dan əvvəlki hissə ailə adıdır),
`level`, `language`, `scenario_group`, `variant_kind` (`base` / `invariant` / `contrast`),
`distractor_errors` (səhv variantın arxasındakı səbəb — hesabatın "hansı səhvi tutur" bölməsi).

> **Şəxsi data qaydası:** `halx-pii` datasını və şəxsi məlumatı API-yə **göndərməyin**.
> Müştəri adları, telefon, e-poçt, şəxsiyyət məlumatı olan sətirləri əvvəlcə təmizləyin.

## 3. İşə salın

```powershell
# API-dən keçir (resumable — yarıda qalsa təkrar işlədin, davam edir)
.venv\Scripts\python.exe valen_eval.py run my_batch

# Hesabat (HTML + PDF + weak.jsonl)
.venv\Scripts\python.exe valen_eval.py report my_batch
```

Nəticələr `my_batch/run/` və `my_batch/report/` qovluqlarına düşür:

| Fayl | Nədir |
|---|---|
| `run/answers.jsonl` | modelin xam cavabları (resumable) |
| `report/valen_batch_report.html` | əsas hesabat (brauzerdə açın) |
| `report/Valen-1.5-2B_on_my_batch.pdf` | eyni hesabat PDF kimi |
| `report/questions_scored.jsonl` | hər sual üzrə nəticə, ehtimallar, səhv teqi |
| `report/weak.jsonl` | yalnız Unsure/Wrong sətirlər — fine-tuning üçün xam material |
| `report/predictions.jsonl` | `predictions_template` formatında doldurulmuş ehtimallar |

## 4. Claude ilə hesabat

Repo-da `AGENTS.md` (və `CLAUDE.md`) var — Claude Code / Claude Desktop bu faylı avtomatik oxuyur
və repo qaydalarını (terminologiya, scoring, data qaydaları) bilir. Təhlil üçün Claude-a belə deyin:

> "`my_batch/report/` qovluğundakı nəticələri təhlil et: zəif ailələri, səhv növlərini və
> fine-tuning üçün ən dəyərli nümunələri çıxar. `GLOSSARY.md` və `docs/adr/` terminologiyasına əməl et."

Claude `weak.jsonl`, `questions_scored.jsonl` və HTML hesabatı oxuyub sizə prioritetli zəiflik
siyahısı verə bilər.

## 5. Ölçmə qaydası (vacib)

Bu repo **ADR-0001** qaydası ilə ölçür: cavab yalnız Gold ehtimalı **0.8-dən yuxarı** olduqda
**Correct** sayılır. Qalanlar **Unsure** (Gold hələ də ən ehtimallı) və **Wrong** (başqa variant
daha ehtimallı) bölünür. Səbəb: 0.55 ehtimalla "düz" cavab da zəif nöqtədir, argmax bunu gizlədir.
Ətraflı: `docs/adr/0001-*.md`. Terminologiya: `GLOSSARY.md`.

## 6. GitHub-a yerləşdirmə

Bu qovluq artıq git repo-dur, ilk commit hazırdır. GitHub-da **boş** repo yaradın (private
tövsiyə olunur), sonra:

```powershell
git remote add origin https://github.com/<org>/<repo>.git
git branch -M main
git push -u origin main
```

`gh` CLI varsa bir əmrlə:

```powershell
gh repo create <org>/<repo> --private --source=. --push
```

> **Push etməzdən əvvəl yoxlayın:** `.env` faylı yoxdur (yalnız `.env.example`), `run/` və
> `report/` qovluqları yoxdur, `example_batch/` yalnız input+gold+images saxlayır.
> `git status` təmiz olmalıdır.

## Fayl strukturu

```
valen_eval.py            əsas skript: run / report
suallar_eval.py          metrikalar (judge, summ, ECE, cədvəllər) — valen_eval import edir
thx_eval.py              API çağırışı (solve), .env oxuma, şəkil base64 — valen_eval import edir
test_valen_eval.py       özünü yoxlama (python test_valen_eval.py)
GLOSSARY.md              terminlər (Gold, Outcome, Weak row, Slice ...)
docs/adr/                scoring qərarları (0001, 0002)
example_batch/           işlək nümunə data (6.5 MB)
```

## Qeydlər

- PDF hesabatı üçün Windows-da Microsoft Edge lazımdır (`suallar_eval.py`-də `EDGE` yolu).
  Edge yoxdursa HTML hesabat kifayətdir; PDF addımı xəta verərsə, HTML-i brauzerdən çap edin.
- API batch-i rədd edərsə (400), skript batch-i yarıya bölüb səhv sətri təcrid edir və **Skipped**
  kimi işarələyir — Wrong saymır.
- Şəkillər API-yə kiçildilmədən göndərilir (nümunədə <10 KB). Böyük şəkillər üçün
  `thx_eval.data_url()` istifadə edin (1500 px-ə kiçildir, Pillow tələb edir).
- `thx_eval.py`-də `fetch` funksiyası HAL-X-ın daxili HuggingFace datasına
  (`mineria-agentic-datasets/thx02-training-data`) istinad edir. Bu repoda istifadə olunmur
  (öz datanızı `valen_eval.py` ilə verirsiniz). Repo-nu **ictimai** etsəniz, `fetch`, `FILES`,
  `REPO`, `hf_get` və `hf_token` hissələrini silin — daxili data adı görünməsin.
