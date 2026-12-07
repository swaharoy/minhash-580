# MinHash reuse for LLM agents (COMP 480/580, Assignment 2)

MinHash + LSH search to make the Spartacus agent cheaper without losing verified accuracy:

| File | What it does |
|---|---|
| `minhash.py` | MinHash signatures over word 3-shingles (128 universal hash functions, seed 580) and LSH search with K hash values per table and L tables. Standard library only. |
| `policy.py` | Task-level reuse: before the agent runs, find a verified record that is the same request (LSH candidates, the dataset's validation fields, a similarity threshold calibrated from `history.jsonl`, answer consistency) and reuse its answer. |
| `content.py` | Content-level reuse: wraps `read_file`, `bash` and `grep`; a near-duplicate output is replaced by an exact unified diff against the most recent similar output, or returned unchanged when the diff does not save enough. Final design (v2): at the first such fold in a task, the other near-duplicates in that directory are returned with it as a chain of exact diffs, so the agent need not read them one by one. |
| `run.py` | Experiment driver: offline analyses, live agent runs, replay of the task-reuse configurations, diagnosis runs. |
| `analyze.py` | Tables and figures from `results/`. |

The harness, datasets and verifiers are used unmodified. Nothing in the method or in the default commands reads `hidden/` or
`MANIFEST.json`: answers are graded only through each dataset's own `verify.py`. One optional
evaluation check, `python3 run.py offline --check-answer-lines`, reads `hidden/content.json` to
count whether planted answer lines appear in folds; it is off by default, affects no decision,
and no number in the report depends on it.

## Setup

Either clone the three repositories side by side (the default paths of `run.py`):

```
assignment_2/
├── Assignment2_COMP_580/   course repo (datasets, verifiers)
├── Spartacus/              agent harness
└── minhash-580/            this repo
```

or point `run.py` at them from anywhere (global options go before the command):

- **Datasets:** `--datasets` takes names *or paths* of dataset folders (each with `env/` and
  `verify.py`), e.g. `python3 run.py live --datasets /data/assignment2/datasets/tickets,/data/heldout/bugs`.
  Names are looked up under `--datasets-dir` (default `../Assignment2_COMP_580/assignment2/datasets`).
- **Spartacus:** `--spartacus <path to the repository>` or `SPARTACUS_HOME`; otherwise
  `../Spartacus` if present, else the installed package (`pip install <path to Spartacus>`).
- **Output:** `--results <folder>` (default `results/`, created on the first run; no results are
  committed). A task already logged in that folder is skipped, so an interrupted run resumes; to
  start over, or to run held-out tasks that reuse task ids, use a new folder for every step,
  including `analyze.py`: `python3 run.py --results /tmp/fresh live --datasets <path>`, then
  `.venv/bin/python analyze.py --results /tmp/fresh`.

- Python ≥ 3.9. `run.py` and the three method files need only the standard library.
- `analyze.py` needs matplotlib: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`.
- Live runs need a Gemini key, read by the harness from `~/.config/spartacus/env`:

```bash
mkdir -p ~/.config/spartacus
echo 'GEMINI_API_KEY=...' > ~/.config/spartacus/env && chmod 600 ~/.config/spartacus/env
```

## Reproducing the experiments

Datasets: hosts, configs, revisions, threads, code, logs, docs, tickets (370 tasks; bugs and
citations are used only in offline checks). Model `gemini-3.5-flash-lite`, 30 turns per task,
sub-agents off, the same prompt in every configuration.

**Everything in one go.** Set the three paths, then paste the whole block from inside this
repository (Gemini key set up as above; ≈ 80M input tokens, ≈ $25, a few hours). It writes every
log, table and figure to `$OUT`; if it is interrupted, paste it again and it resumes.

```bash
SPARTACUS=/path/to/Spartacus                          # the harness repository
DATASETS=/path/to/Assignment2_COMP_580/assignment2/datasets
OUT=results                                           # output folder (created if missing)

R="python3 run.py --spartacus $SPARTACUS --datasets-dir $DATASETS --results $OUT" && \
$R offline && \
$R live --config baseline,content --no-bundle --workers 2 --max-tokens 90000000 && \
$R diagnose --no-bundle --workers 2 && \
$R diagnose --out diagnose_bundle --workers 2 && \
$R replay && \
python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt && \
.venv/bin/python analyze.py --results $OUT
```

Results: `$OUT/tables/` and `$OUT/figures/` (and the logs under `$OUT/runs/`). The block is the
table below without the pilot (step 2), whose tasks the full run includes. The paths must not
contain spaces.

| Step | Command | LLM cost |
|---|---|---|
| 1. Offline analyses: MinHash accuracy, (K, L) sweep, LSH scaling, threshold calibration and sweeps, fold simulation | `python3 run.py offline` | none (≈ 1 min) |
| 2. Pilot: first 3 tasks per dataset, baseline + content | `python3 run.py pilot --no-bundle --workers 2` | ≈ 5M input tokens |
| 3. Full live runs, baseline + content v1 (paired per task) | `python3 run.py live --config baseline,content --no-bundle --workers 2 --max-tokens 90000000` | ≈ 64M input tokens (≈ $20) |
| 4. Diagnosis: content v1 again, with transcripts, on the tasks where a fold fired | `python3 run.py diagnose --no-bundle --workers 2` | ≈ 8M input tokens |
| 5. Final content design (v2, bundling) on the same tasks | `python3 run.py diagnose --out diagnose_bundle --workers 2` | ≈ 7M input tokens |
| 6. Task-only and both configurations, content v2 on all tasks, threshold sweep | `python3 run.py replay` | none |
| 7. Tables and figures (from everything above) | `.venv/bin/python analyze.py` | none |

**Content design iterations.** The main run (step 3) used the first content design (v1,
`--no-bundle`). It saved no tokens: folds fired in only 62 of 370 tasks, and in those the agent
made more requests. Transcripts (step 4) showed why; the final design (v2, the default in
`content.py`) bundles near-duplicates and was evaluated on the same 62 tasks (step 5). Bundling
changes nothing before a task's first fold, so `replay` composes v2 on all tasks from the v1 rows
of tasks without a fold and the v2 reruns of the others (`results/runs/content_v2`, `both_v2`).

- Live logs: `results/runs/<config>/<dataset>.jsonl`, one row per task (pass/fail, failed checks,
  answer, requests, input/output tokens, tool calls per tool, wall time, turn cap, compaction,
  fold statistics). A rerun skips completed tasks and retries failed API calls, so an
  interrupted run resumes where it stopped. `--datasets` and `--limit N` select a subset.
- `--max-tokens` is a budget for the whole run: no new task starts once the logged input tokens
  reach it; it never cuts a task short.
- Outputs: `results/offline/*.json`, `results/replay/threshold_sweep.json`,
  `results/tables/*.{csv,tex}`, `results/figures/*.{pdf,png}`.

**Replay (step 6).** Task-level reuse decides only *whether* the agent runs; when it runs, its
input is identical to the matching live configuration. So the task-only configuration is the
policy walked over the tasks in `seq` order on top of the baseline logs (both: on top of the
content logs): a reused answer is graded by `verify.py` and costs only the lookup; any other task
takes its logged run, and its answer is indexed only if it passed verification. This is what a
live run would do, with one sample per task.

**Randomness.** The MinHash hash functions are fixed by seed 580 and tasks are processed in `seq`
order, so steps 1, 6 and 7 are deterministic. LLM sampling cannot be seeded through the harness,
so live runs vary from run to run.

## Using the modules

```python
import policy, content
from spartacus import Harness

index = policy.TaskPolicy("datasets/tickets/env")      # indexes history.jsonl
decision = index.lookup(task)                            # Decision(answer, source, similarity, schema) or None
if decision is None:
    reuse = content.ContentReuse(workdir)
    Harness(workdir, extra_tools=reuse.tools()).run(prompt)
    # ... after verify.py passes:
    index.add(task, answer)
```
