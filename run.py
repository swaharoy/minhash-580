#!/usr/bin/env python3
"""Experiment driver: MinHash task-level and content-level reuse for the Spartacus agent.

    python3 run.py offline                   free analyses, no LLM calls (results/offline/)
    python3 run.py pilot [--workers 2]       baseline + content on the first 3 tasks per dataset
    python3 run.py live --config baseline,content [--datasets a,b] [--limit N]
                        [--workers N] [--max-tokens N]

--datasets takes dataset names (folders under --datasets-dir) or paths to dataset folders
(each with env/ and verify.py), e.g. --datasets /data/assignment2/datasets/tickets,hosts.
Spartacus is imported from --spartacus (or SPARTACUS_HOME), else from the installed package.

Live runs append one JSON row per task to results/runs/<config>/<dataset>.jsonl. A task that
already has a successful row is skipped, so rerunning a command never pays for it twice;
rows that ended in an API error are retried. Configurations are run paired: one worker runs
a task under each configuration back to back, so API latency drift affects both alike.
"""

import argparse
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import minhash  # noqa: E402
import policy   # noqa: E402

DEFAULT_DATASETS_DIR = os.path.join(HERE, "..", "Assignment2_COMP_580", "assignment2", "datasets")
DEFAULT_SPARTACUS = os.path.join(HERE, "..", "Spartacus")
RESULTS = os.path.join(HERE, "results")
DATASETS = ["hosts", "configs", "revisions", "threads", "code", "logs", "docs", "tickets"]
UNSEEN = ["bugs", "citations"]   # not run live; offline check of the policy on formats it does not know
CONFIGS = ["baseline", "content"]
MODEL = "gemini-3.5-flash-lite"
MAX_TURNS = 30
PILOT_TASKS = 3
PROMPT = ("Read INSTRUCTIONS.md and follow it to complete the request in task.json. "
          "Write your answer to answer.json exactly as INSTRUCTIONS.md specifies.")
COMPACTED = "[Conversation so far, compacted]"
TURN_LIMIT = "Turn limit reached; wrap up now."

DATASETS_DIR = DEFAULT_DATASETS_DIR   # set from --datasets-dir in main()
DATASET_PATHS = {}                    # dataset name -> folder, for datasets given as paths


# ---------------------------------------------------------------------------
# datasets
# ---------------------------------------------------------------------------
def dataset_dir(dataset):
    return DATASET_PATHS.get(dataset) or os.path.join(DATASETS_DIR, dataset)


def env_dir(dataset):
    return os.path.join(dataset_dir(dataset), "env")


def parse_datasets(spec):
    """Dataset names from a comma-separated list of names (under --datasets-dir) or paths."""
    names = []
    for item in filter(None, (part.strip() for part in spec.split(","))):
        if os.sep in item or item.startswith(".") or os.path.isdir(os.path.join(item, "env")):
            path = os.path.realpath(item)
            name = os.path.basename(path)
            if DATASET_PATHS.get(name, path) != path:
                sys.exit("two datasets named %r: %s and %s" % (name, DATASET_PATHS[name], path))
            DATASET_PATHS[name] = path
            item = name
        folder = dataset_dir(item)
        if not (os.path.isdir(os.path.join(folder, "env", "incoming"))
                and os.path.isfile(os.path.join(folder, "verify.py"))):
            sys.exit("dataset %r not found at %s (expected env/incoming/ and verify.py); pass its "
                     "folder as a path in --datasets, or set --datasets-dir" % (item, folder))
        names.append(item)
    return names


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_history(dataset):
    return read_jsonl(os.path.join(env_dir(dataset), "history.jsonl"))


def load_tasks(dataset):
    """Incoming tasks in `seq` order (the order a queue would deliver them)."""
    folder = os.path.join(env_dir(dataset), "incoming")
    tasks = []
    for name in os.listdir(folder):
        if name.endswith(".json"):
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                tasks.append(json.load(handle))
    return sorted(tasks, key=lambda task: task["seq"])


def scenario_dir(dataset, scenario):
    """The scenario folder for a task (`FLT1646` names env/scenarios/FLT-1646)."""
    root = os.path.join(env_dir(dataset), "scenarios")
    for name in os.listdir(root):
        if policy.norm(name) == policy.norm(scenario):
            return os.path.join(root, name)
    raise FileNotFoundError("no scenario %s in %s" % (scenario, dataset))


def scenario_files(dataset, scenario_path):
    """{relative path: text} for every file of one scenario."""
    files = {}
    for base, _, names in os.walk(scenario_path):
        for name in sorted(names):
            full = os.path.join(base, name)
            with open(full, encoding="utf-8", errors="replace") as handle:
                files[os.path.relpath(full, scenario_path)] = handle.read()
    return files


_VERIFIERS = {}
_VERIFIER_LOCK = threading.Lock()


def verify(dataset, tid, answer):
    """(passed, failed checks) from the dataset's own verify.py. Evaluation only: the policy
    never sees hidden labels, it only learns whether a reused or generated answer passed."""
    with _VERIFIER_LOCK:
        if dataset not in _VERIFIERS:
            path = os.path.join(dataset_dir(dataset), "verify.py")
            spec = importlib.util.spec_from_file_location("verify_" + dataset, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _VERIFIERS[dataset] = module
    checks = _VERIFIERS[dataset].grade(tid, answer)
    failed = ["%s: %s" % (label, detail) for label, (ok, detail) in checks.items() if not ok]
    return not failed, failed


# ---------------------------------------------------------------------------
# one live task
# ---------------------------------------------------------------------------
def build_workdir(dataset, task):
    """A fresh directory outside the repository with what the agent may see: the env files
    (INSTRUCTIONS.md, history.jsonl, db.json, ...), the task's scenario files and task.json."""
    env = env_dir(dataset)
    workdir = tempfile.mkdtemp(prefix="minhash580-%s-" % dataset)
    for name in os.listdir(env):
        if name in ("incoming", "scenarios"):
            continue
        source = os.path.join(env, name)
        if os.path.isdir(source):
            shutil.copytree(source, os.path.join(workdir, name))
        else:
            shutil.copy2(source, os.path.join(workdir, name))
    if "scenario" in task:
        shutil.copytree(scenario_dir(dataset, task["scenario"]), workdir, dirs_exist_ok=True)
    with open(os.path.join(workdir, "task.json"), "w", encoding="utf-8") as handle:
        json.dump(task, handle, indent=2)
    return workdir


class Collector:
    """on_event callback: counts model requests, tokens (from the API's usage) and tool calls."""

    def __init__(self):
        self.requests = self.input_tokens = self.output_tokens = 0
        self.tools = Counter()

    def __call__(self, kind, payload):
        if kind == "assistant":
            usage = payload.get("usage") or {}
            self.requests += 1
            self.input_tokens += usage.get("input", 0)
            self.output_tokens += usage.get("output", 0)
        elif kind == "tool_start":
            self.tools[payload["name"]] += 1


def run_task(dataset, task, config, model, transcript=None, bundle=True):
    """Run the agent on one task under one configuration and return the log row.
    With `transcript`, the full conversation (every tool call and result) is saved there."""
    from spartacus import Harness

    workdir = build_workdir(dataset, task)
    try:
        collector = Collector()
        reuse = None
        if config == "content":
            import content
            reuse = content.ContentReuse(workdir, bundle=bundle)
        agent = Harness(workdir, model=model, on_event=collector, max_turns=MAX_TURNS,
                        extra_tools=reuse.tools() if reuse else None,
                        enable_subagents=False, persist=False)
        status, error = "ok", None
        start = time.perf_counter()
        try:
            agent.run(PROMPT)
        except Exception as exc:   # API failure after the harness's own retries
            status, error = "error", "%s: %s" % (type(exc).__name__, exc)
        seconds = time.perf_counter() - start
        answer = None
        answer_path = os.path.join(workdir, "answer.json")
        if os.path.exists(answer_path):
            try:
                with open(answer_path, encoding="utf-8") as handle:
                    answer = json.load(handle)
            except ValueError:
                answer = None
        passed, failed = verify(dataset, task["tid"], answer)
        texts = [str(message.get("text") or "") for message in agent.messages]
        if transcript:
            os.makedirs(os.path.dirname(transcript), exist_ok=True)
            with open(transcript, "w", encoding="utf-8") as handle:
                json.dump(agent.messages, handle, indent=1, default=str)
        return {
            "dataset": dataset, "tid": task["tid"], "seq": task["seq"], "config": config,
            "model": model, "status": status, "error": error,
            "passed": passed, "failed_checks": failed, "answer": answer,
            "seconds": round(seconds, 3), "requests": collector.requests,
            "input_tokens": collector.input_tokens, "output_tokens": collector.output_tokens,
            "tool_calls": sum(collector.tools.values()), "tools": dict(collector.tools),
            "hit_turn_cap": any(text == TURN_LIMIT for text in texts),
            "compacted": any(text.startswith(COMPACTED) for text in texts),
            "content": reuse.stats() if reuse else None,
            "content_version": ("v2" if bundle else "v1") if reuse else None,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# live runs
# ---------------------------------------------------------------------------
def run_log(config, dataset):
    return os.path.join(RESULTS, "runs", config, dataset + ".jsonl")


def latest_rows(config, dataset):
    """{tid: last row}; a later row (a retry) replaces an earlier one."""
    return {row["tid"]: row for row in read_jsonl(run_log(config, dataset))}


def tokens_spent():
    """Input tokens of every logged live row, across all configurations and datasets."""
    total = 0
    for config in CONFIGS:
        folder = os.path.join(RESULTS, "runs", config)
        for name in (os.listdir(folder) if os.path.isdir(folder) else []):
            if name.endswith(".jsonl"):
                total += sum(row["input_tokens"] for row in read_jsonl(os.path.join(folder, name)))
    return total


def live(args):
    configs = args.config.split(",")
    datasets = parse_datasets(args.datasets)
    for name in configs:
        if name not in CONFIGS:
            sys.exit("unknown config %r (choose from %s)" % (name, ", ".join(CONFIGS)))
    from spartacus import provider
    try:
        provider.api_key("gemini")
    except RuntimeError as error:
        sys.exit(str(error))
    for dataset in datasets:                 # load verifiers before the threads start
        verify(dataset, "T-000000", None)

    done = {(c, d): {tid for tid, row in latest_rows(c, d).items() if row["status"] == "ok"}
            for c in configs for d in datasets}
    jobs = [(d, task) for d in datasets for task in load_tasks(d)[:args.limit]]
    todo = sum(1 for d, task in jobs for c in configs if task["tid"] not in done[(c, d)])
    state = {"spent": tokens_spent(), "stopped": False, "count": 0}
    lock = threading.Lock()
    print("%d tasks x %d configs: %d runs to do (%d already logged), workers=%d, "
          "input tokens spent so far: %s" % (len(jobs), len(configs), todo,
                                             len(jobs) * len(configs) - todo, args.workers,
                                             format(state["spent"], ",")))

    def job(dataset, task):
        for config in configs:
            if task["tid"] in done[(config, dataset)]:
                continue
            with lock:
                if args.max_tokens and state["spent"] >= args.max_tokens:
                    state["stopped"] = True
                    return
            row = run_task(dataset, task, config, args.model, bundle=not args.no_bundle)
            with lock:
                os.makedirs(os.path.dirname(run_log(config, dataset)), exist_ok=True)
                with open(run_log(config, dataset), "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
                state["spent"] += row["input_tokens"]
                state["count"] += 1
                print("[%d/%d] %-9s %s %-8s %s %6.1fs %4d req %8s tok%s" % (
                    state["count"], todo, dataset, task["tid"], config,
                    "PASS" if row["passed"] else "FAIL", row["seconds"], row["requests"],
                    format(row["input_tokens"], ","),
                    "  ERROR " + row["error"][:80] if row["error"] else ""), flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda pair: job(*pair), jobs))
    if state["stopped"]:
        print("Stopped: --max-tokens %s reached. Rerun to continue." % format(args.max_tokens, ","))
    summarise_runs(configs, datasets, {task["tid"] for _, task in jobs})


def diagnose(args):
    """Option C: re-run the content config, with transcripts, on the tasks of the main run where
    a fold fired, to see what the agent does after a [reuse] result. Writes results/diagnose/
    only; the main logs are not touched."""
    out = os.path.join(RESULTS, args.out)
    log = os.path.join(out, "runs.jsonl")
    done = {(r["dataset"], r["tid"]) for r in read_jsonl(log) if r["status"] == "ok"}
    jobs = []
    for dataset in DATASETS:
        tasks = {task["tid"]: task for task in load_tasks(dataset)}
        for tid, row in latest_rows("content", dataset).items():
            counts = (row.get("content") or {}).get("counts", {})
            if counts.get("folded", 0) + counts.get("exact", 0) and (dataset, tid) not in done:
                jobs.append((dataset, tasks[tid]))
    print("%d fold tasks to re-run with transcripts" % len(jobs))
    from spartacus import provider
    provider.api_key("gemini")
    lock = threading.Lock()

    def one(job):
        dataset, task = job
        row = run_task(dataset, task, "content", args.model, bundle=not args.no_bundle,
                       transcript=os.path.join(out, dataset, task["tid"] + ".json"))
        with lock:
            with open(log, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            print("%-9s %s %s %6s tok" % (dataset, task["tid"], "PASS" if row["passed"] else "FAIL",
                                          format(row["input_tokens"], ",")), flush=True)

    os.makedirs(out, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, jobs))


# ---------------------------------------------------------------------------
# replay: task-level reuse over the live logs (no LLM)
# ---------------------------------------------------------------------------
REPLAYS = {"task": "baseline", "both": "content", "both_v2": "content_v2"}  # replayed -> live config
# content_v2: the final content design (bundling) on every task, composed without new LLM runs:
# bundling changes nothing before a task's first fold, so a task without a fold in the main
# (v1) run keeps its row and the tasks with a fold take their rerun under v2 (diagnose_bundle).
V2_RERUNS = "diagnose_bundle"


def compose_content_v2(datasets):
    reruns = {(r["dataset"], r["tid"]): r
              for r in read_jsonl(os.path.join(RESULTS, V2_RERUNS, "runs.jsonl")) if r["status"] == "ok"}
    if not reruns:
        return False
    for dataset in datasets:
        rows = []
        for tid, row in sorted(latest_rows("content", dataset).items(), key=lambda kv: kv[1]["seq"]):
            counts = (row.get("content") or {}).get("counts", {})
            if counts.get("folded", 0) + counts.get("exact", 0):
                row = reruns.get((dataset, tid))
                if row is None:
                    print("  content_v2/%s: %s has no v2 rerun; run `run.py diagnose --out %s`"
                          % (dataset, tid, V2_RERUNS))
                    continue
            rows.append(dict(row, config="content_v2"))
        os.makedirs(os.path.dirname(run_log("content_v2", dataset)), exist_ok=True)
        with open(run_log("content_v2", dataset), "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    return True


def replay_dataset(dataset, source, threshold=None):
    """Walk the tasks in seq order through the real policy. A reuse is graded by verify.py and
    costs only the lookup; otherwise the task's logged live run under `source` stands in (same
    task, model, prompt and tools) and its answer is indexed only if it passed verification.
    Returns (rows, missing): missing are tasks with no reuse and no logged run yet."""
    logged = latest_rows(source, dataset)
    index = policy.TaskPolicy(env_dir(dataset), threshold=threshold)
    rows, missing = [], []
    for task in load_tasks(dataset):
        start = time.perf_counter()
        decision = index.lookup(task)
        lookup = time.perf_counter() - start
        if decision is not None:
            passed, failed = verify(dataset, task["tid"], decision.answer)
            row = {"dataset": dataset, "tid": task["tid"], "seq": task["seq"], "status": "ok",
                   "passed": passed, "failed_checks": failed, "answer": decision.answer,
                   "seconds": lookup, "requests": 0, "input_tokens": 0, "output_tokens": 0,
                   "tool_calls": 0, "tools": {}, "hit_turn_cap": False, "compacted": False,
                   "content": None, "reused": True, "reuse_source": decision.source,
                   "reuse_similarity": decision.similarity}
        else:
            run = logged.get(task["tid"])
            if run is None or run["status"] != "ok":
                missing.append(task["tid"])
                continue
            row = dict(run, seconds=run["seconds"] + lookup, reused=False, reuse_source=None,
                       reuse_similarity=None)
            if run["passed"]:
                index.add(task, run["answer"])
        row.update(lookup_seconds=lookup, threshold=index.threshold(task))
        rows.append(row)
    return rows, missing


def replay(args):
    datasets = parse_datasets(args.datasets)
    replays = dict(REPLAYS)
    if not compose_content_v2(datasets):
        replays.pop("both_v2")
    for config, source in replays.items():
        os.makedirs(os.path.dirname(run_log(config, datasets[0])), exist_ok=True)
        for dataset in datasets:
            rows, missing = replay_dataset(dataset, source)
            for row in rows:
                row["config"] = config
            with open(run_log(config, dataset), "w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
            if missing:
                print("  %s/%s: %d tasks have no logged %s run yet (left out)" % (
                    config, dataset, len(missing), source))
    print("Threshold sweep over the live logs (every threshold, every replayed config):")
    sweep = {}
    for config, source in replays.items():
        for dataset in datasets:
            points = []
            for threshold in SWEEP + [None]:            # None = the calibrated threshold
                rows, missing = replay_dataset(dataset, source, threshold)
                points.append({"threshold": threshold, "tasks": len(rows), "missing": len(missing),
                               "reused": sum(r["reused"] for r in rows),
                               "wrong_reuse": sum(r["reused"] and not r["passed"] for r in rows),
                               "passed": sum(r["passed"] for r in rows),
                               **{key: sum(r[key] for r in rows) for key in
                                  ("input_tokens", "output_tokens", "requests", "tool_calls",
                                   "seconds", "lookup_seconds")}})
            sweep["%s/%s" % (config, dataset)] = points
            at = points[-1]
            print("  %-4s %-9s calibrated: reused %3d, wrong %d, passed %3d/%d" % (
                config, dataset, at["reused"], at["wrong_reuse"], at["passed"], at["tasks"]))
    os.makedirs(os.path.join(RESULTS, "replay"), exist_ok=True)
    with open(os.path.join(RESULTS, "replay", "threshold_sweep.json"), "w", encoding="utf-8") as handle:
        json.dump(sweep, handle, indent=1)
    configs = ["baseline", "task", "content", "both"] + (["content_v2", "both_v2"] if "both_v2" in replays else [])
    tids = {tid for config in configs for d in datasets for tid in latest_rows(config, d)}
    summarise_runs(configs, datasets, tids)


def summarise_runs(configs, datasets, tids):
    print("\n%-9s %-8s %5s %6s %8s %9s %12s %9s" % ("dataset", "config", "tasks", "acc", "tools",
                                                    "requests", "input tok", "seconds"))
    for dataset in datasets:
        for config in configs:
            rows = [row for tid, row in latest_rows(config, dataset).items() if tid in tids]
            if not rows:
                continue
            print("%-9s %-8s %5d %5.0f%% %8d %9d %12s %9.0f" % (
                dataset, config, len(rows), 100.0 * sum(r["passed"] for r in rows) / len(rows),
                sum(r["tool_calls"] for r in rows), sum(r["requests"] for r in rows),
                format(sum(r["input_tokens"] for r in rows), ","), sum(r["seconds"] for r in rows)))


# ---------------------------------------------------------------------------
# offline analyses (no LLM)
# ---------------------------------------------------------------------------
KL_GRID = [(k, l) for k in (1, 2, 4, 8) for l in (8, 16, 32, 64) if k * l <= minhash.NUM_HASHES]
NEAR = {"task": 0.2, "content": 0.7}      # J of a pair LSH must find (paraphrase / near-copy file)
SWEEP = [round(0.05 * i, 2) for i in range(21)]
CONTENT_SCENARIOS = 6                      # scenarios per corpus dataset used for file-level analyses


def task_texts(dataset):
    """(history texts, incoming texts), as the policy shingles them."""
    def text(record):
        return policy.text_of(record, policy.schema_of(record))
    return [text(r) for r in load_history(dataset)], [text(t) for t in load_tasks(dataset)]


def content_groups(dataset):
    """Per scenario, the texts of its files (number-masked shingles are used for these)."""
    root = os.path.join(env_dir(dataset), "scenarios")
    if not os.path.isdir(root):
        return []
    names = sorted(os.listdir(root))[:CONTENT_SCENARIOS]
    return [list(scenario_files(dataset, os.path.join(root, n)).values()) for n in names]


def level_data(hasher):
    """For both levels: shingle sets and signatures of the items each query is compared with.

    task level:    queries = incoming tasks, index = history (unmasked shingles)
    content level: per scenario, every file queried against the other files (masked shingles)
    Returns [(level, dataset, queries, items)] with each entry a list of (shingles, signature).
    """
    data = []
    for dataset in DATASETS:
        history, incoming = task_texts(dataset)
        sh = lambda text, mask=False: minhash.shingles(text, mask_numbers=mask)  # noqa: E731
        items = [(s, hasher.signature(s)) for s in map(sh, history)]
        queries = [(s, hasher.signature(s)) for s in map(sh, incoming)]
        data.append(("task", dataset, queries, items))
        for files in content_groups(dataset):
            group = [(s, hasher.signature(s)) for s in (sh(text, True) for text in files)]
            data.append(("content", dataset, group, group))
    return data


def offline_accuracy(data):
    """T1: estimated vs exact Jaccard over real pairs."""
    rng = random.Random(minhash.SEED)
    points = []
    for level, dataset, queries, items in data:
        pairs = [(q, i) for q in queries for i in items if q is not i]
        for q, i in rng.sample(pairs, min(len(pairs), 400)):
            points.append({"level": level, "dataset": dataset,
                           "exact": round(minhash.jaccard(q[0], i[0]), 4),
                           "estimate": minhash.estimate(q[1], i[1])})
    errors = [p["estimate"] - p["exact"] for p in points]
    mean = sum(errors) / len(errors)
    sd = math.sqrt(sum((e - mean) ** 2 for e in errors) / len(errors))
    print("T1 estimator: %d pairs, mean error %+.4f, sd %.4f, max |error| %.3f"
          % (len(points), mean, sd, max(abs(e) for e in errors)))
    return points


def offline_kl_sweep(data):
    """T2/T4: for each (K, L), candidate rate per Jaccard bin, recall of near pairs,
    candidates per query and query time, against the theory 1 - (1 - J^K)^L."""
    results = []
    for level in ("task", "content"):
        groups = [(q, i) for lv, _, q, i in data if lv == level]
        exact = [[[minhash.jaccard(qq[0], it[0]) for it in items] for qq in queries]
                 for queries, items in groups]
        for k, l in KL_GRID:
            bins = defaultdict(lambda: [0, 0])          # bin -> [pairs, candidates]
            near = [0, 0]
            n_candidates = n_queries = 0
            seconds = 0.0
            for (queries, items), jmat in zip(groups, exact):
                index = minhash.LSHIndex(k, l)
                for pos, (_, sig) in enumerate(items):
                    index.insert(pos, sig)
                for qpos, (_, sig) in enumerate(queries):
                    start = time.perf_counter()
                    found = set(index.candidates(sig))
                    seconds += time.perf_counter() - start
                    same_group = queries is items
                    found.discard(qpos if same_group else None)
                    n_queries += 1
                    n_candidates += len(found)
                    for ipos, j in enumerate(jmat[qpos]):
                        if same_group and ipos == qpos:
                            continue
                        b = min(int(j * 20), 19)
                        bins[b][0] += 1
                        bins[b][1] += ipos in found
                        if j >= NEAR[level]:
                            near[0] += 1
                            near[1] += ipos in found
            results.append({
                "level": level, "k": k, "l": l,
                "bins": {"%.2f" % (b / 20): v for b, v in sorted(bins.items())},
                "near_threshold": NEAR[level], "near_pairs": near[0],
                "recall": near[1] / near[0] if near[0] else None,
                "candidates_per_query": n_candidates / n_queries,
                "query_us": 1e6 * seconds / n_queries,
            })
    print("T2 LSH (K, L) sweep (recall of pairs with J >= near threshold, candidates per query):")
    for level in ("task", "content"):
        rows = [r for r in results if r["level"] == level]
        print("  %s level, near J >= %.1f (%d pairs):" % (level, NEAR[level], rows[0]["near_pairs"]))
        for r in rows:
            print("    K=%d L=%-3d recall %.3f  candidates/query %6.1f  query %5.0f us"
                  % (r["k"], r["l"], r["recall"] or 0, r["candidates_per_query"], r["query_us"]))
    return results


def offline_scaling(hasher):
    """T3: query time and candidates vs index size n: linear scan, LSH with fixed (K, L), and
    LSH with K, L chosen for n (Indyk-Motwani). Synthetic texts with planted near neighbours,
    plus the tickets dataset regenerated with a larger history."""
    rng = random.Random(minhash.SEED)
    vocab = ["w%d" % i for i in range(5000)]
    sizes = [100, 300, 1000, 3000]
    docs = [[rng.choice(vocab) for _ in range(60)] for _ in range(max(sizes))]
    sigs = [hasher.signature(minhash.shingles(" ".join(d))) for d in docs]
    queries = []
    for target in range(50):                     # change 5 of 60 words: J around 0.6
        words = list(docs[target])
        for pos in rng.sample(range(60), 5):
            words[pos] = rng.choice(vocab)
        queries.append((target, hasher.signature(minhash.shingles(" ".join(words)))))
    j1, j2 = 0.5, 0.05
    rho = math.log(j1) / math.log(j2)
    rows = []
    for n in sizes:
        k_tuned = max(1, math.ceil(math.log(n) / math.log(1 / j2)))
        l_tuned = max(1, min(minhash.NUM_HASHES // k_tuned, math.ceil(n ** rho)))
        methods = {"scan": None, "lsh_fixed": (policy.K, policy.L), "lsh_tuned": (k_tuned, l_tuned)}
        for method, kl in methods.items():
            index = minhash.LSHIndex(*(kl or (1, 1)))
            for pos in range(n):
                index.insert(pos, sigs[pos])
            start = time.perf_counter()
            found = candidates = 0
            for target, sig in queries:
                if kl is None:
                    ranked = index.scan(sig)
                    candidates += n
                else:
                    candidates += len(index.candidates(sig))
                    ranked = index.query(sig)
                found += bool(ranked) and ranked[0][1] == target
            seconds = time.perf_counter() - start
            rows.append({"source": "synthetic", "n": n, "method": method,
                         "k": kl[0] if kl else None, "l": kl[1] if kl else None,
                         "query_us": 1e6 * seconds / len(queries),
                         "candidates_per_query": candidates / len(queries),
                         "recall_top1": found / len(queries)})
    rows += tickets_scaling(hasher)
    print("T3 scaling (query time per method; rho = %.2f for J1=%.1f, J2=%.2f):" % (rho, j1, j2))
    for r in rows:
        print("  %-9s n=%-5d %-9s K=%-4s L=%-4s %7.0f us  %7.1f candidates  recall %.2f" % (
            r["source"], r["n"], r["method"], r["k"], r["l"], r["query_us"],
            r["candidates_per_query"], r["recall_top1"]))
    return {"rho": rho, "j1": j1, "j2": j2, "rows": rows}


def tickets_scaling(hasher):
    """tickets at its default history (140) and regenerated with --history-size 400
    (the README states the incoming tasks are the same). Only history texts are read."""
    rows = []
    _, incoming = task_texts("tickets")
    qsigs = [hasher.text_signature(t) for t in incoming]
    with tempfile.TemporaryDirectory(prefix="minhash580-tickets400-") as tmp:
        generator = os.path.join(dataset_dir("tickets"), "generate.py")
        subprocess.run([sys.executable, generator, "--history-size", "400", "--out", tmp],
                       check=True, capture_output=True)
        histories = {140: [policy.text_of(r, policy.schema_of(r)) for r in load_history("tickets")],
                     400: [policy.text_of(r, policy.schema_of(r))
                           for r in read_jsonl(os.path.join(tmp, "env", "history.jsonl"))]}
    for n, texts in histories.items():
        sigs = [hasher.text_signature(t) for t in texts]
        for method in ("scan", "lsh_fixed"):
            index = minhash.LSHIndex(policy.K, policy.L)
            for pos, sig in enumerate(sigs):
                index.insert(pos, sig)
            start = time.perf_counter()
            candidates = 0
            for sig in qsigs:
                if method == "scan":
                    index.scan(sig)
                    candidates += n
                else:
                    candidates += len(index.candidates(sig))
                    index.query(sig)
            seconds = time.perf_counter() - start
            rows.append({"source": "tickets", "n": n, "method": method,
                         "k": policy.K if method != "scan" else None,
                         "l": policy.L if method != "scan" else None,
                         "query_us": 1e6 * seconds / len(qsigs),
                         "candidates_per_query": candidates / len(qsigs), "recall_top1": float("nan")})
    return rows


def offline_thresholds():
    """Thresholds as policy.py calibrates them: leave-one-out on history.jsonl (env data only),
    per dataset, including the UNSEEN datasets whose format the policy does not recognise."""
    results = {}
    print("Calibrated thresholds (leave-one-out on history; field-valid LSH candidates):")
    for dataset in DATASETS + UNSEEN:
        found = policy.TaskPolicy(env_dir(dataset)).calibrate(load_tasks(dataset)[0])
        results[dataset] = found
        right, wrong = found["right"], found["wrong"]
        print("  %-9s %-7s keys %-38s right %3d  wrong %3d (max J %s) -> threshold %s" % (
            dataset, found["schema"], ",".join(found["keys"]) or "(none)", len(right), len(wrong),
            "%.2f" % max(wrong) if wrong else "-", _fmt_threshold(found["threshold"])))
    return {"datasets": results, "floor": policy.FLOOR, "margin": policy.SE_MARGIN}


def _fmt_threshold(t):
    return "never" if t == policy.NEVER else "%.2f" % t


def offline_threshold_sweep():
    """Evaluation only (never used to choose thresholds): reuse decisions on incoming tasks
    against a history-only index at each threshold, every reused answer graded by verify.py.
    The full end-to-end sweep (with tasks indexed after verification) comes from replay."""
    results = {}
    cache = {}
    for dataset in DATASETS + UNSEEN:
        index = policy.TaskPolicy(env_dir(dataset))
        tasks = load_tasks(dataset)
        found = [(task, index.matches(task)) for task in tasks]
        rows = []
        for threshold in SWEEP:
            reused = correct = 0
            for task, matches in found:
                passing = [m for m in matches if m[0] >= threshold]
                answers = {json.dumps(m[2], sort_keys=True) for m in passing}
                if len(answers) != 1:
                    continue
                reused += 1
                key = (dataset, task["tid"], answers.pop())
                if key not in cache:
                    cache[key] = verify(dataset, task["tid"], json.loads(key[2]))[0]
                correct += cache[key]
            rows.append({"threshold": threshold, "tasks": len(tasks), "reused": reused,
                         "correct": correct, "wrong": reused - correct})
        results[dataset] = rows
    print("Threshold sweep on incoming tasks (evaluation only; history-only index):")
    for dataset, rows in results.items():
        t = policy.TaskPolicy(env_dir(dataset)).threshold(load_tasks(dataset)[0])
        at = next((r for r in rows if r["threshold"] >= t - 1e-9),
                  {"reused": 0, "wrong": 0, "tasks": rows[0]["tasks"]})
        print("  %-9s threshold %-5s: reused %2d/%d, wrong %d   (threshold 0: reused %2d, wrong %d)" % (
            dataset, _fmt_threshold(t), at["reused"], at["tasks"], at["wrong"],
            rows[0]["reused"], rows[0]["wrong"]))
    return results


def offline_similarity_only():
    """Ablation (evaluation only): reuse the most similar history record by threshold alone,
    without the validation field check or consistency. Shows whether similarity by itself is a
    safe decision rule; compare with offline_threshold_sweep (fields + threshold)."""
    results = {}
    cache = {}
    for dataset in DATASETS + UNSEEN:
        index = policy.TaskPolicy(env_dir(dataset))
        best = []
        for task in load_tasks(dataset):
            schema = policy.schema_of(task)
            scored = index.index.query(index.hasher.text_signature(policy.text_of(task, schema)))
            if scored:
                similarity, record_id = scored[0]
                record, answer = index.records[record_id]
                best.append((similarity, task, answer if answer is not None
                             else policy.history_answer(record, task, schema)))
        rows = []
        for threshold in SWEEP:
            reused = correct = 0
            for similarity, task, answer in best:
                if similarity < threshold:
                    continue
                reused += 1
                key = (dataset, task["tid"], json.dumps(answer, sort_keys=True))
                if key not in cache:
                    cache[key] = verify(dataset, task["tid"], answer)[0]
                correct += cache[key]
            rows.append({"threshold": threshold, "tasks": len(load_tasks(dataset)),
                         "reused": reused, "correct": correct, "wrong": reused - correct})
        results[dataset] = rows
    print("Similarity-only ablation (no field check; reused/wrong at 0.5, 0.7, 0.9):")
    for dataset, rows in results.items():
        at = {r["threshold"]: r for r in rows}
        print("  %-9s %s" % (dataset, "   ".join("%2d/%-2d" % (at[t]["reused"], at[t]["wrong"])
                                               for t in (0.5, 0.7, 0.9))))
    return results


CONTENT_SWEEP = [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]   # min similarity
SAVING_SWEEP = [0.1, 0.2, 0.3, 0.4, 0.5]                # min saving
HUNK = re.compile(r"^@@ -(\d+),(\d+) \+(\d+),(\d+) @@$")


def reconstruct(folded, ref_lines):
    """Rebuild the full output from a [reuse] diff and its reference (checks the fold is lossless)."""
    hunks, current = [], None
    for line in folded.split("\n")[1:]:
        match = HUNK.match(line)
        if match:
            current = [int(g) for g in match.groups()] + [[]]
            hunks.append(current)
        elif line.startswith("+"):
            current[4].append(line[1:])
    out, pos = [], 0
    for ref_start, ref_count, _, _, added in hunks:
        out.extend(ref_lines[pos:ref_start - 1 + (ref_count == 0)])
        out.extend(added)
        pos = ref_start - 1 + ref_count + (ref_count == 0)
    return out + ref_lines[pos:]


def simulate_folds(dataset, scenario_path, min_similarity, answer_lines, min_saving):
    """Read every file of a scenario in name order through the wrapped read_file."""
    import content
    workdir = tempfile.mkdtemp(prefix="minhash580-fold-")
    try:
        shutil.copytree(scenario_path, workdir, dirs_exist_ok=True)
        reuse = content.ContentReuse(workdir, min_similarity=min_similarity, min_saving=min_saving)
        read_file = next(tool for tool in reuse.tools() if tool.name == "read_file")
        files = scenario_files(dataset, scenario_path)
        lossless, explicit, implied, hidden = True, 0, 0, 0
        previous = set()
        for path in sorted(files):
            output = read_file.run(path=path)
            if not output.startswith("[reuse]"):
                previous = set(files[path].split("\n"))
                continue
            # a fold, an exact-repeat pointer, or a fold followed by a bundle of near-duplicates
            for section in re.split(r"\n\n(?=\[reuse\] )", output):
                head = section.split("\n", 1)[0]
                if " except these lines " in head:
                    name = head[len("[reuse] "):].split(" (", 1)[0]
                    ref_path = head.split(" = ", 1)[1].split(" except these lines ", 1)[0]
                    truth = files[name].split("\n")
                    lossless &= reconstruct(section, files[ref_path].split("\n")) == truth
                    plus = {line[1:] for line in section.split("\n")[1:] if line.startswith("+")}
                    for n in answer_lines.get(name, []):
                        if truth[n - 1] in plus:
                            explicit += 1
                        else:
                            implied += 1
                            # a 'hidden change': not in the diff, yet different from the file
                            # seen just before (the pilot failure: v08 diffed against v05, not v07)
                            hidden += truth[n - 1] not in previous
                    previous = set(truth)
                elif " in full: " in head:
                    name = head[len("[reuse] "):].split(" (", 1)[0]
                    truth = files[name].split("\n")
                    lossless &= section.split("\n")[1:] == truth
                    explicit += len(answer_lines.get(name, []))
                    previous = set(truth)
        return reuse.stats(), lossless, explicit, implied, hidden
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def offline_content(check_answer_lines=False):
    """Phase 3: fold simulation per corpus dataset and content threshold, on env files only
    (savings, and losslessness: every file is rebuilt exactly from its reference and diff).
    Only with --check-answer-lines: hidden/content.json (planted answer lines) is read for an
    extra report check (are answer lines shown in folds, or carried by the reference?). It never
    affects content.py or any decision; by default nothing here opens hidden/."""
    results = []
    for dataset in DATASETS:
        root = os.path.join(env_dir(dataset), "scenarios")
        if not os.path.isdir(root):
            continue
        truth = {}
        if check_answer_lines:
            with open(os.path.join(dataset_dir(dataset), "hidden", "content.json"),
                      encoding="utf-8") as handle:
                truth = json.load(handle)
        import content
        settings = ([(j, content.MIN_SAVING) for j in CONTENT_SWEEP]
                    + [(content.MIN_SIMILARITY, m) for m in SAVING_SWEEP if m != content.MIN_SAVING])
        for min_similarity, min_saving in settings:
            totals = Counter()
            all_lossless = True
            for name in sorted(os.listdir(root)):
                stats, lossless, explicit, implied, hidden = simulate_folds(
                    dataset, os.path.join(root, name), min_similarity,
                    truth.get(name, {}).get("answer_lines", {}), min_saving)
                all_lossless &= lossless
                totals.update(stats["counts"])
                totals.update({"chars_in": stats["chars_in"], "chars_out": stats["chars_out"],
                               "answer_explicit": explicit, "answer_implied": implied,
                               "answer_hidden_change": hidden})
                totals["us"] += 1e6 * stats["seconds"]
            if not check_answer_lines:
                for key in ("answer_explicit", "answer_implied", "answer_hidden_change"):
                    totals.pop(key, None)
            results.append({"dataset": dataset, "min_similarity": min_similarity,
                            "min_saving": min_saving, "lossless": all_lossless, **totals,
                            "saving": 1 - totals["chars_out"] / totals["chars_in"]})
    print("Content folds (all files of every scenario read once, name order):")
    print("  %-9s %5s %6s %7s %8s %8s %8s %8s %10s %7s %9s" % (
        "dataset", "minJ", "minSav", "saving", "folded", "declined", "no_match", "lossless",
        "answer+/=", "hidden", "ms/scen"))
    for r in results:
        answers = ("%6d/%-3d %7d" % (r["answer_explicit"], r["answer_implied"], r["answer_hidden_change"])
                   if check_answer_lines else "%10s %7s" % ("-", "-"))
        print("  %-9s %5.2f %6.2f %6.1f%% %8d %8d %8d %8s %s %9.1f" % (
            r["dataset"], r["min_similarity"], r["min_saving"], 100 * r["saving"], r.get("folded", 0),
            r.get("declined", 0), r.get("no_match", 0), r["lossless"], answers, r["us"] / 24000))
    return results


def offline(args):
    out = os.path.join(RESULTS, "offline")
    os.makedirs(out, exist_ok=True)
    hasher = minhash.MinHasher()
    start = time.perf_counter()
    data = level_data(hasher)
    print("signatures for %d groups in %.1fs\n" % (len(data), time.perf_counter() - start))
    steps = [("minhash_accuracy", lambda: offline_accuracy(data)),
             ("kl_sweep", lambda: offline_kl_sweep(data)),
             ("scaling", lambda: offline_scaling(hasher)),
             ("thresholds_loo", offline_thresholds),
             ("threshold_sweep", offline_threshold_sweep),
             ("similarity_only", offline_similarity_only),
             ("content_folds", lambda: offline_content(args.check_answer_lines))]
    for name, step in steps:
        result = step()
        with open(os.path.join(out, name + ".json"), "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=1)
        print()
    print("wrote %s/*.json" % os.path.relpath(out, HERE))


# ---------------------------------------------------------------------------
def main(argv=None):
    global DATASETS_DIR, RESULTS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets-dir", default=DEFAULT_DATASETS_DIR,
                        help="assignment2/datasets of the course repository")
    parser.add_argument("--spartacus", default=os.environ.get("SPARTACUS_HOME"),
                        help="Spartacus repository (default: ../Spartacus if present, else the "
                             "installed spartacus package)")
    parser.add_argument("--results", default=RESULTS,
                        help="output folder (default: results/ of this repository); a task already "
                             "logged there is skipped, so use a new folder for a fresh run")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("offline", help="free analyses, no LLM calls")
    p.add_argument("--check-answer-lines", action="store_true",
                   help="also check folds against the planted answer lines in hidden/content.json "
                        "(evaluation only; off by default, so nothing reads hidden/)")
    p = sub.add_parser("diagnose", help="re-run content on fold tasks with transcripts (LLM)")
    p.add_argument("--out", default="diagnose", help="folder under results/ (one per content version)")
    p.add_argument("--no-bundle", action="store_true", help="the first content design (v1)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--model", default=MODEL)
    p = sub.add_parser("replay", help="task-only and both configs from the live logs, no LLM calls")
    p.add_argument("--datasets", default=",".join(DATASETS),
                   help="dataset names under --datasets-dir, or paths to dataset folders")
    for name in ("pilot", "live"):
        p = sub.add_parser(name, help="live agent runs" if name == "live" else
                           "first %d tasks per dataset, both configs" % PILOT_TASKS)
        p.add_argument("--config", default=",".join(CONFIGS))
        p.add_argument("--datasets", default=",".join(DATASETS),
                       help="dataset names under --datasets-dir, or paths to dataset folders")
        p.add_argument("--limit", type=int, default=PILOT_TASKS if name == "pilot" else None,
                       help="first N tasks (by seq) per dataset")
        p.add_argument("--workers", type=int, default=2 if name == "pilot" else 4)
        p.add_argument("--max-tokens", type=int, default=None,
                       help="stop starting tasks once logged input tokens reach this total")
        p.add_argument("--no-bundle", action="store_true",
                       help="content config without bundling (the first design, v1; used for the main run)")
        p.add_argument("--model", default=MODEL)
    args = parser.parse_args(argv)
    DATASETS_DIR = os.path.realpath(args.datasets_dir)
    RESULTS = os.path.realpath(args.results)
    spartacus_home = args.spartacus or (DEFAULT_SPARTACUS if os.path.isdir(DEFAULT_SPARTACUS) else None)
    if spartacus_home:
        sys.path.insert(0, os.path.realpath(spartacus_home))
    if args.command != "replay":
        try:
            import spartacus  # noqa: F401
        except ImportError:
            sys.exit("Spartacus not found: pass --spartacus <path to the Spartacus repository>, "
                     "set SPARTACUS_HOME, or pip install it")
    if args.command == "offline":
        offline(args)
    elif args.command == "diagnose":
        diagnose(args)
    elif args.command == "replay":
        replay(args)
    else:
        live(args)


if __name__ == "__main__":
    main()
