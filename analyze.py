"""Tables and figures for the report, from results/ only (no LLM calls, no dataset reads).

    .venv/bin/python analyze.py          (needs matplotlib: pip install -r requirements.txt)

Inputs:  results/offline/*.json (run.py offline), results/runs/<config>/*.jsonl (run.py live
         and run.py replay), results/replay/threshold_sweep.json, results/diagnose/ (optional).
Outputs: results/tables/*.csv and *.tex, results/figures/*.pdf and *.png.
With --results <folder>, reads and writes that folder instead (as run.py --results).
"""

import csv
import glob
import json
import math
import os
import statistics
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
TABLES = os.path.join(RESULTS, "tables")
FIGURES = os.path.join(RESULTS, "figures")

DATASETS = ["hosts", "configs", "revisions", "threads", "code", "logs", "docs", "tickets"]
CONFIGS = ["baseline", "task", "content", "both"]
LABELS = {"baseline": "Baseline", "task": "Task reuse", "content": "Content reuse", "both": "Both",
          "content_v2": "Content reuse v2 (bundling)", "both_v2": "Both, content v2"}
# Categorical slots 1-4 of the validated default palette, fixed per configuration.
COLORS = {"baseline": "#257de0", "task": "#f47230", "content": "#00b894", "both": "#f2a600"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
SE_128 = 1 / math.sqrt(128)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 200,
})


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_json(*parts):
    path = os.path.join(RESULTS, *parts)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_runs(root="runs"):
    """{config: {(dataset, tid): last row}}."""
    runs = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(RESULTS, root, "*", "*.jsonl"))):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    runs[row["config"]][(row["dataset"], row["tid"])] = row
    return runs


def overhead(row):
    """MinHash seconds spent on this task: task lookup plus content folding."""
    return (row.get("lookup_seconds") or 0) + ((row.get("content") or {}).get("seconds") or 0)


def fold_fired(row):
    counts = (row.get("content") or {}).get("counts", {})
    return counts.get("folded", 0) + counts.get("exact", 0) > 0


# ---------------------------------------------------------------------------
# output helpers
# ---------------------------------------------------------------------------
def write_table(name, header, rows, caption):
    os.makedirs(TABLES, exist_ok=True)
    with open(os.path.join(TABLES, name + ".csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    tex = ["% " + caption, "\\begin{tabular}{l" + "r" * (len(header) - 1) + "}", "\\toprule",
           " & ".join(_tex(h) for h in header) + " \\\\", "\\midrule"]
    tex += [" & ".join(_tex(c) for c in row) + " \\\\" for row in rows]
    tex += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(TABLES, name + ".tex"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(tex) + "\n")
    print("  table  %s (%d rows)" % (name, len(rows)))


def _tex(cell):
    return str(cell).replace("%", "\\%").replace("_", "\\_").replace("&", "\\&")


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGURES, "%s.%s" % (name, ext)))
    plt.close(fig)
    print("  figure %s" % name)


def legend_below(ax, ncol=4):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=ncol, handlelength=1.5)


# ---------------------------------------------------------------------------
# live results
# ---------------------------------------------------------------------------
def totals(rows):
    n = len(rows)
    return {"tasks": n, "passed": sum(r["passed"] for r in rows),
            "reused": sum(bool(r.get("reused")) for r in rows),
            "wrong_reuse": sum(bool(r.get("reused")) and not r["passed"] for r in rows),
            "tool_calls": sum(r["tool_calls"] for r in rows),
            "requests": sum(r["requests"] for r in rows),
            "input_tokens": sum(r["input_tokens"] for r in rows),
            "output_tokens": sum(r["output_tokens"] for r in rows),
            "seconds": sum(r["seconds"] for r in rows),
            "overhead": sum(overhead(r) for r in rows)}


def main_tables(runs):
    per = {(c, d): totals([r for (ds, _), r in runs[c].items() if ds == d])
           for c in CONFIGS for d in DATASETS}
    rows = []
    for d in DATASETS + ["all"]:
        for c in CONFIGS:
            t = totals(list(runs[c].values())) if d == "all" else per[(c, d)]
            if not t["tasks"]:
                continue
            base = totals(list(runs["baseline"].values())) if d == "all" else per[("baseline", d)]
            rows.append([d, LABELS[c], t["tasks"], "%.1f%%" % (100 * t["passed"] / t["tasks"]),
                         t["reused"], t["wrong_reuse"], t["tool_calls"], t["requests"],
                         "{:,}".format(t["input_tokens"]),
                         "%+.1f%%" % (100 * (t["input_tokens"] / base["input_tokens"] - 1)),
                         "%.0f" % t["seconds"], "%.2f" % t["overhead"]])
    write_table("main_results",
                ["dataset", "config", "tasks", "accuracy", "reused", "wrong reuse", "tool calls",
                 "requests", "input tokens", "tokens vs baseline", "time (s)", "MinHash overhead (s)"],
                rows, "Four configurations per dataset; time includes MinHash overhead.")
    return per


def fold_split_table(runs):
    """Content vs baseline on the same tasks, split by whether a fold fired."""
    rows = []
    for name, fired in (("a fold fired", True), ("no fold fired", False)):
        keys = [k for k, r in runs["content"].items() if fold_fired(r) == fired and k in runs["baseline"]]
        if not keys:
            continue
        ratio = [runs["content"][k]["input_tokens"] / max(1, runs["baseline"][k]["input_tokens"]) for k in keys]
        reads = [sum(runs[c][k]["tools"].get("read_file", 0) for k in keys) for c in ("baseline", "content")]
        req = [statistics.mean(runs[c][k]["requests"] for k in keys) for c in ("baseline", "content")]
        rows.append([name, len(keys),
                     sum(runs["baseline"][k]["passed"] for k in keys),
                     sum(runs["content"][k]["passed"] for k in keys),
                     "%.3f" % statistics.median(ratio), "%.1f / %.1f" % tuple(req),
                     "%d / %d" % tuple(reads)])
    write_table("content_fold_split",
                ["content tasks", "n", "baseline passed", "content passed", "median token ratio",
                 "requests/task (base / content)", "read_file calls (base / content)"],
                rows, "Paired comparison on the same tasks; with no fold the two configs see identical tool outputs.")


def content_iterations_table(runs):
    """Content design iterations on the tasks where a fold fired in the main (v1) run, and the
    composite v2 configuration on all tasks."""
    def rerun(folder):
        path = os.path.join(RESULTS, folder, "runs.jsonl")
        if not os.path.exists(path):
            return {}
        with open(path, encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        return {(r["dataset"], r["tid"]): r for r in rows}
    v1_rerun, v2_rerun = rerun("diagnose"), rerun("diagnose_bundle")
    keys = sorted(k for k, r in runs["content"].items() if fold_fired(r))
    if not keys or not v2_rerun:
        return
    sources = [("Baseline", runs["baseline"]), ("Content v1, main run", runs["content"]),
               ("Content v1, rerun with transcripts", v1_rerun), ("Content v2 (bundling)", v2_rerun)]
    base = sum(runs["baseline"][k]["input_tokens"] for k in keys)
    rows = []
    for name, src in sources:
        ks = [k for k in keys if k in src]
        tok = sum(src[k]["input_tokens"] for k in ks)
        ratio = statistics.median(src[k]["input_tokens"] / runs["baseline"][k]["input_tokens"] for k in ks)
        rows.append(["%d fold tasks" % len(keys), name, "%d/%d" % (sum(src[k]["passed"] for k in ks), len(ks)),
                     "{:,}".format(tok), "%+.1f%%" % (100 * (tok / base - 1)), "%.2f" % ratio,
                     "%.1f" % statistics.mean(src[k]["requests"] for k in ks),
                     sum(src[k]["tools"].get("read_file", 0) for k in ks)])
    base_all = totals(list(runs["baseline"].values()))
    for c in ("content", "content_v2", "both", "both_v2"):
        if runs.get(c):
            t = totals(list(runs[c].values()))
            rows.append(["all 370 tasks", LABELS[c], "%d/%d" % (t["passed"], t["tasks"]),
                         "{:,}".format(t["input_tokens"]),
                         "%+.1f%%" % (100 * (t["input_tokens"] / base_all["input_tokens"] - 1)), "",
                         "%.1f" % (t["requests"] / t["tasks"]), ""])
    write_table("content_iterations", ["tasks", "content design", "passed", "input tokens",
                                       "tokens vs baseline", "median ratio", "requests/task",
                                       "read_file calls"], rows,
                "v1 = first design (main run); v2 = bundling (final). v2 on all tasks: v1 rows for "
                "tasks without a fold (identical behaviour), v2 reruns for the fold tasks.")


def fig_efficiency(runs, per):
    """Per dataset: input tokens relative to baseline, and accuracy, for each config."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    width = 0.19
    xs = range(len(DATASETS))
    for i, c in enumerate(CONFIGS):
        tok = [100 * per[(c, d)]["input_tokens"] / per[("baseline", d)]["input_tokens"]
               if per[(c, d)]["tasks"] else 0 for d in DATASETS]
        acc = [100 * per[(c, d)]["passed"] / per[(c, d)]["tasks"] if per[(c, d)]["tasks"] else 0
               for d in DATASETS]
        offs = [x + (i - 1.5) * (width + 0.01) for x in xs]
        axes[0].bar(offs, tok, width, color=COLORS[c], label=LABELS[c], linewidth=0)
        axes[1].bar(offs, acc, width, color=COLORS[c], label=LABELS[c], linewidth=0)
    axes[0].set_title("Input tokens (% of baseline)")
    axes[0].axhline(100, color=MUTED, linewidth=1)
    axes[1].set_title("Accuracy (% of tasks passing verify.py)")
    axes[1].set_ylim(60, 101)
    for ax in axes:
        ax.set_xticks(list(xs))
        ax.set_xticklabels(DATASETS, rotation=40, ha="right")
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "efficiency_by_dataset")


def fig_efficiency_vs_correctness(runs, per):
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for c in CONFIGS:
        pts = [(per[(c, d)]["input_tokens"] / per[(c, d)]["tasks"] / 1e3,
                100 * per[(c, d)]["passed"] / per[(c, d)]["tasks"]) for d in DATASETS if per[(c, d)]["tasks"]]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=22, color=COLORS[c], alpha=0.45,
                   linewidths=0)
        t = totals(list(runs[c].values()))
        x, y = t["input_tokens"] / t["tasks"] / 1e3, 100 * t["passed"] / t["tasks"]
        ax.scatter([x], [y], s=70, color=COLORS[c], edgecolors="white", linewidths=2, zorder=3,
                   label="%s (all datasets)" % LABELS[c])
    ax.set_xlabel("Input tokens per task (thousands)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Efficiency vs correctness (small dots: one dataset)")
    legend_below(ax, ncol=2)
    save(fig, "efficiency_vs_correctness")


def fig_fold_ratio(runs):
    """Token ratio content/baseline per task, tasks with and without a fold."""
    groups = []
    for fired in (False, True):
        keys = [k for k, r in runs["content"].items() if fold_fired(r) == fired and k in runs["baseline"]]
        groups.append([math.log2(runs["content"][k]["input_tokens"] / max(1, runs["baseline"][k]["input_tokens"]))
                       for k in keys])
    if not all(groups):
        return
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    parts = ax.boxplot(groups, orientation="horizontal", widths=0.45, patch_artist=True, showfliers=True,
                       medianprops={"color": TEXT}, flierprops={"markersize": 3, "markeredgecolor": MUTED})
    for patch in parts["boxes"]:
        patch.set_facecolor(COLORS["content"] + "33")
        patch.set_edgecolor(COLORS["content"])
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks([1, 2])
    ax.set_yticklabels(["no fold fired\n(n=%d)" % len(groups[0]), "a fold fired\n(n=%d)" % len(groups[1])])
    ticks = [-2, -1, 0, 1, 2]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["%gx" % 2 ** t for t in ticks])
    ax.set_xlabel("Input tokens, content reuse / baseline (same task, log scale)")
    ax.set_title("Content reuse: per-task token ratio")
    save(fig, "content_token_ratio")


def fig_overhead(runs):
    """MinHash overhead per task vs time saved per task, per configuration."""
    base = totals(list(runs["baseline"].values()))
    rows, names, over, saved = [], [], [], []
    for c in ("task", "content", "both"):
        if not runs[c]:
            continue
        t = totals(list(runs[c].values()))
        o = 1e3 * t["overhead"] / t["tasks"]
        s = (base["seconds"] - t["seconds"]) / t["tasks"]
        rows.append([LABELS[c], "%.2f" % o, "%.2f" % s, "%.1f" % (base["seconds"] - t["seconds"])])
        names.append(LABELS[c])
        over.append(o)
        saved.append(1e3 * s)
    write_table("overhead", ["config", "MinHash overhead per task (ms)", "time saved per task (s)",
                             "time saved total (s)"], rows,
                "Overhead: policy lookup (incl. calibration) + content folding. Saved: vs baseline wall time.")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.2), sharey=True)
    for ax, values, title in ((axes[0], over, "MinHash overhead per task (ms)"),
                              (axes[1], saved, "Wall time saved per task vs baseline (ms)")):
        ax.barh(names, values, height=0.45, color=[COLORS[c] for c in ("task", "content", "both")][:len(names)])
        ax.set_title(title)
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.grid(axis="y", visible=False)
        for y, v in enumerate(values):
            ax.text(max(v, 0), y, " %.1f" % v, va="center", ha="left", color=TEXT, fontsize=8)
    save(fig, "overhead_vs_savings")


# ---------------------------------------------------------------------------
# thresholds
# ---------------------------------------------------------------------------
def fig_threshold_offline():
    """Reuses and wrong reuses vs threshold, with the field check vs similarity alone."""
    sweep, alone = load_json("offline", "threshold_sweep.json"), load_json("offline", "similarity_only.json")
    if not sweep or not alone:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharex=True)
    for data, label, color in ((sweep, "Field check + threshold (ours)", COLORS["baseline"]),
                               (alone, "Similarity alone", COLORS["task"])):
        th = [p["threshold"] for p in data[DATASETS[0]]]
        reused = [sum(data[d][i]["reused"] for d in DATASETS) for i in range(len(th))]
        wrong = [sum(data[d][i]["wrong"] for d in DATASETS) for i in range(len(th))]
        axes[0].plot(th, reused, color=color, label=label)
        axes[1].plot(th, wrong, color=color, label=label)
    axes[0].set_title("Reused answers (incoming tasks, 8 datasets)")
    axes[1].set_title("Wrong reused answers (verify.py fails)")
    for ax in axes:
        ax.set_xlabel("Similarity threshold (estimated Jaccard)")
        ax.axvline(0.2, color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
    axes[0].text(0.21, axes[0].get_ylim()[1] * 0.95, "floor 0.2", color=MUTED, fontsize=7.5, va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "threshold_field_check_vs_similarity")


def fig_threshold_replay():
    """Task-only config end to end: accuracy and input tokens vs threshold (replay, 0 LLM cost)."""
    sweep = load_json("replay", "threshold_sweep.json")
    if not sweep:
        return
    loo = load_json("offline", "thresholds_loo.json") or {"datasets": {}}
    calibrated = {d: c["threshold"] for d, c in loo["datasets"].items()}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharex=True)
    for group, color, datasets in (("tickets", COLORS["task"], ["tickets"]),
                                   ("other 7 datasets", COLORS["baseline"],
                                    [d for d in DATASETS if d != "tickets"])):
        points = list(zip(*[sweep["task/%s" % d] for d in datasets]))
        fixed = [p for p in points if p[0]["threshold"] is not None]
        th = [p[0]["threshold"] for p in fixed]
        tasks = [sum(x["tasks"] for x in p) for p in fixed]
        acc = [100 * sum(x["passed"] for x in p) / n for p, n in zip(fixed, tasks)]
        tok = [sum(x["input_tokens"] for x in p) / 1e6 for p in fixed]
        wrong = [sum(x["wrong_reuse"] for x in p) for p in fixed]
        for ax, ys in zip(axes, (acc, tok, wrong)):
            ax.plot(th, ys, color=color, label=group)
        cal = points[-1]                     # the calibrated threshold (per dataset)
        n = sum(x["tasks"] for x in cal)
        for ax, y in zip(axes, (100 * sum(x["passed"] for x in cal) / n,
                                sum(x["input_tokens"] for x in cal) / 1e6,
                                sum(x["wrong_reuse"] for x in cal))):
            cal_t = calibrated.get(datasets[0], 0.2) if len(datasets) == 1 else 0.2
            ax.scatter([cal_t], [y], s=55, color=color, edgecolors="white", linewidths=2, zorder=3)
    axes[0].set_title("Accuracy (%)")
    axes[1].set_title("Input tokens (millions)")
    axes[2].set_title("Wrong reuses")
    for ax in axes:
        ax.set_xlabel("Threshold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "threshold_replay")


def fig_tickets_loo():
    data = load_json("offline", "thresholds_loo.json")
    if not data:
        return
    t = data["datasets"]["tickets"]
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    bins = [i / 20 for i in range(21)]
    ax.hist([t["right"], t["wrong"]], bins=bins, color=[COLORS["baseline"], COLORS["task"]],
            label=["same answer (%d pairs)" % len(t["right"]),
                   "different answer: hard negative (%d)" % len(t["wrong"])],
            rwidth=0.85, linewidth=0)
    ax.axvline(t["threshold"], color=TEXT, linewidth=1.2)
    ax.text(t["threshold"] + 0.01, ax.get_ylim()[1] * 0.92, "threshold %.2f" % t["threshold"], fontsize=7.5)
    ax.set_xlabel("Estimated Jaccard of field-equal history pairs (tickets)")
    ax.set_ylabel("Pairs")
    ax.set_title("Tickets: hard negatives reach higher similarity than duplicates")
    legend_below(ax, ncol=1)
    save(fig, "tickets_loo")
    rows = []
    for d, c in data["datasets"].items():
        thr = "never" if c["threshold"] in (None, float("inf")) or c["threshold"] > 1 else "%.3f" % c["threshold"]
        rows.append([d, c["schema"], ", ".join(c["keys"]) or "(none)", len(c["right"]), len(c["wrong"]),
                     "%.2f" % max(c["wrong"]) if c["wrong"] else "-", thr])
    write_table("thresholds", ["dataset", "schema", "key fields", "right pairs", "wrong pairs",
                               "max wrong J", "threshold"], rows,
                "Thresholds calibrated by leave-one-out on history.jsonl; bugs/citations offline only.")


# ---------------------------------------------------------------------------
# theory vs empirical
# ---------------------------------------------------------------------------
def fig_minhash_accuracy():
    data = load_json("offline", "minhash_accuracy.json")
    if not data:
        return
    fig, ax = plt.subplots(figsize=(3.6, 3.3))
    xs = [p["exact"] for p in data]
    ys = [p["estimate"] for p in data]
    ax.scatter(xs, ys, s=4, color=COLORS["baseline"], alpha=0.25, linewidths=0, label="pair (%d)" % len(xs))
    grid = [i / 100 for i in range(101)]
    ax.plot(grid, grid, color=TEXT, linewidth=1, label="estimate = J")
    ax.fill_between(grid, [j - 2 * math.sqrt(j * (1 - j) / 128) for j in grid],
                    [j + 2 * math.sqrt(j * (1 - j) / 128) for j in grid], color=MUTED, alpha=0.15,
                    linewidth=0, label="± 2 SE, sqrt(J(1-J)/128)")
    err = [y - x for x, y in zip(xs, ys)]
    inside = sum(abs(e) <= 2 * math.sqrt(x * (1 - x) / 128) + 1e-9 for x, e in zip(xs, err)) / len(err)
    ax.set_xlabel("Exact Jaccard")
    ax.set_ylabel("MinHash estimate (128 hashes)")
    ax.set_title("Estimate vs exact: bias %+.4f, sd %.4f,\n%.1f%% within 2 SE"
                 % (statistics.mean(err), statistics.pstdev(err), 100 * inside))
    legend_below(ax, ncol=1)
    save(fig, "minhash_accuracy")


def fig_lsh_recall():
    """P(candidate) = 1 - (1 - J^K)^L against the empirical share of pairs found, per J bin."""
    data = load_json("offline", "kl_sweep.json")
    if not data:
        return
    chosen = {"task": (2, 64), "content": (4, 32)}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    grid = [i / 200 for i in range(201)]
    for ax, level in zip(axes, ("task", "content")):
        for k, l in ((1, 64), chosen[level], (8, 16)):
            row = next((r for r in data if r["level"] == level and r["k"] == k and r["l"] == l), None)
            if row is None:
                continue
            main = (k, l) == chosen[level]
            color = COLORS["baseline"] if main else MUTED
            ax.plot(grid, [1 - (1 - j ** k) ** l for j in grid], color=color,
                    linewidth=2 if main else 1, label="theory K=%d, L=%d" % (k, l))
            bins = sorted((float(b), v) for b, v in row["bins"].items() if v[0] >= 5)
            ax.scatter([b + 0.025 for b, _ in bins], [v[1] / v[0] for _, v in bins], s=18 if main else 10,
                       color=color, edgecolors="white", linewidths=1, zorder=3,
                       label="measured K=%d, L=%d" % (k, l) if main else None)
        ax.set_title("%s level (chosen K=%d, L=%d)" % (level.capitalize(), *chosen[level]))
        ax.set_xlabel("Jaccard of the pair (exact, binned)")
    axes[0].set_ylabel("P(pair becomes a candidate)")
    axes[0].legend(loc="lower right", fontsize=7)
    axes[1].legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    save(fig, "lsh_candidate_probability")
    rows = [[r["level"], r["k"], r["l"], "%.3f" % r["recall"], "%.1f" % r["candidates_per_query"],
             "%.1f" % r["query_us"]] for r in data]
    write_table("kl_sweep", ["level", "K", "L", "recall (near pairs)", "candidates/query", "query (us)"],
                rows, "LSH search parameter sweep: recall of near pairs vs candidates and query time.")


def fig_scaling():
    data = load_json("offline", "scaling.json")
    if not data:
        return
    rows = [r for r in data["rows"] if r["source"] == "synthetic"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    names = {"scan": "linear scan", "lsh_fixed": "LSH, fixed K=2, L=64", "lsh_tuned": "LSH, K grows with log n"}
    for method, color in (("scan", COLORS["task"]), ("lsh_fixed", COLORS["baseline"]),
                          ("lsh_tuned", COLORS["content"])):
        pts = sorted((r["n"], r["query_us"], r["candidates_per_query"]) for r in rows if r["method"] == method)
        axes[0].plot([p[0] for p in pts], [p[1] for p in pts], color=color, marker="o", markersize=4,
                     label=names[method])
        axes[1].plot([p[0] for p in pts], [p[2] for p in pts], color=color, marker="o", markersize=4,
                     label=names[method])
    n = sorted({r["n"] for r in rows})
    tuned = sorted((r["n"], r["candidates_per_query"]) for r in rows if r["method"] == "lsh_tuned")
    if tuned:
        c0 = tuned[-1][1] / tuned[-1][0] ** data["rho"]
        axes[1].plot(n, [c0 * x ** data["rho"] for x in n], color=MUTED, linewidth=1,
                     linestyle=(0, (2, 2)), label="theory n^rho, rho=%.2f" % data["rho"])
    for ax, title in ((axes[0], "Query time (microseconds)"), (axes[1], "Candidates per query")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Indexed items n")
        ax.set_title(title)
    axes[1].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    save(fig, "lsh_scaling")


def fig_content_offline():
    data = load_json("offline", "content_folds.json")
    if not data:
        return
    content = _content_defaults()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    order = ["code", "revisions", "configs", "hosts", "threads", "logs"]
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
    for d, color in zip(order, palette):
        sim = sorted((r["min_similarity"], 100 * r["saving"]) for r in data
                     if r["dataset"] == d and r["min_saving"] == content.MIN_SAVING)
        sav = sorted((r["min_saving"], 100 * r["saving"]) for r in data
                     if r["dataset"] == d and r["min_similarity"] == content.MIN_SIMILARITY)
        axes[0].plot([p[0] for p in sim], [p[1] for p in sim], color=color, marker="o", markersize=3, label=d)
        axes[1].plot([p[0] for p in sav], [p[1] for p in sav], color=color, marker="o", markersize=3, label=d)
    axes[0].set_xlabel("Minimum similarity (min saving %.1f)" % content.MIN_SAVING)
    axes[1].set_xlabel("Minimum saving (min similarity %.1f)" % content.MIN_SIMILARITY)
    axes[0].set_ylabel("Characters saved (%)")
    axes[0].set_title("Offline: every scenario file read once")
    axes[1].set_title("Offline: savings check")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.06),
               title="threads and logs fold nothing at any setting (0%, overlapping)", title_fontsize=7.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "content_offline")
    rows = [[r["dataset"], r["min_similarity"], r["min_saving"], "%.1f%%" % (100 * r["saving"]),
             r.get("folded", 0), r.get("declined", 0), r.get("no_match", 0), r["lossless"],
             r.get("answer_explicit", "-"), r.get("answer_implied", "-"), r.get("answer_hidden_change", "-")]
            for r in data]
    write_table("content_offline", ["dataset", "min similarity", "min saving", "chars saved", "folded",
                                    "declined", "no match", "lossless", "answer lines shown",
                                    "answer lines unchanged", "hidden changes"], rows,
                "Offline fold simulation (env files only; answer-line columns only with "
                "run.py offline --check-answer-lines, which reads hidden/content.json).")


def _content_defaults():
    """MIN_SIMILARITY and MIN_SAVING as set in content.py (read as text: no harness import)."""
    import re
    import types
    with open(os.path.join(HERE, "content.py"), encoding="utf-8") as handle:
        text = handle.read()
    get = lambda name: float(re.search(r"^%s = ([0-9.]+)" % name, text, re.M).group(1))  # noqa: E731
    return types.SimpleNamespace(MIN_SIMILARITY=get("MIN_SIMILARITY"), MIN_SAVING=get("MIN_SAVING"))


def main(argv=None):
    global RESULTS, TABLES, FIGURES
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default=RESULTS,
                        help="folder written by run.py (default: results/ of this repository)")
    RESULTS = os.path.realpath(parser.parse_args(argv).results)
    TABLES, FIGURES = os.path.join(RESULTS, "tables"), os.path.join(RESULTS, "figures")
    runs = load_runs()
    print("runs: %s" % {c: len(runs[c]) for c in CONFIGS})
    if all(runs[c] for c in CONFIGS):
        per = main_tables(runs)
        fold_split_table(runs)
        content_iterations_table(runs)
        fig_efficiency(runs, per)
        fig_efficiency_vs_correctness(runs, per)
        fig_fold_ratio(runs)
        fig_overhead(runs)
    else:
        print("  live tables skipped: run `run.py live` and `run.py replay` first")
    fig_threshold_offline()
    fig_threshold_replay()
    fig_tickets_loo()
    fig_minhash_accuracy()
    fig_lsh_recall()
    fig_scaling()
    fig_content_offline()


if __name__ == "__main__":
    main()
