"""Compute the metrics of Table 1.2 from episode logs; write tables and plots.

Usage: python analyze.py ../results/main/episodes.jsonl [more.jsonl ...] --out ../results/main
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AGENT_ORDER = ["OL", "CL", "CLM"]


def load(paths: list[str]) -> pd.DataFrame:
    rows = []
    for p in paths:
        for line in Path(p).read_text("utf-8").splitlines():
            r = json.loads(line)
            if "error" in r:
                continue
            e = r["errors"]
            rows.append({
                **{k: r[k] for k in ("key", "task_id", "house", "cls", "cmd_idx", "agent", "model",
                                     "repeat", "l_opt", "goal_type", "success", "end_reason",
                                     "n_actions", "n_calls", "invalid_replies", "latency_llm",
                                     "tokens_in", "tokens_out", "path_cells")},
                "err_precond": e.get("precondition", 0),
                "err_args": e.get("invalid_args", 0),
                "err_halluc": e.get("unknown_entity", 0),
            })
    df = pd.DataFrame(rows).drop_duplicates("key", keep="last")
    df["success"] = df["success"].astype(bool)
    return df


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def metrics(g: pd.DataFrame) -> pd.Series:
    n = len(g)
    k = int(g["success"].sum())
    lo, hi = wilson(k, n)
    actions = g["n_actions"].sum()
    errors = g["err_precond"].sum() + g["err_args"].sum()
    succ = g[g["success"] & (g["goal_type"] == "achieve")]
    infeasible = g[g["goal_type"] == "refuse"]
    feasible = g[g["goal_type"] == "achieve"]
    return pd.Series({
        "episodes": n,
        "SR": k / n,
        "SR_CI_low": lo,
        "SR_CI_high": hi,
        "Executability": 1 - (errors + g["err_halluc"].sum()) / actions if actions else math.nan,
        "InvalidActionRate": errors / actions if actions else math.nan,
        "HallucinationRate": g["err_halluc"].sum() / actions if actions else math.nan,
        "PlanEfficiency": (succ["l_opt"] / succ["n_actions"]).mean() if len(succ) else math.nan,
        "CorrectRefusal": (infeasible["end_reason"] == "refuse").mean() if len(infeasible) else math.nan,
        "WrongRefusal": (feasible["end_reason"] == "refuse").mean() if len(feasible) else math.nan,
        "LLMCalls": g["n_calls"].mean(),
        "TokensIn": g["tokens_in"].mean(),
        "TokensOut": g["tokens_out"].mean(),
        "LatencyPerCall": g["latency_llm"].sum() / max(g["n_calls"].sum(), 1),
        "LatencyEpisode": g["latency_llm"].mean(),
    })


def paraphrase_robustness(df: pd.DataFrame) -> pd.DataFrame:
    """Spread of SR across the three phrasings of the same commands."""
    sr = df.groupby(["model", "agent", "cmd_idx"])["success"].mean().unstack("cmd_idx")
    sr["SR_range"] = sr.max(axis=1) - sr.min(axis=1)
    return sr


def mcnemar(df: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Exact McNemar test on paired episodes (same task, phrasing, repeat)."""
    out = []
    for model, g in df.groupby("model"):
        pa = g[g["agent"] == a].set_index(["task_id", "cmd_idx", "repeat"])["success"]
        pb = g[g["agent"] == b].set_index(["task_id", "cmd_idx", "repeat"])["success"]
        both = pa.to_frame("a").join(pb.to_frame("b"), how="inner")
        if both.empty:
            continue
        b01 = int((~both["a"] & both["b"]).sum())   # only b succeeded
        b10 = int((both["a"] & ~both["b"]).sum())   # only a succeeded
        p = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
        out.append({"model": model, "pair": f"{a} vs {b}", "n": len(both),
                    f"only_{b}": b01, f"only_{a}": b10, "p_value": p})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Task-level statistics. The three phrasings (and repeats) of one task are not
# independent, so the task, not the episode, is the unit of resampling/testing.

N_BOOT = 10_000


def task_means(g: pd.DataFrame) -> pd.Series:
    return g.groupby("task_id")["success"].mean()


def cluster_bootstrap_ci(per_task: np.ndarray, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_task), size=(N_BOOT, len(per_task)))
    boot = per_task[idx].mean(axis=1)
    return float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2))


def clustered_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, agent), g in df.groupby(["model", "agent"]):
        pt = task_means(g).to_numpy()
        lo, hi = cluster_bootstrap_ci(pt)
        invalid = (g["err_precond"] + g["err_args"]) > 0
        rows.append({"model": model, "agent": agent, "tasks": len(pt), "episodes": len(g),
                     "SR": g["success"].mean(), "SR_task_CI_low": lo, "SR_task_CI_high": hi,
                     "EpisodesWithInvalid": invalid.mean(),
                     "InvalidPerEpisode": (g["err_precond"] + g["err_args"]).mean(),
                     "EpisodesWithHalluc": (g["err_halluc"] > 0).mean()})
    return pd.DataFrame(rows).set_index(["model", "agent"])


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    m = len(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def paired_task_tests(df: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """For each model and pair (a, b): per-task success difference b - a,
    task-clustered bootstrap CI of the mean difference, Wilcoxon signed-rank
    test and sign test over tasks; Holm correction over all comparisons."""
    rows = []
    for model, gm in df.groupby("model"):
        for a, b in pairs:
            ta = task_means(gm[gm["agent"] == a])
            tb = task_means(gm[gm["agent"] == b])
            both = pd.concat([ta.rename("a"), tb.rename("b")], axis=1, join="inner")
            if both.empty:
                continue
            d = (both["b"] - both["a"]).to_numpy()
            lo, hi = cluster_bootstrap_ci(d, seed=1)
            nz = d[d != 0]
            p_w = float(wilcoxon(nz).pvalue) if len(nz) else 1.0
            better, worse = int((d > 0).sum()), int((d < 0).sum())
            p_s = binomtest(better, better + worse, 0.5).pvalue if better + worse else 1.0
            rows.append({"model": model, "pair": f"{a} → {b}", "tasks": len(d),
                         "mean_diff": d.mean(), "diff_CI_low": lo, "diff_CI_high": hi,
                         "tasks_b_better": better, "tasks_a_better": worse,
                         "p_wilcoxon": p_w, "p_sign": p_s})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_wilcoxon_holm"] = holm(out["p_wilcoxon"].tolist())
        for c in ("p_wilcoxon", "p_sign", "p_wilcoxon_holm"):
            out[c] = out[c].map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}")
    return out


def plot_sr(summary: pd.DataFrame, path: Path) -> None:
    models = list(summary.index.get_level_values("model").unique())
    agents = [a for a in AGENT_ORDER if a in summary.index.get_level_values("agent")]
    fig, ax = plt.subplots(figsize=(1.8 + 1.6 * len(models), 3.6))
    width = 0.8 / max(len(agents), 1)
    for i, ag in enumerate(agents):
        xs, ys, err = [], [], [[], []]
        for j, m in enumerate(models):
            if (m, ag) not in summary.index:
                continue
            r = summary.loc[(m, ag)]
            xs.append(j + (i - (len(agents) - 1) / 2) * width)
            ys.append(r["SR"])
            err[0].append(r["SR"] - r["SR_CI_low"])
            err[1].append(r["SR_CI_high"] - r["SR"])
        ax.bar(xs, ys, width, yerr=err, capsize=3, label=ag)
    ax.set_xticks(range(len(models)), models)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Success Rate")
    ax.legend(title="Агент", frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_by_class(df: pd.DataFrame, path: Path) -> None:
    sr = df.groupby(["model", "agent", "cls"])["success"].mean()
    models = sorted(df["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.6), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        sub = sr.loc[m].unstack("agent").reindex(columns=[a for a in AGENT_ORDER if a in sr.loc[m].index.get_level_values(0)])
        sub.plot.bar(ax=ax, width=0.8, rot=0, legend=False)
        ax.set_title(m)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Клас сценарію")
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel("Success Rate")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Агент", loc="lower center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or Path(a.logs[0]).parent)
    out.mkdir(parents=True, exist_ok=True)
    df = load(a.logs)

    summary = df.groupby(["model", "agent"]).apply(metrics, include_groups=False)
    by_class = df.groupby(["model", "agent", "cls"])["success"].mean().unstack("cls")
    ends = df.groupby(["model", "agent"])["end_reason"].value_counts().unstack(fill_value=0)
    robust = paraphrase_robustness(df)
    tests = pd.concat([mcnemar(df, "OL", "CL"), mcnemar(df, "CL", "CLM"), mcnemar(df, "OL", "CLM")],
                      ignore_index=True)
    clustered = clustered_summary(df)
    task_tests = paired_task_tests(df, [("OL", "CL"), ("CL", "CLM"), ("OL", "CLM")])

    summary.to_csv(out / "summary.csv")
    by_class.to_csv(out / "sr_by_class.csv")
    clustered.to_csv(out / "summary_task_level.csv")
    task_tests.to_csv(out / "task_level_tests.csv", index=False)
    with (out / "summary.md").open("w", encoding="utf-8") as f:
        for title, table in [("Metrics", summary), ("Success rate by class", by_class),
                             ("End reasons", ends), ("Paraphrase robustness", robust),
                             ("McNemar tests (episode level)", tests),
                             ("Task-level SR with task-clustered bootstrap CI", clustered),
                             ("Paired task-level tests (Wilcoxon, sign test, Holm correction)", task_tests)]:
            f.write(f"## {title}\n\n{table.to_markdown(floatfmt='.3f')}\n\n")
    plot_sr(summary, out / "sr_by_agent.png")
    plot_by_class(df, out / "sr_by_class.png")
    print((out / "summary.md").read_text("utf-8"))


if __name__ == "__main__":
    main()
