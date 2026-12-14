"""Compare the cloud model with the local models on the same subsample.

The cloud run (free tier) covers every second task of the test set (36 tasks,
3 per class and house), direct phrasing only, agents OL and CL. The local
models are cut to exactly the same episodes from the main run.

Usage: python cloud_compare.py [--model gemini-3.5-flash-lite]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import pandas as pd
from scipy.stats import binomtest

from analyze import load, mcnemar, metrics

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"
LOCAL = ["gemma3:4b", "llama3.1:8b", "qwen3:8b"]


def paired(df: pd.DataFrame, agent: str, m1: str, m2: str) -> dict:
    a = df[(df.agent == agent) & (df.model == m1)].set_index("task_id")["success"]
    b = df[(df.agent == agent) & (df.model == m2)].set_index("task_id")["success"]
    j = a.to_frame("a").join(b.to_frame("b"), how="inner")
    only_b, only_a = int((~j.a & j.b).sum()), int((j.a & ~j.b).sum())
    p = binomtest(only_b, only_b + only_a, 0.5).pvalue if only_a + only_b else 1.0
    return {"agent": agent, "pair": f"{m1} vs {m2}", "n": len(j),
            f"only {m1}": only_a, f"only {m2}": only_b, "p_value": p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    a = ap.parse_args()

    cloud = load([str(RES / "cloud" / "episodes.jsonl")])
    cloud = cloud[cloud.model == a.model]
    tasks = set(cloud.task_id)
    local = load([str(RES / "main" / "episodes.jsonl")])
    local = local[local.task_id.isin(tasks) & (local.cmd_idx == 0) & local.agent.isin(["OL", "CL"])]
    df = pd.concat([local, cloud], ignore_index=True)
    order = LOCAL + [a.model]

    summ = df.groupby(["model", "agent"]).apply(metrics, include_groups=False)
    summ = summ.reindex([(m, ag) for m in order for ag in ("OL", "CL")])
    by_cls = df.pivot_table(index=["model", "agent"], columns="cls", values="success", aggfunc="mean")
    by_cls = by_cls.reindex(summ.index)
    tests = mcnemar(df, "OL", "CL")
    cross = pd.DataFrame([paired(df, ag, "qwen3:8b", a.model) for ag in ("OL", "CL")])

    out = RES / "cloud"
    summ.to_csv(out / "compare_summary.csv")
    with (out / "compare.md").open("w", encoding="utf-8") as f:
        f.write(f"# {a.model} vs local models on the same {len(tasks)} tasks (direct phrasing)\n\n")
        f.write(summ.to_markdown(floatfmt=".3f") + "\n\n## SR by class\n\n")
        f.write(by_cls.to_markdown(floatfmt=".2f") + "\n\n## OL vs CL (exact McNemar)\n\n")
        f.write(tests.to_markdown(floatfmt=".4f") + "\n\n## qwen3:8b vs cloud model, same agent\n\n")
        f.write(cross.to_markdown(floatfmt=".4f") + "\n")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.38
    for i, ag in enumerate(("OL", "CL")):
        s = summ.xs(ag, level="agent").reindex(order)
        x = [j + (i - 0.5) * w for j in range(len(order))]
        err = [s.SR - s.SR_CI_low, s.SR_CI_high - s.SR]
        ax.bar(x, s.SR, w, yerr=err, capsize=3, label=ag, color=["#1f77b4", "#ff7f0e"][i])
    ax.set_xticks(range(len(order)), order)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Success Rate")
    ax.legend(title="Агент")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "sr_cloud.png", dpi=150)
    print((out / "compare.md").read_text("utf-8"))


if __name__ == "__main__":
    main()
