"""Approbation of the agent in robot missions: mission time, path length, demo figures.

Mission-time model (assumed parameters of a small indoor service robot):
  grid cell = 0.5 m, driving speed 0.4 m/s  -> 1.25 s per cell
  pick / place = 6 s, open / close = 4 s, done / refuse = 0 s
The robot waits while the planner decides, so the LLM latency adds to the mission time.

Usage: python approbation.py ../results/main/episodes.jsonl --model qwen3:8b --agent CL --out ../results/approbation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from render import draw
from sim.world import World

CELL_TIME = 0.5 / 0.4
SKILL_TIME = {"pick": 6.0, "place": 6.0, "open": 4.0, "close": 4.0, "go_to": 0.0, "done": 0.0, "refuse": 0.0}


def execution_time(steps: list[dict]) -> float:
    t = 0.0
    for s in steps:
        t += max(len(s["path"]) - 1, 0) * CELL_TIME
        if s["ok"]:
            t += SKILL_TIME.get(s["action"], 0.0)
    return t


def oracle_steps(task: dict) -> list[dict]:
    w = World.from_init(task["init"])
    out = []
    for action, args in task["oracle_plan"]:
        r = w.execute(action, args)
        out.append({"action": action, "args": args, "ok": r.ok, "path": [list(c) for c in r.path]})
    return out


def path_cells(steps: list[dict]) -> int:
    return sum(max(len(s["path"]) - 1, 0) for s in steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--tasks", default="scenarios/test_tasks.json")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--agent", default="CL")
    ap.add_argument("--out", default="../results/approbation")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = {t["id"]: t for t in json.loads(Path(a.tasks).read_text("utf-8"))}
    recs = [json.loads(l) for l in Path(a.log).read_text("utf-8").splitlines()]
    recs = [r for r in recs if r["model"] == a.model and r["agent"] == a.agent and "error" not in r]

    rows = []
    for r in recs:
        t = tasks[r["task_id"]]
        o = oracle_steps(t)
        exec_t = execution_time(r["steps"])
        rows.append({
            "key": r["key"], "task_id": r["task_id"], "cls": r["cls"], "cmd_idx": r["cmd_idx"],
            "success": r["success"], "end_reason": r["end_reason"],
            "l_opt": r["l_opt"], "l_agent": r["n_actions"],
            "errors": sum(r["errors"].values()),
            "path_agent_m": path_cells(r["steps"]) * 0.5,
            "path_opt_m": path_cells(o) * 0.5,
            "exec_time_s": exec_t,
            "llm_time_s": r["latency_llm"],
            "mission_time_s": exec_t + r["latency_llm"],
            "opt_time_s": execution_time(o),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out / f"missions_{a.model.replace(':', '_')}_{a.agent}.csv", index=False)

    ok = df[df["success"] & (df["cls"] != "S6")]
    summary = pd.DataFrame({
        "успішних місій": ok.groupby("cls").size(),
        "дій агента / оптимум": ok.groupby("cls")["l_agent"].mean().round(1).astype(str)
                                + " / " + ok.groupby("cls")["l_opt"].mean().round(1).astype(str),
        "шлях агента, м": ok.groupby("cls")["path_agent_m"].mean().round(1),
        "оптимальний шлях, м": ok.groupby("cls")["path_opt_m"].mean().round(1),
        "час місії, с": ok.groupby("cls")["mission_time_s"].mean().round(0),
        "з них LLM, с": ok.groupby("cls")["llm_time_s"].mean().round(1),
        "оптимальний час, с": ok.groupby("cls")["opt_time_s"].mean().round(0),
    })
    s6 = df[df["cls"] == "S6"]
    lines = [f"# Апробація: {a.model}, агент {a.agent}", "",
             "## Успішні місії (S1–S5)", "", summary.to_markdown(), "",
             f"Усього успішних місій S1–S5: {len(ok)}; середня частка часу на рішення LLM: "
             f"{(ok['llm_time_s'] / ok['mission_time_s']).mean():.1%}; "
             f"сумарний шлях агента відносно оптимального: {(ok["path_agent_m"].sum() / ok["path_opt_m"].sum()):.2f}", "",
             f"## Нездійсненні завдання (S6): відмов {int((s6['end_reason'] == 'refuse').sum())} з {len(s6)}, "
             f"середній час до відмови {s6[s6['end_reason'] == 'refuse']['mission_time_s'].mean():.0f} с, "
             f"шлях до відмови {s6[s6['end_reason'] == 'refuse']['path_agent_m'].mean():.1f} м", ""]

    # demo missions: for every class the successful phrasing-0 episode with the most manipulations
    demos = []
    for cls in sorted(df["cls"].unique()):
        cand = [r for r in recs if r["cls"] == cls and r["success"] and r["cmd_idx"] == 0]
        if not cand:
            continue
        best = max(cand, key=lambda r: (sum(s["action"] in ("open", "pick", "place") for s in r["steps"] if s["ok"]), -sum(r["errors"].values()),
                                        -r["n_actions"]))
        demos.append(best)
    fail = [r for r in recs if not r["success"] and r["cls"] == "S4" and r["cmd_idx"] == 0]
    if fail:
        demos.append(fail[0])
    lines += ["## Демонстраційні місії", ""]
    for r in demos:
        world = World.from_init(tasks[r["task_id"]]["init"])
        path = []
        for s in r["steps"]:
            if s["ok"]:
                world.execute(s["action"], s["args"])
            for c in s["path"]:
                if not path or path[-1] != c:
                    path.append(c)
        name = f"demo_{r['task_id']}_{a.agent}.png"
        verdict = "успіх" if r["success"] else "невдача"
        draw(world, path, f"{r['task_id']} ({a.model}, {a.agent}): «{r['command']}» -> {verdict}", out / name)
        row = df[df["key"] == r["key"]].iloc[0]
        lines.append(f"### {r['task_id']} — «{r['command']}» ({verdict}, {name})")
        lines.append(f"дій {row.l_agent} (оптимум {row.l_opt}), помилок {row.errors}, шлях {row.path_agent_m} м "
                     f"(оптимум {row.path_opt_m} м), час місії {row.mission_time_s:.0f} с, з них LLM {row.llm_time_s:.1f} с")
        lines.append("")
        for i, s in enumerate(r["steps"], 1):
            res = s["message"] if s["ok"] else "ERROR: " + s["message"]
            lines.append(f"{i}. `{s['action']}({', '.join(s['args'])})` -> {res}  \n   _{s['thought']}_")
        lines.append("")
    (out / "approbation.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:16]))


if __name__ == "__main__":
    main()
