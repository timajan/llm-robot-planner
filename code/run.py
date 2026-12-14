"""Run experiment episodes and append them to a JSONL log (resumable).

Examples:
  python run.py --agents OL,CL,CLM --models qwen3:8b --out ../results/main/episodes.jsonl
  python run.py --agents CL --models oracle --limit 10        # dry run, no LLM needed
  python run.py --agents OL,CL --models gemini-4-hydrogen --commands 0 --repeats 3 --out ../results/cloud/episodes.jsonl
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

from agents import AGENTS
from llm import QuotaExhausted, ScriptedClient, ServiceUnavailable, make_client
from sim.world import World

MAX_STEPS = 30


def oracle_client(task: dict, agent: str) -> ScriptedClient:
    """Replays the reference plan; checks the whole pipeline without an LLM."""
    steps = [{"action": a, "args": args} for a, args in task["oracle_plan"]]
    if agent == "OL":
        return ScriptedClient([{"thought": "oracle", "plan": steps}], name="oracle")
    return ScriptedClient([{"thought": "oracle", **s} for s in steps], name="oracle")


def run_episode(task: dict, cmd_idx: int, agent_name: str, client, max_steps: int) -> dict:
    world = World.from_init(task["init"])
    command = task["commands"][cmd_idx]
    agent = AGENTS[agent_name]()
    t0 = time.perf_counter()
    ep = agent.run(world, command, client, max_steps)
    wall = time.perf_counter() - t0
    goal = task["goal"]
    if goal["type"] == "refuse":
        success = ep.end_reason == "refuse"
    else:
        success = ep.end_reason == "done" and world.goal_reached(goal)
    errors = {}
    for s in ep.steps:
        if s["error_type"]:
            errors[s["error_type"]] = errors.get(s["error_type"], 0) + 1
    return {
        "success": success,
        "end_reason": ep.end_reason,
        "goal_reached": world.goal_reached(goal) if goal["type"] == "achieve" else None,
        "n_actions": len(ep.steps),
        "errors": errors,
        "path_cells": sum(max(len(s["path"]) - 1, 0) for s in ep.steps),
        "n_calls": len(ep.calls),
        "invalid_replies": sum(1 for c in ep.calls if c["error"]),
        "latency_llm": round(sum(c["latency"] for c in ep.calls), 3),
        "wall_time": round(wall, 3),
        "tokens_in": sum(c["tokens_in"] for c in ep.calls),
        "tokens_out": sum(c["tokens_out"] for c in ep.calls),
        "served_by": sorted({c["served_by"] for c in ep.calls}),
        "plan_thought": ep.thought,
        "steps": ep.steps,
        "calls": ep.calls,
    }


def env_info() -> dict:
    pkgs = {}
    for p in ("ollama", "pydantic", "numpy", "pandas", "scipy", "matplotlib"):
        try:
            pkgs[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "packages": pkgs}
    try:  # exact local model versions (digests) for reproducibility
        import ollama
        info["ollama_models"] = {m.model: m.digest[:12] for m in ollama.list().models}
        info["ollama_server"] = ollama.Client()._client.get("/api/version").json().get("version")
    except Exception as e:  # Ollama not running: keep the rest of the record
        info["ollama_models"] = f"unavailable: {type(e).__name__}"
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="scenarios/test_tasks.json")
    ap.add_argument("--agents", default="OL,CL,CLM")
    ap.add_argument("--models", default="oracle")
    ap.add_argument("--commands", default="0,1,2", help="phrasing indices")
    ap.add_argument("--classes", default="", help="e.g. S1,S3 (default: all)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="first N tasks only")
    ap.add_argument("--every", type=int, default=1, help="take every N-th task (quick samples)")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--out", default="../results/dry_run/episodes.jsonl")
    a = ap.parse_args()

    tasks = json.loads(Path(a.tasks).read_text("utf-8"))
    if a.classes:
        tasks = [t for t in tasks if t["cls"] in a.classes.split(",")]
    if a.every > 1:
        tasks = tasks[:: a.every]
    if a.limit:
        tasks = tasks[: a.limit]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "env.json").write_text(json.dumps(env_info(), indent=1), encoding="utf-8")

    done = set()
    if out.exists():
        for line in out.read_text("utf-8").splitlines():
            r = json.loads(line)
            if "error" not in r:
                done.add(r["key"])

    jobs = [(t, c, ag, m, rep)
            for m in a.models.split(",")
            for ag in a.agents.split(",")
            for t in tasks
            for c in map(int, a.commands.split(","))
            for rep in range(a.repeats)]
    todo = [j for j in jobs if "|".join(map(str, (j[0]["id"], j[1], j[2], j[3], j[4]))) not in done]
    print(f"{len(jobs)} episodes in plan, {len(jobs) - len(todo)} already done, {len(todo)} to run", flush=True)

    clients = {}
    n_ok = 0
    with out.open("a", encoding="utf-8") as f:
        for i, (task, c, ag, model, rep) in enumerate(todo, 1):
            key = "|".join(map(str, (task["id"], c, ag, model, rep)))
            rec = {"key": key, "task_id": task["id"], "house": task["house"], "cls": task["cls"],
                   "cmd_idx": c, "command": task["commands"][c], "agent": ag, "model": model,
                   "repeat": rep, "l_opt": task["l_opt"], "goal_type": task["goal"]["type"]}
            try:
                if model == "oracle":
                    client = oracle_client(task, ag)
                else:
                    if model not in clients:
                        clients[model] = make_client(model)
                        if hasattr(clients[model], "warmup"):
                            clients[model].warmup()
                    client = clients[model]
                rec.update(run_episode(task, c, ag, client, a.max_steps))
                n_ok += rec["success"]
                status = "OK " if rec["success"] else "-- "
                print(f"[{i}/{len(todo)}] {status}{key}  actions={rec['n_actions']} "
                      f"end={rec['end_reason']} llm={rec['latency_llm']}s", flush=True)
            except KeyboardInterrupt:
                raise
            except (QuotaExhausted, ServiceUnavailable) as e:  # nothing logged: re-runs on resume
                print(f"[{i}/{len(todo)}] STOP: {e}. Run the same command again later.", flush=True)
                break
            except Exception as e:  # transport errors etc.: logged, re-run on resume
                rec["error"] = f"{type(e).__name__}: {e}"
                print(f"[{i}/{len(todo)}] ERR {key}: {rec['error']}", flush=True)
                traceback.print_exc(limit=1)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
    print(f"finished: {n_ok}/{len(todo)} successful")


if __name__ == "__main__":
    main()
