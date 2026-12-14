"""Planner variants compared in the experiments.

OL   open-loop baseline: one LLM call produces the whole plan, executed blindly.
CL   closed-loop ReAct agent: one action per call, sees results and observations.
CLM  CL + structured memory of everything observed (ablation of the memory module).
"""

from __future__ import annotations

from llm import LLMClient
from sim.world import World

from . import prompts as P
from .memory import WorldMemory

MAX_INVALID_IN_ROW = 3
LAST_K = 3  # steps shown verbatim to the CL+M agent

STEP_TOKENS = {"ollama": 512, "cloud": 8000}   # the cloud budget also covers thinking tokens
PLAN_TOKENS = {"ollama": 1024, "cloud": 16000}


def _budget(client: LLMClient, table: dict) -> int:
    return table["cloud"] if client.name.startswith(("gemini", "gemma-4")) else table["ollama"]


def _valid_step(data: dict | None) -> str | None:
    if data is None:
        return "the reply is not valid JSON"
    if data.get("action") not in P.ACTIONS:
        return f"unknown action {data.get('action')!r}"
    args = data.get("args")
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        return "args must be a list of strings"
    return None


def _valid_plan(plan) -> str | None:
    if not isinstance(plan, list) or not plan:
        return "the reply has no plan"
    for item in plan:
        if not isinstance(item, dict):
            return "plan items must be objects"
        err = _valid_step(item)
        if err:
            return err
    return None


class Episode:
    """Collects the log of one episode."""

    def __init__(self):
        self.steps: list[dict] = []
        self.calls: list[dict] = []
        self.end_reason = "max_steps"
        self.thought = None

    def call(self, reply, error=None):
        self.calls.append({"latency": round(reply.latency, 3), "tokens_in": reply.tokens_in,
                           "tokens_out": reply.tokens_out, "served_by": reply.served_by,
                           "error": error or reply.error})

    def step(self, action, args, result, thought=None):
        self.steps.append({"action": action, "args": args, "ok": result.ok,
                           "error_type": result.error_type, "message": result.message,
                           "thought": thought, "path": [list(c) for c in result.path]})


class OpenLoopAgent:
    name = "OL"

    def run(self, world: World, command: str, client: LLMClient, max_steps: int) -> Episode:
        ep = Episode()
        house_map = world.static_map()
        user = P.plan_message(house_map, command, world.observe(), max_steps)
        reply = None
        for _ in range(MAX_INVALID_IN_ROW):
            reply = client.complete(P.SYSTEM_PLAN, user, P.PLAN_SCHEMA, _budget(client, PLAN_TOKENS))
            data = reply.data
            plan = data.get("plan") if isinstance(data, dict) else None
            err = reply.error or _valid_plan(plan)
            ep.call(reply, err)
            if err is None:
                break
        else:
            ep.end_reason = "invalid_responses"
            return ep
        ep.thought = data.get("thought")
        for item in plan[:max_steps]:
            action, args = item["action"], item["args"]
            result = world.execute(action, args)
            ep.step(action, args, result)
            if not result.ok:
                ep.end_reason = "plan_error"
                return ep
            if result.terminal:
                ep.end_reason = action
                return ep
        # a plan without done()/refuse() is treated as an implicit done()
        ep.end_reason = "done" if len(plan) <= max_steps else "max_steps"
        return ep


class ClosedLoopAgent:
    name = "CL"
    use_memory = False

    def run(self, world: World, command: str, client: LLMClient, max_steps: int) -> Episode:
        ep = Episode()
        house_map = world.static_map()
        memory = WorldMemory(house_map) if self.use_memory else None
        history: list[str] = []
        invalid_in_row, note = 0, None
        while len(ep.steps) < max_steps:
            obs = world.observe()
            if memory:
                memory.update(obs)
            shown = history[-LAST_K:] if memory else history
            user = P.step_message(house_map, command, shown, obs, len(ep.steps) + 1, max_steps,
                                  memory.render() if memory else None, note)
            reply = client.complete(P.SYSTEM_STEP, user, P.STEP_SCHEMA, _budget(client, STEP_TOKENS))
            err = reply.error or _valid_step(reply.data)
            ep.call(reply, err)
            if err:
                invalid_in_row += 1
                if invalid_in_row >= MAX_INVALID_IN_ROW:
                    ep.end_reason = "invalid_responses"
                    return ep
                note = f"NOTE: your previous reply was rejected ({err}). Reply with valid JSON."
                continue
            invalid_in_row, note = 0, None
            action, args = reply.data["action"], reply.data["args"]
            result = world.execute(action, args)
            ep.step(action, args, result, reply.data.get("thought"))
            n = len(ep.steps)
            history.append(f"{n}. {P.fmt_call(action, args)} -> {P.fmt_result(result.ok, result.message)}")
            if result.terminal:
                ep.end_reason = action
                return ep
        return ep


class ClosedLoopMemoryAgent(ClosedLoopAgent):
    name = "CLM"
    use_memory = True


AGENTS = {a.name: a for a in (OpenLoopAgent, ClosedLoopAgent, ClosedLoopMemoryAgent)}
