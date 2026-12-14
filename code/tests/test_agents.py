import json
from pathlib import Path

from agents import AGENTS
from agents.memory import WorldMemory
from llm import ScriptedClient
from run import oracle_client, run_episode
from sim.world import World

TASKS = json.loads((Path(__file__).parent.parent / "scenarios" / "test_tasks.json").read_text("utf-8"))


def test_oracle_replay_succeeds_for_every_agent():
    for task in TASKS[::5]:
        for agent in AGENTS:
            rec = run_episode(task, 0, agent, oracle_client(task, agent), 30)
            assert rec["success"], (task["id"], agent, rec["end_reason"])
            assert rec["n_actions"] == task["l_opt"]


def test_open_loop_stops_at_first_error():
    task = TASKS[0]
    client = ScriptedClient([{"thought": "", "plan": [
        {"action": "pick", "args": ["juice"]}, {"action": "done", "args": []}]}])
    rec = run_episode(task, 0, "OL", client, 30)
    assert not rec["success"] and rec["end_reason"] == "plan_error"
    assert rec["errors"] == {"unknown_entity": 1}


def test_closed_loop_survives_invalid_replies_and_errors():
    task = TASKS[0]
    client = ScriptedClient([{"bad": 1}, {"thought": "", "action": "pick", "args": ["juice"]},
                             {"thought": "", "action": "refuse", "args": ["x"]}])
    rec = run_episode(task, 0, "CL", client, 30)
    assert rec["invalid_replies"] == 1 and rec["n_actions"] == 2
    assert rec["end_reason"] == "refuse" and not rec["success"]


def test_memory_tracks_seen_objects():
    w = World.from_init({"house": "A", "objects": {"milk": "fridge", "apple": "kitchen_table"},
                         "doors": {}, "containers": {"fridge": False}, "robot_room": "kitchen"})
    m = WorldMemory(w.static_map())
    m.update(w.observe())
    assert m.objects == {"apple": "kitchen_table"}
    w.execute("go_to", ["fridge"])
    w.execute("open", ["fridge"])
    m.update(w.observe())
    assert m.objects["milk"] == "fridge" and "fridge" in m.checked
    text = m.render()
    assert "milk: fridge (kitchen)" in text and "rooms not visited yet" in text
