import json
from pathlib import Path

import pytest

from oracle import solve
from sim.world import ERR_ARGS, ERR_PRECOND, ERR_UNKNOWN, World

TASKS = json.loads((Path(__file__).parent.parent / "scenarios" / "test_tasks.json").read_text("utf-8"))


def make_world(**kw):
    init = {
        "house": "A",
        "objects": {"milk": "fridge", "apple": "kitchen_table", "book": "bookshelf"},
        "doors": {"kitchen_door": False},
        "containers": {"fridge": False},
        "robot_room": "hallway",
    }
    init.update(kw)
    return World.from_init(init)


def test_closed_door_blocks_path_and_can_be_opened():
    w = make_world(doors={"kitchen_door": False, "kitchen_living_door": False})
    r = w.execute("go_to", ["kitchen"])
    assert not r.ok and r.error_type == ERR_PRECOND and "kitchen_door" in r.message
    assert w.execute("go_to", ["kitchen_door"]).ok
    assert w.execute("open", ["kitchen_door"]).ok
    r = w.execute("go_to", ["kitchen"])
    assert r.ok and w.robot_room == "kitchen" and len(r.path) > 1


def test_container_preconditions_and_hand_rule():
    w = make_world(doors={"kitchen_door": True})
    w.execute("go_to", ["fridge"])
    assert w.execute("pick", ["milk"]).error_type == ERR_PRECOND  # fridge closed
    obs = w.observe()
    fridge = next(p for p in obs["places"] if p["name"] == "fridge")
    assert fridge["state"] == "closed" and "objects" not in fridge  # contents hidden
    assert w.execute("open", ["fridge"]).ok
    assert w.execute("pick", ["milk"]).ok
    assert w.execute("close", ["fridge"]).error_type == ERR_PRECOND  # hand is full
    assert w.execute("go_to", ["kitchen_table"]).ok
    assert w.execute("place", ["milk", "kitchen_table"]).ok
    assert w.goal_reached({"type": "achieve", "any_of": [[["at", "milk", "kitchen_table"]]]})


def test_error_types():
    w = make_world()
    assert w.execute("pick", ["juice"]).error_type == ERR_UNKNOWN
    assert w.execute("go_to", ["garage"]).error_type == ERR_UNKNOWN
    assert w.execute("go_to", ["milk"]).error_type == ERR_ARGS
    assert w.execute("place", ["milk"]).error_type == ERR_ARGS
    assert w.execute("fly", []).error_type == ERR_ARGS


def test_in_room_counts_held_object():
    w = make_world(doors={"kitchen_door": True}, containers={"fridge": True})
    w.execute("go_to", ["fridge"])
    w.execute("pick", ["milk"])
    w.execute("go_to", ["hallway"])
    assert w.holds(["in_room", "milk", "hallway"])


@pytest.mark.parametrize("task", TASKS, ids=[t["id"] for t in TASKS])
def test_oracle_plan_executes_in_simulator(task):
    """The reference plan must succeed in the grid simulator (abstraction is sound)."""
    w = World.from_init(task["init"])
    plan = solve(w, task["goal"])
    assert plan is not None and len(plan) == task["l_opt"] <= 30
    for action, args in plan[:-1]:
        r = w.execute(action, args)
        assert r.ok, r.message
    if task["goal"]["type"] == "achieve":
        assert w.goal_reached(task["goal"])
    else:
        assert plan[-1][0] == "refuse"


def test_absent_objects_never_exist():
    for t in TASKS:
        if t["cls"] == "S6":
            assert t["note"] not in t["init"]["objects"]
