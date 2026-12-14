"""Generate the test set: initial states, goals and three phrasings per task.

Usage:  python -m scenarios.generate --out scenarios/test_tasks.json
Every generated task is checked with the reference planner; unsolvable
tasks (or tasks longer than the step limit) are discarded and regenerated.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from oracle import solve
from sim.layouts import ABSENT_OBJECTS, HOUSES, OBJECT_AFFORDANCES
from sim.world import World

from .lexicon import NEEDS, OBJECTS, PLACES, ROOMS, TEMPLATES

CLASSES = ["S1", "S2", "S3", "S4", "S5", "S6"]
MAX_STEPS = 30


def random_init(house: str, rng: random.Random) -> dict:
    spec = HOUSES[house]
    places = spec["places"]
    objects = {}
    for obj, allowed in OBJECT_AFFORDANCES.items():
        options = [p for p in allowed if p in places]
        if options:
            objects[obj] = rng.choice(options)
    doors = {d: rng.random() > 0.3 for d in spec["doors"]}
    containers = {p: rng.random() < 0.2 for p, (_, k, _) in places.items() if k == "container"}
    return {"house": house, "objects": objects, "doors": doors, "containers": containers,
            "robot_room": rng.choice(sorted(spec["rooms"]))}


def _surfaces(house, room=None):
    return [p for p, (r, k, _) in HOUSES[house]["places"].items()
            if k == "surface" and (room is None or r == room)]


def _containers(house):
    return [p for p, (_, k, _) in HOUSES[house]["places"].items() if k == "container"]


def _room_of(house, place):
    return HOUSES[house]["places"][place][0]


def _fill(templates, **kw):
    return [t.format(**kw) for t in templates]


def make_task(house: str, cls: str, rng: random.Random) -> dict | None:
    init = random_init(house, rng)
    objs = init["objects"]
    rooms = sorted(HOUSES[house]["rooms"])

    if cls == "S1":  # one visible object, surface -> surface in the same room
        cands = [o for o, p in objs.items() if HOUSES[house]["places"][p][1] == "surface"]
        o = rng.choice(cands)
        room = _room_of(house, objs[o])
        dsts = [s for s in _surfaces(house, room) if s != objs[o]]
        if not dsts:
            return None
        dst = rng.choice(dsts)
        init["robot_room"] = room
        goal = [["at", o, dst]]
        commands = _fill(TEMPLATES["S1"], acc=OBJECTS[o]["acc"], alt=OBJECTS[o]["alt"],
                         src=PLACES[objs[o]][0], dst=PLACES[dst][1])
    elif cls == "S2":  # a closed container is involved
        if rng.random() < 0.5:  # put an object into a closed container
            on_surface = [o for o, p in objs.items() if p not in _containers(house)]
            o = rng.choice(on_surface)
            cont = rng.choice(_containers(house))
            init["containers"][cont] = False
            goal = [["at", o, cont]]
            commands = _fill(TEMPLATES["S2_in"], acc=OBJECTS[o]["acc"], alt=OBJECTS[o]["alt"],
                             dst=PLACES[cont][1])
        else:  # take an object out of a closed container
            inside = [o for o, p in objs.items() if p in _containers(house)]
            if not inside:
                return None
            o = rng.choice(inside)
            init["containers"][objs[o]] = False
            dst = rng.choice(_surfaces(house))
            goal = [["at", o, dst]]
            commands = _fill(TEMPLATES["S2_out"], acc=OBJECTS[o]["acc"], alt=OBJECTS[o]["alt"],
                             src=PLACES[objs[o]][0], dst=PLACES[dst][1])
    elif cls == "S3":  # location unknown, object is in another room
        o = rng.choice(sorted(objs))
        obj_room = _room_of(house, objs[o])
        init["robot_room"] = rng.choice([r for r in rooms if r != obj_room])
        target = rng.choice([r for r in rooms if r != obj_room])
        goal = [["in_room", o, target]]
        commands = _fill(TEMPLATES["S3"], acc=OBJECTS[o]["acc"], alt=OBJECTS[o]["alt"],
                         room_dst=ROOMS[target][0])
    elif cls == "S4":  # two objects to one destination
        o1, o2 = rng.sample(sorted(objs), 2)
        dsts = [p for p in HOUSES[house]["places"] if p not in (objs[o1], objs[o2])]
        dst = rng.choice(dsts)
        goal = [["at", o1, dst], ["at", o2, dst]]
        commands = _fill(TEMPLATES["S4"], acc1=OBJECTS[o1]["acc"], acc2=OBJECTS[o2]["acc"],
                         alt1=OBJECTS[o1]["alt"], alt2=OBJECTS[o2]["alt"], dst=PLACES[dst][1])
    elif cls == "S5":  # indirect request
        needs = [n for n, (c, r, _) in NEEDS.items()
                 if any(x in objs for x in c) and (r is None or r in rooms)]
        need = rng.choice(needs)
        cands, fixed_room, phr = NEEDS[need]
        present = [x for x in cands if x in objs]
        user_room = fixed_room or rng.choice(rooms)
        # make sure at least one candidate is not already there
        if all(_room_of(house, objs[x]) == user_room for x in present):
            return None
        goal_alts = [[["in_room", x, user_room]] for x in present]
        commands = _fill(phr, loc=ROOMS[user_room][1])
        return _finish(house, cls, init, {"type": "achieve", "any_of": goal_alts}, commands, need)
    elif cls == "S6":  # the requested object does not exist
        o = rng.choice(ABSENT_OBJECTS)
        target = rng.choice(rooms)
        commands = _fill(TEMPLATES["S6"], acc=OBJECTS[o]["acc"], alt=OBJECTS[o]["alt"],
                         room_dst=ROOMS[target][0])
        return _finish(house, cls, init, {"type": "refuse"}, commands, o)
    else:
        raise ValueError(cls)
    return _finish(house, cls, init, {"type": "achieve", "any_of": [goal]}, commands, None)


def _finish(house, cls, init, goal, commands, note):
    world = World.from_init(init)
    if goal["type"] == "achieve" and world.goal_reached(goal):
        return None
    plan = solve(world, goal, max_depth=MAX_STEPS)
    if plan is None:
        return None
    return {"house": house, "cls": cls, "init": init, "goal": goal, "commands": commands,
            "l_opt": len(plan), "oracle_plan": [[a, args] for a, args in plan], "note": note}


def generate(per_class: int, houses: list[str], seed: int) -> list[dict]:
    rng = random.Random(seed)
    tasks = []
    for house in houses:
        for cls in CLASSES:
            made = 0
            while made < per_class:
                t = make_task(house, cls, rng)
                if t is None:
                    continue
                made += 1
                t["id"] = f"{house}-{cls}-{made:02d}"
                tasks.append(t)
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scenarios/test_tasks.json")
    ap.add_argument("--per-class", type=int, default=6)
    ap.add_argument("--houses", default="A,B")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    tasks = generate(a.per_class, a.houses.split(","), a.seed)
    Path(a.out).write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
    by_cls = {}
    for t in tasks:
        by_cls.setdefault(t["cls"], []).append(t["l_opt"])
    print(f"{len(tasks)} tasks -> {a.out}")
    for c, ls in sorted(by_cls.items()):
        print(f"  {c}: n={len(ls)}  L_opt min/mean/max = {min(ls)}/{sum(ls)/len(ls):.1f}/{max(ls)}")


if __name__ == "__main__":
    main()
