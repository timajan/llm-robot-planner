"""Symbolic reference planner (breadth-first search over abstract states).

It knows the full state and the formal goal, so it is not a competitor to the
LLM agents: it gives the optimal plan length L_opt used by the Plan Efficiency
metric, and it checks that every generated task is solvable.

Movement is abstracted to the room graph (a place is reachable if its room is
connected to the robot's room through open doors), which matches the grid
simulator because the layouts have no blocked areas inside rooms.
"""

from __future__ import annotations

from collections import deque

from sim.world import World


def _reachable_rooms(start: str, doors_open: dict[str, bool], door_rooms: dict) -> set[str]:
    seen, stack = {start}, [start]
    while stack:
        r = stack.pop()
        for d, (a, b) in door_rooms.items():
            if doors_open[d] and r in (a, b):
                o = b if r == a else a
                if o not in seen:
                    seen.add(o)
                    stack.append(o)
    return seen


def solve(init_world: World, goal: dict, max_depth: int = 30) -> list[tuple[str, list[str]]] | None:
    """Return an optimal action list (ending with done()/refuse()) or None."""
    if goal["type"] == "refuse":
        return [("refuse", ["object not found"])]

    w = init_world
    door_rooms = {n: d.rooms for n, d in w.doors.items()}
    place_room = {n: p.room for n, p in w.places.items()}
    containers = sorted(n for n, p in w.places.items() if p.kind == "container")
    doors = sorted(w.doors)
    goal_objs = sorted({p[1] for alt in goal["any_of"] for p in alt if p[0] in ("at", "in_room")})
    # objects not in the goal never move, so they are not part of the state
    rooms = sorted(w.layout.rooms)

    start = (
        w.robot_room, w.near, w.holding,
        tuple(w.objects[o] for o in goal_objs),
        tuple(w.doors[d].is_open for d in doors),
        tuple(w.places[c].is_open for c in containers),
    )

    def satisfied(s) -> bool:
        room, _, holding, locs, dstate, cstate = s
        loc = dict(zip(goal_objs, locs))
        dopen = dict(zip(doors, dstate))
        copen = dict(zip(containers, cstate))

        def holds(p):
            if p[0] == "at":
                return loc[p[1]] == p[2]
            if p[0] == "in_room":
                l = loc[p[1]]
                return (room if l == "robot" else place_room[l]) == p[2]
            is_open = dopen.get(p[1], copen.get(p[1]))
            return is_open == (p[0] == "open")
        return any(all(holds(p) for p in alt) for alt in goal["any_of"])

    def successors(s):
        room, near, holding, locs, dstate, cstate = s
        dopen = dict(zip(doors, dstate))
        copen = dict(zip(containers, cstate))
        reach = _reachable_rooms(room, dopen, door_rooms)
        for r in rooms:
            if r in reach and near != r:
                yield ("go_to", [r]), (r, r, holding, locs, dstate, cstate)
        for p, pr in place_room.items():
            if pr in reach and near != p:
                yield ("go_to", [p]), (pr, p, holding, locs, dstate, cstate)
        for d, (a, b) in door_rooms.items():
            if near == d:
                continue
            if room in (a, b):
                yield ("go_to", [d]), (room, d, holding, locs, dstate, cstate)
            elif a in reach or b in reach:
                side = a if a in reach else b
                yield ("go_to", [d]), (side, d, holding, locs, dstate, cstate)
        if holding is None and near is not None:
            if near in dopen:
                i = doors.index(near)
                flipped = dstate[:i] + (not dstate[i],) + dstate[i + 1:]
                yield ("close" if dstate[i] else "open", [near]), (room, near, holding, locs, flipped, cstate)
            if near in copen:
                i = containers.index(near)
                flipped = cstate[:i] + (not cstate[i],) + cstate[i + 1:]
                yield ("close" if cstate[i] else "open", [near]), (room, near, holding, locs, dstate, flipped)
            for k, o in enumerate(goal_objs):
                if locs[k] == near and copen.get(near, True):
                    nl = locs[:k] + ("robot",) + locs[k + 1:]
                    yield ("pick", [o]), (room, near, o, nl, dstate, cstate)
        if holding is not None and near in place_room and copen.get(near, True):
            k = goal_objs.index(holding)
            nl = locs[:k] + (near,) + locs[k + 1:]
            yield ("place", [holding, near]), (room, near, None, nl, dstate, cstate)

    if satisfied(start):
        return [("done", [])]
    parent = {start: None}
    queue = deque([(start, 0)])
    while queue:
        s, depth = queue.popleft()
        if depth >= max_depth - 1:
            continue
        for act, ns in successors(s):
            if ns in parent:
                continue
            parent[ns] = (s, act)
            if satisfied(ns):
                plan = [("done", [])]
                cur = ns
                while parent[cur] is not None:
                    prev, a = parent[cur]
                    plan.append(a)
                    cur = prev
                return plan[::-1]
            queue.append((ns, depth + 1))
    return None
