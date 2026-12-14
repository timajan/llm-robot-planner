"""Grid world of a mobile robot with high-level skills.

The world checks the preconditions of every skill, executes it and reports
the result in a form an LLM can react to. It knows nothing about LLMs.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from .layouts import HOUSES

Cell = tuple[int, int]

SKILLS = ("go_to", "open", "close", "pick", "place", "done", "refuse")
ARITY = {"go_to": 1, "open": 1, "close": 1, "pick": 1, "place": 2, "done": 0, "refuse": None}

# error types used by the metrics
ERR_UNKNOWN = "unknown_entity"      # argument does not exist in the world (hallucination)
ERR_ARGS = "invalid_args"           # wrong number / kind of arguments
ERR_PRECOND = "precondition"        # entity exists, but a precondition is violated


@dataclass
class Door:
    name: str
    cell: Cell
    rooms: tuple[str, str]
    is_open: bool


@dataclass
class Place:
    name: str
    room: str
    kind: str  # "surface" | "container"
    cell: Cell
    is_open: bool = True  # surfaces are always "open"


@dataclass
class ActionResult:
    ok: bool
    message: str
    error_type: str | None = None
    path: list[Cell] = field(default_factory=list)
    terminal: bool = False  # done() / refuse()


class Layout:
    """Static part of a house: geometry, doors, furniture."""

    def __init__(self, house: str):
        spec = HOUSES[house]
        self.house = house
        self.width, self.height = spec["size"]
        self.rooms: dict[str, set[Cell]] = {}
        for name, (x0, y0, x1, y1) in spec["rooms"].items():
            self.rooms[name] = {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
        self.cell_room: dict[Cell, str] = {c: r for r, cells in self.rooms.items() for c in cells}
        self.door_specs = {n: (tuple(c), a, b) for n, (c, a, b) in spec["doors"].items()}
        self.place_specs = {n: (r, k, tuple(c)) for n, (r, k, c) in spec["places"].items()}
        self.place_cells = {spec_c for (_, _, spec_c) in self.place_specs.values()}
        self._validate()
        self.room_center = {r: self._center(r) for r in self.rooms}

    def _validate(self) -> None:
        for name, (cell, a, b) in self.door_specs.items():
            assert cell not in self.cell_room, f"door {name} is inside a room"
            sides = {self.cell_room.get(n) for n in _neighbours(cell)}
            assert {a, b} <= sides, f"door {name} does not connect {a} and {b}"
        for name, (room, kind, cell) in self.place_specs.items():
            assert kind in ("surface", "container"), name
            assert self.cell_room.get(cell) == room, f"place {name} is not inside {room}"
            assert any(self.free_room_cell(n) for n in _neighbours(cell)), f"{name} unreachable"
        names = list(self.rooms) + list(self.door_specs) + list(self.place_specs)
        assert len(names) == len(set(names)), "entity names must be unique"

    def free_room_cell(self, cell: Cell) -> bool:
        return cell in self.cell_room and cell not in self.place_cells

    def _center(self, room: str) -> Cell:
        cells = [c for c in self.rooms[room] if self.free_room_cell(c)]
        cx = sum(c[0] for c in cells) / len(cells)
        cy = sum(c[1] for c in cells) / len(cells)
        return min(cells, key=lambda c: (abs(c[0] - cx) + abs(c[1] - cy), c))


def _neighbours(cell: Cell) -> list[Cell]:
    x, y = cell
    return [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]


class World:
    """Dynamic state of a house plus the skill executor."""

    def __init__(self, house: str, objects: dict[str, str], doors_open: dict[str, bool],
                 containers_open: dict[str, bool], robot_room: str):
        self.layout = L = Layout(house)
        self.doors = {n: Door(n, c, (a, b), bool(doors_open.get(n, True)))
                      for n, (c, a, b) in L.door_specs.items()}
        self.places = {n: Place(n, r, k, c, True if k == "surface" else bool(containers_open.get(n, False)))
                       for n, (r, k, c) in L.place_specs.items()}
        for obj, loc in objects.items():
            assert loc in self.places, f"{obj} is at unknown place {loc}"
        self.objects: dict[str, str] = dict(objects)  # object -> place name or "robot"
        self.robot_cell: Cell = L.room_center[robot_room]
        self.near: str | None = robot_room
        self.holding: str | None = None

    @classmethod
    def from_init(cls, init: dict) -> "World":
        return cls(init["house"], init["objects"], init.get("doors", {}),
                   init.get("containers", {}), init["robot_room"])

    # ------------------------------------------------------------------ queries
    @property
    def robot_room(self) -> str:
        return self.layout.cell_room[self.robot_cell]

    def entity_kind(self, name: str) -> str | None:
        if name in self.layout.rooms:
            return "room"
        if name in self.doors:
            return "door"
        if name in self.places:
            return "place"
        if name in self.objects:
            return "object"
        return None

    def object_room(self, obj: str) -> str:
        loc = self.objects[obj]
        return self.robot_room if loc == "robot" else self.places[loc].room

    def visible_objects(self) -> set[str]:
        room = self.robot_room
        vis = set()
        for obj, loc in self.objects.items():
            if loc == "robot":
                vis.add(obj)
            elif self.places[loc].room == room and self.places[loc].is_open:
                vis.add(obj)
        return vis

    # ------------------------------------------------------------- navigation
    def _passable(self, cell: Cell, ignore_doors: bool = False) -> bool:
        if self.layout.free_room_cell(cell):
            return True
        for d in self.doors.values():
            if d.cell == cell:
                return d.is_open or ignore_doors
        return False

    def astar(self, start: Cell, goals: set[Cell], ignore_doors: bool = False) -> list[Cell] | None:
        if not goals:
            return None
        if start in goals:
            return [start]

        def h(c: Cell) -> int:
            return min(abs(c[0] - g[0]) + abs(c[1] - g[1]) for g in goals)

        frontier = [(h(start), 0, start)]
        came: dict[Cell, Cell | None] = {start: None}
        cost = {start: 0}
        while frontier:
            _, g, cur = heapq.heappop(frontier)
            if cur in goals:
                path = [cur]
                while came[path[-1]] is not None:
                    path.append(came[path[-1]])
                return path[::-1]
            if g > cost[cur]:
                continue
            for n in _neighbours(cur):
                if not self._passable(n, ignore_doors):
                    continue
                ng = g + 1
                if ng < cost.get(n, 1 << 30):
                    cost[n] = ng
                    came[n] = cur
                    heapq.heappush(frontier, (ng + h(n), ng, n))
        return None

    def _target_cells(self, name: str, kind: str) -> set[Cell]:
        L = self.layout
        if kind == "room":
            return {L.room_center[name]}
        if kind == "place":
            p = self.places[name]
            return {n for n in _neighbours(p.cell) if L.free_room_cell(n)}
        if kind == "door":
            return {n for n in _neighbours(self.doors[name].cell) if L.free_room_cell(n)}
        return set()

    # -------------------------------------------------------------- execution
    def execute(self, action: str, args: list[str]) -> ActionResult:
        call = f"{action}({', '.join(args)})"
        if action not in SKILLS:
            return ActionResult(False, f"{call}: unknown skill", ERR_ARGS)
        if action == "refuse":
            return ActionResult(True, "OK", terminal=True)
        if ARITY[action] != len(args):
            return ActionResult(False, f"{call}: expected {ARITY[action]} argument(s)", ERR_ARGS)
        for a in args:
            if self.entity_kind(a) is None:
                return ActionResult(False, f"{call}: '{a}' does not exist in this house", ERR_UNKNOWN)
        return getattr(self, "_do_" + action)(call, *args)

    def _do_done(self, call: str) -> ActionResult:
        return ActionResult(True, "OK", terminal=True)

    def _do_go_to(self, call: str, x: str) -> ActionResult:
        kind = self.entity_kind(x)
        if kind == "object":
            return ActionResult(False, f"{call}: {x} is an object; go to the place where it is", ERR_ARGS)
        if self.near == x:
            return ActionResult(True, f"OK, but the robot was already next to {x}; nothing changed")
        goals = self._target_cells(x, kind)
        path = self.astar(self.robot_cell, goals)
        if path is None:
            relaxed = self.astar(self.robot_cell, goals, ignore_doors=True)
            if relaxed is None:
                return ActionResult(False, f"{call}: {x} is unreachable", ERR_PRECOND)
            blocking = [d.name for d in self.doors.values() if not d.is_open and d.cell in relaxed]
            return ActionResult(False, f"{call}: the path is blocked by closed door {blocking[0]}", ERR_PRECOND)
        self.robot_cell = path[-1]
        self.near = x
        msg = "OK"
        if kind == "door":  # standing at a door, the robot sees its state
            msg = f"OK, {x} is {'open' if self.doors[x].is_open else 'closed'}"
        return ActionResult(True, msg, path=path)

    def _openable(self, call: str, x: str) -> tuple[Door | Place | None, ActionResult | None]:
        if x in self.doors:
            target: Door | Place = self.doors[x]
        elif x in self.places and self.places[x].kind == "container":
            target = self.places[x]
        else:
            return None, ActionResult(False, f"{call}: {x} cannot be opened or closed", ERR_ARGS)
        if self.near != x:
            return None, ActionResult(False, f"{call}: robot is not near {x}", ERR_PRECOND)
        if self.holding is not None:
            return None, ActionResult(False, f"{call}: hand is not empty (holding {self.holding})", ERR_PRECOND)
        return target, None

    def _do_open(self, call: str, x: str) -> ActionResult:
        target, err = self._openable(call, x)
        if err:
            return err
        target.is_open = True
        return ActionResult(True, "OK")

    def _do_close(self, call: str, x: str) -> ActionResult:
        target, err = self._openable(call, x)
        if err:
            return err
        if isinstance(target, Door) and self.robot_cell == target.cell:
            return ActionResult(False, f"{call}: robot is standing in the doorway", ERR_PRECOND)
        target.is_open = False
        return ActionResult(True, "OK")

    def _do_pick(self, call: str, o: str) -> ActionResult:
        if self.entity_kind(o) != "object":
            return ActionResult(False, f"{call}: {o} is not a movable object", ERR_ARGS)
        if self.holding is not None:
            return ActionResult(False, f"{call}: hand is not empty (holding {self.holding})", ERR_PRECOND)
        loc = self.objects[o]
        if o in self.visible_objects() and loc != self.near:
            # the object is in sight, so saying where it lies reveals nothing new
            return ActionResult(False, f"{call}: robot is not next to {loc}, where {o} is; go_to({loc}) first",
                                ERR_PRECOND)
        if loc != self.near or not self.places[loc].is_open:
            return ActionResult(False, f"{call}: {o} is not visible from here", ERR_PRECOND)
        self.objects[o] = "robot"
        self.holding = o
        return ActionResult(True, "OK")

    def _do_place(self, call: str, o: str, y: str) -> ActionResult:
        if self.holding != o:
            what = self.holding or "nothing"
            return ActionResult(False, f"{call}: robot is not holding {o} (holding {what})", ERR_PRECOND)
        if y not in self.places:
            return ActionResult(False, f"{call}: {y} is not a surface or container", ERR_ARGS)
        if self.near != y:
            return ActionResult(False, f"{call}: robot is not near {y}", ERR_PRECOND)
        if not self.places[y].is_open:
            return ActionResult(False, f"{call}: {y} is closed", ERR_PRECOND)
        self.objects[o] = y
        self.holding = None
        return ActionResult(True, "OK")

    # ------------------------------------------------------------ observation
    def static_map(self) -> dict:
        """What the robot knows in advance: rooms, doors, furniture (not objects)."""
        m = {}
        for room in sorted(self.layout.rooms):
            m[room] = {
                "places": [f"{p.name} ({p.kind})" for p in self.places.values() if p.room == room],
                "doors": [f"{d.name} -> {d.rooms[1] if d.rooms[0] == room else d.rooms[0]}"
                          for d in self.doors.values() if room in d.rooms],
            }
        return m

    def observe(self) -> dict:
        room = self.robot_room
        places = []
        for p in self.places.values():
            if p.room != room:
                continue
            entry: dict = {"name": p.name, "type": p.kind}
            if p.kind == "container":
                entry["state"] = "open" if p.is_open else "closed"
            if p.is_open:
                entry["objects"] = sorted(o for o, loc in self.objects.items() if loc == p.name)
            places.append(entry)
        doors = [{"name": d.name, "leads_to": d.rooms[1] if d.rooms[0] == room else d.rooms[0],
                  "state": "open" if d.is_open else "closed"}
                 for d in self.doors.values() if room in d.rooms]
        return {"room": room, "near": self.near, "holding": self.holding,
                "places": places, "doors": doors}

    # ------------------------------------------------------------------- goal
    def holds(self, pred: list[str]) -> bool:
        kind = pred[0]
        if kind == "at":
            return self.objects.get(pred[1]) == pred[2]
        if kind == "in_room":
            obj, room = pred[1], pred[2]
            return obj in self.objects and self.object_room(obj) == room
        if kind in ("open", "closed"):
            x = pred[1]
            ent = self.doors.get(x) or self.places.get(x)
            return ent is not None and ent.is_open == (kind == "open")
        raise ValueError(f"unknown predicate {pred}")

    def goal_reached(self, goal: dict) -> bool:
        if goal["type"] == "refuse":
            return False
        return any(all(self.holds(p) for p in alt) for alt in goal["any_of"])
