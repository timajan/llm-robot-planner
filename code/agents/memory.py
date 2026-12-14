"""Structured memory of the CL+M agent, built only from the robot's observations."""

from __future__ import annotations


class WorldMemory:
    def __init__(self, house_map: dict):
        self.place_room = {}
        self.containers = []
        for room, info in house_map.items():
            for p in info["places"]:
                name, kind = p.split(" (")
                self.place_room[name] = room
                if kind.startswith("container"):
                    self.containers.append(name)
        self.rooms = list(house_map)
        self.objects: dict[str, str] = {}        # object -> place or "gripper"
        self.container_state: dict[str, str] = {}
        self.checked: set[str] = set()           # containers seen open (contents known)
        self.doors: dict[str, str] = {}
        self.visited: list[str] = []

    def update(self, obs: dict) -> None:
        room = obs["room"]
        if room not in self.visited:
            self.visited.append(room)
        for d in obs["doors"]:
            self.doors[d["name"]] = d["state"]
        for p in obs["places"]:
            name = p["name"]
            if "state" in p:
                self.container_state[name] = p["state"]
            if "objects" in p:  # contents visible: forget stale locations there
                if "state" in p:
                    self.checked.add(name)
                for o, loc in list(self.objects.items()):
                    if loc == name and o not in p["objects"]:
                        del self.objects[o]
                for o in p["objects"]:
                    self.objects[o] = name
        if obs["holding"]:
            self.objects[obs["holding"]] = "gripper"
        for o, loc in list(self.objects.items()):
            if loc == "gripper" and obs["holding"] != o:
                del self.objects[o]

    def render(self) -> str:
        def where(loc):
            return "in the gripper" if loc == "gripper" else f"{loc} ({self.place_room[loc]})"

        objs = "; ".join(f"{o}: {where(l)}" for o, l in sorted(self.objects.items())) or "none yet"
        conts = []
        for c in self.containers:
            state = self.container_state.get(c, "state unknown")
            seen = "contents known" if c in self.checked else "contents not seen"
            conts.append(f"{c} ({self.place_room[c]}): {state}, {seen}")
        doors = "; ".join(f"{d}: {s}" for d, s in sorted(self.doors.items())) or "none seen"
        not_visited = [r for r in self.rooms if r not in self.visited]
        return "\n".join([
            "MEMORY (everything you have observed so far):",
            f"- objects seen: {objs}",
            f"- containers: {'; '.join(conts)}",
            f"- doors: {doors}",
            f"- rooms visited: {', '.join(self.visited)}",
            f"- rooms not visited yet: {', '.join(not_visited) or 'none'}",
        ])
