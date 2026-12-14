"""Draw a house and the robot's trajectory for one logged episode.

Usage:
  python render.py --tasks scenarios/test_tasks.json --task A-S2-03            # initial state only
  python render.py --log ../results/main/episodes.jsonl --key "A-S2-03|0|CLM|qwen3:8b|0" --out fig.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from sim.world import World  # noqa: E402

ROOM_COLORS = ["#e8f1fb", "#eaf6ea", "#fdf2e3", "#f3eafa", "#fbeaea", "#eef3f3"]


def draw(world: World, path: list[list[int]] | None, title: str, out: Path) -> None:
    L = world.layout
    fig, ax = plt.subplots(figsize=(L.width * 0.62, L.height * 0.62))
    ax.add_patch(Rectangle((0, 0), L.width, L.height, color="#555555"))
    for i, (room, cells) in enumerate(sorted(L.rooms.items())):
        for (x, y) in cells:
            ax.add_patch(Rectangle((x, y), 1, 1, color=ROOM_COLORS[i % len(ROOM_COLORS)]))
        cx = sum(c[0] for c in cells) / len(cells) + 0.5
        cy = max(c[1] for c in cells) + 0.85
        ax.text(cx, cy, room, ha="center", va="center", fontsize=7, color="#333", style="italic")
    for d in world.doors.values():
        x, y = d.cell
        ax.add_patch(Rectangle((x, y), 1, 1, color="#8fd18f" if d.is_open else "#d9534f"))
    for p in world.places.values():
        x, y = p.cell
        color = "#b08850" if p.kind == "surface" else ("#4a78b5" if p.is_open else "#2c4a73")
        ax.add_patch(Rectangle((x + 0.08, y + 0.08), 0.84, 0.84, color=color))
        objs = [o for o, loc in world.objects.items() if loc == p.name]
        label = p.name.replace("_", "_\n") + ("\n" + "\n".join(objs) if objs else "")
        ax.text(x + 0.5, y + 0.5, label, ha="center", va="center", fontsize=4.2, color="white")
    if path:
        xs = [c[0] + 0.5 for c in path]
        ys = [c[1] + 0.5 for c in path]
        ax.plot(xs, ys, "-", color="#e67e22", lw=2, alpha=0.85)
        ax.plot(xs[0], ys[0], "o", color="#27ae60", ms=8)
        ax.plot(xs[-1], ys[-1], "s", color="#c0392b", ms=7)
    else:
        rx, ry = world.robot_cell
        ax.plot(rx + 0.5, ry + 0.5, "o", color="#27ae60", ms=8)
    ax.set_xlim(0, L.width)
    ax.set_ylim(L.height, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="scenarios/test_tasks.json")
    ap.add_argument("--task")
    ap.add_argument("--log")
    ap.add_argument("--key")
    ap.add_argument("--out", default="episode.png")
    a = ap.parse_args()
    tasks = {t["id"]: t for t in json.loads(Path(a.tasks).read_text("utf-8"))}
    path, title = None, ""
    if a.log:
        rec = next(json.loads(l) for l in Path(a.log).read_text("utf-8").splitlines()
                   if json.loads(l)["key"] == a.key)
        task = tasks[rec["task_id"]]
        path = []
        for s in rec["steps"]:
            for c in s["path"]:
                if not path or path[-1] != c:
                    path.append(c)
        title = f"{rec['agent']} / {rec['model']}: «{rec['command']}» -> {'успіх' if rec['success'] else 'невдача'}"
        world = World.from_init(task["init"])
        for s in rec["steps"]:  # replay to show the final state (opened doors, moved objects)
            if s["ok"]:
                world.execute(s["action"], s["args"])
    else:
        task = tasks[a.task]
        title = f"{task['id']}: «{task['commands'][0]}»"
        world = World.from_init(task["init"])
    draw(world, path, title, Path(a.out))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
