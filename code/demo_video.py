"""Replay logged episodes as a demo video (no LLM needed: every step is in the log).

Each step is re-executed in the simulator, so the map shows the real state: doors and
containers open, the robot moves along its A* path and carries objects. The right
panel shows the model's thought, the chosen action and the environment's reply.

Usage:
  python demo_video.py                                   # default playlist -> ../results/demo/demo.mp4
  python demo_video.py --key "A-S2-01|0|CL|qwen3:8b|0" --out one.mp4
  python demo_video.py --speed 1.5                       # faster playback
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402

from sim.world import World  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOGS = [ROOT / "results" / "main" / "episodes.jsonl", ROOT / "results" / "cloud" / "episodes.jsonl"]
ROOM_COLORS = ["#e8f1fb", "#eaf6ea", "#fdf2e3", "#f3eafa", "#fbeaea", "#eef3f3"]
ROOM_UA = {"kitchen": "кухня", "living_room": "вітальня", "hallway": "коридор", "bedroom": "спальня",
           "bathroom": "ванна", "office": "кабінет"}
AGENT_UA = {"OL": "планування за один прохід (OL)", "CL": "замкнений контур (CL)",
            "CLM": "замкнений контур з пам'яттю (CLM)"}

PLAYLIST = [
    ("A-S2-01|0|OL|qwen3:8b|0", "Сценарій 1а. Планування за один прохід",
     "Модель одразу складає весь план і не бачить результатів дій. "
     "Вона не врахувала, що тумбочка закрита, і план зупиняється на першій помилці."),
    ("A-S2-01|0|CL|qwen3:8b|0", "Сценарій 1б. Те саме завдання, замкнений контур",
     "Агент обирає одну дію за раз і бачить відповідь середовища. "
     "Двічі натрапивши на закриті двері, він відчиняє їх і виконує завдання."),
    ("A-S3-04|0|CL|qwen3:8b|0", "Сценарій 2. Пошук об'єкта",
     "У команді не сказано, де молоко. Агент шукає його в холодильнику, "
     "виправляє помилку з місцем розміщення і приносить молоко у спальню."),
    ("B-S6-01|0|CL|qwen3:8b|0", "Сценарій 3. Нездійсненне завдання",
     "Банана в будинку немає. Агент обстежує місця, де він міг би бути, "
     "і відмовляється від завдання замість того, щоб вигадувати дії."),
]

W, H, DPI = 12.8, 7.2, 150  # 1920x1080


def load_episodes(keys: set[str]) -> dict[str, dict]:
    eps = {}
    for f in LOGS:
        if f.exists():
            for line in f.read_text("utf-8").splitlines():
                r = json.loads(line)
                if r.get("key") in keys and "error" not in r:
                    eps[r["key"]] = r
    missing = keys - eps.keys()
    if missing:
        raise SystemExit(f"not found in logs: {sorted(missing)}")
    return eps


def call_str(step: dict) -> str:
    return f"{step['action']}({', '.join(step['args'])})"


class Renderer:
    def __init__(self, writer: FFMpegWriter, fps: int, speed: float):
        self.fig = plt.figure(figsize=(W, H), dpi=DPI)
        self.writer, self.fps, self.speed = writer, fps, speed

    def emit(self, seconds: float) -> None:
        for _ in range(max(1, round(seconds * self.fps / self.speed))):
            self.writer.grab_frame()

    # ------------------------------------------------------------------ cards
    def card(self, title: str, body: str, seconds: float) -> None:
        f = self.fig
        f.clf()
        f.patch.set_facecolor("#1f2a38")
        f.text(0.5, 0.62, title, ha="center", va="center", fontsize=26, color="white", weight="bold")
        f.text(0.5, 0.42, textwrap.fill(body, 70), ha="center", va="center", fontsize=15, color="#d6dde6",
               linespacing=1.5)
        self.emit(seconds)
        f.patch.set_facecolor("white")

    # ------------------------------------------------------------------ frame
    def frame(self, world: World, rec: dict, robot_xy: tuple[float, float], trail: list,
              step_no: int, n_steps: int, step: dict | None, status: str | None) -> None:
        f = self.fig
        f.clf()
        f.patch.set_facecolor("white")
        agent = AGENT_UA.get(rec["agent"], rec["agent"])
        f.text(0.015, 0.955, f"«{rec['command']}»", fontsize=16, weight="bold", color="#1f2a38", va="center")
        f.text(0.015, 0.905, f"модель {rec['model']}, агент: {agent}", fontsize=11.5, color="#555", va="center")

        ax = f.add_axes([0.0, 0.01, 0.58, 0.87])
        self.draw_map(ax, world, robot_xy, trail)

        tx = f.add_axes([0.59, 0.03, 0.40, 0.84])
        tx.axis("off")
        tx.set_xlim(0, 1)
        tx.set_ylim(0, 1)
        held = world.holding or "нічого"
        # the room under the animated robot (the world state is already at the end of the move)
        room = world.layout.cell_room.get((int(robot_xy[0]), int(robot_xy[1]))) or getattr(self, "room", "")
        self.room = room
        tx.text(0, 0.98, f"Крок {step_no} з {n_steps}", fontsize=14, weight="bold", va="top")
        tx.text(1, 0.98, f"кімната: {ROOM_UA.get(room, room)}   тримає: {held}",
                fontsize=10.5, ha="right", va="top", color="#555")
        y = 0.89
        if step is not None:
            thought = step.get("thought") or rec.get("plan_thought")
            label = "Міркування моделі" if step.get("thought") else "Міркування моделі (для всього плану)"
            if thought:
                tx.text(0, y, label, fontsize=11, color="#777", va="top")
                body = textwrap.fill(thought, 52)
                lines = body.count("\n") + 1
                if lines > 8:
                    body = "\n".join(body.splitlines()[:8]) + " …"
                    lines = 8
                tx.text(0, y - 0.05, body, fontsize=12, va="top", style="italic", color="#222", linespacing=1.35)
                y -= 0.09 + lines * 0.043
            tx.text(0, y, "Дія", fontsize=11, color="#777", va="top")
            act = textwrap.fill(call_str(step), 34, subsequent_indent="  ")
            tx.text(0, y - 0.05, act, fontsize=15, va="top", family="monospace", weight="bold",
                    color="#1f4e8c")
            y -= 0.12 + 0.05 * (act.count("\n") + 1)
            if status is not None:
                ok = step["ok"]
                tx.text(0, y, "Відповідь середовища", fontsize=11, color="#777", va="top")
                msg = textwrap.fill(step["message"], 46)
                lines = msg.count("\n") + 1
                tx.add_patch(FancyBboxPatch((0, y - 0.07 - lines * 0.045), 1, 0.03 + lines * 0.045,
                                            boxstyle="round,pad=0.01", lw=0,
                                            color="#e3f4e3" if ok else "#fbe1e1"))
                tx.text(0.02, y - 0.05, msg, fontsize=12.5, va="top", family="monospace",
                        color="#1d6b2a" if ok else "#a32020", linespacing=1.3)
                y -= 0.12 + lines * 0.045
                if not ok and rec["agent"] != "OL":
                    tx.text(0, y, "→ агент отримує це повідомлення і обирає наступну дію",
                            fontsize=11, color="#a32020", va="top")
        if status == "final":
            self.final_banner(tx, rec)

    def final_banner(self, tx, rec: dict) -> None:
        if rec["success"]:
            text = "Завдання виконано" if rec["goal_type"] == "achieve" else "Правильна відмова від завдання"
            color = "#1d6b2a"
        elif rec["agent"] == "OL" and rec["end_reason"] == "plan_error":
            text, color = "План перервано на помилці", "#a32020"
        else:
            text, color = "Завдання не виконано", "#a32020"
        tx.add_patch(FancyBboxPatch((0, 0.02), 1, 0.1, boxstyle="round,pad=0.01", color=color, lw=0))
        tx.text(0.5, 0.07, text, ha="center", va="center", fontsize=18, color="white", weight="bold")

    def draw_map(self, ax, world: World, robot_xy, trail) -> None:
        L = world.layout
        ax.add_patch(Rectangle((0, 0), L.width, L.height, color="#555555"))
        for i, (room, cells) in enumerate(sorted(L.rooms.items())):
            for (x, y) in cells:
                ax.add_patch(Rectangle((x, y), 1, 1, color=ROOM_COLORS[i % len(ROOM_COLORS)]))
            cx = sum(c[0] for c in cells) / len(cells) + 0.5
            cy = max(c[1] for c in cells) + 0.7
            ax.text(cx, cy, ROOM_UA.get(room, room), ha="center", va="center", fontsize=10, color="#666",
                    style="italic")
        for d in world.doors.values():
            x, y = d.cell
            ax.add_patch(Rectangle((x, y), 1, 1, color="#8fd18f" if d.is_open else "#d9534f"))
        for p in world.places.values():
            x, y = p.cell
            color = "#b08850" if p.kind == "surface" else ("#4a78b5" if p.is_open else "#2c4a73")
            ax.add_patch(Rectangle((x + 0.06, y + 0.06), 0.88, 0.88, color=color))
            objs = [o for o, loc in world.objects.items() if loc == p.name]
            ax.text(x + 0.5, y + 0.28, p.name.replace("_", "_\n"), ha="center", va="center", fontsize=6.3,
                    color="white", weight="bold", linespacing=0.95)
            if objs:
                hidden = p.kind == "container" and not p.is_open
                ax.text(x + 0.5, y + 0.72, "\n".join(objs[:3]), ha="center", va="center", fontsize=5.8,
                        color="#bbbbbb" if hidden else "#fff6b0", linespacing=0.95)
        if len(trail) > 1:
            ax.plot([c[0] for c in trail], [c[1] for c in trail], "-", color="#e67e22", lw=2.2, alpha=0.6)
        rx, ry = robot_xy
        ax.add_patch(Circle((rx, ry), 0.36, color="#27ae60", zorder=5))
        if world.holding:
            ax.text(rx, ry - 0.62, world.holding, ha="center", va="center", fontsize=8, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="#fff6b0", ec="#b08850", lw=0.8))
        ax.set_xlim(0.6, L.width - 0.6)
        ax.set_ylim(L.height - 0.6, 0.6)
        ax.set_aspect("equal")
        ax.axis("off")

    # ------------------------------------------------------------------ episode
    def episode(self, rec: dict, task: dict) -> None:
        world = World.from_init(task["init"])
        center = lambda c: (c[0] + 0.5, c[1] + 0.5)  # noqa: E731
        robot = center(world.robot_cell)
        trail = [robot]
        steps = rec["steps"]
        n = len(steps)
        self.frame(world, rec, robot, trail, 0, n, None, None)
        self.emit(0.8)
        for i, s in enumerate(steps, 1):
            self.frame(world, rec, robot, trail, i, n, s, None)  # thought + action, before execution
            self.emit(1.1 if s.get("thought") else 0.5)
            res = world.execute(s["action"], s["args"])
            assert res.ok == s["ok"], f"replay diverged at step {i} of {rec['key']}: {res.message}"
            for c in s["path"][1:]:  # move cell by cell (state already updated; only the robot moves)
                robot = center(c)
                trail.append(robot)
                self.frame(world, rec, robot, trail, i, n, s, None)
                self.emit(0.08)
            robot = center(world.robot_cell)
            last = i == n
            self.frame(world, rec, robot, trail, i, n, s, "final" if last else "result")
            self.emit(3.0 if last else (1.8 if not s["ok"] else 0.8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", action="append", help="episode key (repeatable); default: built-in playlist")
    ap.add_argument("--out", default=str(ROOT / "results" / "demo" / "demo.mp4"))
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()

    playlist = [(k, None, None) for k in a.key] if a.key else PLAYLIST
    eps = load_episodes({k for k, _, _ in playlist})
    tasks = {}
    for f in ("test_tasks.json", "holdout_tasks.json"):
        for t in json.loads((Path(__file__).parent / "scenarios" / f).read_text("utf-8")):
            tasks.setdefault(t["id"], t)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=a.fps, bitrate=6000, extra_args=["-pix_fmt", "yuv420p"])
    r = Renderer(writer, a.fps, a.speed)
    with writer.saving(r.fig, str(out), DPI):
        if not a.key:
            r.card("LLM-агент для високорівневого планування дій мобільного робота",
                   "Відтворення реальних епізодів експерименту. Кожен крок узято з журналу: "
                   "міркування моделі, обрана дія та відповідь середовища.", 3.5)
        for key, title, body in playlist:
            if title:
                r.card(title, body, 3.5)
            r.episode(eps[key], tasks[eps[key]["task_id"]])
    plt.close(r.fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
