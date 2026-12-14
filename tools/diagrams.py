"""Schematic figures 1.1, 2.1, 2.2 and 4.6: one layout, two outputs.

Writes figures/<name>.drawio (editable in diagrams.net) and figures/<name>.png
(rendered with matplotlib from the same coordinates).
Usage: .venv\\Scripts\\python tools\\diagrams.py
Coordinates are draw.io units; the figures are about 900 units wide and are
inserted 16 cm wide, so font size 19 prints at about 9.5 pt.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
FONT = "Times New Roman"
FS, FS_EDGE = 19, 16
LW = 1.5


class Fig:
    def __init__(self, name: str, w: int, h: int):
        self.name, self.w, self.h = name, w, h
        self.boxes, self.edges, self.labels, self.frames = [], [], [], []

    def box(self, x, y, w, h, text, bold=False, rounded=False, fs=FS):
        self.boxes.append(dict(x=x, y=y, w=w, h=h, text=text, bold=bold, rounded=rounded, fs=fs))

    def edge(self, *pts, dashed=False, arrow=True, both=False):
        self.edges.append(dict(pts=pts, dashed=dashed, arrow=arrow, both=both))

    def label(self, x, y, text, ha="center", va="center", fs=FS_EDGE):
        self.labels.append(dict(x=x, y=y, text=text, ha=ha, va=va, fs=fs))

    def frame(self, x, y, w, h, text):
        self.frames.append(dict(x=x, y=y, w=w, h=h, text=text))

    # ---- draw.io -------------------------------------------------------------------
    def drawio(self):
        mxfile = ET.Element("mxfile", host="app.diagrams.net")
        diag = ET.SubElement(mxfile, "diagram", name=self.name, id=self.name)
        model = ET.SubElement(diag, "mxGraphModel", grid="1", gridSize="5", page="0",
                              pageWidth=str(self.w), pageHeight=str(self.h))
        root = ET.SubElement(model, "root")
        ET.SubElement(root, "mxCell", id="0")
        ET.SubElement(root, "mxCell", id="1", parent="0")
        n = 0

        def cell(value, style, x, y, w, h):
            nonlocal n
            n += 1
            c = ET.SubElement(root, "mxCell", id=f"c{n}", value=value, style=style, vertex="1", parent="1")
            ET.SubElement(c, "mxGeometry", x=str(x), y=str(y), width=str(w), height=str(h), **{"as": "geometry"})

        font = f"fontFamily={FONT};fontColor=#000000;"
        for f in self.frames:
            cell("", f"rounded=0;whiteSpace=wrap;html=0;fillColor=none;strokeColor=#000000;strokeWidth={LW};dashed=1;",
                 f["x"], f["y"], f["w"], f["h"])
            cell(f["text"], f"text;html=0;align=left;verticalAlign=top;{font}fontSize={FS_EDGE};fontStyle=2;fillColor=#FFFFFF;",
                 f["x"] + 6, f["y"] + 4, f["w"] - 12, 24)
        for b in self.boxes:
            style = (f"rounded={1 if b['rounded'] else 0};whiteSpace=wrap;html=0;fillColor=#FFFFFF;"
                     f"strokeColor=#000000;strokeWidth={2.5 if b['bold'] else LW};{font}fontSize={b['fs']};"
                     f"fontStyle={1 if b['bold'] else 0};")
            cell(b["text"], style, b["x"], b["y"], b["w"], b["h"])
        for e in self.edges:
            n += 1
            end = "block" if e["arrow"] else "none"
            start = "block" if e["both"] else "none"
            style = (f"endArrow={end};endFill=1;startArrow={start};startFill=1;html=0;rounded=0;"
                     f"strokeColor=#000000;strokeWidth={LW};dashed={1 if e['dashed'] else 0};")
            c = ET.SubElement(root, "mxCell", id=f"c{n}", style=style, edge="1", parent="1")
            g = ET.SubElement(c, "mxGeometry", relative="1", **{"as": "geometry"})
            (sx, sy), (tx, ty) = e["pts"][0], e["pts"][-1]
            ET.SubElement(g, "mxPoint", x=str(sx), y=str(sy), **{"as": "sourcePoint"})
            ET.SubElement(g, "mxPoint", x=str(tx), y=str(ty), **{"as": "targetPoint"})
            if len(e["pts"]) > 2:
                arr = ET.SubElement(g, "Array", **{"as": "points"})
                for x, y in e["pts"][1:-1]:
                    ET.SubElement(arr, "mxPoint", x=str(x), y=str(y))
        for lb in self.labels:
            lines = lb["text"].split("\n")
            w = max(len(s) for s in lines) * lb["fs"] * 0.55 + 10
            h = len(lines) * lb["fs"] * 1.2 + 4
            x = lb["x"] - (w / 2 if lb["ha"] == "center" else (w if lb["ha"] == "right" else 0))
            y = lb["y"] - (h / 2 if lb["va"] == "center" else (h if lb["va"] == "bottom" else 0))
            cell(lb["text"], f"text;html=0;align={lb['ha']};verticalAlign=middle;{font}fontSize={lb['fs']};labelBackgroundColor=#FFFFFF;",
                 round(x), round(y), round(w), round(h))
        ET.indent(mxfile)
        ET.ElementTree(mxfile).write(OUT / f"{self.name}.drawio", encoding="utf-8", xml_declaration=True)

    # ---- PNG -----------------------------------------------------------------------
    def png(self):
        fig = plt.figure(figsize=(self.w / 72, self.h / 72), dpi=200)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, self.w)
        ax.set_ylim(self.h, 0)
        ax.axis("off")
        kw = dict(family=FONT, color="black")
        for f in self.frames:
            ax.add_patch(patches.Rectangle((f["x"], f["y"]), f["w"], f["h"], fill=False, lw=LW, ls="--"))
            ax.text(f["x"] + 8, f["y"] + 6, f["text"], ha="left", va="top", fontsize=FS_EDGE, style="italic", zorder=4, bbox=dict(fc="white", ec="none", pad=1), **kw)
        for e in self.edges:
            pts = e["pts"]
            ls = "--" if e["dashed"] else "-"
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color="black", lw=LW, ls=ls, solid_capstyle="butt", zorder=1)
            style = dict(arrowstyle="-|>", color="black", lw=LW, mutation_scale=16, shrinkA=0, shrinkB=0)
            if e["arrow"]:
                ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=style, zorder=2)
            if e["both"]:
                ax.annotate("", xy=pts[0], xytext=pts[1], arrowprops=style, zorder=2)
        for b in self.boxes:
            if b["rounded"]:
                p = patches.FancyBboxPatch((b["x"], b["y"]), b["w"], b["h"], boxstyle="round,pad=0,rounding_size=10",
                                           fc="white", ec="black", lw=LW, zorder=3)
            else:
                p = patches.Rectangle((b["x"], b["y"]), b["w"], b["h"], fc="white", ec="black",
                                      lw=2.5 if b["bold"] else LW, zorder=3)
            ax.add_patch(p)
            ax.text(b["x"] + b["w"] / 2, b["y"] + b["h"] / 2, b["text"], ha="center", va="center", fontsize=b["fs"],
                    weight="bold" if b["bold"] else "normal", linespacing=1.15, zorder=4, **kw)
        for lb in self.labels:
            ax.text(lb["x"], lb["y"], lb["text"], ha=lb["ha"], va=lb["va"], fontsize=lb["fs"], linespacing=1.1,
                    zorder=4, bbox=dict(fc="white", ec="none", pad=0.5), **kw)
        fig.savefig(OUT / f"{self.name}.png", dpi=200, facecolor="white")
        plt.close(fig)


def fig_1_1():
    f = Fig("fig_1_1_robot_architecture", 900, 370)
    f.box(380, 15, 160, 55, "Команда\nкористувача", rounded=True)
    f.box(15, 120, 155, 105, "SENSORS\nСенсори\n(камера, лідар)")
    f.box(195, 120, 155, 105, "PERCEPTION\nСприйняття\n(змодельовано:\nсимвольний стан)", fs=18)
    f.box(375, 110, 170, 125, "DECISION /\nPLANNING\nLLM-агент\n(предмет роботи)", bold=True)
    f.box(570, 120, 155, 105, "CONTROL\nКерування\n(навички, A*)")
    f.box(750, 120, 135, 105, "ACTION\nВиконання")
    f.box(15, 305, 870, 50, "Середовище: будинок з кімнатами, дверима, меблями та об'єктами")
    for x0, x1 in ((170, 195), (350, 375), (545, 570), (725, 750)):
        f.edge((x0, 172), (x1, 172))
    f.edge((460, 70), (460, 110))
    f.edge((647, 225), (647, 268), (480, 268), (480, 235))
    f.label(563, 285, "результат дії", va="center")
    f.edge((817, 225), (817, 305))
    f.edge((92, 305), (92, 225))
    return f


def fig_2_1():
    f = Fig("fig_2_1_system_architecture", 900, 415)
    f.box(15, 20, 190, 70, "Сценарії завдань\n(JSON)")
    f.box(255, 20, 230, 70, "Модуль експериментів\n(run.py)")
    f.box(690, 20, 195, 70, "Мовна модель\n(Ollama / Gemini)")
    f.box(15, 170, 230, 95, "Середовище\n(симулятор, перевірка\nпередумов і мети)")
    f.box(380, 170, 170, 95, "LLM-агент\n(OL / CL / CLM)", bold=True)
    f.box(690, 170, 195, 95, "Клієнт LLM\n(LLMClient)")
    f.box(255, 330, 230, 70, "Журнали епізодів\n(JSONL)")
    f.box(560, 330, 325, 70, "Аналіз результатів\n(метрики, статистика, графіки)")
    f.edge((205, 55), (255, 55))
    f.edge((330, 90), (330, 130), (130, 130), (130, 170))
    f.edge((430, 90), (430, 170))
    f.edge((245, 200), (380, 200))
    f.label(312, 195, "спостереження,\nрезультат дії", va="bottom")
    f.edge((380, 238), (245, 238))
    f.label(312, 244, "дія", va="top")
    f.edge((550, 200), (690, 200))
    f.label(620, 195, "запит", va="bottom")
    f.edge((690, 238), (550, 238))
    f.label(620, 244, "відповідь JSON", va="top")
    f.edge((787, 170), (787, 90), both=True)
    f.edge((130, 265), (130, 365), (255, 365))
    f.edge((440, 265), (440, 330))
    f.edge((485, 365), (560, 365))
    return f


def fig_2_2():
    f = Fig("fig_2_2_interaction_loop", 900, 625)
    for x, t, b in ((40, "Середовище", False), (340, "LLM-агент", True), (640, "Мовна модель", False)):
        f.box(x, 15, 220, 55, t, bold=b)
        f.edge((x + 110, 70), (x + 110, 620), dashed=True, arrow=False)
    f.edge((150, 110), (450, 110))
    f.label(300, 105, "початкове спостереження", va="bottom")
    f.frame(20, 135, 860, 405, "цикл: доки агент не викличе done() або refuse() і виконано менше 30 дій")
    f.edge((450, 210), (750, 210))
    f.label(600, 205, "запит: інструкція, команда,\nспостереження, історія", va="bottom")
    f.edge((750, 275), (450, 275))
    f.label(600, 270, "JSON: міркування + дія", va="bottom")
    f.box(365, 292, 170, 52, "перевірка\nформату", rounded=True, fs=18)
    f.edge((450, 385), (150, 385))
    f.label(300, 380, "дія, напр. open(fridge)", va="bottom")
    f.box(45, 400, 210, 60, "перевірка передумов,\nвиконання дії", rounded=True, fs=18)
    f.edge((150, 510), (450, 510))
    f.label(300, 505, "результат (OK або причина\nпомилки) + нове спостереження", va="bottom")
    f.box(30, 555, 240, 55, "перевірка цільових умов:\nуспіх або невдача", rounded=True, fs=18)
    return f


def fig_4_6():
    f = Fig("fig_4_6_ros2_integration", 900, 725)
    f.box(340, 15, 200, 55, "Команда\nкористувача", rounded=True)
    f.box(15, 100, 240, 80, "Сприйняття\n(камера, детектор\nоб'єктів)")
    f.box(15, 215, 240, 80, "Граф сцени\n(об'єкти, місця,\nстани дверей)")
    f.box(340, 110, 200, 90, "LLM-агент\n(вузол ROS 2)", bold=True)
    f.box(640, 110, 245, 90, "Семантична карта\n(кімнати, двері, меблі\nз координатами)")
    f.box(325, 250, 230, 90, "Шар контролю\n(аргументи, цикли,\nліміти)")
    f.box(325, 390, 230, 80, "Виконавець навичок\n(сервери дій ROS 2)")
    f.box(180, 515, 230, 85, "MoveIt 2\npick, place,\nopen, close")
    f.box(470, 515, 230, 85, "Nav2\ngo_to")
    f.box(325, 650, 230, 60, "Мобільна база\nта маніпулятор")
    f.edge((440, 70), (440, 110))
    f.edge((135, 180), (135, 215))
    f.edge((255, 255), (300, 255), (300, 155), (340, 155))
    f.edge((640, 135), (540, 135))
    f.edge((762, 200), (762, 557), (700, 557))
    f.edge((440, 200), (440, 250))
    f.label(448, 225, "дія", ha="left")
    f.edge((440, 340), (440, 390))
    f.label(448, 365, "перевірена дія", ha="left")
    f.edge((390, 470), (390, 492), (295, 492), (295, 515))
    f.edge((490, 470), (490, 492), (585, 492), (585, 515))
    f.edge((295, 600), (295, 625), (400, 625), (400, 650))
    f.edge((585, 600), (585, 625), (480, 625), (480, 650))
    f.edge((555, 430), (600, 430), (600, 175), (540, 175))
    f.label(608, 300, "результат дії\n(код завершення\n→ текст)", ha="left")
    return f


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for make in (fig_1_1, fig_2_1, fig_2_2, fig_4_6):
        f = make()
        f.drawio()
        f.png()
        print("written", f.name)
