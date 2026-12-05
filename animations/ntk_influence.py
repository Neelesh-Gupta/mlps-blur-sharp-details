"""How far one gradient step reaches: measured NTK rows Theta(x, x') / Theta(x', x') for the raw MLP
and the sigma = 10 Fourier-feature MLP, as the training point x' slides across [0, 1].

Data: animation_data/ntk_influence.npz (written by animations/compute_ntk_influence_curves.py, same MLP and seed as the post).
Render: manim -qm animations/ntk_influence.py NtkInfluence
"""
from pathlib import Path

import numpy as np
from manim import *

D = np.load(Path(__file__).resolve().parents[1] / "animation_data" / "ntk_influence.npz")
X = D["x"]
ROWS = {"raw": D["raw"], "sigma_10": D["sigma_10"]}
N = len(X)


class NtkInfluence(Scene):
    def construct(self):
        self.camera.background_color = "#0f1117"
        xp = ValueTracker(0.15)

        title = MathTex(r"\Theta(x, x') = \nabla_\theta f(x)^\top \nabla_\theta f(x')", font_size=40).to_edge(UP, buff=0.3)
        subtitle = Text("how much one gradient step at x′ moves the prediction at x", font_size=22, color=GREY_A).next_to(title, DOWN, buff=0.15)

        def make_axes(shift):
            ax = Axes(x_range=[0, 1, 0.25], y_range=[0.5, 1.1, 0.1], x_length=5.0, y_length=3.4,
                      axis_config={"include_tip": False, "color": GREY_B, "font_size": 20},
                      x_axis_config={"include_numbers": True, "numbers_to_include": [0, 0.5, 1]},
                      y_axis_config={"include_numbers": True, "numbers_to_include": [0.6, 0.8, 1.0],
                                     "decimal_number_config": {"num_decimal_places": 1}})
            return ax.move_to(shift)

        panels = {"raw": (make_axes(LEFT * 3.25 + DOWN * 0.55), BLUE, "raw MLP"),
                  "sigma_10": (make_axes(RIGHT * 3.55 + DOWN * 0.55), TEAL, "Fourier features, σ = 10")}
        notes = {"raw": "a step moves every point almost equally",
                 "sigma_10": "a shared shift plus a narrow local spike"}

        statics = VGroup(title, subtitle)
        for name, (ax, color, label) in panels.items():
            statics.add(ax, Text(label, font_size=26, color=color).next_to(ax, UP, buff=0.55))
            statics.add(Text(notes[name], font_size=20, color=GREY_A).next_to(ax, DOWN, buff=0.45))
            statics.add(MathTex("x", font_size=26).next_to(ax.x_axis.get_end(), RIGHT, buff=0.12))
        y_lab = MathTex(r"\Theta(x, x') / \Theta(x', x')", font_size=30).rotate(PI / 2)
        y_lab.next_to(panels["raw"][0], LEFT, buff=0.45)
        statics.add(y_lab)

        def column() -> int:
            return int(np.clip(round(xp.get_value() * (N - 1)), 0, N - 1))

        def make_dynamic():
            j = column()
            group = VGroup()
            for name, (ax, color, _) in panels.items():
                y = np.clip(ROWS[name][:, j], 0.5, 1.1)
                group.add(ax.plot_line_graph(X, y, add_vertex_dots=False, line_color=color, stroke_width=3.5))
                top = ax.c2p(X[j], 1.1)
                bottom = ax.c2p(X[j], 0.5)
                group.add(DashedLine(bottom, top, color=YELLOW, stroke_width=2, dash_length=0.07))
                group.add(Dot(ax.c2p(X[j], float(np.clip(ROWS[name][j, j], 0.5, 1.1))), radius=0.07, color=YELLOW))
                group.add(MathTex("x'", font_size=28, color=YELLOW).next_to(top, UP, buff=0.06))
            return group

        dynamic = always_redraw(make_dynamic)
        self.add(statics, dynamic)
        self.wait(0.5)
        self.play(xp.animate.set_value(0.85), run_time=3.5, rate_func=smooth)
        self.wait(0.5)
        self.play(xp.animate.set_value(0.15), run_time=3.5, rate_func=smooth)
        self.wait(0.5)
