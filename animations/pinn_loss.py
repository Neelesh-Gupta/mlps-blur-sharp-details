"""What a PINN's loss sees, as an illustration (not a training run).

Candidate u_s(x) = sin(2 pi x) + s * 0.1 sin(50 pi x) + (1 - s) * 0.3 moves from a smooth guess that misses the
fast wiggle and the boundary values (s = 0) to the exact solution of u'' = f, u(0) = u(1) = 0 (s = 1).
The readouts are the two terms of the cell 8 loss, evaluated exactly on the same 256 collocation points.
Render: manim -qm animations/pinn_loss.py PinnLoss
"""
import numpy as np
from manim import *

XS = np.linspace(0, 1, 1200)
X_COL = np.linspace(0, 1, 256)
FAST = 0.1 * (50 * np.pi) ** 2  # amplitude of the fast part of f


def f_rhs(x):
    return -(2 * np.pi) ** 2 * np.sin(2 * np.pi * x) - FAST * np.sin(50 * np.pi * x)


def u_exact(x):
    return np.sin(2 * np.pi * x) + 0.1 * np.sin(50 * np.pi * x)


def u_cand(x, s):
    return np.sin(2 * np.pi * x) + s * 0.1 * np.sin(50 * np.pi * x) + (1 - s) * 0.3


def residual(x, s):  # u_s'' - f
    return (1 - s) * FAST * np.sin(50 * np.pi * x)


MEAN_F2 = float(np.mean(f_rhs(X_COL) ** 2))


class PinnLoss(Scene):
    def construct(self):
        self.camera.background_color = "#0f1117"
        s = ValueTracker(0.0)

        title = MathTex(r"\mathcal{L}(\theta) = \text{equation term} + \text{boundary term}", font_size=36).to_edge(UP, buff=0.25)
        note = Text("illustration: a candidate solution moving toward the exact one", font_size=18, color=GREY_A).next_to(title, DOWN, buff=0.12)
        self.add(title, note)

        top = Axes(x_range=[0, 1, 0.25], y_range=[-1.6, 1.6, 0.8], x_length=8.2, y_length=2.6,
                   axis_config={"include_tip": False, "color": GREY_B, "font_size": 18},
                   y_axis_config={"include_numbers": True, "numbers_to_include": [-0.8, 0, 0.8],
                                  "decimal_number_config": {"num_decimal_places": 1}}).move_to(LEFT * 2.2 + UP * 0.95)
        bot = Axes(x_range=[0, 1, 0.25], y_range=[-2800, 2800, 1400], x_length=8.2, y_length=2.0,
                   axis_config={"include_tip": False, "color": GREY_B, "font_size": 18},
                   x_axis_config={"include_numbers": True, "numbers_to_include": [0, 0.5, 1]},
                   y_axis_config={"include_numbers": True, "numbers_to_include": [-1400, 0, 1400],
                                  "decimal_number_config": {"num_decimal_places": 0}}).move_to(LEFT * 2.2 + DOWN * 2.15)
        exact = top.plot_line_graph(XS, u_exact(XS), add_vertex_dots=False, line_color=GREY_C, stroke_width=2)
        ticks = VGroup(*[Line(bot.c2p(x, 0) + DOWN * 0.06, bot.c2p(x, 0) + UP * 0.06, color=GREY_B, stroke_width=1) for x in X_COL[::4]])
        top_lab = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.35, color=TEAL, stroke_width=4), MathTex(r"u_\theta(x)", font_size=26)).arrange(RIGHT, buff=0.12),
            VGroup(Line(ORIGIN, RIGHT * 0.35, color=GREY_C, stroke_width=4), Text("exact solution", font_size=18)).arrange(RIGHT, buff=0.12),
            VGroup(Dot(radius=0.07, color=YELLOW), Text("boundary values, target 0", font_size=18)).arrange(RIGHT, buff=0.12),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to(RIGHT * 4.6 + UP * 1.45)
        bot_lab = MathTex(r"\text{residual } u_\theta''(x) - f(x)", font_size=26, color=ORANGE).next_to(bot, UP, buff=0.15).align_to(bot, LEFT).shift(RIGHT * 1.1)
        self.add(top, bot, exact, ticks, top_lab, bot_lab)

        def make_dynamic():
            v = s.get_value()
            g = VGroup()
            g.add(top.plot_line_graph(XS, u_cand(XS, v), add_vertex_dots=False, line_color=TEAL, stroke_width=3))
            r = residual(XS, v)
            pts = [bot.c2p(x, y) for x, y in zip(XS, r)]
            area = Polygon(bot.c2p(0, 0), *pts, bot.c2p(1, 0), stroke_width=0, fill_color=ORANGE, fill_opacity=0.35)
            g.add(area, bot.plot_line_graph(XS, r, add_vertex_dots=False, line_color=ORANGE, stroke_width=1.5))
            for xb in (0.0, 1.0):
                g.add(Dot(top.c2p(xb, float(u_cand(xb, v))), radius=0.08, color=YELLOW))
            eq = float(np.mean(residual(X_COL, v) ** 2)) / MEAN_F2
            bc = 10 * float((u_cand(0.0, v) ** 2 + u_cand(1.0, v) ** 2) / 2)
            readout = VGroup(
                Text(f"equation term   {eq:.2f}", font_size=22, color=ORANGE),
                Text(f"boundary term   {bc:.2f}", font_size=22, color=YELLOW),
                Text(f"total loss        {eq + bc:.2f}", font_size=24),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to(RIGHT * 4.75 + DOWN * 1.55)
            g.add(readout)
            return g

        self.add(always_redraw(make_dynamic))
        self.wait(0.5)
        self.play(s.animate.set_value(1.0), run_time=3.5, rate_func=smooth)
        self.wait(1.0)
        self.play(s.animate.set_value(0.0), run_time=3.5, rate_func=smooth)
        self.wait(0.5)
