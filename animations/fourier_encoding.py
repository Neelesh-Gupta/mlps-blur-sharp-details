"""What a Fourier-feature encoding does to one coordinate: six cosine features cos(2 pi b_j x)
for sigma = 1 and sigma = 10 (same standard-normal draws, scaled by sigma), read off at a moving x.

Illustration of the encoding itself (no training). Self-contained: numpy only.
Render: manim -qm animations/fourier_encoding.py FourierEncoding
"""
import numpy as np
from manim import *

Z = np.random.default_rng(9).standard_normal(6)
Z = Z[np.argsort(np.abs(Z))]  # slowest feature on top
XS = np.linspace(0, 1, 600)
ROW_Y = [1.75, 0.85, -0.05, -0.95, -1.85, -2.75]
AMP = 0.3


class FourierEncoding(Scene):
    def construct(self):
        self.camera.background_color = "#0f1117"
        xt = ValueTracker(0.1)

        title = MathTex(r"\gamma(x) = \big[\cos(2\pi b_j x),\ \sin(2\pi b_j x)\big]_{j=1}^{m}", font_size=36).to_edge(UP, buff=0.25)
        sub = Text("shown: the cosine half of six features, read off at the yellow position x", font_size=18, color=GREY_A)
        sub.next_to(title, DOWN, buff=0.12)
        self.add(title, sub)

        columns = []
        for sigma, x0, bar_cx, note in [(1, -5.8, -1.4, "nearby x, nearly the same code"),
                                        (10, 1.2, 5.6, "nearby x, very different codes")]:
            b = sigma * Z
            x1 = x0 + 3.6
            head = Text(f"σ = {sigma}", font_size=28, color=TEAL if sigma == 10 else BLUE).move_to([(x0 + bar_cx + 0.6) / 2, 2.45, 0])
            self.add(head)
            self.add(Text("feature value", font_size=16, color=GREY_A).move_to([bar_cx, 2.2, 0]))
            for k, (bj, y) in enumerate(zip(b, ROW_Y)):
                pts = [[x0 + 3.6 * x, y + AMP * np.cos(2 * np.pi * bj * x), 0] for x in XS]
                curve = VMobject(stroke_color=GREY_B, stroke_width=2).set_points_as_corners(pts)
                lab = Text(f"b = {bj:.1f}", font_size=16, color=GREY_A).next_to([x0, y, 0], LEFT, buff=0.12)
                axis = Line([bar_cx, y - 0.35, 0], [bar_cx, y + 0.35, 0], color=GREY_C, stroke_width=1.5)
                self.add(curve, lab, axis)
            self.add(Text(note, font_size=18, color=GREY_A).move_to([(x0 + bar_cx + 0.6) / 2, -3.55, 0]))
            columns.append((b, x0, bar_cx))

        def make_dynamic():
            x = xt.get_value()
            g = VGroup()
            for b, x0, bar_cx in columns:
                px = x0 + 3.6 * x
                g.add(DashedLine([px, ROW_Y[0] + 0.45, 0], [px, ROW_Y[-1] - 0.45, 0], color=YELLOW, stroke_width=2, dash_length=0.06))
                for bj, y in zip(b, ROW_Y):
                    v = float(np.cos(2 * np.pi * bj * x))
                    g.add(Dot([px, y + AMP * v, 0], radius=0.055, color=YELLOW))
                    w = 0.6 * abs(v)
                    if w > 0.01:
                        g.add(Rectangle(width=w, height=0.32, stroke_width=0, fill_opacity=0.9,
                                        fill_color=TEAL if v >= 0 else ORANGE).move_to([bar_cx + np.sign(v) * w / 2, y, 0]))
            g.add(MathTex(f"x = {x:.2f}", font_size=30, color=YELLOW).move_to([0.1, 2.45, 0]))
            return g

        self.add(always_redraw(make_dynamic))
        self.wait(0.5)
        self.play(xt.animate.set_value(0.9), run_time=3.5, rate_func=smooth)
        self.wait(0.5)
        self.play(xt.animate.set_value(0.1), run_time=3.5, rate_func=smooth)
        self.wait(0.5)
