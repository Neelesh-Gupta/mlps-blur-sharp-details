"""NTK eigenvalue per frequency: the raw cliff lifts into a plateau as sigma grows.

Data: animation_data/ntk_spectrum.npz (written by mlps_blur_sharp_details.py, cell 4).
Render: manim -qm animations/ntk_spectrum.py NtkSpectrum
"""
from pathlib import Path

import numpy as np
from manim import *

DATA = np.load(Path(__file__).resolve().parents[1] / "animation_data" / "ntk_spectrum.npz")
LOG_SPECTRA = np.log10(np.clip(np.stack([DATA[f"sigma_{s}"] for s in (0, 1, 10, 50)]), 1e-4, None))  # (4, 64)
K = DATA["k"]
LABELS = ["raw  (σ = 0)", "σ = 1", "σ = 10", "σ = 50"]
HIGHLIGHT = {1: YELLOW, 5: GREEN, 20: ORANGE, 60: RED}
C = np.log(100.0)  # time scale: the k = 1 curve reaches 0.01 at t = 1


def log_spectrum(s: float) -> np.ndarray:
    """Interpolate log10(lambda_k / lambda_1) between the four saved sigmas."""
    i = int(np.clip(np.floor(s), 0, 2))
    w = float(np.clip(s - i, 0, 1))
    return (1 - w) * LOG_SPECTRA[i] + w * LOG_SPECTRA[i + 1]


class NtkSpectrum(Scene):
    def construct(self):
        self.camera.background_color = "#0f1117"
        s = ValueTracker(0.0)

        bars_ax = Axes(x_range=[0, 65, 8], y_range=[0, 4.4, 1], x_length=7.6, y_length=4.6,
                       axis_config={"include_tip": False, "color": GREY_B}, y_axis_config={"include_ticks": True})
        bars_ax.to_edge(LEFT, buff=0.9).shift(DOWN * 0.45)
        for e in range(-4, 1):
            lab = MathTex(rf"10^{{{e}}}", font_size=24).next_to(bars_ax.c2p(0, e + 4), LEFT, buff=0.12)
            self.add(lab)
        for k in (1, 16, 32, 48, 64):
            self.add(MathTex(str(k), font_size=24).next_to(bars_ax.c2p(k, 0), DOWN, buff=0.12))
        x_lab = Text("frequency k", font_size=22).next_to(bars_ax.c2p(32, 0), DOWN, buff=0.5)
        y_lab = MathTex(r"\lambda_k / \lambda_1", font_size=30).next_to(bars_ax, UP, buff=0.15).align_to(bars_ax, LEFT)

        def make_bars():
            vals = log_spectrum(s.get_value())
            w = bars_ax.c2p(1, 0)[0] - bars_ax.c2p(0, 0)[0]
            group = VGroup()
            for k, v in zip(K, vals):
                bottom, top = bars_ax.c2p(k, 0), bars_ax.c2p(k, v + 4)
                color = HIGHLIGHT.get(int(k), BLUE_D)
                rect = Rectangle(width=w * 0.8, height=max(top[1] - bottom[1], 0.01), stroke_width=0,
                                 fill_color=color, fill_opacity=0.95 if int(k) in HIGHLIGHT else 0.7)
                rect.move_to([bottom[0], (bottom[1] + top[1]) / 2, 0])
                group.add(rect)
            return group

        bars = always_redraw(make_bars)

        curve_ax = Axes(x_range=[0, 1, 0.5], y_range=[0, 1, 0.5], x_length=3.6, y_length=3.2,
                        axis_config={"include_tip": False, "color": GREY_B, "include_numbers": True,
                                     "font_size": 22})
        curve_ax.to_edge(RIGHT, buff=0.6).shift(DOWN * 0.25)
        curve_title = MathTex(r"e^{-\eta \lambda_k t}", font_size=40).next_to(curve_ax, UP, buff=0.35)
        t_lab = Text("training time t", font_size=20).next_to(curve_ax, DOWN, buff=0.45)
        err_lab = Text("remaining error", font_size=20).rotate(PI / 2).next_to(curve_ax, LEFT, buff=0.45)

        def make_curves():
            vals = 10 ** log_spectrum(s.get_value())
            group = VGroup()
            for k, color in HIGHLIGHT.items():
                lam = float(vals[k - 1])
                group.add(curve_ax.plot(lambda t, lam=lam: np.exp(-C * lam * t), x_range=[0, 1, 0.02],
                                        color=color, stroke_width=4))
            return group

        curves = always_redraw(make_curves)
        legend = VGroup(*[
            VGroup(Line(ORIGIN, RIGHT * 0.35, color=c, stroke_width=5), MathTex(f"k={k}", font_size=24)).arrange(RIGHT, buff=0.1)
            for k, c in HIGHLIGHT.items()
        ]).arrange(RIGHT, buff=0.3).next_to(t_lab, DOWN, buff=0.25)

        def make_label():
            i = int(np.clip(round(s.get_value()), 0, 3))
            return Text(LABELS[i], font_size=34, color=WHITE).to_corner(UL, buff=0.45)

        label = always_redraw(make_label)
        title = Text("empirical NTK eigenvalue per frequency", font_size=26, color=GREY_A).to_edge(UP, buff=0.4).shift(RIGHT * 1.2)

        self.add(bars_ax, x_lab, y_lab, bars, curve_ax, curve_title, t_lab, err_lab, curves, legend, label, title)
        self.wait(0.5)
        self.play(s.animate.set_value(3), run_time=6, rate_func=smooth)
        self.wait(1.0)
        self.play(s.animate.set_value(0), run_time=3, rate_func=smooth)
        self.wait(0.5)
