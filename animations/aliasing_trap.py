"""The aliasing trap: a 1D fit to 20 dots as sigma slides from 0.5 to 100, with the induced kernel inset.

Data: animation_data/aliasing_trap.npz (written by mlps_blur_sharp_details.py, cell 7).
Render: manim -qm animations/aliasing_trap.py AliasingTrap
"""
from pathlib import Path

import numpy as np
from manim import *

D = np.load(Path(__file__).resolve().parents[1] / "animation_data" / "aliasing_trap.npz")
SIGMAS, FITS, KERNELS = D["sigmas"], D["fits"], D["kernels"]
X, Y_TRUE, LAGS = D["x_dense"], D["y_dense"], D["lags"]
LOG_HELD = np.log10(D["held_mse"])
N = len(SIGMAS)


def interp(arr: np.ndarray, i: float) -> np.ndarray:
    j = int(np.clip(np.floor(i), 0, N - 2))
    w = float(np.clip(i - j, 0, 1))
    return (1 - w) * arr[j] + w * arr[j + 1]


class AliasingTrap(Scene):
    def construct(self):
        self.camera.background_color = "#0f1117"
        idx = ValueTracker(0.0)

        ax = Axes(x_range=[0, 1, 0.25], y_range=[-2.5, 2.5, 1], x_length=7.4, y_length=5.4,
                  axis_config={"include_tip": False, "color": GREY_B, "font_size": 22},
                  y_axis_config={"include_numbers": True})
        ax.to_edge(LEFT, buff=0.6).shift(DOWN * 0.55)
        truth = ax.plot_line_graph(X, Y_TRUE, add_vertex_dots=False, line_color=GREY_C, stroke_width=3)
        dots = VGroup(*[Dot(ax.c2p(x, y), radius=0.06, color=WHITE) for x, y in zip(D["x_dots"], D["y_dots"])])

        def held(i: float) -> float:
            return float(10 ** interp(LOG_HELD, i))

        def make_fit():
            i = idx.get_value()
            y = np.clip(interp(FITS, i), -2.45, 2.45)
            color = RED if held(i) > 0.1 else TEAL
            return ax.plot_line_graph(X, y, add_vertex_dots=False, line_color=color, stroke_width=4)

        fit = always_redraw(make_fit)

        def make_sigma_label():
            s = float(10 ** interp(np.log10(SIGMAS), idx.get_value()))
            return MathTex(rf"\sigma = {s:.2f}", font_size=44).to_corner(UL, buff=0.4)

        sigma_label = always_redraw(make_sigma_label)

        k_ax = Axes(x_range=[-0.25, 0.25, 0.25], y_range=[-0.3, 1.05, 0.5], x_length=3.9, y_length=2.3,
                    axis_config={"include_tip": False, "color": GREY_B, "font_size": 20},
                    x_axis_config={"include_numbers": True})
        k_ax.to_corner(UR, buff=0.5).shift(DOWN * 1.05)
        formula = MathTex(r"k_\gamma(v_1 - v_2) = \frac{1}{m}\sum_{j=1}^{m}\cos\big(2\pi\, b_j^\top (v_1 - v_2)\big)",
                          font_size=26).next_to(k_ax, UP, buff=0.25)
        lag_lab = MathTex(r"v_1 - v_2", font_size=24).next_to(k_ax, DOWN, buff=0.4)
        ticks = VGroup(*[DashedLine(k_ax.c2p(t, -0.3), k_ax.c2p(t, 1.05), color=YELLOW, stroke_width=2, dash_length=0.06)
                         for t in (-0.05, 0.05)])
        tick_lab = Text("dot spacing", font_size=18, color=YELLOW).next_to(ticks, UP, buff=0.05).shift(RIGHT * 0.9 + DOWN * 0.05)

        def make_kernel():
            return k_ax.plot_line_graph(LAGS, interp(KERNELS, idx.get_value()), add_vertex_dots=False,
                                        line_color=TEAL_A, stroke_width=3)

        kernel = always_redraw(make_kernel)

        def make_mse():
            v = held(idx.get_value())
            c = RED if v > 0.1 else TEAL_A
            return VGroup(Text("between-dots MSE", font_size=22, color=c), Text(f"{v:.1e}", font_size=30, color=c)
                          ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).next_to(lag_lab, DOWN, buff=0.45).align_to(k_ax, LEFT)

        mse = always_redraw(make_mse)
        legend = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.4, color=GREY_C, stroke_width=4), Text("truth", font_size=20)).arrange(RIGHT, buff=0.12),
            VGroup(Line(ORIGIN, RIGHT * 0.4, color=TEAL, stroke_width=4), Text("fit (100 Adam steps)", font_size=20)).arrange(RIGHT, buff=0.12),
            VGroup(Dot(radius=0.06, color=WHITE), Text("20 training dots", font_size=20)).arrange(RIGHT, buff=0.12),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).next_to(mse, DOWN, buff=0.35).align_to(k_ax, LEFT)

        self.add(ax, truth, fit, dots, sigma_label, k_ax, formula, lag_lab, ticks, tick_lab, kernel, mse, legend)
        self.wait(0.5)
        self.play(idx.animate.set_value(8), run_time=3, rate_func=smooth)   # sigma 0.5 -> 2.92 (best)
        self.wait(1.0)
        self.play(idx.animate.set_value(N - 1), run_time=4, rate_func=smooth)  # -> sigma 100
        self.wait(1.0)
        self.play(idx.animate.set_value(0), run_time=3, rate_func=smooth)
        self.wait(0.5)
