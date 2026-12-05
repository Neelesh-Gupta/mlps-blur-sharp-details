"""Image + 2D FFT race: raw MLP vs Fourier features (sigma = 10) over 500 training steps.

Data: animation_data/fft_race.npz (written by mlps_blur_sharp_details.py, cell 5), one render per 10 steps.
Render: manim -qm animations/fft_race.py FftRace
"""
from pathlib import Path

import numpy as np
from manim import *
from matplotlib import colormaps

DATA = np.load(Path(__file__).resolve().parents[1] / "animation_data" / "fft_race.npz")
STEPS = DATA["steps"]
N_FRAMES = len(STEPS)
RES = DATA["image"].shape[0]
MAGMA = colormaps["magma"]


HANN = np.outer(np.hanning(128), np.hanning(128))  # window removes the FFT edge cross


def log_spectrum(img: np.ndarray) -> np.ndarray:
    return np.log10(np.abs(np.fft.fftshift(np.fft.fft2(img.astype(np.float64) * HANN))) + 1e-3)


GT_SPEC = log_spectrum(DATA["image"])
LO, HI = float(GT_SPEC.min()), float(GT_SPEC.max())


def to_gray_rgb(img: np.ndarray) -> np.ndarray:
    g = (np.clip(img.astype(np.float64), 0, 1) * 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def to_spec_rgb(img: np.ndarray) -> np.ndarray:
    z = np.clip((log_spectrum(img) - LO) / (HI - LO), 0, 1)
    return (MAGMA(z)[..., :3] * 255).astype(np.uint8)


FRAMES = {name: ([to_gray_rgb(f) for f in DATA[name]], [to_spec_rgb(f) for f in DATA[name]]) for name in ("raw", "sigma_10")}
SIDE = 3.2


def pixel_image(rgb: np.ndarray) -> ImageMobject:
    im = ImageMobject(rgb)
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    im.height = SIDE
    return im


class FftRace(Scene):
    def construct(self):
        self.camera.background_color = "#0f1117"
        idx = ValueTracker(0)
        cols = {"raw": LEFT * 1.9, "sigma_10": RIGHT * 1.9}
        top_y, bottom_y = 1.7, -1.75

        headers = VGroup(
            Text("raw MLP", font_size=28).move_to(cols["raw"] + UP * (top_y + SIDE / 2 + 0.28)),
            Text("Fourier features, σ = 10", font_size=28).move_to(cols["sigma_10"] + UP * (top_y + SIDE / 2 + 0.28)),
        )
        row_labels = VGroup(
            Text("image", font_size=22, color=GREY_B).rotate(PI / 2).move_to(LEFT * (1.9 + SIDE / 2 + 0.35) + UP * top_y),
            Text("2D FFT (log |F|)", font_size=22, color=GREY_B).rotate(PI / 2).move_to(LEFT * (1.9 + SIDE / 2 + 0.35) + UP * bottom_y),
        )

        def frame_i() -> int:
            return int(np.clip(round(idx.get_value()), 0, N_FRAMES - 1))

        def rgba(rgb: np.ndarray) -> np.ndarray:
            return np.dstack([rgb, np.full(rgb.shape[:2], 255, dtype=np.uint8)])

        panels = Group()
        for name, shift in cols.items():
            imgs, specs = FRAMES[name]
            for frames, y in ((imgs, top_y), (specs, bottom_y)):
                im = pixel_image(frames[0]).move_to(shift + UP * y)
                im.add_updater(lambda m, frames=frames: setattr(m, "pixel_array", rgba(frames[frame_i()])))
                panels.add(im)

        rings = VGroup()
        for shift in cols.values():
            for r in (8, 16, 32):
                c = DashedVMobject(Circle(radius=r / RES * SIDE, color=GREY_A, stroke_width=1.5), num_dashes=24)
                rings.add(c.move_to(shift + UP * bottom_y))
        nyq = VGroup(
            Text("dashed rings:", font_size=20, color=GREY_A),
            Text("8, 16, 32 cycles/image", font_size=20, color=GREY_A),
            Text("32 = Nyquist of the", font_size=20, color=GREY_A),
            Text("64x64 training grid", font_size=20, color=GREY_A),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        nyq.move_to(UP * bottom_y).align_to(RIGHT * (1.9 + SIDE / 2 + 0.3), LEFT)

        def make_counter():
            return VGroup(Text("step", font_size=28, color=GREY_A),
                          Text(f"{STEPS[frame_i()]}", font_size=44)).arrange(DOWN, buff=0.15).move_to(LEFT * 5.9)

        counter = always_redraw(make_counter)

        self.add(panels, rings, nyq, headers, row_labels, counter)
        self.wait(0.5)
        self.play(idx.animate.set_value(N_FRAMES - 1), run_time=8, rate_func=linear)
        self.wait(1.5)
