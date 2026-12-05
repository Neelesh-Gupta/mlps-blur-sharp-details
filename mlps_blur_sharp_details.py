# %% Setup: pinned installs, imports, seeds
%pip install -q "torch==2.13.0" "numpy==2.3.3" "matplotlib==3.10.8" "scikit-image==0.26.0"
import math
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from skimage import data, transform
from torch.func import functional_call, jacrev

SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = "cpu"  # everything here is small; CPU keeps the printed numbers identical for every reader
ARTIFACTS = Path("animation_data"); ARTIFACTS.mkdir(exist_ok=True)  # arrays saved here drive the animations
torch.set_printoptions(precision=4, sci_mode=False)
print(f"torch {torch.__version__} | numpy {np.__version__} | device={device}")

# %% Frequency and the FFT in 1D
N_1D = 256
x_1d = (torch.arange(N_1D) / N_1D).unsqueeze(-1)  # 256 evenly spaced points on [0, 1)
FREQS = [1, 5, 10, 20]  # cycles per unit length
signal = sum(torch.sin(2 * math.pi * k * x_1d) for k in FREQS).squeeze(-1)

def amplitude_spectrum(y: torch.Tensor) -> torch.Tensor:
    """Amplitude of each sine in y (index = frequency in cycles per unit)."""
    return torch.fft.rfft(y).abs() * 2 / y.shape[-1]

amps = amplitude_spectrum(signal)
peaks = torch.topk(amps, k=4).indices.sort().values
print("FFT peaks at k =", peaks.tolist(), "| amplitudes:", [f"{amps[k]:.3f}" for k in peaks])
print(f"largest amplitude anywhere else: {amps[[k for k in range(len(amps)) if k not in FREQS]].max():.1e}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.2))
ax1.plot(x_1d.squeeze(), signal, lw=1.2); ax1.set(xlabel="x", ylabel="y", title="sum of four sines")
ax2.stem(range(41), amps[:41]); ax2.set(xlabel="frequency k (cycles per unit)", ylabel="amplitude", title="its FFT")
plt.tight_layout(); plt.show()

# %% Watching spectral bias happen
def make_mlp(in_dim: int, width: int = 128, depth: int = 4, act: type[nn.Module] = nn.ReLU) -> nn.Sequential:
    """Coordinate MLP: `depth` hidden layers of `width` units, then a linear readout."""
    layers: list[nn.Module] = []
    for i in range(depth):
        layers += [nn.Linear(in_dim if i == 0 else width, width), act()]
    return nn.Sequential(*layers, nn.Linear(width, 1))

torch.manual_seed(SEED)
mlp_1d = make_mlp(1)
opt = torch.optim.Adam(mlp_1d.parameters(), lr=1e-3)
steps_1d, residual_log = [], []  # residual amplitude at each planted frequency, every 20 steps
for step in range(1, 2001):
    pred = mlp_1d(x_1d).squeeze(-1)
    loss = ((pred - signal) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 20 == 0:
        steps_1d.append(step)
        residual_log.append(amplitude_spectrum(pred.detach() - signal)[FREQS].numpy())
residual_log = np.array(residual_log)  # (n_logs, 4); starts near 1.0 = "not learned at all"

for j, k in enumerate(FREQS):
    below = np.nonzero(residual_log[:, j] < 0.1)[0]
    when = f"step {steps_1d[below[0]]}" if len(below) else "never (in 2000 steps)"
    print(f"k={k:2d}: residual {residual_log[-1, j]:.3f} at step 2000 | first below 0.1: {when}")

plt.figure(figsize=(6.5, 3.6))
for j, k in enumerate(FREQS):
    plt.plot(steps_1d, residual_log[:, j], label=f"k = {k}")
plt.xlabel("training step"); plt.ylabel("residual amplitude at k"); plt.ylim(0, 1.1)
plt.title("raw ReLU MLP: low frequencies first"); plt.legend(); plt.show()

# %% The empirical NTK spectrum
def fourier_features(v: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """gamma(v) = [cos(2 pi B v), sin(2 pi B v)]: the whole Fourier-feature idea in one line."""
    proj = 2 * math.pi * v @ B.T
    return torch.cat([proj.cos(), proj.sin()], dim=-1)

def empirical_ntk(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """Theta[i, j] = grad_theta f(x_i) . grad_theta f(x_j), at the model's current weights."""
    params = {name: p.detach() for name, p in model.named_parameters()}
    jac = jacrev(lambda p: functional_call(model, p, (inputs,)).squeeze(-1))(params)
    J = torch.cat([j.reshape(inputs.shape[0], -1) for j in jac.values()], dim=1)
    return J @ J.T

N_CIRCLE = 128
theta = 2 * math.pi * torch.arange(N_CIRCLE) / N_CIRCLE
circle = torch.stack([theta.cos(), theta.sin()], dim=-1) / (2 * math.pi)  # circumference 1: sigma reads in cycles
k_axis = np.arange(1, N_CIRCLE // 2 + 1)
cos_modes = torch.stack([torch.cos(k * theta) for k in k_axis]); cos_modes /= cos_modes.norm(dim=1, keepdim=True)

ntk_by_freq = {}
for sigma in [0, 1, 10, 50]:  # sigma = 0 means raw (x, y) input
    B = torch.randn(128, 2, generator=torch.Generator().manual_seed(SEED)) * sigma
    inputs = circle if sigma == 0 else fourier_features(circle, B)
    torch.manual_seed(SEED)
    theta_gram = empirical_ntk(make_mlp(inputs.shape[1]), inputs)
    proj = cos_modes @ theta_gram @ cos_modes.T  # Theta seen in the Fourier basis
    off_diag = (proj - torch.diag(proj.diagonal())).norm() / proj.norm()
    lam = proj.diagonal().numpy(); ntk_by_freq[sigma] = lam / lam[0]  # eigenvalue at frequency k, relative to k = 1
    shown = "  ".join(f"k={k}:{ntk_by_freq[sigma][k - 1]:.0e}" for k in [2, 5, 10, 20, 40, 64])
    print(f"sigma={sigma:>2} | off-diagonal {off_diag:.2f} | lambda_k / lambda_1  {shown}")

np.savez(ARTIFACTS / "ntk_spectrum.npz", k=k_axis, **{f"sigma_{s}": v for s, v in ntk_by_freq.items()})
plt.figure(figsize=(6.5, 3.6))
for sigma, lam in ntk_by_freq.items():
    plt.semilogy(k_axis, lam, label="raw" if sigma == 0 else f"sigma = {sigma}")
plt.xlabel("frequency k (cycles around the circle)"); plt.ylabel("lambda_k / lambda_1")
plt.title("empirical NTK eigenvalue per frequency"); plt.legend(); plt.show()

# %% Fourier features in ~10 lines + the image fit
class FourierFeatures(nn.Module):
    """Fixed random Fourier features: gamma(v) = [cos(2 pi B v), sin(2 pi B v)], B ~ N(0, sigma^2)."""

    def __init__(self, in_dim: int, n_features: int = 128, sigma: float = 10.0, seed: int = SEED) -> None:
        super().__init__()
        B = torch.randn(n_features, in_dim, generator=torch.Generator().manual_seed(seed)) * sigma
        self.register_buffer("B", B)  # sampled once, never trained
        self.out_dim = 2 * n_features

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        return fourier_features(v, self.B)

def coord_model(in_dim: int, sigma: float | None, **mlp_kwargs) -> nn.Module:
    """sigma=None: raw coordinates straight into the MLP. Otherwise: Fourier features, then the same MLP."""
    if sigma is None:
        return make_mlp(in_dim, **mlp_kwargs)
    encoder = FourierFeatures(in_dim, sigma=sigma)
    return nn.Sequential(encoder, make_mlp(encoder.out_dim, **mlp_kwargs))

RES = 128
image = torch.from_numpy(transform.resize(data.camera(), (RES, RES), anti_aliasing=True).astype(np.float32))
grid = torch.stack(torch.meshgrid(torch.arange(RES) / RES, torch.arange(RES) / RES, indexing="xy"), dim=-1)
is_train = torch.zeros(RES, RES, dtype=torch.bool); is_train[::2, ::2] = True  # 64x64 training pixels
x_train, y_train, x_held, y_held = grid[is_train], image[is_train], grid[~is_train], image[~is_train]

def psnr(mse: float) -> float:
    return -10 * math.log10(mse)

MODELS = {"raw": None, "sigma_1": 1.0, "sigma_10": 10.0, "sigma_50": 50.0}
STEPS, SNAP_EVERY = 500, 10
snapshots: dict[str, list[np.ndarray]] = {name: [] for name in MODELS}
print(f"{x_train.shape[0]} training pixels, {x_held.shape[0]} held-out pixels")
for name, sigma in MODELS.items():
    torch.manual_seed(SEED)
    model = coord_model(2, sigma)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(1, STEPS + 1):
        loss = ((model(x_train).squeeze(-1) - y_train) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % SNAP_EVERY == 0:
            with torch.no_grad():
                snapshots[name].append(model(grid).squeeze(-1).numpy())
    with torch.no_grad():
        held_mse = ((model(x_held).squeeze(-1) - y_held) ** 2).mean().item()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{name:>8} | {n_params:6d} params | train PSNR {psnr(loss.item()):5.1f} dB | held-out PSNR {psnr(held_mse):5.1f} dB")

snap_steps = np.arange(SNAP_EVERY, STEPS + 1, SNAP_EVERY)
np.savez_compressed(ARTIFACTS / "fft_race.npz", image=image.numpy(), steps=snap_steps,
                    **{name: np.stack(s).astype(np.float16) for name, s in snapshots.items()})

fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
for ax, (title, img) in zip(axes, [("ground truth", image.numpy())] + [(n, s[-1]) for n, s in snapshots.items()]):
    ax.imshow(np.clip(img, 0, 1), cmap="gray", vmin=0, vmax=1); ax.set_title(title); ax.axis("off")
plt.suptitle(f"after {STEPS} steps (full 128x128 render: training + held-out pixels)"); plt.tight_layout(); plt.show()

# %% Error per frequency band over training
freq = np.fft.fftfreq(RES) * RES  # cycles per image
radius = np.hypot(freq[:, None], freq[None, :])
BANDS = {"0-8": (0, 8), "8-16": (8, 16), "16-32": (16, 32), "32+": (32, np.inf)}  # 32 = Nyquist of the 64x64 training grid
gt_fft = np.fft.fft2(image.numpy())

def band_errors(pred: np.ndarray) -> np.ndarray:
    """Relative error per radial frequency band: |FFT(pred - truth)| / |FFT(truth)| within the band."""
    err_fft = np.fft.fft2(pred.astype(np.float64)) - gt_fft
    return np.array([np.linalg.norm(err_fft[(radius >= lo) & (radius < hi)]) /
                     np.linalg.norm(gt_fft[(radius >= lo) & (radius < hi)]) for lo, hi in BANDS.values()])

band_err = {name: np.stack([band_errors(s) for s in snaps]) for name, snaps in snapshots.items()}  # (n_snaps, 4)
np.savez(ARTIFACTS / "band_error.npz", steps=snap_steps, bands=list(BANDS), **band_err)

print("relative error per band at step", STEPS, "(1.0 = band not learned at all)")
print(f"{'model':>8} | " + " | ".join(f"{b:>6}" for b in BANDS))
for name, err in band_err.items():
    print(f"{name:>8} | " + " | ".join(f"{e:6.2f}" for e in err[-1]))

fig, axes = plt.subplots(1, 4, figsize=(15, 3.2), sharey=True)
for ax, (j, band) in zip(axes, enumerate(BANDS)):
    for name, err in band_err.items():
        ax.plot(snap_steps, err[:, j], label=name)
    ax.set(title=f"band {band} cycles/image", xlabel="step"); ax.set_ylim(0, 1.5)
axes[0].set_ylabel("relative error"); axes[0].legend(); plt.tight_layout(); plt.show()

# %% The aliasing trap in 1D
def target_1d(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(2 * math.pi * x) + 0.5 * torch.sin(2 * math.pi * 6 * x)  # slow trend + 6-cycle wiggle

x_dots = (torch.arange(20) / 20).unsqueeze(-1); y_dots = target_1d(x_dots)  # 20 samples: Nyquist = 10 cycles
x_dense = (torch.arange(400) / 400).unsqueeze(-1); y_dense = target_1d(x_dense)
between = torch.ones(400, dtype=torch.bool); between[::20] = False  # dense points that are NOT training dots
SIGMAS = np.geomspace(0.5, 100, 25)
lags = torch.linspace(-0.25, 0.25, 201)  # v1 - v2, for plotting the induced kernel
fits, kernels, train_mse, held_mse = [], [], [], []
for sigma in SIGMAS:
    torch.manual_seed(SEED)
    model = coord_model(1, float(sigma))  # same seed -> same B directions, only the scale sigma changes
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(100):  # same small budget for every sigma
        loss = ((model(x_dots) - y_dots) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        dense = model(x_dense)
        fits.append(dense.squeeze(-1).numpy()); train_mse.append(loss.item())
        held_mse.append(((dense - y_dense)[between] ** 2).mean().item())
        kernels.append(torch.cos(2 * math.pi * model[0].B @ lags[None, :]).mean(0).numpy())  # k(v1 - v2)

np.savez(ARTIFACTS / "aliasing_trap.npz", sigmas=SIGMAS, x_dense=x_dense.squeeze(-1).numpy(), y_dense=y_dense.squeeze(-1).numpy(),
         x_dots=x_dots.squeeze(-1).numpy(), y_dots=y_dots.squeeze(-1).numpy(), fits=np.stack(fits),
         lags=lags.numpy(), kernels=np.stack(kernels), train_mse=train_mse, held_mse=held_mse)
best = int(np.argmin(held_mse))
for i in sorted(set(range(0, 25, 4)) | {best}):
    tag = "  <- best held-out" if i == best else ""
    print(f"sigma {SIGMAS[i]:6.2f} | train MSE {train_mse[i]:.1e} | between-dots MSE {held_mse[i]:.1e}{tag}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.6))
ax1.loglog(SIGMAS, train_mse, "o-", ms=3, label="train (the 20 dots)"); ax1.loglog(SIGMAS, held_mse, "o-", ms=3, label="between the dots")
ax1.set(xlabel="sigma", ylabel="MSE", title="underfit -> sweet spot -> alias"); ax1.legend()
ax2.plot(x_dense, y_dense, "k", lw=1, alpha=0.4, label="truth")
for i in [0, best, 24]:
    ax2.plot(x_dense, fits[i], lw=1.2, label=f"sigma = {SIGMAS[i]:.1f}")
ax2.plot(x_dots, y_dots, "ko", ms=4); ax2.set(xlabel="x", ylim=(-2.5, 2.5)); ax2.legend(fontsize=8, ncol=2)
plt.tight_layout(); plt.show()

# %% Multi-scale Fourier PINN on 1D Poisson
def u_exact(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(2 * math.pi * x) + 0.1 * torch.sin(50 * math.pi * x)  # 1 slow cycle + 25 fast cycles

def f_rhs(x: torch.Tensor) -> torch.Tensor:
    return -(2 * math.pi) ** 2 * torch.sin(2 * math.pi * x) - 0.1 * (50 * math.pi) ** 2 * torch.sin(50 * math.pi * x)  # = u''

class MultiScaleFF(nn.Module):
    """One Fourier-feature block per sigma, concatenated: each block covers its own frequency band."""

    def __init__(self, sigmas: list[float], n_features: int = 64) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(FourierFeatures(1, n_features, s, seed=SEED + i) for i, s in enumerate(sigmas))
        self.out_dim = sum(b.out_dim for b in self.blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([b(x) for b in self.blocks], dim=-1)

def pinn_model(sigmas: list[float]) -> nn.Module:
    # tanh, not ReLU: a ReLU net is piecewise linear, so its u'' is zero almost everywhere
    if not sigmas:
        return make_mlp(1, width=64, act=nn.Tanh)
    encoder = MultiScaleFF(sigmas)
    return nn.Sequential(encoder, make_mlp(encoder.out_dim, width=64, act=nn.Tanh))

x_col = torch.linspace(0, 1, 256).unsqueeze(-1); f_col = f_rhs(x_col)  # collocation points, ~10 per fast cycle
x_bc = torch.tensor([[0.0], [1.0]])  # u(0) = u(1) = 0

def pinn_loss(model: nn.Module) -> torch.Tensor:
    x = x_col.clone().requires_grad_(True)
    u = model(x)
    du = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    d2u = torch.autograd.grad(du.sum(), x, create_graph=True)[0]
    return ((d2u - f_col) ** 2).mean() / f_col.pow(2).mean() + 10 * (model(x_bc) ** 2).mean()

x_eval = torch.linspace(0, 1, 2001).unsqueeze(-1); u_eval = u_exact(x_eval)
PINNS = {"plain": [], "sigma 1": [1.0], "sigma 10": [10.0], "sigma 20": [20.0], "multi {1, 20}": [1.0, 20.0]}
pinn_curves = {}
for name, sigmas in PINNS.items():
    torch.manual_seed(SEED)
    model = pinn_model(sigmas)
    adam = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(1000):
        loss = pinn_loss(model); adam.zero_grad(); loss.backward(); adam.step()
    lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=500, history_size=50, line_search_fn="strong_wolfe",
                              tolerance_grad=1e-12, tolerance_change=1e-15)  # same Adam -> L-BFGS recipe for every model

    def closure() -> torch.Tensor:
        lbfgs.zero_grad(); l = pinn_loss(model); l.backward(); return l

    lbfgs.step(closure)
    with torch.no_grad():
        u_pred = model(x_eval)
    pinn_curves[name] = u_pred.squeeze(-1).numpy()
    rel_l2 = ((u_pred - u_eval).norm() / u_eval.norm()).item()
    slow = 2 * (u_pred * torch.sin(2 * math.pi * x_eval)).mean().item()   # recovered amplitude of the slow mode
    fast = 2 * (u_pred * torch.sin(50 * math.pi * x_eval)).mean().item()  # recovered amplitude of the fast mode
    print(f"{name:>13} | rel L2 {rel_l2:.1e} | slow amp {slow:5.2f} (true 1.00) | fast amp {fast:5.2f} (true 0.10)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 3.6))
for ax, (lo, hi) in [(ax1, (0, 1)), (ax2, (0.2, 0.3))]:
    keep = (x_eval.squeeze(-1) >= lo) & (x_eval.squeeze(-1) <= hi)
    ax.plot(x_eval[keep], u_eval[keep], "k", lw=2.5, alpha=0.3, label="exact")
    for name, curve in pinn_curves.items():
        ax.plot(x_eval[keep], curve[keep.numpy()], lw=1, label=name)
    ax.set(xlabel="x", ylabel="u(x)", title=f"x in [{lo}, {hi}]")
ax1.legend(fontsize=8, ncol=3); plt.tight_layout(); plt.show()
