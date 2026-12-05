"""Empirical NTK rows Theta(x, x') / Theta(x', x') on [0, 1) for the post's MLP at initialisation.

Same make_mlp / Fourier-feature definitions and seed as cells 3-5 of mlps_blur_sharp_details.py, so the curves
belong to the networks the post trains. Writes animation_data/ntk_influence.npz for the ntk-influence scene.
Run: python animations/compute_ntk_influence_curves.py   (about 10 s on CPU)
"""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, jacrev

SEED = 0
OUT = Path(__file__).resolve().parents[1] / "animation_data" / "ntk_influence.npz"
OUT.parent.mkdir(exist_ok=True)


def make_mlp(in_dim: int, width: int = 128, depth: int = 4) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(depth):
        layers += [nn.Linear(in_dim if i == 0 else width, width), nn.ReLU()]
    return nn.Sequential(*layers, nn.Linear(width, 1))


def fourier_features(v: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    proj = 2 * math.pi * v @ B.T
    return torch.cat([proj.cos(), proj.sin()], dim=-1)


def empirical_ntk(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    params = {name: p.detach() for name, p in model.named_parameters()}
    jac = jacrev(lambda p: functional_call(model, p, (inputs,)).squeeze(-1))(params)
    J = torch.cat([j.reshape(inputs.shape[0], -1) for j in jac.values()], dim=1)
    return J @ J.T


x = torch.linspace(0, 1, 401).unsqueeze(-1)
rows = {}
for name, sigma in [("raw", None), ("sigma_10", 10.0)]:
    torch.manual_seed(SEED)
    if sigma is None:
        inputs, model = x, make_mlp(1)
    else:
        B = torch.randn(128, 1, generator=torch.Generator().manual_seed(SEED)) * sigma
        inputs = fourier_features(x, B)
        model = make_mlp(inputs.shape[1])
    gram = empirical_ntk(model, inputs).double()
    rows[name] = (gram / gram.diagonal()[None, :]).numpy()  # column j: Theta(x, x_j) / Theta(x_j, x_j)
    j = 200
    r = rows[name][:, j]
    print(f"{name:>8} | influence of a step at x'=0.5 on x=0.0: {r[0]:.2f}, x=0.45: {r[j-20]:.2f}, x=0.55: {r[j+20]:.2f}, x=1.0: {r[-1]:.2f}")

np.savez(OUT, x=x.squeeze(-1).numpy(), **rows)
print("saved", OUT)
