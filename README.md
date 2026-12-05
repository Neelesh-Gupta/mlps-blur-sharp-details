# Why standard MLPs blur out sharp details

A small neural network that maps a position, such as a pixel location, to a value, such as a brightness, learns smooth shapes quickly and sharp edges very slowly. This repository holds the experiments behind that claim. They measure the effect, explain it with the neural tangent kernel, fix it with random Fourier features, show how that fix fails when pushed too far, and apply the same ideas to a physics-informed neural network. Everything runs on a laptop CPU in about five minutes.

## What the code does

1. Fits a plain MLP to a sum of four sine waves and measures how fast it learns each one.
2. Measures the network's neural tangent kernel, frequency by frequency, with and without Fourier features.
3. Fits a photograph with four networks that differ only in how the pixel position is encoded, and measures the error in each band of detail.
4. Sweeps the Fourier-feature scale σ on a one-dimensional curve to find where blur turns into false detail.
5. Solves a one-dimensional Poisson equation with five physics-informed networks, including a multi-scale one.

## Blog post

[Why Standard MLPs Blur Out Sharp Details: How Fourier Features Trade Blur for False Detail](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/mlps-blur-sharp-details/)

## Words used here

| Term | Meaning |
|---|---|
| Coordinate MLP | A fully connected network whose input is a position and whose output is the value of a signal there. |
| Frequency k | How many times a wave repeats over the interval [0, 1). A sharp edge needs high frequencies. |
| FFT | Fast Fourier transform: splits a signal into the sine waves it is made of. |
| Spectral bias | The tendency of gradient descent to learn low frequencies much faster than high ones. |
| NTK, Θ(x, x′) | Neural tangent kernel: the dot product of the network's weight gradients at two inputs. It says how much a training step at x′ moves the output at x. |
| Eigenvalue λ_k | The NTK's strength along frequency k. Error at frequency k shrinks at a speed set by λ_k. |
| Fourier features γ(v) | A fixed layer that replaces a position v with [cos 2πBv, sin 2πBv], where B holds random frequencies drawn from a Gaussian with spread σ. |
| σ | The spread of those random frequencies. Small σ gives blur; large σ gives false detail between samples (aliasing). |
| PSNR | Peak signal-to-noise ratio in decibels; higher means closer to the true image. |
| PINN | Physics-informed neural network: trained so its output satisfies a differential equation, instead of being shown the solution. |
| Collocation points | The points where a PINN's equation is checked during training. |
| Multi-scale | A signal with important structure at very different sizes, such as a slow wave with a fast ripple on top. |
| Adam, L-BFGS | Two optimisers. L-BFGS uses curvature information and is used here after Adam to train the PINNs. |

## How it works

![The two pipelines: an image fit where (x, y) goes through Fourier features into an MLP that predicts brightness, and a multi-scale PINN that encodes x at two scales and checks u'' against the equation](results/ff-pipeline.png)

*A diagram, not data. Top: each pixel position (x, y) is turned into 256 sine and cosine values before entering a four-layer ReLU MLP that predicts the pixel's brightness; the dashed path is the baseline that feeds the raw position straight in. Bottom: the PINN encodes x at two scales (σ = 1 and σ = 20), joins them, passes them through a four-layer tanh MLP to get u(x), and differentiates u twice so the loss can compare u'' with the equation's right-hand side.*

![Left: a matrix stretching a circle into an ellipse along its eigenvectors. Right: a signal split into sine waves with a bar chart of their sizes](results/eigen-primer.png)

*A sketch, not data. Left: the matrix [[3, 1], [1, 3]] stretches the (1, 1) direction by 4 and the (1, −1) direction by 2 (blue and orange arrows); any other direction, like the grey arrow, is both stretched and turned. Right: a wiggly signal is a sum of sine waves at k = 1, 5 and 20, and the bars show how much of each it contains, which is what an FFT measures. The NTK links the two ideas: its eigenvectors are close to sine waves.*

## What each part of the code does

The main code is `mlps_blur_sharp_details.py` (cells marked with `# %%`), and `mlps_blur_sharp_details.ipynb` is the same code, already run. The printed output of every cell is in `results/mlps_blur_sharp_details_outputs.txt`.

### Part 1: setup

Pins the package versions, fixes every random seed to 0 and runs on the CPU, so the numbers below can be reproduced.

### Part 2: frequency and the FFT

Adds four sine waves with k = 1, 5, 10 and 20, all of height 1, and checks that the FFT finds exactly those four.

![Four sine waves added together, and their FFT with four equal spikes](results/four_sines_and_their_fft.png)

*Measured. Left: the test signal over x from 0 to 1. Right: its FFT, with frequency on the horizontal axis and size on the vertical axis; there are four spikes of height 1, one per sine wave, and nothing else.*

**Result:** peaks at k = 1, 5, 10 and 20, each with amplitude 1.000; the largest amplitude anywhere else is 6.9e-07, which is rounding noise.

### Part 3: watching spectral bias happen

Trains a plain four-layer ReLU MLP (width 128) on that signal with Adam (learning rate 1e-3) for 2,000 steps, and records every 20 steps how much of each sine wave is still missing.

![Remaining amplitude of each sine wave over 2,000 training steps](results/raw_mlp_residual_per_frequency_over_training.png)

*Measured. Each line is one sine wave; the vertical axis is how much of it is still missing (1 means not learned, 0 means learned) and the horizontal axis is the training step. The k = 1 line is already close to 0.1 at the first record, k = 5 falls over the first few hundred steps, and k = 10 and k = 20 are still high after 2,000 steps.*

**Result:**

| Frequency | Still missing at step 2,000 | First below 0.1 |
|---|---|---|
| k = 1 | 0.025 | step 40 |
| k = 5 | 0.122 | step 540 |
| k = 10 | 0.305 | not within 2,000 steps |
| k = 20 | 0.728 | not within 2,000 steps |

### Background: what the NTK measures

These three visuals explain the kernel that the next part measures.

![Inputs on a line mapped to gradient vectors; close inputs point the same way, a far input is at a right angle](results/gradient-features.png)

*A sketch, not data. Each input becomes one long vector: how the output would change if each weight were nudged. Vectors that point the same way are linked, so training one input also moves the other; vectors at right angles are independent. The sketch shows the two extremes. In the networks here, the raw network keeps almost every pair strongly linked, while the Fourier-feature network keeps a weaker link shared by all inputs plus a strong link between close neighbours.*

![Measured NTK influence curves for the raw MLP and the sigma = 10 Fourier-feature MLP as the training point slides from 0.15 to 0.85](results/ntk-influence.gif)

*Measured with `animations/compute_ntk_influence_curves.py`, on the same MLP and seed as the main code, at initialisation. Each curve shows how much one training step at the yellow point x′ moves the output at every other x (1 means as much as at x′). The raw network's curve (blue) stays almost flat, so each step mostly moves the whole function together. The Fourier-feature curve (teal) sits near 0.8, a shift shared by the whole output, plus a narrow spike that follows x′.*

![NTK strength per frequency rising from a steep cliff to a flat line as sigma grows, with decay curves for four frequencies](results/ntk-spectrum.gif)

*The bars are measured (Part 4); the curves are computed from them. The bars show the NTK's strength at each frequency relative to k = 1, on a log scale, as σ goes from 0 (raw) to 1, 10 and 50; between those four values the animation blends the bars. The curves on the right apply the decay formula e^(−ηλt) to four frequencies with an arbitrary time unit, so they compare speeds; they are not a measured training error.*

### Part 4: the NTK spectrum

Places 128 points on a circle, computes the network's NTK at initialisation with `torch.func.jacrev`, and measures its strength along the cosine wave at each frequency, relative to k = 1. It repeats this for raw coordinates and for Fourier features with σ = 1, 10 and 50. The "off-diagonal" number shows how far the cosines are from being exact eigenvectors (0 would be exact).

![NTK strength per frequency on a log scale for raw coordinates and three values of sigma](results/ntk_eigenvalue_per_frequency_by_sigma.png)

*Measured. Horizontal axis: frequency k around the circle; vertical axis: strength relative to k = 1, on a log scale; higher means that frequency is learned faster. The raw network (blue) drops steeply, Fourier features lift the curve, and at σ = 50 (red) it is flat.*

**Result** (strength relative to k = 1):

| Encoding | Off-diagonal | k = 5 | k = 20 | k = 40 | k = 64 |
|---|---|---|---|---|---|
| raw | 0.22 | 1e-02 | 2e-03 | 4e-04 | 4e-04 |
| σ = 1 | 0.16 | 7e-02 | 4e-03 | 1e-03 | 1e-03 |
| σ = 10 | 0.31 | 9e-01 | 3e-01 | 8e-02 | 6e-02 |
| σ = 50 | 0.43 | 1e+00 | 1e+00 | 1e+00 | 1e+00 |

### Part 5: Fourier features and the photograph

Wraps the encoding as a ten-line `FourierFeatures` module and fits scikit-image's camera photograph, resized to 128×128. Each model trains on every other pixel in each direction (4,096 pixels) for 500 Adam steps and is tested on the other 12,288 pixels. The four models differ only in their encoding.

![A Fourier-feature encoding of one coordinate: six cosine features for sigma = 1 and sigma = 10 read at a moving position](results/fourier-encoding.gif)

*An illustration of the encoding, with no training. Each wavy line is one feature, a cosine of the position x at one random frequency b, and the bars on the right are the values the network receives at the yellow position. With σ = 1 the bars barely change as x moves, so nearby positions look almost the same; with σ = 10 they change quickly, so even close positions get clearly different codes. Only six cosine features are shown; the image model uses 128 frequencies, each with a sine and a cosine.*

![The original photograph and the four reconstructions after 500 steps](results/camera_image_fits_raw_vs_fourier_sigmas.png)

*Measured. The original photograph (left) and each model's full 128×128 render after 500 steps. The raw network is blurred, σ = 1 has soft edges, σ = 10 is sharper but adds a fine grain and stripes (for example on the tripod legs) that are partly false detail, and σ = 50 breaks down into noise.*

**Result:**

| Encoding | Parameters | Training PSNR | Held-out PSNR |
|---|---|---|---|
| raw | 50,049 | 20.4 dB | 20.4 dB |
| σ = 1 | 82,561 | 28.3 dB | 26.1 dB |
| σ = 10 | 82,561 | 66.6 dB | 25.4 dB |
| σ = 50 | 82,561 | 62.4 dB | 9.3 dB |

![Training replay of the raw and sigma = 10 models as images and as 2D spectra](results/fft-race.gif)

*Measured: a replay of the saved renders from Part 5, every 10 steps. Top row: the reconstructions; bottom row: the strength of each frequency (log scale, coarse detail at the centre), with dashed rings at 8, 16 and 32 cycles across the image. The raw spectrum stays near the centre. The σ = 10 spectrum starts as noise and takes on the overall shape of the photograph's spectrum; a similar shape does not mean the detail is correct, which Part 6 measures.*

### Part 6: error per band of detail

Takes the FFT of each saved render's error, groups frequencies into rings of 0-8, 8-16, 16-32 and 32+ cycles per image, and divides by the true image's content in each ring (1.0 means that band is not learned at all). 32 cycles is the finest detail the 64×64 training grid can pin down.

![Error per frequency band over training for the four models](results/image_error_per_frequency_band.png)

*Measured. One panel per band, coarse on the left and finest on the right; each line is one model's relative error over training. σ = 1 and σ = 10 bring the middle bands down quickly, the raw model barely improves beyond the coarsest band, and σ = 50 makes the fine bands worse (its curve leaves the chart in the last panel).*

**Result** (relative error at step 500):

| Encoding | 0-8 | 8-16 | 16-32 | 32+ |
|---|---|---|---|---|
| raw | 0.10 | 0.78 | 0.90 | 0.91 |
| σ = 1 | 0.02 | 0.22 | 0.55 | 0.83 |
| σ = 10 | 0.01 | 0.17 | 0.50 | 0.92 |
| σ = 50 | 0.38 | 0.83 | 1.25 | 4.73 |

### Part 7: the aliasing trap

Fits a slow sine plus a 6-cycle wiggle from 20 evenly spaced samples, with 25 values of σ between 0.5 and 100 and the same 100 Adam steps each, and measures the error at the 380 points between the samples.

![Error on and between the 20 samples as sigma grows, and three of the fits](results/aliasing_sweep_error_vs_sigma_1d.png)

*Measured. Left: error on the 20 samples (blue) and between them (orange) against σ, both axes logarithmic; the training error drops and stays near zero while the error between samples traces a rough U with its lowest point near σ ≈ 3. Right: the true curve (grey), the samples (dots) and three fits: σ = 0.5 is too smooth, σ ≈ 2.9 follows the curve, and σ = 100 hits every sample but is wrong in between.*

![A 1D fit to 20 dots as sigma slides from 0.5 to 100, with the kernel shown in an inset](results/aliasing-trap.gif)

*Measured: built from the saved Part 7 fits and kernels. The white dots are the only data the network sees and the grey curve is the truth. As σ grows the fit first smooths over the wiggle, then matches near σ ≈ 3, then spikes through every dot with noise in between; it turns red once the error between dots passes 0.1. The inset shows the kernel narrowing; once it is thinner than the dot spacing (yellow dashed lines), each dot is fitted on its own.*

**Result:**

| σ | Error on samples | Error between samples |
|---|---|---|
| 0.50 | 8.1e-02 | 8.8e-02 |
| 1.21 | 1.6e-04 | 2.2e-02 |
| 2.92 | 2.5e-06 | 4.1e-03 (lowest) |
| 7.07 | 4.0e-06 | 2.1e-02 |
| 17.10 | 7.3e-06 | 2.5e-01 |
| 41.35 | 5.1e-06 | 6.1e-01 |
| 100.00 | 4.2e-06 | 6.9e-01 |

At σ = 2.92 the kernel width 1/(2πσ) is 0.054, close to the 0.05 spacing of the samples. Neighbouring values of σ score almost as well, so this is a starting point for a sweep, not an exact rule.

### Part 8: multi-scale PINNs

Solves u'' = f on (0, 1) with u(0) = u(1) = 0, where the true solution is u(x) = sin(2πx) + 0.1 sin(50πx): one slow cycle plus 25 fast ones. Five width-64 tanh PINNs differ only in their encoding (none, σ = 1, σ = 10, σ = 20, and both σ = 1 and σ = 20). Each gets 1,000 Adam steps and then up to 500 L-BFGS steps. The loss is the mean squared equation residual at 256 points divided by the mean of f², plus 10 times the mean squared boundary value.

![How a PINN is scored: a candidate solution moving to the exact one while the equation and boundary terms fall to zero](results/pinn-loss.gif)

*An illustration of the loss, not a training run. The teal curve is a candidate solution and the grey curve the exact one; the candidate starts without the fast ripple and at 0.3 instead of 0 at both ends (yellow dots). The orange area is the residual, how far the candidate's u'' is from f. The equation term starts at 1.00 and the boundary term at 0.90; both fall to 0 as the candidate becomes the exact solution.*

![The solution split into slow and fast parts, and which frequencies a sigma = 1 block and a sigma = 20 block offer](results/multi-scale-encoding.png)

*A sketch; the curve shapes are the true spreads, but their heights are not to scale. Top: the solution is a slow wave plus a fast ripple one tenth as tall. Middle: a σ = 1 block draws nearly all its frequencies below about 2 cycles; a σ = 20 block spreads them thinly out to about 40. The green lines mark the frequencies the solution needs, 1 and 25. Using both blocks covers both.*

![Exact solution and the five trained PINNs, with a close-up](results/multiscale_pinn_poisson_solutions.png)

*Measured. Left: the exact solution (thick grey) and the five PINNs over the whole interval; right: a close-up of x between 0.2 and 0.3. σ = 10 lies on the exact solution, the multi-scale model has the right shape but bulges upward between the two ends, σ = 20 keeps only the fast ripple around zero, the plain network stays at zero, and σ = 1 has the wrong shape.*

**Result:**

| Encoding | Relative L2 error | Slow amplitude (true 1.00) | Fast amplitude (true 0.10) |
|---|---|---|---|
| none | 1.0e+00 | 0.00 | 0.00 |
| σ = 1 | 1.1e+00 | 0.23 | 0.07 |
| σ = 10 | 4.8e-03 | 1.00 | 0.10 |
| σ = 20 | 9.6e-01 | 0.04 | 0.10 |
| σ = 1 and 20 | 2.1e-01 | 0.96 | 0.10 |

A well-chosen single σ is far more accurate; the multi-scale encoding recovers both parts without tuning σ. The σ = 20 block inside the multi-scale model is a separate random draw from the single σ = 20 model, so that comparison is indicative rather than exact.

## Limits

- Every result is one run with one seed, on a CPU, with small networks and short training. Other seeds will move the numbers somewhat.
- The NTK theory is exact only for infinitely wide networks; these networks have width 128 or 64, and Part 3 uses Adam on an interval rather than gradient flow on a circle, so the theory explains the results qualitatively.
- The Part 4 values are the kernel's strength along each cosine wave; they equal true eigenvalues only when the off-diagonal number is 0, which it is not.
- Part 5 uses one grayscale photograph at 128×128; the PSNR gap between σ = 1 and σ = 10 is small (0.7 dB).
- The PINN results do not match the original paper (Wang, Wang & Perdikaris, 2021): this code uses L-BFGS, a simpler multi-scale design that joins the blocks at the input, and under a minute of training per model.
- Spectral bias is one cause of PINN failure among several.

## Files

| Path | What it holds |
|---|---|
| `mlps_blur_sharp_details.py` | All eight parts as notebook cells (`# %%`). |
| `mlps_blur_sharp_details.ipynb` | The same code, already run, with its outputs. |
| `results/mlps_blur_sharp_details_outputs.txt` | The printed output of every part. |
| `results/*.png`, `results/*.gif` | The plots, diagrams and animations shown above. |
| `animations/*.py` | Manim scenes for the animations; they read `animation_data/`, which the main code writes. |
| `animations/compute_ntk_influence_curves.py` | Computes the NTK influence curves that `animations/ntk_influence.py` draws. |
| `animations/diagram_sources/` | Editable sources of the diagrams (Excalidraw and Mermaid). |
| `requirements.txt` | Pinned package versions. |

## Run it

Tested with Python 3.11.9 on CPU; all eight parts take about five minutes (307 s on the machine used).

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute mlps_blur_sharp_details.ipynb --output run.ipynb
```

The `.py` file is the same code in notebook-cell form (its first cell has a `%pip` line), so run it cell by cell in VS Code or Jupyter rather than with plain `python`. Running it writes the arrays the animations need into `animation_data/`. To redraw an animation (needs Manim and LaTeX):

```bash
python animations/compute_ntk_influence_curves.py
manim -qm animations/ntk_influence.py NtkInfluence
```
