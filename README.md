# Score-space deception with disruption limits

This repository reproduces the score-space simulations for the manuscript. It compares the original deceptive tracking design with a pointwise disruption cap and a quadratic running disruption penalty. The benchmark uses the parameters of John and Vamvoudakis, Section V-B, Example 2(a), with the follower's counteracting input set to zero.

## Reproduce the results

Use Python 3.11 or later with the dependencies listed in `requirements.txt`.

```sh
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python comparison.py
```

The command regenerates the figures, tables, trajectories, and numerical checks under `results/`. The input parameters are defined in `score_space.py`. No external data or LaTeX installation is required. The benchmark was verified with Python 3.12, NumPy 2.3.5, SciPy 1.17.0, and Matplotlib 3.10.8.

## Numerical methods

- `score_space.py` implements discounted linear–quadratic tracking and the hard-cap state–costate boundary-value problem. It also runs the horizon sensitivity, independent rollout, and inactive-cap checks.
- `comparison.py` tunes the running penalty to match peak disruption at five hard caps, evaluates discounted tracking cost, and propagates the score deviation from the no-deception trajectory.

The evaluation grid covers `[0, 100]` with a time step of 0.01. The time-domain panels display `[0, 12]`. Instantaneous disruption is the weighted norm of the deceptive forcing `Bv`. Score deviation is the Euclidean distance from the no-deception trajectory obtained by propagating the signed input. The reported comparison cost contains the tracking term only.

The inactive-cap check compares the constrained solution at a cap of 2 with the analytical design on the common grid through `8*pi`. The maximum input difference in the reproduced run is approximately 1.67e-8.

## Results

| File | Contents |
|---|---|
| `benchmark_comparison.pdf` | Tracking cost versus peak disruption and instantaneous disruption at the matched peak of 1.0 |
| `benchmark_score_deviation.pdf` | Score deviation from the no-deception trajectory |
| `benchmark_matched_peaks.csv` | Running weights and tracking costs at five matched peaks |
| `benchmark_metrics.json` | Tracking, effort, peak disruption, and peak score deviation for the three plotted designs |
| `bound_sweep.csv`, `benchmark_running_sweep.csv` | Numerical data for the two sweep curves |
| `original_P1.csv`, `constrained_bound_0.5.csv`, `constrained_bound_1.csv`, `benchmark_matched_running.csv` | Trajectories supporting the comparisons and verification |
| `verification.json` | Solver residuals, horizon comparisons, tolerance refinement, and inactive-cap agreement |

## Reference

V. M. John and K. G. Vamvoudakis, “Deception in Learning of Leader-Follower Games,” *IEEE Transactions on Automatic Control*, 71(9), 5981–5996, 2026. [DOI](https://doi.org/10.1109/TAC.2026.3678503)
