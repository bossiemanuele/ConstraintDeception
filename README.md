# Disruption-Limited Deception in Leader–Follower Games

**How closely can a deceptive leader track a target while limiting the disruption it injects into the score dynamics?**

This project extends the score-space tracking benchmark of John and Vamvoudakis with two ways to limit the leader’s deceptive input. It compares a **hard cap** and a **quadratic running penalty** at equal peak disruption, then measures how far each design moves the leader’s score from its no-deception trajectory.

> **At the same peak disruption of 1.00, the hard cap achieved 8.5% lower discounted tracking cost, while the running penalty produced 22.5% less peak score deviation.** In this benchmark, matching peaks still leaves a trade-off between tracking the deceptive target and staying close to the nominal score trajectory.

## Results

### Tracking at matched disruption peaks

The hard cap achieved **4.6–9.6% lower discounted tracking cost** across the five tested peaks. The running penalty was tuned separately at each peak. The reported cost measures target tracking alone.

```mermaid
xychart-beta
    title "Discounted tracking cost at matched peaks"
    x-axis "Sampled peak disruption" [0.25, 0.50, 0.75, 1.00, 1.25]
    y-axis "Discounted tracking cost" 3.0 --> 5.6
    line [5.487, 4.806, 4.232, 3.772, 3.434]
    line [5.233, 4.419, 3.826, 3.450, 3.266]
```

*Upper line – running penalty. Lower line – hard cap.* [Full trade-off and disruption time series](results/benchmark_comparison.pdf) · [Matched-peak data](results/benchmark_matched_peaks.csv)

### Deviation from the no-deception trajectory

Score deviation measures the Euclidean distance from the nominal score trajectory. It reflects how the dynamics respond to the signed deceptive input over time.

```mermaid
xychart-beta
    title "Peak score deviation"
    x-axis ["Original design", "Hard cap", "Running penalty"]
    y-axis "Peak score deviation" 0 --> 1.4
    bar [1.297, 1.112, 0.862]
```

| Design | Sampled peak disruption | Discounted tracking cost | Peak score deviation |
| --- | ---: | ---: | ---: |
| Original design | 1.516 | **3.222** | 1.297 |
| Hard cap | 1.000 | **3.450** | 1.112 |
| Running penalty | 1.000 | 3.772 | **0.862** |

[Score-deviation time series](results/benchmark_score_deviation.pdf) · [Full benchmark metrics](results/benchmark_metrics.json)

## Benchmark design

Disruption is the weighted norm $\|Bv(t)\|_S$ of the forcing induced by the deceptive input $v(t)$. The experiments use Section V-B, Example 2(a) of the reference paper with the follower’s counteracting input set to zero.

| Design | How it treats disruption |
| --- | --- |
| Original design | Uses discounted linear–quadratic tracking with the original input-effort cost. |
| Hard cap | Enforces $\|Bv(t)\|_S \leq \varepsilon$ pointwise. A state–costate boundary-value problem gives the finite-horizon numerical solution. |
| Running penalty | Adds a quadratic cost on instantaneous disruption. Its weight is tuned to match the hard cap’s sampled peak. |

The comparison uses a horizon of 100 time units and a sampling interval of 0.01. The [verification results](results/verification.json) include horizon and tolerance checks, an independent rollout, and agreement with the analytical tracking input to within $1.67\times10^{-8}$ when the cap is inactive.

## Reproduce the figures

Use Python 3.11 or later. From the repository root, run:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python comparison.py
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

[`comparison.py`](comparison.py) runs the benchmark and regenerates the figures, trajectories, and tables in [`results/`](results/). [`score_space.py`](score_space.py) defines the model, implements the tracking and hard-cap solvers, and runs the numerical checks.

## Reference

V. M. John and K. G. Vamvoudakis, “Deception in Learning of Leader-Follower Games,” *IEEE Transactions on Automatic Control*, vol. 71, no. 9, pp. 5981–5996, 2026. [DOI](https://doi.org/10.1109/TAC.2026.3678503)
