"""Reproduce the score-space comparisons and manuscript figures."""

import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.signal import lsim
import score_space as base
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "pdf.fonttype": 42,
        "lines.linewidth": 1.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
OUT = base.OUTPUT
FORMATS = [
    ("Original deceptive design", "#555555", ":"),
    ("Hard cap", "#0072B2", "-"),
    ("Running cost", "#D55E00", "--"),
]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def write_csv(name, columns, data):
    np.savetxt(
        OUT / (name + ".csv"),
        np.column_stack(data),
        delimiter=",",
        header=columns,
        comments="",
    )


def score_deviation(time, control):
    # Equal initial scores and rewards give delta_dot = A @ delta + B @ v.
    n = base.A.shape[0]
    system = (base.A, base.B, np.eye(n), np.zeros_like(base.B))
    _, deviation, _ = lsim(system, U=control, T=time)
    return np.linalg.norm(deviation, axis=1)


def plot_score_deviation(time, trajectories):
    fig, ax = plt.subplots(figsize=(7, 2.65))
    for data, (label, color, style) in zip(trajectories, FORMATS):
        ax.plot(
            time, score_deviation(time, data[:, -2]), style, color=color, label=label
        )
    ax.set(
        xlim=(0, 12),
        ylim=(0, None),
        xlabel="Time",
        ylabel=r"Score deviation, $\|\Delta z_A(t)\|_2$",
    )
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8
    )
    save(fig, "benchmark_score_deviation")


def benchmark():
    hard = np.loadtxt(OUT / "constrained_bound_1.csv", delimiter=",", skiprows=1)
    baseline = np.loadtxt(OUT / "original_P1.csv", delimiter=",", skiprows=1)
    time = hard[:, 0]
    weight = (base.B.T @ base.S @ base.B).item()

    def soft(eta):
        control, _ = base.paper_controller(base.R + eta * weight)

        def rhs(t, x):
            return base.A @ x + base.B[:, 0] * control(x, t)

        sol = solve_ivp(
            rhs,
            (0, time[-1]),
            base.INITIAL_ERROR,
            t_eval=time,
            method="DOP853",
            rtol=1e-9,
            atol=1e-11,
        )
        if not sol.success:
            raise RuntimeError(f"Feedback integration failed: {sol.message}")
        v = np.array([control(x, t) for x, t in zip(sol.y.T, time)])
        return np.column_stack(
            (time, sol.y.T, base.reference(time).T, v, np.sqrt(weight) * abs(v))
        )

    def match_peak(peak):
        eta = brentq(lambda weight: soft(weight)[:, -1].max() - peak, 0, 100)
        matched = soft(eta)
        np.testing.assert_allclose(matched[:, -1].max(), peak, rtol=0, atol=1e-9)
        return eta, matched

    eta, matched = match_peak(hard[:, -1].max())
    write_csv(
        "benchmark_matched_running",
        "time,error1,error2,desired1,desired2,v,disruption",
        matched.T,
    )

    def cost(data):
        err = data[:, 1:3] - data[:, 3:5]
        return np.trapezoid(
            0.5
            * np.exp(-base.ALPHA * time)
            * np.einsum("ij,jk,ik->i", err, base.Q, err),
            time,
        )

    tracking_costs = []
    for cap in (0.25, 0.5, 0.75, 1.0, 1.25):
        if cap == 1:
            hard_data = hard
        elif cap == 0.5:
            hard_data = np.loadtxt(
                OUT / "constrained_bound_0.5.csv", delimiter=",", skiprows=1
            )
        else:
            problem = base.PontryaginControlProblem(cap).solve()
            state, costate = np.split(problem.solution.sol(time), 2)
            control = problem.input_from_costate(costate)
            hard_data = np.column_stack(
                (
                    time,
                    state.T,
                    base.reference(time).T,
                    control,
                    np.sqrt(weight) * np.abs(control),
                )
            )
        peak = hard_data[:, -1].max()
        np.testing.assert_allclose(peak, cap, rtol=0, atol=1e-9)
        running_weight, running_data = (eta, matched) if cap == 1 else match_peak(peak)
        hard_cost, running_cost = cost(hard_data), cost(running_data)
        tracking_costs.append(
            (
                cap,
                peak,
                running_weight,
                running_data[:, -1].max(),
                hard_cost,
                running_cost,
                100 * (running_cost - hard_cost) / running_cost,
            )
        )
    write_csv(
        "benchmark_matched_peaks",
        "cap,hard_sampled_peak,eta,running_sampled_peak,hard_tracking_cost,running_tracking_cost,hard_tracking_reduction_percent",
        np.array(tracking_costs).T,
    )

    def summary(data):
        control = data[:, -2]
        effort = np.trapezoid(
            0.5 * np.exp(-base.ALPHA * time) * base.R.item() * control**2, time
        )
        return {
            "sampled_peak_disruption": float(data[:, -1].max()),
            "discounted_tracking_cost": float(cost(data)),
            "discounted_input_effort": float(effort),
            "peak_sampled_score_deviation": float(score_deviation(time, control).max()),
        }

    metrics = {
        label: summary(data)
        for label, data in zip(
            ("original_deceptive_design", "hard_cap", "running_cost"),
            (baseline, hard, matched),
        )
    }
    (OUT / "benchmark_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    rows = []
    for w in sorted([0, eta, *np.geomspace(0.01, 100, 18)]):
        data = soft(w)
        rows.append((w, data[:, -1].max(), cost(data)))
    write_csv(
        "benchmark_running_sweep", "eta,peak_disruption,tracking_cost", np.array(rows).T
    )
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.65))
    sweep = np.genfromtxt(OUT / "bound_sweep.csv", delimiter=",", names=True)
    ax[0].plot(
        sweep["peak_disruption"],
        sweep["tracking_cost"],
        color=FORMATS[1][1],
        label="Hard cap",
    )
    ax[0].plot(
        np.array(rows)[:, 1],
        np.array(rows)[:, 2],
        "--",
        color=FORMATS[2][1],
        label="Running cost",
    )
    for data, (_, color, _) in zip((hard, matched), FORMATS[1:]):
        ax[0].scatter(
            data[:, -1].max(),
            cost(data),
            s=28,
            color=color,
            edgecolor="white",
            linewidth=0.7,
            zorder=4,
        )
    ax[0].scatter(
        baseline[:, -1].max(),
        cost(baseline),
        s=24,
        marker="D",
        color=FORMATS[0][1],
        edgecolor="white",
        linewidth=0.7,
        zorder=5,
    )
    ax[0].set(
        xlabel=r"Sampled peak of $\|Bv(t)\|_S$", ylabel="Discounted tracking cost"
    )
    for data, (label, color, style) in zip([baseline, hard, matched], FORMATS):
        ax[1].plot(time, data[:, -1], style, color=color, label=label)
    ax[1].set(xlim=(0, 12), xlabel="Time", ylabel=r"Disruption, $\|Bv(t)\|_S$")
    handles, labels = ax[1].get_legend_handles_labels()
    order = [1, 2, 0]
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    save(fig, "benchmark_comparison")
    plot_score_deviation(time, (baseline, hard, matched))
    print("Benchmark matched eta:", eta)


def main():
    base.main()
    benchmark()


if __name__ == "__main__":
    main()
