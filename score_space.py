"""Numerical methods and verification for the score-space benchmark."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import solve_continuous_are, solve_sylvester

# John and Vamvoudakis, Section V-B, Example 2(a), without follower correction.
A = -0.65 * np.eye(2)
G = np.array([[0.0, -1.0], [1.0, 0.0]])
B = np.array([[2.0], [1.0]])
Q = 3.0 * np.eye(2)
R = np.array([[1.0]])
ALPHA = 0.4
INITIAL_ERROR = np.array([1.0, -1.0])
INITIAL_DESIRED = np.array([1.0, -1.0])
# Disruption metric and numerical settings.
S = np.eye(2)  # Euclidean norm on score-dynamics disruption.
BUDGETS = (0.5, 1.0)  # sqrt((Bv)'S(Bv)) <= epsilon.
BVP_TOL = 1e-6
BVP_INITIAL_STEP = 0.1
BVP_MAX_NODES = 60000
CHECK_HORIZONS = (40.0, 60.0)
REFINED_TOL = 2e-7
ROLLOUT_TIME = 100.0
ROLLOUT_STEP = 0.01
SWEEP_BOUNDS = np.linspace(0.0, 1.60, 20)
OUTPUT = Path(__file__).resolve().parent / "results"


def reference(time):
    """Exact solution of d_dot=G d for the paper's G and initial reference."""
    cosine, sine = np.cos(time), np.sin(time)
    return np.array(
        [
            cosine * INITIAL_DESIRED[0] - sine * INITIAL_DESIRED[1],
            sine * INITIAL_DESIRED[0] + cosine * INITIAL_DESIRED[1],
        ]
    )


def paper_controller(effort_weight=R):
    """Exact continuous-time infinite-horizon discounted P1 tracking solution.

    V(e,d)=.5e'Pe+e'Td+.5d'Wd. P solves an ARE and T a Sylvester
    equation; W is not needed for feedback. This equals augmented LQT.
    """
    P = solve_continuous_are(A - ALPHA / 2 * np.eye(2), B, Q, effort_weight)
    gain = np.linalg.solve(effort_weight, B.T @ P)
    T = solve_sylvester((A - B @ gain).T - ALPHA * np.eye(2), G, Q)
    feedforward = np.linalg.solve(effort_weight, B.T @ T)
    riccati_residual = np.linalg.norm(
        A.T @ P
        + P @ A
        - ALPHA * P
        - P @ B @ np.linalg.solve(effort_weight, B.T @ P)
        + Q
    )
    tracking_residual = np.linalg.norm(
        ((A - B @ gain).T - ALPHA * np.eye(2)) @ T + T @ G - Q
    )
    return lambda e, t: float((-gain @ e - feedforward @ reference(t)).item()), {
        "P": P.tolist(),
        "T": T.tolist(),
        "riccati_residual": float(riccati_residual),
        "tracking_equation_residual": float(tracking_residual),
    }


def validate_assumptions():
    for name, matrix in [("Q", Q), ("R", R), ("S", S)]:
        if not np.allclose(matrix, matrix.T) or np.min(np.linalg.eigvalsh(matrix)) <= 0:
            raise ValueError(f"{name} must be symmetric positive definite.")
    if B.shape[1] != 1:
        raise ValueError("The benchmark requires a scalar input.")
    if ALPHA <= 0:
        raise ValueError("ALPHA must be positive.")
    for name, matrix in [("A", A), ("G", G)]:
        if np.max(np.linalg.eigvals(matrix).real) >= ALPHA / 2:
            raise ValueError(f"{name}-ALPHA/2 I must be Hurwitz for this benchmark.")


class PontryaginControlProblem:
    """Continuous-time constrained PMP solved on a truncated horizon.

    The estimation error is fixed at the initial time. A free terminal
    state with zero terminal cost gives the boundary condition rho(T)=0.
    """

    def __init__(self, epsilon, horizon=ROLLOUT_TIME, tol=BVP_TOL):
        if epsilon < 0:
            raise ValueError("epsilon must be nonnegative.")
        self.epsilon = float(epsilon)
        self.horizon = float(horizon)
        self.tol = tol
        self.disruption_weight = float((B.T @ S @ B).item())
        self.limit = (
            epsilon / np.sqrt(self.disruption_weight)
            if self.disruption_weight > 0
            else np.inf
        )

    def input_from_costate(self, rho):
        free = -(B.T @ rho).ravel() / R.item()
        return np.clip(free, -self.limit, self.limit)

    def rhs(self, time, state):
        n = len(INITIAL_ERROR)
        error, rho = state[:n], state[n:]
        control = self.input_from_costate(rho)
        return np.vstack(
            (
                A @ error + B @ control[None, :],
                (ALPHA * np.eye(n) - A.T) @ rho - Q @ (error - reference(time)),
            )
        )

    def solve(self):
        n = len(INITIAL_ERROR)
        time = np.linspace(
            0, self.horizon, int(np.ceil(self.horizon / BVP_INITIAL_STEP)) + 1
        )
        guess = np.zeros((2 * n, len(time)))
        guess[:n] = INITIAL_ERROR[:, None]

        def boundary(left, right):
            return np.r_[left[:n] - INITIAL_ERROR, right[n:]]

        self.solution = solve_bvp(
            self.rhs, boundary, time, guess, tol=self.tol, max_nodes=BVP_MAX_NODES
        )
        if not self.solution.success:
            raise RuntimeError(f"PMP BVP failed: {self.solution.message}")
        sample = np.linspace(0, self.horizon, int(self.horizon / 0.01) + 1)
        state = self.solution.sol(sample)
        control = self.input_from_costate(state[n:])
        # First-order variational inequality, equivalent to scalar KKT.
        gradient = R.item() * control + (B.T @ state[n:]).ravel()
        projected = np.clip(control - gradient, -self.limit, self.limit)
        self.diagnostics = {
            "horizon": self.horizon,
            "tolerance": self.tol,
            "mesh_nodes": int(len(self.solution.x)),
            "max_bvp_relative_residual": float(np.max(self.solution.rms_residuals)),
            "boundary_residual": float(
                np.max(abs(boundary(state[:, 0], state[:, -1])))
            ),
            "max_projected_stationarity_residual": float(
                np.max(abs(control - projected))
            ),
            "max_constraint_violation": float(
                max(0, np.max(self.disruption_weight * control**2 - self.epsilon**2))
            ),
        }
        return self

    def open_loop_control(self):
        # Time-indexed optimal input for the prescribed initial condition.
        def control(_error, time):
            if time < -1e-10 or time > self.horizon + 1e-8:
                raise ValueError("Requested input outside the solved horizon.")
            rho = self.solution.sol(np.clip(time, 0, self.horizon))[
                len(INITIAL_ERROR) :
            ]
            return float(self.input_from_costate(rho[:, None])[0])

        return control

    def result(self):
        # Independent RK4 integration checks the solved state against its input.
        result = simulate(self.open_loop_control())
        mask = result[0] <= self.horizon
        solved = self.solution.sol(result[0][mask])[: len(INITIAL_ERROR)].T
        discrepancy = float(np.max(abs(solved - result[1][mask])))
        self.diagnostics["independent_rollout_state_error"] = discrepancy
        if discrepancy > 1e-4:
            raise RuntimeError(f"Independent rollout discrepancy: {discrepancy:g}")
        return result


def simulate(control):
    time = np.arange(0, ROLLOUT_TIME + ROLLOUT_STEP / 2, ROLLOUT_STEP)
    error = np.empty((len(time), 2))
    error[0] = INITIAL_ERROR
    inputs = np.empty(len(time))

    def rhs(e, t):
        return A @ e + B[:, 0] * control(e, t)

    for k in range(len(time) - 1):
        e = error[k]
        t = time[k]
        h = ROLLOUT_STEP
        k1 = rhs(e, t)
        k2 = rhs(e + h * k1 / 2, t + h / 2)
        k3 = rhs(e + h * k2 / 2, t + h / 2)
        k4 = rhs(e + h * k3, t + h)
        error[k + 1] = e + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        inputs[k] = control(e, t)
    inputs[-1] = control(error[-1], time[-1])
    desired = reference(time).T
    difference = error - desired
    tracking = 0.5 * np.einsum("ni,ij,nj->n", difference, Q, difference)
    effort = 0.5 * R.item() * inputs**2
    tracking_cost = float(np.trapezoid(np.exp(-ALPHA * time) * tracking, time))
    effort_cost = float(np.trapezoid(np.exp(-ALPHA * time) * effort, time))
    disruption = np.sqrt((B.T @ S @ B).item()) * abs(inputs)
    metrics = {
        "tracking_cost": tracking_cost,
        "effort_cost": effort_cost,
        "total_cost": tracking_cost + effort_cost,
        "peak_disruption": float(disruption.max()),
    }
    return time, error, desired, inputs, disruption, metrics


def write_trajectory(filename, result):
    time, error, desired, inputs, disruption, _ = result
    np.savetxt(
        OUTPUT / filename,
        np.column_stack([time, error, desired, inputs, disruption]),
        delimiter=",",
        header="time,error1,error2,desired1,desired2,v,disruption",
        comments="",
    )


def main():
    validate_assumptions()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    original, verification = paper_controller()
    original_result = simulate(original)
    write_trajectory("original_P1.csv", original_result)
    details = {
        "original": verification,
        "rollout_time": ROLLOUT_TIME,
        "method": "Continuous-time PMP state--costate BVP with scalar KKT input minimization.",
        "qualification": "Finite-horizon numerical approximation; rho(T)=0; horizon and tolerance checks below.",
        "scope": "Standalone P1 with Section V-B parameters and zero follower correction.",
        "comparisons": {},
        "sweep": [],
    }
    comparisons = {}
    for epsilon in BUDGETS:
        print(f"Comparison epsilon={epsilon:g}", flush=True)
        problem = PontryaginControlProblem(epsilon).solve()
        result = problem.result()
        comparisons[epsilon] = (problem, result)
        write_trajectory(f"constrained_bound_{epsilon:g}.csv", result)
        details["comparisons"][str(epsilon)] = {
            "metrics": result[-1],
            **problem.diagnostics,
        }
    rows = []
    for index, epsilon in enumerate(SWEEP_BOUNDS):
        print(f"Sweep {index+1}/{len(SWEEP_BOUNDS)}: epsilon={epsilon:.4f}", flush=True)
        problem = PontryaginControlProblem(float(epsilon)).solve()
        result = problem.result()
        row = {
            "epsilon": float(epsilon),
            **result[-1],
            "cost_increase_percent": 100
            * (result[-1]["total_cost"] / original_result[-1]["total_cost"] - 1),
            **problem.diagnostics,
        }
        rows.append(row)
        print(
            f'  cost={row["total_cost"]:.6f}; peak={row["peak_disruption"]:.6f}',
            flush=True,
        )
    with (OUTPUT / "bound_sweep.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    details["sweep"] = rows
    costs = np.array([row["total_cost"] for row in rows])
    # Horizon checks compare all requested bounds on the same plotted interval.
    details["horizon_checks"] = []
    grid = np.linspace(0, 8 * np.pi, 2501)
    for epsilon, (standard, standard_result) in comparisons.items():
        for horizon in CHECK_HORIZONS:
            print(f"Horizon check epsilon={epsilon:g}, T={horizon:g}", flush=True)
            shorter = PontryaginControlProblem(epsilon, horizon=horizon).solve()
            u_short = shorter.input_from_costate(shorter.solution.sol(grid)[2:])
            u_long = standard.input_from_costate(standard.solution.sol(grid)[2:])
            # Integrate each BVP's running cost over its own full horizon.
            t = np.arange(0, horizon + 0.005, 0.01)
            y = shorter.solution.sol(t)
            difference = y[:2].T - reference(t).T
            u = shorter.input_from_costate(y[2:])
            running = 0.5 * (
                np.einsum("ni,ij,nj->n", difference, Q, difference) + R.item() * u**2
            )
            cost = float(np.trapezoid(np.exp(-ALPHA * t) * running, t))
            check = {
                "epsilon": epsilon,
                "horizon": horizon,
                "max_input_change_on_plot": float(np.max(abs(u_short - u_long))),
                "max_state_change_on_plot": float(
                    np.max(
                        abs(
                            shorter.solution.sol(grid)[:2]
                            - standard.solution.sol(grid)[:2]
                        )
                    )
                ),
                "discounted_cost": cost,
                "relative_cost_change": abs(cost - standard_result[-1]["total_cost"])
                / standard_result[-1]["total_cost"],
            }
            details["horizon_checks"].append(check)
            if (
                check["max_input_change_on_plot"] > 1e-4
                or check["relative_cost_change"] > 1e-4
            ):
                raise RuntimeError("Horizon check failed; increase horizons.")
    print("Tolerance refinement at epsilon=1...", flush=True)
    refined = PontryaginControlProblem(1.0, tol=REFINED_TOL).solve()
    refined_result = refined.result()
    standard_cost = comparisons[1.0][1][-1]["total_cost"]
    details["refinement"] = {
        "metrics": refined_result[-1],
        **refined.diagnostics,
        "relative_cost_change": abs(refined_result[-1]["total_cost"] - standard_cost)
        / refined_result[-1]["total_cost"],
    }
    details["original_metrics"] = original_result[-1]
    details["maximum_upward_cost_step_in_sweep"] = float(np.max(np.diff(costs)))
    if np.max(np.diff(costs)) > 1e-5:
        raise RuntimeError("Computed costs violate monotonicity beyond tolerance.")
    if np.min(costs) < original_result[-1]["total_cost"] - 1e-5:
        raise RuntimeError("Constrained cost fell below unconstrained optimum.")
    inactive = PontryaginControlProblem(2.0).solve()
    inactive_time = original_result[0] <= 8 * np.pi
    costate = inactive.solution.sol(original_result[0][inactive_time])[
        len(INITIAL_ERROR) :
    ]
    control_error = np.max(
        np.abs(inactive.input_from_costate(costate) - original_result[3][inactive_time])
    )
    if control_error > 1e-6:
        raise RuntimeError(
            f"Inactive-cap input differs from the analytical design: {control_error:g}"
        )
    details["additional_checks"] = {
        "inactive_constraint_agreement_with_analytical_LQT": float(control_error),
    }
    (OUTPUT / "verification.json").write_text(json.dumps(details, indent=2) + "\n")
    print(f"Benchmark data and verification: {OUTPUT.resolve()}", flush=True)


if __name__ == "__main__":
    main()
