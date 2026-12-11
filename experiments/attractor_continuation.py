# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""Move a trained ESN's context in steps along a straight line between two contexts, with the arm in the loop.

    uv run python experiments/attractor_continuation.py \\
        experiments/manual_demonstration_v2_closed_loop_attractors/continuation.toml --workers 30

The configuration names a run of ``attractor_fixed_points.py`` and one of
``attractor_exponents.py`` (``[runs]``); the ESNs, the tracker, and the outcomes'
measures are those of the ``attractor_starts.py`` run the fixed points were found from.
Each ``[[line]]`` table gives an ESN (``esn``, its key), the two contexts (``from`` and
``to``, task names), and a target (``target``, a task's name). The context is moved from
the first to the second in ``steps`` equal steps (``[continuation]``), and held at each,
the first context's included: ``steps`` + 1 contexts, each the first's weights times
1 - s and the second's times s, s from 0 to 1. At each:

- **the fixed point** of the ESN on its own, by Newton's method from the step before's,
  from the first context's fixed point of ``attractor_fixed_points.py`` whose hand is
  nearest the ``target`` at the first; and the eigenvalues of the ESN and the arm as one
  system there, the arm at rest at its posture
  (:class:`arm_esn_ctrl.dynamics.RobotLoop`), and of the ESN on its own. If Newton's
  method does not converge, the next step starts from the last fixed point found;
- **the robot's run** for ``duration`` seconds, by the system's map, from the state the
  step before's run ended in; at the first, from the first context's attractor: the
  fixed point above, the arm at rest at it, if it attracts with the arm, and otherwise
  the end of ``attractor_exponents.py``'s run with the first context, on its cycle. Its
  outcome is read as ``attractor_starts.py`` reads it, with the hand's place at the end;
  its largest joint torques are kept.

The lines are spread over ``--workers`` processes, one each, each computing with one
thread. The run directory receives, for each line (``<line>``: the ESN's key and the
two contexts, such as ``T_A_to_B``):

- ``continuation_<line>.csv``: one row per step: s and the context's weights; whether
  Newton's method converged, and the fixed point's posture, winding, hand, and distance
  from each target (``fixed_`` columns), with the arm (``system_``) and on its own
  (``own_``) the largest eigenvalue modulus, the unstable modes, and the slowest mode's
  growth rate, time constant, and period; and the run's outcome, as
  ``attractor_starts.py``'s ``starts_<pair>.csv`` has it, with its largest joint torques;
- ``continuation_<line>.npz``: every step's fixed point and eigenvalues, the run's joint
  angles every ESN period, its joint torques, each held over the period from
  its instant, and its last state.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from attractor_starts import Trained, load_trained, pair_name, read_outcome, winding
from numpy.typing import NDArray
from robot_fixed_points import describe
from robot_starts import write_csv

from arm_esn_ctrl.demonstrations import endpoint_positions
from arm_esn_ctrl.postures import format_angles, joint_columns
from arm_esn_ctrl.storage import resolve_run_path, start_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="experiment configuration file (TOML)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="worker processes")
    args = parser.parse_args()
    config, run_dir = start_run(args.config)
    fixed_dir = resolve_run_path(config["runs"]["fixed_points"])
    exponents_dir = resolve_run_path(config["runs"]["exponents"])
    starts_config = read_toml(resolve_run_path(read_toml(fixed_dir / "config.toml")["runs"]["starts"]) / "config.toml")
    lines = config["line"]
    jobs = [(line, starts_config, fixed_dir, exponents_dir, config["continuation"]) for line in lines]

    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(min(args.workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as pool:
        for line, (rows, arrays) in zip(lines, pool.map(continue_line, jobs), strict=True):
            name = line_name(line)
            write_csv(run_dir / f"continuation_{name}.csv", rows)
            np.savez_compressed(run_dir / f"continuation_{name}.npz", **arrays)
            print(f"{line['esn']}, from {line['from']} to {line['to']}, from the fixed point nearest {line['target']}:")
            print_line(rows)
    print(f"\nWrote the results to {run_dir}")


def line_name(line: dict[str, Any]) -> str:
    """The name of a line in file names: the ESN's key and the two contexts, such as ``T_A_to_B``."""
    return f"{line['esn']}_{line['from']}_to_{line['to']}"


def continue_line(
    job: tuple[dict[str, Any], dict[str, Any], Path, Path, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The steps of one line, in a worker: the rows of ``continuation_<line>.csv`` and the arrays of its npz."""
    line, starts_config, fixed_dir, exponents_dir, continuation = job
    analysis = starts_config["analysis"]
    table = next(table for table in starts_config["esn"] if table["key"] == line["esn"])
    trained = load_trained(table, starts_config["tracker"], analysis)
    esn = trained.esn
    first, last = esn.context_vector(line["from"]), esn.context_vector(line["to"])

    # The first context's fixed point nearest the target, and its attractor: that fixed point, or its cycle.
    pair = pair_name(line["esn"], line["from"])
    with (fixed_dir / f"fixed_points_{pair}.csv").open(newline="") as f:
        found = list(csv.DictReader(f))
    nearest = min(range(len(found)), key=lambda j: float(found[j][f"distance_{line['target']}_m"]))
    x = np.load(fixed_dir / f"spectra_{pair}.npz")[f"state_{nearest}"]
    if int(found[nearest]["system_n_unstable"]) == 0:
        z = trained.robot_loop(line["from"]).at_rest(x)
    else:
        z = np.load(exponents_dir / f"exponents_{pair}.npz")["final_state"]

    n_steps = round(continuation["duration"] / esn.config.dt)
    rows: list[dict[str, Any]] = []
    arrays: dict[str, list[Any]] = {
        name: [] for name in ("fixed_states", "own_eigenvalues", "system_eigenvalues", "q", "tau", "final")
    }
    for k in range(continuation["steps"] + 1):
        s = k / continuation["steps"]
        context = (1.0 - s) * first + s * last
        robot = trained.robot_loop(context)
        found_x, converged = robot.loop.fixed_point(x)
        if converged:
            x = found_x
        row: dict[str, Any] = (
            {"step": k, "s": s}
            | {f"context_{name}": float(w) for name, w in zip(esn.contexts, context, strict=True)}
            | {"converged": converged}
            | fixed_point_columns(trained, x if converged else None, robot)
        )
        own, system = (
            (np.linalg.eigvals(robot.loop.jacobian(x)), np.linalg.eigvals(robot.jacobian(robot.at_rest(x))))
            if converged
            else (np.full(robot.loop.dimension, np.nan), np.full(robot.dimension, np.nan))
        )
        own, system = own[np.argsort(-np.abs(own))], system[np.argsort(-np.abs(system))]
        row |= describe(own, robot.dt, "own_") | describe(system, robot.dt, "system_")

        q, tau = [z[robot.loop.n_neurons : robot.loop.n_neurons + robot.n_joints]], []
        for _ in range(n_steps):
            tau.append(robot.torque(z))  # held over the period to the next state
            z = robot.advance(z)
            q.append(z[robot.loop.n_neurons : robot.loop.n_neurons + robot.n_joints])
        rows.append(
            row
            | read_outcome(np.array(q), robot.dt, trained, analysis)
            | joint_columns("peak_tau{j}_nm", np.abs(np.array(tau)).max(axis=0))
        )
        for name, value in (
            ("fixed_states", x if converged else np.full(len(x), np.nan)),
            ("own_eigenvalues", own),
            ("system_eigenvalues", system),
            ("q", np.array(q, dtype=np.float32)),
            ("tau", np.array(tau, dtype=np.float32)),
            ("final", z),
        ):
            arrays[name].append(value)
    return rows, {name: np.array(values) for name, values in arrays.items()} | {
        "s": np.array([row["s"] for row in rows])
    }


def fixed_point_columns(trained: Trained, x: NDArray[np.float64] | None, robot: Any) -> dict[str, Any]:
    """A fixed point's posture, winding, hand, and distance from each target; NaN if none was found."""
    if x is None:
        q = np.full(robot.n_joints, np.nan)
        hand = np.full(2, np.nan)
    else:
        q = robot.loop.posture(x)
        hand = endpoint_positions(trained.skeleton, q[np.newaxis])[0]
    return (
        joint_columns("fixed_q{j}_deg", np.degrees(q))
        | {"fixed_winding": winding(float(np.degrees(q[0]))) if x is not None else ""}
        | {"fixed_hand_x_m": float(hand[0]), "fixed_hand_y_m": float(hand[1])}
        | {f"fixed_distance_{name}_m": float(np.linalg.norm(hand - t)) for name, t in trained.targets.items()}
    )


def print_line(rows: list[dict[str, Any]]) -> None:
    """Print each step: the fixed point, whether it attracts with the arm, and the run's outcome."""
    for row in rows:
        fixed = "no fixed point found"
        if row["converged"]:
            kind = "attracts" if row["system_n_unstable"] == 0 else f"{row['system_n_unstable']} unstable modes"
            fixed = (
                f"fixed point at {format_angles([row['fixed_q1_deg'], row['fixed_q2_deg']])} deg: {kind},"
                f" max |λ| {row['system_max_modulus']:.5f}"
            )
        place = f"hand at ({row['final_hand_x_m']:.3f}, {row['final_hand_y_m']:.3f}) m"
        print(f"  s {row['s']:.2f}: {fixed}; the run: {row['outcome']}, {place}")


def read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


if __name__ == "__main__":
    main()
