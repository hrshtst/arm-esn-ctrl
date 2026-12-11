# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""Find where trained ESNs, each context held, can rest, and whether they attract with the arm and on their own.

    uv run python experiments/attractor_fixed_points.py \\
        experiments/manual_demonstration_v2_closed_loop_attractors/fixed_points.toml --workers 30

The configuration names a run of ``attractor_starts.py`` (``starts`` in ``[runs]``),
whose ESNs, contexts, tracker, and outcomes it takes. For each pair of an ESN and a
context, Newton's method seeks a fixed point of the ESN on its own, that context held
(:class:`arm_esn_ctrl.dynamics.ClosedLoop`), from the reservoir's state at the start of
the task and at the end of each run. Fixed points closer than ``distinct``
(``[analysis]``, in the reservoir's state) are one. Each is a fixed point of the ESN
and the arm as one system, the arm at rest at its posture
(:class:`arm_esn_ctrl.dynamics.RobotLoop`): the eigenvalues of the system's Jacobian
tell whether it attracts with the arm (every modulus below 1) and how fast, the
slowest mode's time constant, and those of the ESN's own Jacobian whether it attracts
on its own.

The run directory receives, for each pair (``<pair>`` as ``attractor_starts.py``
names it):

- ``fixed_points_<pair>.csv``: one row per fixed point: its posture and joint 1's
  winding, its hand and the hand's distance from each target, the residual of the
  system's map there, on its own and with the arm the largest eigenvalue modulus, the
  number of eigenvalues outside the unit circle, the slowest mode's growth rate, time
  constant, and period if it oscillates; from how many states at the start and at the
  end of the runs Newton's method reaches it, and how many runs end at rest there;
- ``starts_<pair>.csv``: one row per start posture: the fixed point that Newton's
  method reaches from the state at the start of its run and from that at its end
  (-1: none), and the run's outcome;
- ``spectra_<pair>.npz``: every fixed point's state and eigenvalues, by decreasing
  modulus, on its own and with the arm.

The searches are spread over ``--workers`` processes, each computing with one thread.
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
from attractor_starts import Trained, load_trained, pair_name, winding
from fixed_points import merge
from numpy.typing import NDArray
from robot_fixed_points import describe
from robot_starts import write_csv

from arm_esn_ctrl.demonstrations import endpoint_positions
from arm_esn_ctrl.dynamics import ClosedLoop
from arm_esn_ctrl.postures import format_angles, joint_columns
from arm_esn_ctrl.storage import resolve_run_path, start_run

_loops: dict[tuple[str, str | None], ClosedLoop] = {}  # this process's, set by init_worker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="experiment configuration file (TOML)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="worker processes")
    args = parser.parse_args()
    config, run_dir = start_run(args.config)
    starts_dir = resolve_run_path(config["runs"]["starts"])
    with (starts_dir / "config.toml").open("rb") as f:
        starts_config = tomllib.load(f)
    analysis = starts_config["analysis"]
    trained = {t["key"]: load_trained(t, starts_config["tracker"], analysis) for t in starts_config["esn"]}

    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(
        args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=init_worker,
        initargs=(starts_config,),
    ) as pool:
        for table in starts_config["esn"]:
            key = table["key"]
            for held in trained[key].contexts:
                name = pair_name(key, held)
                runs = np.load(starts_dir / f"runs_{name}.npz")
                with (starts_dir / f"starts_{name}.csv").open(newline="") as f:
                    outcomes = list(csv.DictReader(f))
                print(f"{table['label']}{'' if held is None else f', context {held}'}: {len(outcomes)} runs")
                n = trained[key].esn.config.n_neurons
                seeds = {"start": runs["start_states"], "final": runs["final_states"][:, :n]}
                found: list[NDArray[np.float64]] = []
                reached: dict[str, list[int]] = {}
                for kind, states in seeds.items():
                    jobs = [(key, held, x) for x in states]
                    reached[kind] = [
                        merge(found, x, converged, config["analysis"]["distinct"])
                        for x, converged in pool.map(newton_job, jobs, chunksize=8)
                    ]
                rows, spectra = fixed_point_rows(trained[key], held, found, reached, outcomes, analysis)
                write_csv(run_dir / f"fixed_points_{name}.csv", rows)
                np.savez_compressed(run_dir / f"spectra_{name}.npz", **spectra)
                write_csv(
                    run_dir / f"starts_{name}.csv",
                    [
                        {"start": i, "q1_deg": row["q1_deg"], "q2_deg": row["q2_deg"], "outcome": row["outcome"]}
                        | {"start_fixed_point": reached["start"][i], "final_fixed_point": reached["final"][i]}
                        for i, row in enumerate(outcomes)
                    ],
                )
                print_fixed_points(rows, trained[key], analysis)
    print(f"\nWrote the results to {run_dir}")


def init_worker(starts_config: dict[str, Any]) -> None:
    for table in starts_config["esn"]:
        each = load_trained(table, starts_config["tracker"], starts_config["analysis"])
        for held in each.contexts:
            _loops[(table["key"], held)] = ClosedLoop.from_esn(each.esn, held)


def newton_job(job: tuple[str, str | None, NDArray[np.float64]]) -> tuple[NDArray[np.float64], bool]:
    """Newton's method in this worker, from a state of a run of ESN ``key`` with the context ``held``."""
    key, held, x = job
    return _loops[(key, held)].fixed_point(x)


def fixed_point_rows(
    trained: Trained,
    held: str | None,
    found: list[NDArray[np.float64]],
    reached: dict[str, list[int]],
    outcomes: list[dict[str, str]],
    analysis: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The rows of ``fixed_points_<pair>.csv`` and the arrays of ``spectra_<pair>.npz``.

    A run ends at rest at a fixed point if its joints move slower than the rest speed
    at its end and Newton's method reaches the fixed point from its end.
    """
    robot = trained.robot_loop(held)
    loop = robot.loop
    at_rest = [float(row["final_speed_dps"]) < analysis["rest_speed_dps"] for row in outcomes]
    rows, arrays = [], {}
    for j, x in enumerate(found):
        z = robot.at_rest(x)
        q = loop.posture(x)
        hand = endpoint_positions(trained.skeleton, q[np.newaxis])[0]
        row: dict[str, Any] = (
            {"fixed_point": j}
            | joint_columns("q{j}_deg", np.degrees(q))
            | {"winding": winding(float(np.degrees(q[0]))), "hand_x_m": float(hand[0]), "hand_y_m": float(hand[1])}
            | {f"distance_{name}_m": float(np.linalg.norm(hand - t)) for name, t in trained.targets.items()}
            | {"residual": float(np.abs(robot.advance(z) - z).max())}
        )
        for prefix, jacobian in (("", loop.jacobian(x)), ("system_", robot.jacobian(z))):
            eigenvalues = np.linalg.eigvals(jacobian)
            eigenvalues = eigenvalues[np.argsort(-np.abs(eigenvalues))]
            row |= describe(eigenvalues, loop.dt, prefix)
            arrays[f"{prefix}eigenvalues_{j}"] = eigenvalues
        arrays[f"state_{j}"] = x
        row |= {
            "from_starts": reached["start"].count(j),
            "from_ends": reached["final"].count(j),
            "rest_ends": sum(1 for i, rest in enumerate(at_rest) if rest and reached["final"][i] == j),
        }
        rows.append(row)
    return rows, arrays


def print_fixed_points(rows: list[dict[str, Any]], trained: Trained, analysis: dict[str, Any]) -> None:
    """Print each fixed point found, with the arm and on its own, and where it is."""
    if not rows:
        print("  no fixed point found")
    for row in rows:
        near = ", ".join(f"{1000 * row[f'distance_{name}_m']:.1f} mm from {name}" for name in trained.targets)
        print(
            f"  fixed point {row['fixed_point']} at {format_angles([row['q1_deg'], row['q2_deg']])} deg"
            f" (winding {row['winding']}){', ' + near if near else ''}: with the arm "
            f"{describe_stability(row, 'system_')}; on its own {describe_stability(row, '')};"
            f" from {row['from_starts']} starts and {row['from_ends']} ends, {row['rest_ends']} runs rest there"
        )
    attracting = [row for row in rows if row["system_n_unstable"] == 0]
    for name in trained.targets:
        close = [row for row in attracting if row[f"distance_{name}_m"] <= analysis["rest_radius"]]
        print(f"  attracting with the arm within {1000 * analysis['rest_radius']:g} mm of {name}: {len(close)}")
    print(f"  attracting with the arm: {len(attracting)} of {len(rows)}")


def describe_stability(row: dict[str, Any], prefix: str) -> str:
    """Whether a fixed point attracts, by the eigenvalues ``prefix`` names, and its slowest mode."""
    unstable = row[f"{prefix}n_unstable"]
    kind = "attracts" if unstable == 0 else f"{unstable} unstable modes"
    return f"{kind}, max |λ| {row[f'{prefix}max_modulus']:.5f}, slowest {row[f'{prefix}time_constant_s']:.2f} s"


if __name__ == "__main__":
    main()
