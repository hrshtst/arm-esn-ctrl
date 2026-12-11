# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""Measure the largest Lyapunov exponents along a trained ESN's cycle, with the arm and on its own.

    uv run python experiments/attractor_exponents.py \\
        experiments/manual_demonstration_v2_closed_loop_attractors/exponents.toml --workers 30

Each ESN of the ``[[esn]]`` tables (``key``, ``label``, ``model``, and ``context``, the
name of its periodic task if it has several tasks) drives the robot with the
``[tracker]``, its periodic task's context held, from rest at the first posture of
that task's take, its own start on the curve (:func:`curve_start`), as
``attractor_starts.py`` runs it, for ``settle`` seconds and then ``periods`` taught
periods (``[measure]``). :func:`arm_esn_ctrl.dynamics.lyapunov_exponents` carries its
basis along the run from its start, the first ``settle`` seconds only turning it, and
over the taught periods measures the ``n_exponents`` largest Lyapunov exponents of the ESN and the arm as one
system (:class:`arm_esn_ctrl.dynamics.RobotLoop`), its joint angles and velocities
weighed as in report 020, and those of the ESN on its own
(:class:`arm_esn_ctrl.dynamics.ClosedLoop`) along its own run from the same start, for
as long. Whether each run cycles is read as ``attractor_starts.py`` reads it, by
``[analysis]``.

The run directory receives ``exponents.csv``, one row per ESN and arm (``robot`` or
``own``): the exponents and whether and how the run cycles; and, for each ESN
(``<pair>`` as ``attractor_starts.py`` names it), ``exponents_<pair>.npz``: both runs'
joint angles, every ESN period, both sets of exponents, and the state of the ESN and
the arm as one system at the robot's run's last reference instant (``final_state``),
on the cycle, which ``attractor_continuation.py`` starts from. The ESNs are spread over
``--workers`` processes, one each, each computing with one thread.
"""

from __future__ import annotations

import argparse
import itertools
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from attractor_starts import load_trained, pair_name, read_outcome
from global_starts import closed_loop_run
from numpy.typing import NDArray
from robot_starts import write_csv

from arm_esn_ctrl.autonomous import Setup
from arm_esn_ctrl.dynamics import ClosedLoop, lyapunov_exponents
from arm_esn_ctrl.postures import format_angles
from arm_esn_ctrl.storage import start_run
from arm_esn_ctrl.tracking import task_joint_angles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="experiment configuration file (TOML)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="worker processes")
    args = parser.parse_args()
    config, run_dir = start_run(args.config)
    tables = config["esn"]
    rows: list[dict[str, Any]] = []
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(min(args.workers, len(tables)), mp_context=multiprocessing.get_context("spawn")) as pool:
        for table, (pair_rows, arrays, text) in zip(
            tables, pool.map(measure, tables, itertools.repeat(config)), strict=True
        ):
            np.savez_compressed(run_dir / f"exponents_{pair_name(table['key'], table.get('context'))}.npz", **arrays)
            rows += pair_rows
            print(text)
    write_csv(run_dir / "exponents.csv", rows)
    print(f"\nWrote the results to {run_dir}")


def measure(table: dict[str, Any], config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """The exponents of one ESN, in a worker: its rows of ``exponents.csv``, its arrays, and what to print."""
    span, analysis = config["measure"], config["analysis"]
    held = table.get("context")
    trained = load_trained(table, config["tracker"], analysis)
    cycle, periodic = trained.cycle, trained.periodic
    if cycle is None or periodic is None or (held is not None and held not in trained.contexts):
        msg = f"{table['key']} has no periodic task, or no task {held!r}"
        raise ValueError(msg)
    esn, dt = trained.esn, trained.esn.config.dt
    start = curve_start(periodic)
    settle = round(span["settle"] / dt)
    n_steps = round(span["periods"] * cycle.period / dt)
    duration = (settle + n_steps + 1) * dt  # the robot's states run to a period before its end
    lines = [
        f"{table['label']}: from {format_angles(np.degrees(start))} deg, {span['settle']:g} s and then"
        f" {span['periods']} taught periods of {cycle.period:.3f} s"
    ]

    log, states = trained.track(start, held, duration)
    # From the second instant, each state the image of the one before; the basis turns over the settling.
    robot_exponents = lyapunov_exponents(
        trained.robot_loop(held), states[1 : settle + n_steps + 1], analysis["n_exponents"], aligning=settle - 1
    )
    q_robot = task_joint_angles(log, dt, duration)

    if held is not None:
        esn.set_context(held)
    q_own, own_states = closed_loop_run(esn, start, settle + n_steps)
    own_exponents = lyapunov_exponents(
        ClosedLoop.from_esn(esn, held), own_states, analysis["n_exponents"], aligning=settle
    )

    rows = []
    for arm, q, exponents in (("robot", q_robot, robot_exponents), ("own", q_own, own_exponents)):
        outcome = read_outcome(q, dt, trained, analysis)
        rows.append(
            {"esn": table["key"], "context": held or "", "arm": arm}
            | {f"exponent{k}_per_s": float(value) for k, value in enumerate(exponents, start=1)}
            | {name: outcome[name] for name in ("outcome", "cycles", "turns", "curve_rms_m", "period_ratio")}
        )
        lines.append(
            f"  {'with the arm' if arm == 'robot' else 'on its own'}: exponents"
            f" {', '.join(f'{value:+.3f}' for value in exponents[:4])}, ... /s; the largest over the second"
            f" {exponents[0] / exponents[1]:+.3f}; {outcome['outcome']}, {outcome['turns']:.2f} turns, curve RMS"
            f" {1000 * outcome['curve_rms_m']:.1f} mm"
        )
    arrays = {
        "times": dt * np.arange(len(q_robot)),
        "q_robot": q_robot,
        "q_own": q_own,
        "robot_exponents": robot_exponents,
        "own_exponents": own_exponents,
        "final_state": states[-1],
    }
    return rows, arrays, "\n".join(lines)


def curve_start(setup: Setup) -> NDArray[np.float64]:
    """The first start on the curve of a periodic task's runs, report 027's: the first posture of its take (rad)."""
    (take,) = setup.demos.values()
    return take[0]


if __name__ == "__main__":
    main()
