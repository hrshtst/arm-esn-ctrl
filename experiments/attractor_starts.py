# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""Run trained ESNs of one or several tasks on the robot from rest at a grid of postures, each context held.

    uv run python experiments/attractor_starts.py \\
        experiments/manual_demonstration_v2_closed_loop_attractors/starts.toml --workers 30

Each ESN of the ``[[esn]]`` tables (``key``, ``label``, and ``model``) drives the arm's
reference with one tracker setting (``[tracker]``, as in ``robot_esn.py``, its gains
set where its ``gains_from`` take ends), with each of its contexts held for the whole
run, or none if it has none: one run per pair of an ESN and a context, from rest at
every posture of the grid (``[grid]``: joint 1 over ``joint1_deg``, joint 2 over
``joint2_deg``, both every ``step_deg``, joint 1 the fastest). Through the ESN's
warm-up, the tracker holds the arm at its start posture and the ESN is fed it; then
the ESN is fed the arm's measured joint angles for ``duration`` seconds
(``[evaluation]``).

The outcome of a run is read from the hand at its end (:func:`read_outcome`, by
``[analysis]``): it **rests at** a target of the ESN's tasks, it **cycles** about the
curve of its periodic task, if it has one, or **neither**. The arm has no joint limits,
so joint 1 can rest a turn away from a taught posture; which turn is its winding
(:func:`winding`).

The run directory receives, for each pair (``<pair>``: the ESN's key, and its
context's name after an underscore if it has one, such as ``T_A``):

- ``starts_<pair>.csv``: one row per start posture: the outcome, the arm's posture,
  winding, speed, and hand at the end, the hand's distance from each target, whether
  and how the hand cycles, and the largest joint torques and speed;
- ``runs_<pair>.npz``: every run's joint angles, reference, and joint torques, every
  ESN period; the reservoir's state at the start of the task (``start_states``); and
  the state of the ESN and the arm as one system at the run's last reference instant,
  a period before its end (``final_states``, see :class:`arm_esn_ctrl.dynamics.RobotLoop`), which
  ``attractor_fixed_points.py`` and ``attractor_continuation.py`` start from.

The runs are spread over ``--workers`` processes, each computing with one thread.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from global_starts import final_speed_dps
from numpy.typing import NDArray
from robot_esn import posed, tracker_settings
from robot_starts import write_csv
from skelarm import Skeleton

from arm_esn_ctrl.autonomous import Cycle, Setup, load_setups, task_cycle, task_names
from arm_esn_ctrl.demonstrations import endpoint_positions
from arm_esn_ctrl.dynamics import ClosedLoop, RobotLoop, StateRecorder
from arm_esn_ctrl.esn import ReachingEsn
from arm_esn_ctrl.metrics import cycle_metrics
from arm_esn_ctrl.postures import joint_columns
from arm_esn_ctrl.storage import resolve_run_path, start_run
from arm_esn_ctrl.tracking import TrackerConfig, gains_posture, task_joint_angles, track

CYCLE_COLUMNS = ("cycles", "turns", "curve_rms_m", "period_ratio")  # of cycle_metrics' measures, those kept


@dataclass(frozen=True)
class Trained:
    """A trained ESN, what its runs are read against, and the robot and tracker it drives."""

    esn: ReachingEsn
    contexts: tuple[str | None, ...]  # each held for a whole run: the ESN's tasks, or None for an ESN without
    targets: dict[str, NDArray[np.float64]]  # the hand's target of each task that has one, by name (m)
    cycle: Cycle | None  # what a run is measured against for whether it cycles, if a task is periodic
    periodic: Setup | None  # that task's setup
    skeleton: Skeleton
    simulator: dict[str, Any]  # the [simulator] table of the takes
    tracker: TrackerConfig
    gains: tuple[NDArray[np.float64], NDArray[np.float64]]

    def robot_loop(self, context: str | NDArray[np.float64] | None) -> RobotLoop:
        """The ESN, ``context`` held, and the arm as one map (see :class:`arm_esn_ctrl.dynamics.RobotLoop`)."""
        return RobotLoop.from_tracker(
            ClosedLoop.from_esn(self.esn, context),
            self.skeleton,
            self.tracker,
            self.gains,
            self.simulator["dt"],
            enforce_limits=self.simulator.get("enforce_limits", True),
            stops=self.simulator.get("stops", "projected"),
        )

    def track(
        self, start: NDArray[np.float64], context: str | None, duration: float
    ) -> tuple[Any, NDArray[np.float64]]:
        """A run from rest at ``start`` (rad), ``context`` held: its log and the system's state at every instant."""
        recorder = StateRecorder(self.esn, None if context is None else [(0.0, context)])
        warmup = self.esn.config.warmup_steps
        log = track(
            posed(self.skeleton, start),
            recorder,
            self.tracker,
            self.gains,
            period=self.esn.config.dt,
            warmup_steps=warmup,
            duration=duration,
            dt=self.simulator["dt"],
            enforce_limits=self.simulator.get("enforce_limits", True),
            stops=self.simulator.get("stops", "projected"),
        )
        return log, self.robot_loop(context).run_states(log, recorder, warmup)


def load_trained(table: dict[str, Any], tracker: dict[str, Any], analysis: dict[str, Any]) -> Trained:
    """The ESN of an ``[[esn]]`` table, read against its tasks by ``[analysis]``, with the ``[tracker]``."""
    esn_path = resolve_run_path(table["model"])
    esn = ReachingEsn.load(esn_path)
    with (esn_path.parent / "config.toml").open("rb") as f:
        demonstrations = tomllib.load(f)["demonstrations"]
    names = task_names(demonstrations)
    # Each task's takes from their own starts; a periodic task measured by [analysis]'s cycling.
    evaluation = {
        "duration": 1.0,
        "hold": 0.0,
        "start_offsets_deg": [[0.0, 0.0]],
        "curve_tolerance": analysis["curve_tolerance"],
        "cycle_periods": analysis["cycle_periods"],
        "cycle_turns": analysis["cycle_turns"],
    }
    setups = load_setups({"demonstrations": demonstrations, "esn": {"dt": esn.config.dt}, "evaluation": evaluation})
    targets = {
        name or "target": setup.target
        for name, setup in zip(names or ("",), setups, strict=True)
        if np.all(np.isfinite(setup.target))
    }
    periodic = [(setup, cycle) for setup in setups if (cycle := task_cycle(setup, evaluation)) is not None]
    first = demonstrations[0] if isinstance(demonstrations, list) else demonstrations
    with (resolve_run_path(first["run"]) / "config.toml").open("rb") as f:
        simulator = tomllib.load(f)["simulator"]
    settings = tracker_settings(tracker)
    if len(settings) != 1:
        msg = "[tracker] must give one setting"
        raise ValueError(msg)
    setting = settings[0]
    config = TrackerConfig(
        setting.law,
        setting.omega,
        tracker["acceleration_filter"],
        damping=setting.damping,
        reference_velocity=tracker.get("reference_velocity", True),
        control_period=tracker.get("control_period"),
    )
    skeleton = setups[0].skeleton
    every_demo = [q for setup in setups for q in setup.demos.values()]
    gains = setting.gains(config, skeleton, gains_posture(tracker, every_demo, esn.config.dt))
    return Trained(
        esn,
        tuple(names) or (None,),
        targets,
        periodic[0][1] if periodic else None,
        periodic[0][0] if periodic else None,
        skeleton,
        simulator,
        config,
        gains,
    )


def pair_name(key: str, context: str | None) -> str:
    """The name of a pair of an ESN and a context in file names: ``T_A``, or ``R`` for an ESN without contexts."""
    return key if context is None else f"{key}_{context}"


def grid_starts(grid: dict[str, Any]) -> NDArray[np.float64]:
    """The start postures (deg) of ``[grid]``: each joint over its range every ``step_deg``, joint 1 the fastest."""
    step = grid["step_deg"]
    first, second = (np.arange(low, high + 1e-9, step) for low, high in (grid["joint1_deg"], grid["joint2_deg"]))
    slow, fast = np.meshgrid(second, first, indexing="ij")
    return np.column_stack([fast.ravel(), slow.ravel()])


def winding(q1_deg: float) -> int:
    """Which turn joint 1 is in: 0 from -180 to 180 deg, -1 a turn below it, 1 a turn above, and so on."""
    return int(np.floor((q1_deg + 180.0) / 360.0))


def read_outcome(q: NDArray[np.float64], dt: float, trained: Trained, analysis: dict[str, Any]) -> dict[str, Any]:
    """The outcome of a run, its joint angles ``q`` every ``dt`` seconds, read from the hand at its end.

    It rests at a target (``rest <name>``, the target's task's name, or ``target`` for
    an ESN of one task) if its hand ends within ``rest_radius`` of it and its joints move
    slower than ``rest_speed_dps`` over the last second; it ``cycles`` if it cycles by
    :func:`arm_esn_ctrl.metrics.cycle_metrics` about the ESN's periodic task's curve;
    otherwise ``neither``. Then the arm's posture, winding, speed, and hand at the end,
    the hand's distance from each target, and the measures of the cycling.
    """
    hand = endpoint_positions(trained.skeleton, q)
    speed = final_speed_dps(q, dt)
    distances = {name: float(np.linalg.norm(hand[-1] - target)) for name, target in trained.targets.items()}
    cycle = trained.cycle
    cycled: dict[str, Any] = {}
    if cycle is not None:
        times = dt * np.arange(len(q), dtype=np.float64)
        measures = cycle_metrics(
            times, hand, cycle.curve, cycle.center, cycle.period, cycle.tolerance, cycle.periods, cycle.turns
        )
        cycled = {name: measures[name] for name in CYCLE_COLUMNS}
    nearest = min(distances, key=lambda name: distances[name], default=None)
    if nearest is not None and speed < analysis["rest_speed_dps"] and distances[nearest] <= analysis["rest_radius"]:
        outcome = f"rest {nearest}"
    elif cycled.get("cycles"):
        outcome = "cycles"
    else:
        outcome = "neither"
    final = np.degrees(q[-1])
    return (
        {"outcome": outcome}
        | joint_columns("final_q{j}_deg", final)
        | {
            "final_winding": winding(float(final[0])),
            "final_speed_dps": speed,
            "final_hand_x_m": float(hand[-1, 0]),
            "final_hand_y_m": float(hand[-1, 1]),
        }
        | {f"distance_{name}_m": value for name, value in distances.items()}
        | cycled
    )


@dataclass(frozen=True)
class Context:
    """What every run needs, loaded once per process."""

    trained: dict[str, Trained]
    starts: NDArray[np.float64]  # deg
    duration: float
    analysis: dict[str, Any]


_context: Context | None = None  # this process's, set by init_worker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="experiment configuration file (TOML)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="worker processes")
    args = parser.parse_args()
    config, run_dir = start_run(args.config)
    context = load_context(config)
    starts = context.starts
    pairs = [(table, c) for table in config["esn"] for c in context.trained[table["key"]].contexts]
    first = next(iter(context.trained.values()))
    print(f"{len(starts)} start postures; {len(pairs)} pairs of an ESN and a context; kp {first.gains[0]},"
          f" kd {first.gains[1]}")  # fmt: skip

    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    jobs = [(table["key"], c, i) for table, c in pairs for i in range(len(starts))]
    done: list[tuple[dict[str, Any], dict[str, NDArray[Any]]]] = []
    with ProcessPoolExecutor(
        args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=init_worker, initargs=(config,)
    ) as pool:
        for k, ((key, c, i), result) in enumerate(zip(jobs, pool.map(run_job, jobs, chunksize=4), strict=True)):
            done.append(result)
            if (k + 1) % 540 == 0:
                print(f"  {k + 1} of {len(jobs)} runs", flush=True)
            if i == len(starts) - 1:  # the pair's last run: write its files
                table = next(table for table in config["esn"] if table["key"] == key)
                write_pair(run_dir, context, table, c, done)
                done = []
    print(f"\nWrote the results to {run_dir}")


def load_context(config: dict[str, Any]) -> Context:
    """The ESNs and what their runs are read against, and the start postures."""
    analysis = config["analysis"]
    trained = {table["key"]: load_trained(table, config["tracker"], analysis) for table in config["esn"]}
    return Context(trained, grid_starts(config["grid"]), float(config["evaluation"]["duration"]), analysis)


def init_worker(config: dict[str, Any]) -> None:
    global _context
    _context = load_context(config)


def run_job(job: tuple[str, str | None, int]) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """One run in this worker."""
    assert _context is not None
    return run_start(_context, *job)


def run_start(context: Context, key: str, held: str | None, i: int) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """The run of ESN ``key``, the context ``held``, from start posture ``i``: its row and its arrays."""
    trained, duration = context.trained[key], context.duration
    dt = trained.esn.config.dt
    start = np.radians(context.starts[i])
    log, states = trained.track(start, held, duration)
    q = task_joint_angles(log, dt, duration)
    reference = task_joint_angles(log, dt, duration, channel="q_ref")
    torque = task_joint_angles(log, dt, duration, channel="tau")
    task = log.times >= 0.0
    speed = np.degrees(np.linalg.norm(log.channel("dq").reshape(len(log.times), -1)[task], axis=1))
    row = (
        {"start": i}
        | joint_columns("q{j}_deg", context.starts[i])
        | read_outcome(q, dt, trained, context.analysis)
        | joint_columns("peak_tau{j}_nm", np.abs(torque).max(axis=0))
        | {"peak_speed_dps": float(speed.max())}
    )
    n = trained.esn.config.n_neurons
    arrays = {
        "q": q.astype(np.float32),
        "q_ref": reference.astype(np.float32),
        "tau": torque.astype(np.float32),
        "start_states": states[0, :n].copy(),
        "final_states": states[-1].copy(),
    }
    return row, arrays


def write_pair(
    run_dir: Path,
    context: Context,
    table: dict[str, Any],
    held: str | None,
    results: list[tuple[dict[str, Any], dict[str, NDArray[Any]]]],
) -> None:
    """Write a pair's files and print what its runs come to."""
    name = pair_name(table["key"], held)
    rows = [row for row, _ in results]
    write_csv(run_dir / f"starts_{name}.csv", rows)
    dt = context.trained[table["key"]].esn.config.dt
    arrays: dict[str, Any] = {key: np.array([a[key] for _, a in results]) for key in results[0][1]}
    np.savez_compressed(
        run_dir / f"runs_{name}.npz",
        times=dt * np.arange(round(context.duration / dt) + 1),
        start_q_deg=context.starts,
        **arrays,
    )
    print(f"{table['label']}{'' if held is None else f', context {held}'} ({table['model']}):")
    print_outcomes(rows)
    torque = np.array([max(row["peak_tau1_nm"], row["peak_tau2_nm"]) for row in rows])
    print(f"  largest joint torque median {np.median(torque):.1f} N m (max {torque.max():.1f})")


def print_outcomes(rows: list[dict[str, Any]]) -> None:
    """Print how many runs come to each outcome, those at rest by the winding of joint 1."""
    outcomes = [row["outcome"] for row in rows]
    for outcome in sorted(set(outcomes)):
        group = [row for row in rows if row["outcome"] == outcome]
        text = f"  {outcome}: {len(group)}"
        if outcome.startswith("rest"):
            windings = [row["final_winding"] for row in group]
            text += " (winding " + ", ".join(f"{w}: {windings.count(w)}" for w in sorted(set(windings))) + ")"
        print(text)


if __name__ == "__main__":
    main()
