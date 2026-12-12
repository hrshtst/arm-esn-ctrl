# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""Sweep ESN hyperparameters by how the robot follows the taught path with each ESN (Stage 2).

    uv run python experiments/sweep_robot_esn.py experiments/manual_demonstration_v2_robot_tracking/<sweep>.toml

The configuration holds the ``[demonstrations]`` and ``[esn]`` tables of
``experiments/autonomous_esn.py``; a ``[sweep]`` table, which lists values for one
to three of the ``[esn]`` hyperparameters, as in ``experiments/sweep_esn.py``; the
``[tracker]`` table of ``experiments/robot_esn.py``; and an ``[evaluation]`` table:
the run's duration, the hold, and the start postures. ``[sweep]`` may list more
hyperparameters than three; the heatmaps are then left out. With ``[[settings]]``
tables, a list of chosen settings that each give the same other hyperparameters, each
of them is tried with every combination of ``[sweep]``, such as with every seed, and
no heatmap is drawn. Every combination of the
swept values is trained on the demonstrations and generates the reference of the
simulated arm from every start posture, with every tracker setting, as the ESN arm
of ``robot_esn.py`` does: undisturbed, or pushed and blocked by the optional
``[disturbance]`` table or ``[[disturbance]]`` tables of ``robot_esn.py``, with the
``effort_window``, the ``return_tolerance``, the ringing's cutoff and window, and the
``following_window`` of its ``[evaluation]``.

The combinations are ranked by

1. their failed runs: runs that never arrive, that leave the goal during the hold
   window, or that end before the whole window (the fewest first);
2. the worst path RMSE of their runs from the taught motion, regardless of timing
   (``taught_path_rmse_m``; see :func:`arm_esn_ctrl.metrics.path_rmse`), the
   smallest first: arriving late or moving slowly costs nothing.

The run directory receives:

- ``sweep.csv``: one row per combination: its hyperparameters, its failed runs,
  the worst and the mean path RMSE of its runs, their latest arrival, and the
  hand's largest distance from the target at the end of a run, then, for
  each tracker setting from the first start posture, the path RMSE of the arm and
  of its reference (what the ESN generates), the RMS distance of the hand from the
  taught hand at equal times, the arrival time, the first step, the detour beyond
  the start, and the peak torque;
- with disturbances, also in ``sweep.csv``: the runs whose hand is not back on the
  taught hand path after a disturbance (within the return tolerance, before the
  next disturbance or the end of the run), the latest return over the runs and
  disturbances, and the hand's farthest distance from the path after one; then,
  for each tracker setting from the first start posture, each disturbance's
  ``reference_lead``, ``off_path_m``, ``return_time_s``, ``end_gap_deg``,
  ``ringing_m``, and ``following_gain`` (see ``robot_esn.arm_metrics``), and the peak
  disturbance force;
- ``runs.csv``: the metrics of every run (see ``robot_esn.arm_metrics``);
- ``sweep.png``, with two or three swept hyperparameters: heatmaps of the worst
  path RMSE, the failed runs, and the latest arrival, and with disturbances, of the
  runs not back on the path, the latest return, and the farthest from the path.

With ``seed`` among the swept keys, the other swept values make the settings, each
tried with every seed (a random reservoir; see :mod:`arm_esn_ctrl.sweeps`), and the
run directory also receives:

- ``seeds.csv``: one row per setting, over its seeds: the seeds with a failed run,
  the median, mean, standard deviation, smallest, and largest worst path RMSE, the
  median latest arrival, and the largest distance from the target at the end;
  with disturbances, also the seeds with a run not back on the path, the median
  latest return, and the median farthest distance from the path;
- ``seeds.png``, with two other swept hyperparameters: heatmaps of the median
  worst path RMSE, the seeds with a failed run, the largest final distance, and
  the median latest arrival.

With a ``[ranking]`` table of ``by = "detour_ratio"``, the settings are scored
instead by how many of their runs arrive and hold, the most first, then by the
median detour ratio of their runs that arrive, the smallest first (see
:func:`arm_esn_ctrl.sweeps.score_settings`): how directly the hand goes to the
goal, whatever the take's path. The run directory then also receives
``scores.csv``: one row per setting, the best first, with its typical seed when
the seed is swept; and ``sweep.csv`` gives each combination's median detour ratio.

With ``[[demonstrations]]`` tables in place of ``[demonstrations]``, one per task
as in ``autonomous_esn.py``, every combination's ESN is trained on the
demonstrations of all the tasks, each with its task's context (see
:mod:`arm_esn_ctrl.esn`; ``context_scaling`` is swept as any other
hyperparameter). As in ``robot_esn.py``, it then runs each task from that task's
start postures with that task's context from the warm-up on, and the runs are
measured against that task's target and takes. ``[evaluation]``, but for a task's
own keys (below), and the disturbances apply to every task alike, a push placed by
its ``way`` along that task's taught motion each run starts from. Joint PD's gains
are the same for every task: set where the take of ``gains_from`` ends, or else at
the mean of where the takes of all the tasks end. A combination's failed runs, its scores,
and their summaries are over the runs of all its tasks, and its columns of each
tracker setting are from the first task's first start posture. ``runs.csv`` then
has a ``task`` column, the task's name, and ``scores.csv`` a column of each
task's holding runs, ``holding_runs_<task>``, which shows a setting that fails
one target.

``[evaluation.tasks.<task>]`` tables give a task keys of its own in place of
``[evaluation]``'s, such as its ``duration``, its ``start_offsets_deg``, and its
``extra_starts`` (see :func:`arm_esn_ctrl.autonomous.task_evaluations`): each task's
runs then last as long, and start from where, its own evaluation says.

A periodic task (a ``[task]`` of type ``periodic_curve``, taught by one take) is
measured as in ``robot_esn.py``, from its curve: a run fails if it does not cycle (see
:func:`arm_esn_ctrl.metrics.cycle_metrics`), ``runs.csv`` has the cycle measures,
and ``sweep.csv`` gives each combination's runs that cycle and their median curve
RMS. With a ``[ranking]`` table of ``by = "curve_rms_m"``, the settings are scored by
how many of their runs cycle, the most first, then by the median curve RMS of those
runs, the smallest first (see :func:`arm_esn_ctrl.sweeps.score_cycles`), into
``scores.csv`` as above.

A periodic task may be swept with reaches, each a ``[[demonstrations]]`` table. A
reach's run then fails if it does not arrive and hold, and a periodic task's if it
does not cycle; ``runs.csv`` has a row for every run, a periodic task's cycle measures
empty in a reach's rows, and ``sweep.csv`` gives the latest arrival, the largest
final distance, and the median detour ratio over the reaches' runs alone, and the runs
that cycle and their median curve RMS over the periodic tasks' runs. With a
``[ranking]`` table of ``by = "worse_rank"``, the settings are scored by how many of
their runs pass, then by the worse of two ranks among the settings with as many, by
the median detour ratio of the reaches' runs that arrive and by the median curve RMS
of the periodic tasks' runs that cycle, then by the better (see
:func:`arm_esn_ctrl.sweeps.score_tasks`), into ``scores.csv`` as above.

With ``--workers``, the combinations are spread over that many processes, each
computing with one thread; their results are the same as in one process.

The runs are not saved. To look at one combination, copy its values into a
configuration for ``autonomous_esn.py`` and run its ESN with ``robot_esn.py``.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
import tomllib
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from robot_esn import (
    FOLLOWING_WINDOW,
    RETURN_TOLERANCE,
    Setting,
    arm_metrics,
    per_disturbance,
    posed,
    push_aim,
    ringing_settings,
    tracker_settings,
)
from sweep_esn import plot_sweep

from arm_esn_ctrl.autonomous import (
    Cycle,
    Setup,
    demonstration_tables,
    load_setups,
    task_cycle,
    task_evaluations,
    task_names,
    training_set,
)
from arm_esn_ctrl.demonstrations import endpoint_positions
from arm_esn_ctrl.disturbances import (
    check_recorded_arm,
    disturbance_spans,
    keep_recorded_logs,
    make_disturbance,
    placed,
    recorded_evaluation,
)
from arm_esn_ctrl.esn import EsnConfig, ReachingEsn
from arm_esn_ctrl.metrics import distances_to_path
from arm_esn_ctrl.storage import resolve_run_path, start_run
from arm_esn_ctrl.sweeps import score_cycles, score_settings, score_tasks, summarize_seeds, sweep_combinations
from arm_esn_ctrl.tracking import (
    EsnSource,
    ReferenceSource,
    TrackerConfig,
    gains_posture,
    nearest_demonstration,
    task_joint_angles,
    track,
)

# The heatmaps: metric column in sweep.csv, title, factor to its display unit, and logarithmic colors.
MAPS = [
    ("worst_path_rmse_m", "Worst path RMSE from the taught motion (mm)", 1000.0, True),
    ("failures", "Failed runs: never arrive, leave the goal, or hold too short", 1.0, False),
    ("latest_arrival_s", "Latest arrival (s)", 1.0, False),
]
# More heatmaps with disturbances, as MAPS.
DISTURBANCE_MAPS = [
    ("unreturned", "Runs not back on the path after a disturbance (of {runs})", 1.0, False),
    ("latest_return_s", "Latest return to the path after a disturbance (s)", 1.0, False),
    ("worst_off_path_m", "Farthest from the path after a disturbance (mm)", 1000.0, True),
]
# The heatmaps of seeds.png, as MAPS: each setting over its seeds.
SEED_MAPS = [
    ("median_worst_path_rmse_m", "Median over the seeds of the worst path RMSE (mm)", 1000.0, True),
    ("failing_seeds", "Seeds with a failed run (of {seeds})", 1.0, False),
    ("worst_final_distance_m", "Largest distance from the target at the end (mm)", 1000.0, True),
    ("median_latest_arrival_s", "Median over the seeds of the latest arrival (s)", 1.0, False),
]
# More heatmaps of seeds.png with disturbances, as MAPS.
SEED_DISTURBANCE_MAPS = [
    ("unreturned_seeds", "Seeds with a run not back on the path (of {seeds})", 1.0, False),
    ("median_latest_return_s", "Median over the seeds of the latest return (s)", 1.0, False),
]
MAPPED = (2, 3)  # how many swept hyperparameters the heatmaps can show
# What sweep.csv gives for each tracker setting, from the first start posture: its column, and the run's metric.
PER_SETTING = {
    "path_rmse_m": "taught_path_rmse_m",
    "reference_path_rmse_m": "reference_path_rmse_m",
    "tip_error_m": "taught_tip_error_m",
    "arrival_time_s": "arrival_time_s",
    "first_step_m": "first_step_m",
    "detour_m": "detour_m",
    "peak_torque_nm": "peak_torque_nm",
}


@dataclass(frozen=True)
class Context:
    """What every combination's runs need, loaded once per process.

    The setups, the evaluations, the cycles, the simulators, the disturbances, and their
    spans are each task's, in the order of the tasks: one for a single
    ``[demonstrations]`` table.
    """

    config: dict[str, Any]
    names: tuple[str, ...]  # the tasks' names; none for a single [demonstrations] table
    setups: list[Setup]
    evaluations: list[dict[str, Any]]  # each task's [evaluation] (see task_evaluations)
    cycles: list[Cycle | None]  # what a periodic task's runs are measured against; none for a reach
    simulators: list[dict[str, Any]]
    settings: list[Setting]
    trackers: dict[str, tuple[TrackerConfig, tuple[NDArray[np.float64], NDArray[np.float64]]]]
    spans: list[tuple[float, float]]  # when each disturbance acts in the runs from the first task's first start posture
    # Each task's disturbance of each start posture, its pushes placed along the taught motion, and when each acts.
    disturbances: list[list[Any]]
    start_spans: list[list[list[tuple[float, float]]]]


_context: Context | None = None  # this process's, set by init_worker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="sweep configuration file (TOML)")
    parser.add_argument(
        "--workers", type=int, default=1, help="worker processes, of one thread each (default 1: in this process)"
    )
    args = parser.parse_args()

    config, run_dir = start_run(args.config)
    sweep: dict[str, list[Any]] = config.get("sweep", {})
    listed: list[dict[str, Any]] | None = config.get("settings")
    swept = [*(listed[0] if listed else {}), *sweep]  # the hyperparameters that differ between combinations
    ranking = config.get("ranking", {}).get("by")
    scorers = {"detour_ratio": score_settings, "curve_rms_m": score_cycles, "worse_rank": score_tasks}
    if ranking is not None and ranking not in scorers:
        msg = f'[ranking] by must be "detour_ratio", "curve_rms_m", or "worse_rank", not {ranking!r}'
        raise ValueError(msg)
    context = sweep_context(config)
    disturbance = config.get("disturbance")
    check_recorded_arm(disturbance, context.setups[0].skeleton)
    keep_recorded_logs(disturbance, run_dir)
    settings, spans = context.settings, context.spans
    tasks = f" of {len(context.names)} tasks ({', '.join(context.names)})" if context.names else ""
    durations = [float(evaluation["duration"]) for evaluation in context.evaluations]
    lasting = f"{durations[0]:g} s runs"
    if len(set(durations)) > 1:
        lasting = "runs of " + ", ".join(f"{d:g} s ({name})" for d, name in zip(durations, context.names, strict=True))
    print(
        f"{sum(len(setup.starts) for setup in context.setups)} start postures{tasks}, {len(settings)} tracker settings"
        f" ({', '.join(setting.label for setting in settings)}), {lasting}"
    )
    print(f"Disturbance: {disturbance or 'none'}")
    periodic = [cycle is not None for cycle in context.cycles]
    # A combination's runs of the periodic tasks.
    loops = len(settings) * sum(
        len(setup.starts) for setup, cyclic in zip(context.setups, periodic, strict=True) if cyclic
    )

    combinations = sweep_combinations(sweep, listed)
    rows, run_rows = [], []
    if args.workers == 1:
        results: Iterable[tuple[dict[str, Any], list[dict[str, Any]]]] = (
            sweep_combination(context, combination) for combination in combinations
        )
        pool = None
    else:
        # Many processes of one thread each, rather than threads that the processes would contend for.
        os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
        pool = ProcessPoolExecutor(
            args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=init_worker, initargs=(config,)
        )
        results = pool.map(sweep_job, combinations)
    for k, (combination, (row, runs)) in enumerate(zip(combinations, results, strict=True)):
        rows.append(row)
        run_rows += [combination | run for run in runs]
        values = ", ".join(f"{name}={value:g}" for name, value in combination.items())
        arrivals = ", ".join(f"{row[f'{setting.name}_arrival_time_s']:.2f} s" for setting in settings)
        returns = f"; {row['unreturned']} not back, latest return {row['latest_return_s']:.2f} s" if spans else ""
        if all(periodic):  # a periodic task's runs cycle or not
            print(
                f"[{k + 1:3d}/{len(combinations)}] {values}: {row['cycling_runs']} of {row['runs']} runs cycle;"
                f" median curve RMS {1000 * row['median_curve_rms_m']:6.2f} mm{returns}",
                flush=True,
            )
            continue
        cycling = ""
        if any(periodic):  # and the reaches' arrive or not
            cycling = (
                f"; {row['cycling_runs']} of the {loops} periodic runs cycle,"
                f" median curve RMS {1000 * row['median_curve_rms_m']:6.2f} mm"
            )
        print(
            f"[{k + 1:3d}/{len(combinations)}] {values}: {row['failures']} of {row['runs']} runs fail{cycling};"
            f" worst path RMSE {1000 * row['worst_path_rmse_m']:6.1f} mm; arrival {arrivals}{returns}",
            flush=True,
        )
    if pool is not None:
        pool.shutdown()

    tables = {"sweep.csv": rows, "runs.csv": run_rows}
    names = [name for name in swept if name != "seed"]  # the settings, each tried with every seed
    if "seed" in sweep:
        tables["seeds.csv"] = summarize_seeds(rows, names)
    if ranking:
        tables["scores.csv"] = scorers[ranking](run_rows, names)
    for name, table in tables.items():
        with (run_dir / name).open("w", newline="") as f:
            # Every row's columns, in the order they first come: a reach's run lacks a periodic task's measures.
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for row in table for key in row)))
            writer.writeheader()
            writer.writerows(table)
    if not any(periodic):  # a periodic task's runs neither arrive nor hold
        print_ranking(rows, swept, settings)
    if ranking == "curve_rms_m":
        print_cycle_scores(tables["scores.csv"], names)
    elif ranking == "worse_rank":
        print_task_scores(tables["scores.csv"], names)
    elif ranking:
        print_scores(tables["scores.csv"], names)
    if len(sweep) in MAPPED and not listed:
        maps = [
            (metric, label.format(runs=rows[0]["runs"]), factor, log)
            for metric, label, factor, log in MAPS + (DISTURBANCE_MAPS if spans else [])
        ]
        tops = {"unreturned": float(rows[0]["runs"])}
        title = f"ESN sweep on the robot: {args.config.stem}"
        plot_sweep(rows, sweep, maps, title, tops).savefig(run_dir / "sweep.png", dpi=150)
    if "seed" in sweep:
        if not any(periodic):
            print_seed_ranking(tables["seeds.csv"], names)
        if len(names) in MAPPED and not listed:
            seeds = len(sweep["seed"])
            maps = [
                (metric, label.format(seeds=seeds), factor, log)
                for metric, label, factor, log in SEED_MAPS + (SEED_DISTURBANCE_MAPS if spans else [])
            ]
            title = f"ESN sweep on the robot over {seeds} seeds: {args.config.stem}"
            tops = {"failing_seeds": float(seeds), "unreturned_seeds": float(seeds)}
            plot_sweep(tables["seeds.csv"], {name: sweep[name] for name in names}, maps, title, tops).savefig(
                run_dir / "seeds.png", dpi=150
            )
    print(f"\nWrote the results to {run_dir}")


def sweep_context(config: dict[str, Any]) -> Context:
    """What every combination's runs need, from the sweep's configuration."""
    disturbance = config.get("disturbance")
    # Under a recorded disturbance, the runs start from its log's start posture, with an arm like its log's.
    evaluation = recorded_evaluation(config["evaluation"], disturbance)
    # One setup per task, each with its own target, start postures, and takes, and its own evaluation.
    setups = load_setups(
        {"demonstrations": config["demonstrations"], "esn": {"dt": config["esn"]["dt"]}, "evaluation": evaluation}
    )
    evaluations = task_evaluations(evaluation, task_names(config["demonstrations"]))
    # What a periodic task's runs are measured against; none for a reach.
    cycles = [task_cycle(setup, each) for setup, each in zip(setups, evaluations, strict=True)]
    simulators = []
    for table in demonstration_tables(config["demonstrations"]):
        with (resolve_run_path(table["run"]) / "config.toml").open("rb") as f:
            simulators.append(tomllib.load(f)["simulator"])
    tracker = config["tracker"]
    settings = tracker_settings(tracker)
    # Where joint PD's gains are set: where the reaches of every task end, or the take of [tracker]'s gains_from.
    every_demo = [q for setup in setups for q in setup.demos.values()]
    end_posture = gains_posture(tracker, every_demo, config["esn"]["dt"])
    disturbances = [
        [
            placed(
                disturbance,
                setup.demo_hands[nearest_demonstration(start.q, setup.demos)],
                setup.target,
                config["esn"]["dt"],
            )
            for start in setup.starts
        ]
        for setup in setups
    ]
    start_spans = [[disturbance_spans(each) for each in task] for task in disturbances]
    trackers = {}
    for setting in settings:
        tracker_config = TrackerConfig(
            setting.law,
            setting.omega,
            tracker["acceleration_filter"],
            damping=setting.damping,
            reference_velocity=tracker.get("reference_velocity", True),
            control_period=tracker.get("control_period"),
            mass_matrix=tracker.get("mass_matrix", False),
        )
        trackers[setting.name] = (tracker_config, setting.gains(tracker_config, setups[0].skeleton, end_posture))
    return Context(
        config,
        task_names(config["demonstrations"]),
        setups,
        evaluations,
        cycles,
        simulators,
        settings,
        trackers,
        start_spans[0][0],
        disturbances,
        start_spans,
    )


def init_worker(config: dict[str, Any]) -> None:
    """Load this process's context."""
    global _context
    _context = sweep_context(config)


def sweep_job(combination: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one combination in this worker."""
    assert _context is not None
    return sweep_combination(_context, combination)


def sweep_combination(context: Context, combination: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Train the ESN of ``combination`` and run it from every start posture with every tracker setting.

    An ESN of several tasks is trained on the demonstrations of every task, each with
    its task's context, and runs every task in turn (see :func:`task_runs`).

    Returns its row of ``sweep.csv`` and its runs' metrics, one dict a run.
    """
    esn = ReachingEsn(EsnConfig(**(context.config["esn"] | combination)))
    trajectories, contexts = training_set(context.setups, context.names)
    esn.fit(trajectories, contexts, context.names or None)
    runs = []
    for task in range(len(context.setups)):
        source = EsnSource(esn, [(0.0, task)] if context.names else None)
        runs += task_runs(context, source, task, esn.config.dt, esn.config.warmup_steps)
    summary = summarize(runs, context.settings, len(context.spans))
    periodic = any(cycle is not None for cycle in context.cycles)
    return combination | summary | (summarize_cycles(runs) if periodic else {}), runs


def task_runs(
    context: Context, source: ReferenceSource, task: int, period: float, warmup_steps: int
) -> list[dict[str, Any]]:
    """Run a reference ``source`` from every start posture of the task ``task`` with every tracker setting.

    The source, such as the trained ESN with that task's context from the warm-up on,
    gives a posture every ``period`` (s), after a warm-up of ``warmup_steps`` periods.
    Its runs last as long as that task's evaluation says and are measured against that
    task's target and takes, or its curve; of several tasks, each run then has the
    task's name as its ``task``. Returns the runs' metrics, one dict a run.
    """
    setup, simulator, settings = context.setups[task], context.simulators[task], context.settings
    evaluation, cycle = context.evaluations[task], context.cycles[task]
    duration = float(evaluation["duration"])
    window = evaluation.get("effort_window", [0.0, duration])
    tolerance = evaluation.get("return_tolerance", RETURN_TOLERANCE)
    ringing = ringing_settings(evaluation)
    following = evaluation.get("following_window", FOLLOWING_WINDOW)
    runs = []
    for setting in settings:
        tracker_config, gains = context.trackers[setting.name]
        for i, start in enumerate(setup.starts):
            log = track(
                posed(setup.skeleton, start.q),
                source,
                tracker_config,
                gains,
                period=period,
                warmup_steps=warmup_steps,
                duration=duration,
                dt=simulator["dt"],
                enforce_limits=simulator.get("enforce_limits", True),
                stops=simulator.get("stops", "projected"),
                external_force=make_disturbance(
                    context.disturbances[task][i],
                    endpoint_positions(setup.skeleton, start.q[np.newaxis])[0],
                    push_aim(setup, cycle),
                    dt=simulator["dt"],
                ),
            )
            metrics = arm_metrics(
                log,
                i,
                setup,
                period,
                window,
                context.start_spans[task][i],
                tolerance,
                ringing,
                following,
                cycle,
            )
            hand = endpoint_positions(setup.skeleton, task_joint_angles(log, period, duration))
            failed = not metrics["success"] or metrics["hold_observed_s"] < setup.hold - 1e-9
            if cycle is not None:  # a periodic task's run fails if it does not cycle
                failed = not metrics["cycles"]
            runs.append(
                ({"task": context.names[task]} if context.names else {})
                | {"setting": setting.name, "start": i, "origin": start.origin}
                | metrics
                | {"detour_m": detour(hand, setup.demo_hands[nearest_demonstration(start.q, setup.demos)])}
                | {"failed": failed}
            )
    return runs


def detour(hand: NDArray[np.float64], taught_hand: NDArray[np.float64], every: int = 5) -> float:
    """How much farther from the taught hand path the hand strays than where it started (m).

    As ``sweep_esn.detour``: both paths are compared every ``every`` samples.
    """
    distances = distances_to_path(hand[::every], taught_hand[::every])
    return float(distances.max() - distances[0])


def summarize(runs: list[dict[str, Any]], settings: list[Setting], disturbances: int) -> dict[str, Any]:
    """A combination's failed runs, path RMSE, latest arrival, and median detour ratio; then each setting's first run.

    The path RMSE is the worst and the mean over its runs, and the detour ratio's
    median is over its runs that arrive (NaN if none does). With several tasks, its
    runs are those of all of them, and each setting's first run is the first task's.
    The latest arrival, the largest final distance, and the median detour ratio are
    over the runs of reaches alone: a periodic task's runs, those with ``cycles``,
    have no target (NaN if every run is a periodic task's).

    With ``disturbances`` (how many), also its runs not back on the path after one,
    the latest return, and the farthest from the path, and each setting's first run
    under each disturbance.
    """
    nan = float("nan")
    path_rmse = [run["taught_path_rmse_m"] for run in runs]
    reaches = [run for run in runs if "cycles" not in run]
    arrivals = [run["arrival_time_s"] for run in reaches]
    ratios = [run["detour_ratio"] for run in reaches]  # NaN for a run that never arrives
    summary: dict[str, Any] = {
        "runs": len(runs),
        "failures": sum(run["failed"] for run in runs),
        "worst_path_rmse_m": float(np.max(path_rmse)),
        "mean_path_rmse_m": float(np.mean(path_rmse)),
        "latest_arrival_s": float(np.max(arrivals)) if reaches and np.all(np.isfinite(arrivals)) else nan,
        "worst_final_distance_m": float(np.max([run["final_distance_m"] for run in reaches])) if reaches else nan,
        "median_detour_ratio": float(np.nanmedian(ratios)) if np.any(np.isfinite(ratios)) else nan,
    }
    columns = dict(PER_SETTING)
    if disturbances:
        returns = np.array([[run[name] for name in per_disturbance("return_time_s", disturbances)] for run in runs])
        farthest = [run[name] for run in runs for name in per_disturbance("off_path_m", disturbances)]
        summary |= {
            "unreturned": int(np.sum(~np.all(np.isfinite(returns), axis=1))),
            "latest_return_s": float(returns.max()) if np.all(np.isfinite(returns)) else float("nan"),
            "worst_off_path_m": float(np.max(farthest)),
        }
        for metric in ("reference_lead", "off_path_m", "return_time_s", "end_gap_deg", "ringing_m", "following_gain"):
            columns |= {name: name for name in per_disturbance(metric, disturbances)}
        columns["peak_external_force_n"] = "peak_external_force_n"
    for setting in settings:
        first = next(run for run in runs if run["setting"] == setting.name and run["start"] == 0)
        summary |= {f"{setting.name}_{column}": first[metric] for column, metric in columns.items()}
    return summary


def summarize_cycles(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """A combination with a periodic task: its runs that cycle, and their median curve RMS (NaN if none does).

    The runs of a periodic task are those with ``cycles``; a reach's are left out.
    """
    cycling = [run["curve_rms_m"] for run in runs if run.get("cycles")]
    return {
        "cycling_runs": len(cycling),
        "median_curve_rms_m": float(np.median(cycling)) if cycling else float("nan"),
    }


def print_ranking(rows: list[dict[str, Any]], names: list[str], settings: list[Setting], count: int = 10) -> None:
    """Print the combinations with the fewest failed runs, then the smallest worst path RMSE."""
    ranked = sorted(rows, key=lambda r: (r["failures"], r["worst_path_rmse_m"]))
    succeeding = sum(r["failures"] == 0 for r in rows)
    print(f"\n{succeeding} of {len(rows)} combinations arrive and hold in every run.")
    print("The fewest failed runs, then the smallest worst path RMSE from the taught motion:")
    for r in ranked[:count]:
        values = ", ".join(f"{name}={r[name]:g}" for name in names)
        details = "; ".join(
            f"{setting.label}: path RMSE {1000 * r[f'{setting.name}_path_rmse_m']:.1f} mm"
            f" (reference {1000 * r[f'{setting.name}_reference_path_rmse_m']:.1f} mm),"
            f" tip error {1000 * r[f'{setting.name}_tip_error_m']:.0f} mm,"
            f" arrival {r[f'{setting.name}_arrival_time_s']:.2f} s"
            for setting in settings
        )
        print(
            f"  {values}: {r['failures']} of {r['runs']} fail, worst path RMSE {1000 * r['worst_path_rmse_m']:.1f} mm"
            f" | {details}"
        )


def print_scores(scores: list[dict[str, Any]], names: list[str], count: int = 10) -> None:
    """Print the settings with the most runs that arrive and hold, then the smallest median detour ratio."""
    print("\nThe most runs that arrive and hold, then the smallest median detour ratio of the runs that arrive:")
    for score in scores[:count]:
        values = ", ".join(f"{name}={score[name]:g}" for name in names)
        seed = f"; typical seed {score['typical_seed']}" if "typical_seed" in score else ""
        print(
            f"  {values}: {score['holding_runs']} of {score['runs']} hold,"
            f" median detour ratio {score['median_detour_ratio']:.4f}{seed}"
        )


def print_cycle_scores(scores: list[dict[str, Any]], names: list[str], count: int = 10) -> None:
    """Print the settings with the most runs that cycle, then the smallest median curve RMS of those runs."""
    print("\nThe most runs that cycle, then the smallest median curve RMS of the runs that cycle:")
    for score in scores[:count]:
        values = ", ".join(f"{name}={score[name]:g}" for name in names)
        seed = f"; typical seed {score['typical_seed']}" if "typical_seed" in score else ""
        print(
            f"  {values}: {score['cycling_runs']} of {score['runs']} cycle,"
            f" median curve RMS {1000 * score['median_curve_rms_m']:.2f} mm{seed}"
        )


def print_task_scores(scores: list[dict[str, Any]], names: list[str], count: int = 10) -> None:
    """Print the settings with the most runs that pass, then the worse and the better of their two ranks."""
    print(
        "\nThe most runs that pass, then, among settings with as many, the worse and then the better of two ranks:"
        " by the median detour ratio of the reaches' runs that arrive and by the median curve RMS of the periodic"
        " runs that cycle"
    )
    for score in scores[:count]:
        values = ", ".join(f"{name}={score[name]:g}" for name in names)
        tasks = ", ".join(
            f"{key.removeprefix('passing_runs_')} {score[key]}" for key in score if key.startswith("passing_runs_")
        )
        seed = f"; typical seed {score['typical_seed']}" if "typical_seed" in score else ""
        print(
            f"  {values}: {score['passing_runs']} of {score['runs']} pass ({tasks}),"
            f" median detour ratio {score['median_detour_ratio']:.4f} (rank {score['detour_ratio_rank']}),"
            f" median curve RMS {1000 * score['median_curve_rms_m']:.2f} mm (rank {score['curve_rms_rank']}){seed}"
        )


def print_seed_ranking(rows: list[dict[str, Any]], names: list[str], count: int = 10) -> None:
    """Print the settings whose every seed arrives and holds, by their median worst path RMSE over the seeds."""
    holding = sorted((r for r in rows if r["failing_seeds"] == 0), key=lambda r: r["median_worst_path_rmse_m"])
    print(f"\n{len(holding)} of {len(rows)} settings arrive and hold in every run with all {rows[0]['seeds']} seeds.")
    print("The smallest median worst path RMSE over the seeds:")
    for r in holding[:count]:
        values = ", ".join(f"{name}={r[name]:g}" for name in names)
        returns = ""
        if "unreturned_seeds" in r:
            returns = (
                f"; {r['unreturned_seeds']} seeds not back on the path,"
                f" median latest return {r['median_latest_return_s']:.2f} s"
            )
        print(
            f"  {values}: median {1000 * r['median_worst_path_rmse_m']:.2f} mm,"
            f" mean {1000 * r['mean_worst_path_rmse_m']:.2f} +- {1000 * r['sd_worst_path_rmse_m']:.2f} mm,"
            f" {1000 * r['min_worst_path_rmse_m']:.2f} to {1000 * r['max_worst_path_rmse_m']:.2f} mm;"
            f" median latest arrival {r['median_latest_arrival_s']:.2f} s;"
            f" farthest from the target at the end {1000 * r['worst_final_distance_m']:.1f} mm{returns}"
        )


if __name__ == "__main__":
    main()
