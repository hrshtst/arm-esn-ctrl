# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""Search a baseline's hyperparameters, a DMP's or SEDS's, by how the robot does its task with it.

    uv run python experiments/sweep_baselines.py \
        experiments/manual_demonstration_v2_baselines/<search>.toml --workers 30

A baseline takes the ESN's place as the reference generator of the simulated arm, as
the arms ``dmp`` and ``seds`` of ``experiments/robot_esn.py`` do. The configuration
holds the ``[demonstrations]`` table, or the ``[[demonstrations]]`` tables of several
tasks, the ``[tracker]``, the ``[evaluation]``, and the ``[ranking]`` of
``experiments/sweep_robot_esn.py``, as a task's ESN search had them; a ``[reference]``
table, the period ``dt`` (s) at which the baseline gives a posture and the ``warmup``
(s) through which it gives the start posture, the ESN's; a ``[baseline]`` table; and a
``[sweep]`` table, which lists values for the baseline's hyperparameters.

``[baseline]`` names the baseline's ``arm``, ``"dmp"`` or ``"seds"``, and, of a DMP,
its ``form``, ``"discrete"`` for a reach or ``"rhythmic"`` for a periodic task. Its
other keys are kept in every combination, such as SEDS's ``shift_deg`` or a discrete
DMP's ``feedback``. Every combination of ``[sweep]``'s values, the last varying
fastest, completes the baseline's table of ``robot_esn.py`` (its ``[dmp]`` table's
``discrete`` or ``rhythmic`` table, or its ``[seds]`` table; see ``robot_esn.dmp_models`` and
``robot_esn.seds_models``): the baseline is fitted to each task's takes and runs each
task from that task's start postures with that task's context, undisturbed or under
the configuration's disturbances, with every tracker setting.

Its runs are measured and fail as in ``sweep_robot_esn.py``: a reach's if it does not
arrive and hold, a periodic task's if it does not cycle. The combinations are scored
by ``[ranking]``'s ``by``, as that script scores them: ``"detour_ratio"`` by how many
runs arrive and hold, then by the median detour ratio of the runs that arrive (see
:func:`arm_esn_ctrl.sweeps.score_settings`), ``"curve_rms_m"`` by how many cycle, then
by the median curve RMS of those (see :func:`arm_esn_ctrl.sweeps.score_cycles`).
Combinations that score alike keep the sweep's order: list the fewest basis functions
or components first.

The run directory receives:

- ``scores.csv``: one row per combination, the best first;
- ``runs.csv``: the metrics of every run (see ``robot_esn.arm_metrics``), with its
  combination's values;
- ``sweep.csv``: one row per combination, its failed runs and the summaries of
  ``sweep_robot_esn.py``.

With ``--workers``, the combinations are spread over that many processes, each
computing with one thread; their results are the same as in one process. The runs
are not saved: to look at one combination, give its values to ``robot_esn.py``'s
``[dmp]`` or ``[seds]`` table.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from robot_esn import dmp_models, seds_models
from sweep_robot_esn import (
    Context,
    print_cycle_scores,
    print_scores,
    summarize,
    summarize_cycles,
    sweep_context,
    task_runs,
)

from arm_esn_ctrl.storage import start_run
from arm_esn_ctrl.sweeps import score_cycles, score_settings, sweep_combinations
from arm_esn_ctrl.tracking import DmpSource, ReferenceSource, SedsSource

SCORERS = {"detour_ratio": score_settings, "curve_rms_m": score_cycles}

_context: Context | None = None  # this process's, set by init_worker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="search configuration file (TOML)")
    parser.add_argument(
        "--workers", type=int, default=1, help="worker processes, of one thread each (default 1: in this process)"
    )
    args = parser.parse_args()

    config, run_dir = start_run(args.config)
    ranking = config["ranking"]["by"]
    if ranking not in SCORERS:
        msg = f'[ranking] by must be "detour_ratio" or "curve_rms_m", not {ranking!r}'
        raise ValueError(msg)
    context = baseline_context(config)
    baseline = config["baseline"]
    form = f" ({baseline['form']})" if "form" in baseline else ""
    tasks = f" of {len(context.names)} tasks ({', '.join(context.names)})" if context.names else ""
    print(
        f"The {baseline['arm'].upper()}{form}: {sum(len(setup.starts) for setup in context.setups)} start"
        f" postures{tasks}, {len(context.settings)} tracker settings"
    )
    print(f"Disturbance: {config.get('disturbance') or 'none'}")

    sweep: dict[str, list[Any]] = config["sweep"]
    combinations = sweep_combinations(sweep)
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
    rows, run_rows = [], []
    for k, (combination, (row, runs)) in enumerate(zip(combinations, results, strict=True)):
        rows.append(row)
        run_rows += [combination | run for run in runs]
        values = ", ".join(f"{name}={value:g}" for name, value in combination.items())
        if ranking == "curve_rms_m":
            outcome = f"{row['cycling_runs']} of {row['runs']} runs cycle"
        else:
            outcome = f"{row['runs'] - row['failures']} of {row['runs']} runs arrive and hold"
        print(f"[{k + 1:3d}/{len(combinations)}] {values}: {outcome}", flush=True)
    if pool is not None:
        pool.shutdown()

    names = list(sweep)
    tables = {"scores.csv": SCORERS[ranking](run_rows, names), "runs.csv": run_rows, "sweep.csv": rows}
    for name, table in tables.items():
        with (run_dir / name).open("w", newline="") as f:
            # Every row's columns, in the order they first come.
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for row in table for key in row)))
            writer.writeheader()
            writer.writerows(table)
    if ranking == "curve_rms_m":
        print_cycle_scores(tables["scores.csv"], names)
    else:
        print_scores(tables["scores.csv"], names)
    print(f"\nWrote the results to {run_dir}")


def baseline_context(config: dict[str, Any]) -> Context:
    """What every combination's runs need, as ``sweep_robot_esn.py``'s, at the ``[reference]`` table's period."""
    return sweep_context(config | {"esn": {"dt": config["reference"]["dt"]}})


def init_worker(config: dict[str, Any]) -> None:
    """Load this process's context."""
    global _context
    _context = baseline_context(config)


def sweep_job(combination: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one combination in this worker."""
    assert _context is not None
    return sweep_combination(_context, combination)


def baseline_table(baseline: dict[str, Any], combination: dict[str, Any]) -> dict[str, Any]:
    """The baseline's table of ``robot_esn.py`` for ``combination``: its ``[dmp]`` or ``[seds]`` table.

    ``baseline`` is the ``[baseline]`` table: its keys but ``arm`` and ``form``, and the
    combination's values, make a DMP's table of its form, or SEDS's table.
    """
    values = {key: value for key, value in baseline.items() if key not in ("arm", "form")} | combination
    return {baseline["form"]: values} if baseline["arm"] == "dmp" else values


def sweep_combination(context: Context, combination: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fit the baseline of ``combination`` to every task's takes and run it from every start posture.

    Returns its row of ``sweep.csv`` and its runs' metrics, one dict a run.
    """
    baseline, reference = context.config["baseline"], context.config["reference"]
    period = float(reference["dt"])
    warmup_steps = round(float(reference["warmup"]) / period)
    table = baseline_table(baseline, combination)
    runs = []
    if baseline["arm"] == "dmp":
        dmps = dmp_models(table, context.setups, context.cycles, period)
        for task in range(len(context.setups)):
            source: ReferenceSource = DmpSource(dmps, period, [(0.0, task)])
            runs += task_runs(context, source, task, period, warmup_steps)
    elif baseline["arm"] == "seds":
        models = seds_models(table, context.setups, context.cycles, period)
        for task in range(len(context.setups)):
            source = SedsSource(models, period, [(0.0, task)])
            runs += task_runs(context, source, task, period, warmup_steps)
    else:
        msg = f'[baseline] arm must be "dmp" or "seds", not {baseline["arm"]!r}'
        raise ValueError(msg)
    summary = summarize(runs, context.settings, len(context.spans))
    periodic = any(cycle is not None for cycle in context.cycles)
    return combination | summary | (summarize_cycles(runs) if periodic else {}), runs


if __name__ == "__main__":
    main()
