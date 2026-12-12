# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""Make the summary figures and tables of report 030.

    uv run python reports/030-dmp-and-seds-baselines/make_figures.py

It copies the records of the experiment's runs from the storage root into ``results/`` (their configurations, run
records, and CSV files, not their logs), and reads them from there. It reads the runs' logs under the storage root,
the runs of reports 023, 025, 027, and 028 from those reports' copies, and the runs' console logs under
``results/logs``. It prints the tables of the report and draws into ``results/summary``:

- ``passes.png``: the runs that pass, for each claim, each split of it, and each arm;
- ``series_r.png``: R's joint angles and torques over time, undisturbed and under the pushes;
- ``series_t.png``: T's, undisturbed, with each target's context;
- ``series_t_rest.png``, ``series_t_way.png``: T's, the context changed at rest and on the way, the six changes;
- ``series_e.png``: E's, undisturbed, from an untaught start, under the pushes, and with the block;
- ``series_s.png``: S's, with the ellipse alone and with the three sequences of changes;
- ``takes.png``: R's runs that pass and the median detour ratio against the number of takes.
"""

from __future__ import annotations

import csv
import functools
import re
import shutil
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numpy.typing import NDArray
from skelarm import Skeleton, StateLog

from arm_esn_ctrl.demonstrations import endpoint_positions
from arm_esn_ctrl.esn import ReachingEsn
from arm_esn_ctrl.storage import resolve_run_path

REPORT = Path(__file__).resolve().parent
REPO_ROOT = REPORT.parents[1]
REPORTS = REPO_ROOT / "reports"
RESULTS = REPORT / "results"
SUMMARY = RESULTS / "summary"
LOGS = RESULTS / "logs"  # the runs' console logs
ARM_CONFIG = REPO_ROOT / "experiments" / "demonstrations" / "reach_manual_v2_no_limits.toml"  # the robot
EXPERIMENT = "manual_demonstration_v2_baselines"
TRACKER = "pd_w20_z0.4"  # the one tracker's directory in a robot run
RECORDS = ("config.toml", "run.toml", "metrics.csv", "scores.csv", "runs.csv", "sweep.csv")  # copied of each run
DT = 0.01  # the period of the ESNs and the baselines (s)
HOLD = 2.0  # the hold window after arrival (s)
DPI = 90
TORQUE_FROM = 0.05  # the torque axes are cut at the largest torque after this long (s)

with ARM_CONFIG.open("rb") as _f:
    _ARM = tomllib.load(_f)
SKELETON = Skeleton.from_toml(ARM_CONFIG)
TARGET = np.array(_ARM["task"]["target"]["pos"])  # the reach's target (m)
TOLERANCE = float(_ARM["task"]["target"]["tolerance"])  # the goal's radius (m)

# The searches, by the baseline and task each chose for, and their configurations.
SEARCHES = {
    "R, discrete DMP (a)": "r_dmp_search",
    "T, discrete DMP (a)": "t_dmp_search",
    "E, rhythmic DMP (a)": "e_dmp_search",
    "R, SEDS": "r_seds_search",
    "T, SEDS": "t_seds_search",
    "R, discrete DMP (b)": "r_dmp_b_search",
    "T, discrete DMP (b)": "t_dmp_b_search",
}
SCENARIOS = (
    "r_undisturbed",
    "r_pushes1x",
    "r_pushes2x",
    "r_pushes4x",
    "t_undisturbed",
    "t_switch_to_a",
    "t_switch_to_b",
    "t_switch_to_c",
    "t_switch_early_to_a",
    "t_switch_early_to_b",
    "t_switch_early_to_c",
    "e_undisturbed",
    "e_untaught",
    "e_pushes1x",
    "e_pushes2x",
    "e_pushes4x",
    "e_block",
    "s_ellipse",
    "s_to_reach",
    "s_to_ellipse",
    "s_back_and_forth",
)
TAKE_COUNTS = (1, 3, 6, 9)
TAKE_BASELINES = ("dmp", "dmp_b", "seds")
SIZES = (1, 2, 4)  # the pushes' sizes, times report 007's forces
LABELS = ("A", "B", "C")  # T's targets
TIMINGS = {"at rest": "t_switch_to", "on the way": "t_switch_early_to"}

# The runs of the ESN's own reports that each scenario repeats: the report and the configuration of its ESN #1's run.
ORIGINAL = {
    "r_undisturbed": ("023-one-target-from-many-starts", "robot_esn1"),
    **{f"r_pushes{k}x": ("023-one-target-from-many-starts", f"pushes{k}x_60s_robot_esn1") for k in SIZES},
    "t_undisturbed": ("025-three-targets-by-context", "robot_esn1"),
    **{
        f"{base}_{label.lower()}": (
            "025-three-targets-by-context",
            f"{base.removeprefix('t_')}_{label.lower()}_robot_esn1",
        )
        for base in TIMINGS.values()
        for label in LABELS
    },
    "e_undisturbed": ("027-a-periodic-motion-by-hand", "robot_esn1"),
    "e_untaught": ("027-a-periodic-motion-by-hand", "untaught_robot_esn1"),
    **{f"e_pushes{k}x": ("027-a-periodic-motion-by-hand", f"pushes{k}x_robot_esn1") for k in SIZES},
    "e_block": ("027-a-periodic-motion-by-hand", "block_robot_esn1"),
    "s_ellipse": ("028-a-reach-and-a-periodic-motion-in-one-esn", "robot_esn1"),
    "s_to_reach": ("028-a-reach-and-a-periodic-motion-in-one-esn", "to_reach_robot_esn1"),
    "s_to_ellipse": ("028-a-reach-and-a-periodic-motion-in-one-esn", "to_ellipse_robot_esn1"),
    "s_back_and_forth": ("028-a-reach-and-a-periodic-motion-in-one-esn", "back_and_forth_robot_esn1"),
}
REACH_ALONE = ("028-a-reach-and-a-periodic-motion-in-one-esn", "robot_esn1")  # S with the context reach alone, 24 s
ESN_TAKES = ("023-one-target-from-many-starts", (0.055, 1.2, 1.0, 1.0))  # report 023's take counts, R's setting
NAMES = ("leak_rate", "spectral_radius", "input_scaling", "ridge")
UNSEEN_SHOWN = "unseen 1"  # R's unseen start drawn over time where no baseline fails, report 023's

ARMS = ("esn", "replay", "progress", "dmp", "dmp_b", "seds")
BASELINES = ("dmp", "dmp_b", "seds")
ARM_NAMES = {
    "esn": "ESN",
    "replay": "replay",
    "progress": "progress replay",
    "dmp": "DMP (a)",
    "dmp_b": "DMP (b)",
    "seds": "SEDS",
}
# robot_esn.py's colours of the arms.
ARM_COLORS = {
    "esn": "#2a78d6",
    "replay": "#eb6834",
    "progress": "#2e8b57",
    "dmp": "#b5398e",
    "dmp_b": "#6a3d9a",
    "seds": "#a88a12",
}
ARM_ZORDERS = {"esn": 3.0, "replay": 2.5, "progress": 2.0, "dmp": 2.0, "dmp_b": 2.0, "seds": 2.0}
TEXT_COLOR = "#52514e"
TITLE_COLOR = "#0b0b0b"
GRID_COLOR = "#e1e0d9"
SURFACE_COLOR = "#fcfcfb"
DISTURBANCE_COLOR = "#f0efec"
CHANGE_COLOR = "#8a6fc4"  # a change of the context


def main() -> None:
    copy_records()
    SUMMARY.mkdir(parents=True, exist_ok=True)
    figures: dict[str, Callable[[], Figure]] = {
        "passes.png": plot_passes,
        "series_r.png": functools.partial(plot_series, "R", series_r),
        "series_t.png": functools.partial(plot_series, "T", series_t),
        "series_t_rest.png": functools.partial(
            plot_series, "T, the context changed at rest", series_t_change, "at rest"
        ),
        "series_t_way.png": functools.partial(
            plot_series, "T, the context changed on the way", series_t_change, "on the way"
        ),
        "series_e.png": functools.partial(plot_series, "E", series_e),
        "series_s.png": functools.partial(plot_series, "S", series_s),
        "takes.png": plot_takes,
    }
    for file, plot in figures.items():
        plot().savefig(SUMMARY / file, dpi=DPI)
    print_tables()
    print(f"\nWrote {', '.join(figures)} to {SUMMARY}")


# ---------------------------------------------------------------------------- the runs' records


def stems() -> list[str]:
    """The configurations of every run of the experiment."""
    takes = [f"takes{n}_{baseline}" for n in TAKE_COUNTS for baseline in TAKE_BASELINES]
    return [*SEARCHES.values(), *SCENARIOS, *takes]


def copy_records() -> None:
    """Copy each run's records from the storage root into ``results/<run>/``; the logs stay under the storage root."""
    stored = resolve_run_path(f"results/{EXPERIMENT}")
    for stem in stems():
        source = stored / run_name(stem, stored)
        target = RESULTS / source.name
        target.mkdir(parents=True, exist_ok=True)
        for record in RECORDS:
            if (source / record).exists():
                shutil.copy2(source / record, target / record)


def value(text: str) -> Any:
    """A CSV field as a bool, a float, or the text itself."""
    if text in ("True", "False"):
        return text == "True"
    try:
        return float(text)
    except ValueError:
        return text


@functools.cache
def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="") as f:
        return [{key: value(text) for key, text in row.items()} for row in csv.DictReader(f)]


@functools.cache
def run_name(stem: str, results: Path = RESULTS) -> str:
    """The name of the one run of a configuration under ``results``."""
    matches = sorted(p.name for p in results.glob(f"*-{stem}") if p.is_dir())
    if len(matches) != 1:
        msg = f"expected one run of {stem} in {results}, found {matches}"
        raise FileNotFoundError(msg)
    return matches[0]


@functools.cache
def config(directory: Path) -> dict[str, Any]:
    with (directory / "config.toml").open("rb") as f:
        return tomllib.load(f)


def config_of(stem: str) -> dict[str, Any]:
    return config(RESULTS / run_name(stem))


def table(stem: str, file: str = "metrics.csv") -> list[dict[str, Any]]:
    return read_csv(RESULTS / run_name(stem) / file)


def rows(stem: str, arm: str, task: str | None = None) -> list[dict[str, Any]]:
    """One arm's runs of a robot run, those with ``task``'s first context if given, in the order of their starts."""
    return [row for row in table(stem) if row["arm"] == arm and (task is None or row["task"] == task)]


def report_rows(report: str, stem: str) -> list[dict[str, Any]]:
    """The runs of another report's robot run, from that report's copy."""
    results = REPORTS / report / "results"
    return read_csv(results / run_name(stem, results) / "metrics.csv")


def arms_of(stem: str) -> list[str]:
    present = {row["arm"] for row in table(stem)}
    return [arm for arm in ARMS if arm in present]


def changes(stem: str) -> list[tuple[float, str]]:
    """When the context of a run changes, on the task clock (s), and to which task."""
    return [(float(t["time"]), str(t["task"])) for t in config_of(stem).get("switch", [])]


def forced(state: StateLog) -> list[tuple[float, float]]:
    """When a force acts on the tip in a log: each stretch's first and last time (s). R's pushes come when each arm's
    hand has gone part of the way, so each arm has its own."""
    if "ext_force" not in state.channel_names:
        return []
    acting = np.concatenate(([0], (np.linalg.norm(state.channel("ext_force"), axis=1) > 0.0).astype(int), [0]))
    edges = np.flatnonzero(np.diff(acting))
    return [(float(state.times[a]), float(state.times[b - 1])) for a, b in zip(edges[::2], edges[1::2], strict=True)]


@functools.lru_cache(maxsize=16)
def log(stem: str, arm: str, task: str | None, start: int) -> StateLog:
    """One arm's log from a robot run under the storage root."""
    path = resolve_run_path(f"results/{EXPERIMENT}/{run_name(stem)}")
    if task is not None:
        path = path / task
    return StateLog.load(path / TRACKER / f"{arm}_{start:02d}.sklog.npz")


def extra_starts(stem: str, task: str | None) -> dict[str, list[list[float]]]:
    evaluation = config_of(stem)["evaluation"]
    if task is not None and task in evaluation.get("tasks", {}):
        return evaluation["tasks"][task].get("extra_starts", {})
    return evaluation.get("extra_starts", {})


def where(stem: str, row: dict[str, Any]) -> str:
    """A run's start: its take, or the start's name and posture (deg); with its first context for T and S."""
    origin = str(row["origin"])
    task = row.get("task")
    if origin.startswith("demo_"):
        text = f"take {origin.split('_')[1]}"
    else:
        group, index = origin.split()
        q1, q2 = extra_starts(stem, task)[group][int(index)]
        text = f"{origin} ({q1:g}, {q2:g})"
    return text if task is None or task in ("reach", "ellipse") else f"{task}: {text}"


# ---------------------------------------------------------------------------- what passes


def holds(row: dict[str, Any]) -> bool:
    """A reach that arrives within the goal and stays for the 2 s after (reports 023, 025, and 028)."""
    return bool(row["success"]) and row["hold_observed_s"] >= HOLD - 1e-9


def ends_in_goal(row: dict[str, Any]) -> bool:
    """Under the pushes: the hand arrives and ends within the goal; leaving it during the hold is excused (023)."""
    return bool(row["arrived"]) and row["final_distance_m"] <= TOLERANCE


def cycles(row: dict[str, Any]) -> bool:
    """The hand cycles over the run's last five taught periods (reports 027 and 028)."""
    return bool(row["cycles"])


def switch_holds(row: dict[str, Any]) -> bool:
    """After the change of target, the hand arrives at the new one and holds, as report 025 counts it."""
    return bool(row["switch_success"])


def holds_after(row: dict[str, Any]) -> bool:
    """After the last change of context, to the reach: the hand arrives and stays for the 2 s after (028)."""
    return bool(row["switch_success"]) and row["switch_hold_observed_s"] >= HOLD - 1e-9


def switch_cycles(row: dict[str, Any]) -> bool:
    """After the change to the ellipse, the hand cycles over the run's last five taught periods (028)."""
    return bool(row["switch_cycles"])


def back_and_forth(row: dict[str, Any]) -> bool:
    """The hand cycles over the five taught periods before the last change, and arrives and holds after it (028)."""
    return bool(row["cycles_before_switch_3"]) and holds_after(row)


Runs = Callable[[str], list[tuple[str, dict[str, Any]]]]  # an arm's runs of a split, each with its run's stem


def scenario(stem: str, keep: Callable[[dict[str, Any]], bool] = lambda row: True) -> Runs:
    """A split of one robot run: each arm's runs that ``keep`` keeps."""
    return lambda arm: [(stem, row) for row in rows(stem, arm) if keep(row)]


def to_target(label: str) -> Runs:
    """T's undisturbed runs with the context of one target."""
    return lambda arm: [("t_undisturbed", row) for row in rows("t_undisturbed", arm, label)]


def changed(timing: str) -> Runs:
    """T's runs with the context changed at rest or on the way: the six changes, each from the nine takes' starts."""

    def runs(arm: str) -> list[tuple[str, dict[str, Any]]]:
        chosen = []
        for label in LABELS:
            stem = f"{TIMINGS[timing]}_{label.lower()}"
            chosen += [(stem, row) for row in rows(stem, arm) if row["task"] != label]
        return chosen

    return runs


def reach_alone(arm: str) -> list[tuple[str, dict[str, Any]]]:
    """S with the context reach alone: report 028's ESN's runs, and R's replay's and baselines' runs of B1, from the
    same starts."""
    if arm == "esn":
        report, stem = REACH_ALONE
        return [(stem, row) for row in report_rows(report, stem) if row["arm"] == "esn" and row["task"] == "reach"]
    return [("r_undisturbed", row) for row in rows("r_undisturbed", arm)]


Split = tuple[str, Runs, Callable[[dict[str, Any]], bool]]
AFTER_A_CHANGE = (switch_holds, holds_after, switch_cycles, back_and_forth)  # passes measured after a change


def claims() -> dict[str, tuple[str, list[Split]]]:
    """Each claim: what it counts, and its splits, each with its runs and what makes a run pass."""
    return {
        "B1": ("R, undisturbed: the runs that arrive and hold", [("45 runs", scenario("r_undisturbed"), holds)]),
        "B2": (
            "R, under the pushes, 60 s: the runs that arrive and end within 20 mm",
            [(f"x{k}", scenario(f"r_pushes{k}x"), ends_in_goal) for k in SIZES],
        ),
        "B3": (
            "T, undisturbed: the runs that arrive and hold at the named target",
            [(f"to {label}", to_target(label), holds) for label in LABELS],
        ),
        "B4": (
            "T, the context changed: the runs that arrive and hold at the new target (report 025's count)",
            [(timing, changed(timing), switch_holds) for timing in TIMINGS],
        ),
        "B5": (
            "E, undisturbed: the runs that cycle at the end",
            [
                ("on the curve, 120 s", scenario("e_undisturbed"), cycles),
                ("untaught, 60 s", scenario("e_untaught"), cycles),
            ],
        ),
        "B6": (
            "E, disturbed: the runs that cycle at the end",
            [
                *((f"pushes x{k}", scenario(f"e_pushes{k}x"), cycles) for k in SIZES),
                ("block", scenario("e_block"), cycles),
            ],
        ),
        "B7": (
            "S: the runs that pass as report 028's claims 6 to 9 count them",
            [
                ("ellipse alone", scenario("s_ellipse"), cycles),
                ("to the reach", scenario("s_to_reach"), holds_after),
                ("to the ellipse", scenario("s_to_ellipse"), switch_cycles),
                ("back and forth", scenario("s_back_and_forth"), back_and_forth),
                ("reach alone", reach_alone, holds),
            ],
        ),
    }


def tally(split: Split, arm: str) -> tuple[int, int, list[str], list[str]] | None:
    """An arm's runs of a split that pass, its runs, and the starts of those that fail and pass; None if it has none."""
    _, runs, passes = split
    chosen = runs(arm)
    if not chosen or (arm == "replay" and passes in AFTER_A_CHANGE):
        return None
    failing = [label_of(stem, row) for stem, row in chosen if not passes(row)]
    passing = [label_of(stem, row) for stem, row in chosen if passes(row)]
    return len(passing), len(chosen), failing, passing


def label_of(stem: str, row: dict[str, Any]) -> str:
    text = where(stem if stem in SCENARIOS else "r_undisturbed", row)
    if stem.startswith("t_switch"):
        return f"{row['task']}→{stem[-1].upper()} {text.split(': ', 1)[1]}"
    return text


# ---------------------------------------------------------------------------- measures


def hand(q: NDArray[np.float64]) -> NDArray[np.float64]:
    return endpoint_positions(SKELETON, q)


def in_goal_for_good(state: StateLog) -> float:
    """When the hand enters the goal for the last time (s); NaN if it ends outside (report 023)."""
    outside = np.flatnonzero(np.linalg.norm(hand(state.channel("q")) - TARGET, axis=1) > TOLERANCE)
    if len(outside) == 0:
        return float(state.times[0])
    return float("nan") if outside[-1] == len(state.times) - 1 else float(state.times[outside[-1] + 1])


def median(values: list[float], fmt: str, scale: float = 1.0) -> str:
    """The median of the values that are not NaN, with how many they are when some are."""
    finite = [scale * float(v) for v in values if isinstance(v, float) and not np.isnan(v)]
    if not finite:
        return "-"
    text = format(float(np.median(finite)), fmt)
    return text if len(finite) == len(values) else f"{text} ({len(finite)}/{len(values)})"


# ---------------------------------------------------------------------------- figures


def style(ax: Axes) -> None:
    ax.set_facecolor(SURFACE_COLOR)
    ax.grid(color=GRID_COLOR, linewidth=0.8)
    ax.tick_params(colors=TEXT_COLOR, labelcolor=TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)


def arm_handles(arms: list[str]) -> list[Any]:
    return [Line2D([], [], color=ARM_COLORS[arm], linewidth=1.6, label=ARM_NAMES[arm]) for arm in arms]


def plot_passes() -> Figure:
    fig = Figure(figsize=(19, 9.5), facecolor=SURFACE_COLOR, layout="constrained")
    fig.suptitle(
        "The share of runs that pass, for each claim and each split of it; the count above each bar", color=TITLE_COLOR
    )
    axes = fig.subplots(2, 4)
    shown: list[str] = []
    for ax, (claim, (what, splits)) in zip(axes.flat, claims().items(), strict=False):
        style(ax)
        width = 0.8 / len(ARMS)
        for x, split in enumerate(splits):
            present = [(arm, tallied) for arm in ARMS if (tallied := tally(split, arm)) is not None]
            for k, (arm, (passed, total, _, _)) in enumerate(present):
                left = x - 0.4 + width * (k + 0.5) * len(ARMS) / len(present)
                bar_width = width * len(ARMS) / len(present) * 0.9
                ax.bar(left, passed / total, width=bar_width, color=ARM_COLORS[arm], zorder=3)
                ax.annotate(f"{passed}/{total}", (left, passed / total), ha="center", va="bottom", fontsize=6.5,
                            color=TEXT_COLOR, rotation=90, xytext=(0, 2), textcoords="offset points")  # fmt: skip
                if arm not in shown:
                    shown.append(arm)
        ax.set_xticks(range(len(splits)), [split[0] for split in splits], fontsize=8)
        ax.set_ylim(0.0, 1.32)
        ax.set_yticks(np.linspace(0.0, 1.0, 6))
        ax.set_title(f"{claim}. {what}", color=TITLE_COLOR, fontsize=9, wrap=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("share of runs that pass", color=TEXT_COLOR)
    legend = axes.flat[-1]
    legend.axis("off")
    order = [arm for arm in ARMS if arm in shown]
    legend.legend(handles=[Patch(color=ARM_COLORS[arm], label=ARM_NAMES[arm]) for arm in order], loc="center",
                  frameon=False, labelcolor=TEXT_COLOR)  # fmt: skip
    return fig


Column = tuple[str, str | None, int, str]  # a column of a figure over time: the run, its first context, start, title


def start_index(stem: str, task: str | None, origin: str) -> int:
    return int(next(row["start"] for row in rows(stem, "esn", task) if row["origin"] == origin))


def first_failing(stem: str, baseline: str, task: str | None = None) -> dict[str, Any] | None:
    """The first run of a robot run where the ESN holds and ``baseline`` does not, if there is one."""
    for esn, other in zip(rows(stem, "esn", task), rows(stem, baseline, task), strict=True):
        if holds(esn) and not holds(other):
            return other
    return None


def series_r() -> list[Column]:
    columns: list[Column] = [("r_undisturbed", None, 0, "undisturbed, from take 00's start")]
    failing = first_failing("r_undisturbed", "dmp")
    if failing is not None:
        columns.append(
            ("r_undisturbed", None, int(failing["start"]), f"undisturbed, from {where('r_undisturbed', failing)}")
        )
    else:
        columns.append(("r_undisturbed", None, start_index("r_undisturbed", None, UNSEEN_SHOWN), "undisturbed"))
    columns += [(f"r_pushes{k}x", None, 0, f"pushes x{k}, from take 00's start") for k in SIZES]
    return columns


def series_t() -> list[Column]:
    columns: list[Column] = [("t_undisturbed", label, 0, f"to {label}, from its take 00's start") for label in LABELS]
    for label in LABELS:
        failing = first_failing("t_undisturbed", "seds", label)
        if failing is not None:
            columns.append(
                ("t_undisturbed", label, int(failing["start"]), f"to {label}, from {where('t_undisturbed', failing)}")
            )
            break
    return columns


def series_t_change(timing: str) -> list[Column]:
    columns: list[Column] = []
    for first in LABELS:
        for new in LABELS:
            if new != first:
                stem = f"{TIMINGS[timing]}_{new.lower()}"
                columns.append((stem, first, 0, f"{first} → {new}, from {first}'s take 00's start"))
    return columns


def shown_untaught() -> int:
    """E's untaught start drawn over time: the replay's largest torque from it is the median of the 36, the lower of
    the two middle ones (report 027)."""
    replay = rows("e_untaught", "replay")
    order = np.argsort([row["peak_torque_nm"] for row in replay])
    return int(replay[order[(len(replay) - 1) // 2]]["start"])


def series_e() -> list[Column]:
    untaught = shown_untaught()
    row = rows("e_untaught", "esn")[untaught]
    return [
        ("e_undisturbed", None, 0, "undisturbed, from the take's start"),
        ("e_untaught", None, untaught, f"undisturbed, from {where('e_untaught', row)}"),
        *((f"e_pushes{k}x", None, 0, f"pushes x{k}, from the take's start") for k in SIZES),
        ("e_block", None, 0, "the block, from the take's start"),
    ]


def series_s() -> list[Column]:
    return [
        ("s_ellipse", "ellipse", 0, "ellipse alone, from the ellipse take's start"),
        ("s_to_reach", "ellipse", 0, "ellipse, reach at 16 s, from the ellipse take's start"),
        ("s_to_ellipse", "reach", 0, "reach, ellipse at 20 s, from take 00's start"),
        ("s_back_and_forth", "ellipse", 0, "back and forth, from the ellipse take's start"),
    ]


def plot_series(name: str, columns_of: Callable[..., list[Column]], *args: str) -> Figure:
    """Each arm's joint angles and torques over time, a column per run; the ESN's lines over the others'."""
    columns = columns_of(*args)
    fig = Figure(figsize=(max(4.2 * len(columns), 12), 11), facecolor=SURFACE_COLOR, layout="constrained")
    fig.suptitle(
        f"{name}: the joint angles and joint torques of each arm over time; gray bands: when a force acts on the ESN's"
        " arm's tip, purple lines:"
        f" the changes of context;\neach joint axis spans the arms' angles but DMP (b)'s, each torque axis is cut just"
        f" above the largest torque after the first {1e3 * TORQUE_FROM:g} ms of the arms but the replay and DMP (b)",
        color=TITLE_COLOR,
    )
    axes = fig.subplots(4, len(columns), sharex="col", squeeze=False)
    shown: list[str] = []
    for col, (stem, task, start, title) in enumerate(columns):
        arms = arms_of(stem)
        for arm in arms:
            if arm not in shown:
                shown.append(arm)
        pushed = forced(log(stem, "esn", task, start))
        end = float(log(stem, "esn", task, start).times[-1])
        for row in range(4):
            ax = axes[row, col]
            style(ax)
            for onset, finish in pushed:
                ax.axvspan(onset, finish, color=DISTURBANCE_COLOR, zorder=0.5)
            for time, _ in changes(stem):
                ax.axvline(time, color=CHANGE_COLOR, linewidth=1.0, linestyle="-.", zorder=1.0)
        angles: dict[str, NDArray[np.float64]] = {}
        torques: dict[str, NDArray[np.float64]] = {}
        for arm in arms:
            state = log(stem, arm, task, start)
            angles[arm] = np.degrees(state.channel("q"))
            torques[arm] = np.abs(state.channel("tau")[state.times >= TORQUE_FROM]).max(axis=0)
            for joint in range(2):
                axes[joint, col].plot(state.times, angles[arm][:, joint], color=ARM_COLORS[arm], linewidth=1.1,
                                      zorder=ARM_ZORDERS[arm])  # fmt: skip
                axes[2 + joint, col].plot(state.times, state.channel("tau")[:, joint], color=ARM_COLORS[arm],
                                          linewidth=0.9, zorder=ARM_ZORDERS[arm])  # fmt: skip
        scaled = [arm for arm in arms if arm != "dmp_b"]
        top = max(0.5, *(1.15 * float(torques[arm].max()) for arm in scaled if arm != "replay"))
        leaves = "dmp_b" in arms and float(torques["dmp_b"].max()) > top
        for joint in range(2):
            low = min(float(angles[arm][:, joint].min()) for arm in scaled)
            high = max(float(angles[arm][:, joint].max()) for arm in scaled)
            margin = max(10.0, 0.15 * (high - low))
            axes[joint, col].set_ylim(low - margin, high + margin)
            if "dmp_b" in arms:
                q = angles["dmp_b"][:, joint]
                leaves = leaves or float(q.min()) < low - margin or float(q.max()) > high + margin
            axes[2 + joint, col].set_ylim(-top, top)
        if leaves:
            title += "\nDMP (b)'s lines leave the axes"
        axes[0, col].set_title(title, color=TITLE_COLOR, fontsize=9)
        axes[0, col].set_xlim(-1.0, end)
        axes[-1, col].set_xlabel("time (s)", color=TEXT_COLOR)
    for row, label in enumerate(("joint 1 (deg)", "joint 2 (deg)", "joint 1 torque (N m)", "joint 2 torque (N m)")):
        axes[row, 0].set_ylabel(label, color=TEXT_COLOR)
    order = [arm for arm in ARMS if arm in shown]
    fig.legend(handles=arm_handles(order), loc="outside lower center", ncol=len(order), frameon=False,
               labelcolor=TEXT_COLOR)  # fmt: skip
    return fig


def takes_runs(n: int, baseline: str) -> list[dict[str, Any]]:
    return table(f"takes{n}_{baseline}", "runs.csv")


def esn_takes_runs(n: int) -> list[dict[str, Any]]:
    """Report 023's runs of R's setting trained on ``n`` takes, seeds 1 to 5, from the 36 unseen starts."""
    report, setting = ESN_TAKES
    results = REPORTS / report / "results"
    runs = read_csv(results / run_name(f"takes{n}", results) / "runs.csv")
    return [
        run for run in runs if tuple(run[name] for name in NAMES) == setting and str(run["origin"]).startswith("unseen")
    ]


def plot_takes() -> Figure:
    fig = Figure(figsize=(13, 4.8), facecolor=SURFACE_COLOR, layout="constrained")
    fig.suptitle(
        "R against the number of takes, from the 36 unseen starts: the baselines at their settings chosen at nine"
        " takes;\nthe ESN at R's setting, each dot one reservoir of report 023 (seeds 1 to 5), its line their mean or"
        " their pooled median",
        color=TITLE_COLOR,
    )
    axes = fig.subplots(1, 2)
    x = np.arange(len(TAKE_COUNTS))
    for ax, key in zip(axes, ("passes", "detour_ratio"), strict=True):
        style(ax)
        for baseline in TAKE_BASELINES:
            values = []
            for n in TAKE_COUNTS:
                runs = takes_runs(n, baseline)
                values.append(
                    sum(not run["failed"] for run in runs)
                    if key == "passes"
                    else float(np.nanmedian([run["detour_ratio"] for run in runs]))
                )
            ax.plot(x, values, color=ARM_COLORS[baseline], marker="s", linewidth=1.4, label=ARM_NAMES[baseline])
        line = []
        for k, n in enumerate(TAKE_COUNTS):
            runs = esn_takes_runs(n)
            seeds = sorted({run["seed"] for run in runs})
            each = [[run for run in runs if run["seed"] == seed] for seed in seeds]
            if key == "passes":
                values = [float(sum(not run["failed"] for run in part)) for part in each]
                line.append(float(np.mean(values)))
            else:
                values = [float(np.nanmedian([run["detour_ratio"] for run in part])) for part in each]
                line.append(float(np.nanmedian([run["detour_ratio"] for run in runs])))
            ax.plot([k] * len(values), values, linestyle="", marker="o", markersize=4, color=ARM_COLORS["esn"])
        ax.plot(x, line, color=ARM_COLORS["esn"], linewidth=1.4, label="ESN, R's setting")
        ax.set_xticks(x, [str(n) for n in TAKE_COUNTS])
        ax.set_xlabel("takes", color=TEXT_COLOR)
        ax.set_ylabel(
            "runs that arrive and hold, of 36" if key == "passes" else "median detour ratio of the runs that arrive",
            color=TEXT_COLOR,
        )
    axes[0].set_ylim(-1, 37)
    axes[0].legend(frameon=False, labelcolor=TEXT_COLOR, loc="lower right")
    return fig


# ---------------------------------------------------------------------------- tables


def print_table(header: list[str], body: list[list[str]]) -> None:
    """Rows of text in columns as wide as their widest cell, the header first."""
    widths = [max(len(line[k]) for line in [header, *body]) for k in range(len(header))]
    for line in [header, *body]:
        print("  " + "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip())


def print_tables() -> None:
    print_checks()
    print_esns()
    print_settings()
    print_searches()
    print_claims()
    print_reproduction()
    print_measures()
    print_takes()
    print_told()
    print_series()


def print_checks() -> None:
    print("\n== The runs: their commits")
    for stem in stems():
        with (RESULTS / run_name(stem) / "run.toml").open("rb") as f:
            record = tomllib.load(f)
        dirty = " WITH UNCOMMITTED CHANGES" if record["uncommitted_changes"] else ""
        print(f"  {run_name(stem)}: {record['commit'][:7]}{dirty}")


ESN_OF_TASK = {"R": "r_undisturbed", "T": "t_undisturbed", "E": "e_undisturbed", "S": "s_ellipse"}


def esn_path(task: str) -> Path:
    return resolve_run_path(config_of(ESN_OF_TASK[task])["esn"]["model"])


def trained_on(stem: str) -> str:
    """What the run's console log says the ESN was trained on."""
    first = (LOGS / f"run_{stem}.log").read_text().splitlines()[0]
    return first.split(", trained on ", 1)[1]


def print_esns() -> None:
    print("\n== The ESNs, each its report's ESN #1 as trained there (the [esn] table of its esn.toml)")
    names = ("leak_rate", "spectral_radius", "input_scaling", "ridge", "seed", "n_neurons", "sparsity", "bias",
             "warmup", "context_scaling", "teacher_noise_deg")  # fmt: skip
    body = []
    for task in ESN_OF_TASK:
        path = esn_path(task)
        with path.open("rb") as f:
            settings = tomllib.load(f)["esn"]
        body.append([task, path.parent.name, *[f"{settings[name]:g}" for name in names], trained_on(ESN_OF_TASK[task])])
    print_table(["ESN", "run", *names, "trained on"], body)


def print_settings() -> None:
    print("\n== The baselines' settings in the scenarios' configurations (the same in every scenario of a task)")
    for task, stems_of_task in (
        ("R", [s for s in SCENARIOS if s.startswith("r_")]),
        ("T", [s for s in SCENARIOS if s.startswith("t_")]),
        ("E", [s for s in SCENARIOS if s.startswith("e_")]),
        ("S", [s for s in SCENARIOS if s.startswith("s_")]),
    ):
        first = config_of(stems_of_task[0])
        alike = all(all(config_of(stem).get(arm) == first.get(arm) for arm in BASELINES) for stem in stems_of_task[1:])
        for arm in BASELINES:
            if arm not in first:
                continue
            parts = []
            for key, entry in first[arm].items():
                if isinstance(entry, dict):
                    parts.append(f"{key}: " + ", ".join(f"{k} {v}" for k, v in entry.items()))
                else:
                    parts.append(f"{key} {entry}")
            print(f"  {task} {ARM_NAMES[arm]}: {'; '.join(parts)}")
        print(f"    alike in all {len(stems_of_task)} of {task}'s scenarios: {alike}")


def print_searches() -> None:
    print("\n== The searches: the chosen setting, the first row of scores.csv")
    header = ["baseline", "run", "chosen", "its runs that pass", "median detour ratio or curve RMS", "settings"]
    body = []
    for label, stem in SEARCHES.items():
        scores = table(stem, "scores.csv")
        best = scores[0]
        if "n_basis" in best:
            parts = [f"N {best['n_basis']:g}"]
            parts += [f"K {best['stiffness']:g}"] if "stiffness" in best else [f"alpha_z {best['alpha_z']:g}"]
            parts += [f"alpha_e {best['alpha_e']:g}"] if "alpha_e" in best else []
        else:
            parts = [f"K {best['components']:g}"]
        if "cycling_runs" in best:
            passed, score = best["cycling_runs"], f"{1e3 * best['median_curve_rms_m']:.2f} mm"
        else:
            passed, score = best["holding_runs"], f"{best['median_detour_ratio']:.3f}"
        body.append([label, run_name(stem), ", ".join(parts), f"{passed:.0f} of {best['runs']:.0f}", score,
                     str(len(scores))])  # fmt: skip
    print_table(header, body)
    for label, stem in SEARCHES.items():
        scores = table(stem, "scores.csv")
        key = "cycling_runs" if "cycling_runs" in scores[0] else "holding_runs"
        full = sum(row[key] == row["runs"] for row in scores)
        best = max(row[key] for row in scores)
        print(f"  {label}: {full} of {len(scores)} settings pass every run; the most runs that pass {best:.0f}")


def print_claims() -> None:
    for claim, (what, splits) in claims().items():
        print(f"\n== {claim}. {what}")
        header = ["arm", *[split[0] for split in splits]]
        tallies = {arm: [tally(split, arm) for split in splits] for arm in ARMS}
        body = []
        for arm, each in tallies.items():
            if all(t is None for t in each):
                continue
            body.append([ARM_NAMES[arm], *("-" if t is None else f"{t[0]} of {t[1]}" for t in each)])
        print_table(header, body)
        if claim in ("B4", "B7"):
            print(
                "  (the replay does not follow the context, and robot_esn.py does not measure it after a change: '-')"
            )
        esn = tallies["esn"]
        for baseline in BASELINES:
            each = tallies[baseline]
            if all(t is None for t in each):
                continue
            compared = [(split[0], e, b) for split, e, b in zip(splits, esn, each, strict=True) if b is not None]
            short = [label for label, e, b in compared if e is None or e[0] < b[0]]
            verdict = "holds" if not short else f"fails ({', '.join(short)})"
            print(f"  against {ARM_NAMES[baseline]}: {verdict}")
        print("  The failing runs' starts:")
        for arm, each in tallies.items():
            for split, t in zip(splits, each, strict=True):
                if t is None or not t[2]:
                    continue
                _, total, failing, passing = t
                if len(failing) <= total / 2:
                    text = f"{len(failing)} fail: {'; '.join(failing)}"
                else:
                    text = f"{len(failing)} fail; those that pass: {'; '.join(passing) or 'none'}"
                print(f"    {ARM_NAMES[arm]}, {split[0]}: {text}")


def print_reproduction() -> None:
    print(
        "\n== The ESN and the replay against their reports' runs of the same scenario: the largest absolute"
        " difference\n   over the numeric columns of both, NaN equal to NaN; rows matched by first context and"
        " start's name"
    )
    header = ["scenario", "report's run", "arm", "rows", "columns", "largest difference", "column", "other differ"]
    body = []
    differing = []
    for stem, (report, original) in ORIGINAL.items():
        theirs = report_rows(report, original)
        for arm in ("esn", "replay", "progress"):
            ours = rows(stem, arm)
            if not ours:
                continue
            key = {(row.get("task"), row["origin"]): row for row in theirs if row["arm"] == arm}
            matched = [(row, key.get((row.get("task"), row["origin"]))) for row in ours]
            missing = sum(other is None for _, other in matched)
            columns = [
                c for c in ours[0] if c in next(iter(key.values())) and isinstance(ours[0][c], float) and c != "start"
            ]
            largest, at, other = 0.0, "-", 0
            for row, them in matched:
                if them is None:
                    continue
                for c in columns:
                    a, b = row[c], them[c]
                    if not (isinstance(a, float) and isinstance(b, float)):
                        other += a != b
                        continue
                    if np.isnan(a) and np.isnan(b):
                        continue
                    d = abs(a - b) if not (np.isnan(a) or np.isnan(b)) else float("inf")
                    if d > largest:
                        largest, at = d, c
                text_columns = [c for c in row if c in them and not isinstance(row[c], float) and c != "arm"]
                other += sum(row[c] != them[c] for c in text_columns)
            body.append([stem, run_name(original, REPORTS / report / "results"), arm,
                         f"{len(ours)}" + (f", {missing} unmatched" if missing else ""), str(len(columns)),
                         f"{largest:.3g}", at, str(other)])  # fmt: skip
            if largest > 1e-9 or missing or other:
                differing.append(f"{stem} {arm}")
    print_table(header, body)
    print(f"  scenarios that differ (beyond 1e-9): {', '.join(differing) if differing else 'none'}")


MEASURES: dict[str, list[tuple[str, str, float, str]]] = {
    "reach": [
        ("detour ratio", "detour_ratio", 1.0, ".3f"),
        ("arrival (s)", "arrival_time_s", 1.0, ".2f"),
        ("end (mm)", "final_distance_m", 1e3, ".1f"),
    ],
    "pushes": [
        ("detour ratio", "detour_ratio", 1.0, ".3f"),
        *((f"push {k} off path (mm)", f"off_path_m_{k}", 1e3, ".0f") for k in (1, 2, 3)),
        ("end (mm)", "final_distance_m", 1e3, ".1f"),
    ],
    "switch": [
        ("after the change: arrival (s)", "switch_arrival_time_s", 1.0, ".2f"),
        ("end (mm)", "switch_final_distance_m", 1e3, ".1f"),
        ("speed after (deg/s)", "switch_peak_reference_speed_dps_1", 1.0, ".0f"),
        ("torque after (N m)", "switch_peak_torque_nm_1", 1.0, ".1f"),
    ],
    "ellipse": [
        ("curve RMS (mm)", "curve_rms_m", 1e3, ".2f"),
        ("period (s)", "period_s", 1.0, ".3f"),
        ("joining (s)", "joining_time_s", 1.0, ".2f"),
    ],
    "e_pushes": [
        ("curve RMS (mm)", "curve_rms_m", 1e3, ".2f"),
        *(
            entry
            for k in (1, 2, 3)
            for entry in (
                (f"push {k} off curve (mm)", f"off_path_m_{k}", 1e3, ".0f"),
                (f"push {k} back (s)", f"return_time_s_{k}", 1.0, ".2f"),
            )
        ),
    ],
    "block": [
        ("curve RMS (mm)", "curve_rms_m", 1e3, ".2f"),
        ("off curve (mm)", "off_path_m", 1e3, ".0f"),
        ("back (s)", "return_time_s", 1.0, ".2f"),
        ("torque 2 s after release (N m)", "torque_after_nm", 1.0, ".1f"),
        ("off curve 2 s after (mm)", "off_curve_after_m", 1e3, ".1f"),
    ],
    "to_reach": [
        ("arrival after (s)", "switch_arrival_time_s", 1.0, ".2f"),
        ("end (mm)", "switch_final_distance_m", 1e3, ".1f"),
        ("speed after (deg/s)", "switch_peak_reference_speed_dps_1", 1.0, ".0f"),
        ("torque after (N m)", "switch_peak_torque_nm_1", 1.0, ".1f"),
    ],
    "to_ellipse": [
        ("joining after (s)", "switch_joining_time_s", 1.0, ".2f"),
        ("curve RMS (mm)", "switch_curve_rms_m", 1e3, ".2f"),
        ("speed after (deg/s)", "switch_peak_reference_speed_dps_1", 1.0, ".0f"),
        ("torque after (N m)", "switch_peak_torque_nm_1", 1.0, ".1f"),
    ],
    "back_and_forth": [
        ("arrival 1 (s)", "switch_arrival_time_s_1", 1.0, ".2f"),
        ("joining 2 (s)", "switch_joining_time_s_2", 1.0, ".2f"),
        ("arrival 3 (s)", "switch_arrival_time_s_3", 1.0, ".2f"),
        ("end (mm)", "switch_final_distance_m", 1e3, ".1f"),
    ],
}
WHOLE = [
    ("fastest ref. speed (deg/s)", "peak_reference_speed_dps", 1.0, ".0f"),
    ("largest torque (N m)", "peak_torque_nm", 1.0, ".1f"),
]


def measured_groups() -> list[tuple[str, str, Runs]]:
    """The groups of runs whose measures are printed: a heading, the measures' kind, and the runs."""
    return [
        ("R, undisturbed (45)", "reach", scenario("r_undisturbed")),
        *((f"R, pushes x{k} (9)", "pushes", scenario(f"r_pushes{k}x")) for k in SIZES),
        *(
            (
                f"T, undisturbed, to {label} (45)",
                "reach",
                to_target(label),
            )
            for label in LABELS
        ),
        *((f"T, changed {timing} (54)", "switch", changed(timing)) for timing in TIMINGS),
        ("E, undisturbed, on the curve (8)", "ellipse", scenario("e_undisturbed")),
        ("E, untaught (36)", "ellipse", scenario("e_untaught")),
        *((f"E, pushes x{k} (8)", "e_pushes", scenario(f"e_pushes{k}x")) for k in SIZES),
        ("E, block (8)", "block", scenario("e_block")),
        ("S, ellipse alone (44)", "ellipse", scenario("s_ellipse")),
        ("S, to the reach (8)", "to_reach", scenario("s_to_reach")),
        ("S, to the ellipse (9)", "to_ellipse", scenario("s_to_ellipse")),
        ("S, back and forth (8)", "back_and_forth", scenario("s_back_and_forth")),
    ]


def print_measures() -> None:
    print(
        "\n== The other measures, medians over the runs (with how many runs have the measure, where not all);"
        "\n   the fastest reference joint speed and the largest torque over the whole run"
    )
    for heading, kind, runs in measured_groups():
        measures = MEASURES[kind] + WHOLE
        header = ["arm", *[label for label, _, _, _ in measures]]
        if kind == "pushes":
            header += ["in the goal for good from (s)"]
        body = []
        for arm in ARMS:
            chosen = runs(arm)
            if not chosen:
                continue
            line = [
                ARM_NAMES[arm],
                *(median([row[c] for _, row in chosen], fmt, scale) for _, c, scale, fmt in measures),
            ]
            if kind == "pushes":
                back = [in_goal_for_good(log(stem, arm, None, int(row["start"]))) for stem, row in chosen]
                line.append(median(back, ".1f"))
            body.append(line)
        print(f"\n{heading}:")
        print_table(header, body)
    print(
        "  (R's pushes: the hand's largest distance from the taught path after each push, metrics' off_path_m; in"
        " the goal for good: when the hand enters the goal for the last time, from the log, report 023's measure."
        "\n   E's pushes and block: the largest distance from the curve and the time from the disturbance's end until"
        " the hand is back within 20 mm for good, report 027's.)"
    )


def print_takes() -> None:
    print("\n== Fewer takes: R from the 36 unseen starts, 24 s; the runs that arrive and hold, and the median detour")
    print(
        "   ratio of the runs that arrive; the ESN: report 023's runs of R's setting, seeds 1 to 5 (each seed's count)"
    )
    header = ["takes", *[f"{ARM_NAMES[b]} pass" for b in TAKE_BASELINES],
              *[f"{ARM_NAMES[b]} detour" for b in TAKE_BASELINES], "ESN pass (of 180)", "ESN by seed",
              "ESN detour"]  # fmt: skip
    body = []
    for n in TAKE_COUNTS:
        passes, detours = [], []
        for baseline in TAKE_BASELINES:
            runs = takes_runs(n, baseline)
            passes.append(f"{sum(not run['failed'] for run in runs)} of {len(runs)}")
            detours.append(median([run["detour_ratio"] for run in runs], ".3f"))
        runs = esn_takes_runs(n)
        seeds = sorted({int(run["seed"]) for run in runs})
        by_seed = [sum(not run["failed"] for run in runs if run["seed"] == seed) for seed in seeds]
        body.append([str(n), *passes, *detours, f"{sum(by_seed)} of {len(runs)}", str(by_seed),
                     median([run["detour_ratio"] for run in runs], ".3f")])  # fmt: skip
    print_table(header, body)
    checks = []
    for n in TAKE_COUNTS:
        for baseline in TAKE_BASELINES:
            runs = takes_runs(n, baseline)
            checks.append(all((not run["failed"]) == holds(run) for run in runs))
    print(f"  a run's 'failed' is the opposite of 'holds' in every takes run: {all(checks)}")


FITTED = re.compile(r"Fitted the (\w+) of (\d+) tasks: (\d+) parameters in ([\d.]+) s")


def fits(task: str) -> dict[str, tuple[set[int], list[float], int]]:
    """Each baseline's fits in a task's scenario runs, from their console logs: its parameter counts, its fit times
    (s), and its tasks."""
    found: dict[str, tuple[set[int], list[float], int]] = {}
    for stem in (s for s in SCENARIOS if s.startswith(task.lower() + "_")):
        for match in FITTED.finditer((LOGS / f"run_{stem}.log").read_text()):
            arm = match.group(1).lower()
            counts, times, _ = found.setdefault(arm, (set(), [], int(match.group(2))))
            counts.add(int(match.group(3)))
            times.append(float(match.group(4)))
    return found


TOLD = {  # what each method is told for each task: the kind of model chosen by hand, and the switch written by hand
    "R": {
        "esn": ("none: one ESN", "none"),
        "dmp": ("discrete DMP, one for each take", "none; the take nearest the start chosen by hand"),
        "dmp_b": ("discrete DMP fed the arm's state, one for each take", "none; the nearest take chosen by hand"),
        "seds": ("SEDS, a point attractor; takes 03 and 04 shifted a turn", "none"),
    },
    "T": {
        "esn": ("none: one ESN, the context as input", "none: the context input"),
        "dmp": ("discrete DMP, one for each take", "yes: on a change, the new target's nearest take's DMP"),
        "dmp_b": ("discrete DMP fed the arm's state, one for each take", "yes: as DMP (a)"),
        "seds": ("SEDS, one model for each target", "yes: the context chooses the model"),
    },
    "E": {
        "esn": ("none: one ESN", "none"),
        "dmp": ("rhythmic DMP", "none"),
    },
    "S": {
        "esn": ("none: one ESN, the context as input", "none: the context input"),
        "dmp": ("discrete DMP for the reach, rhythmic DMP for the ellipse", "yes: between the two kinds"),
        "dmp_b": ("discrete DMP (b) for the reach, rhythmic DMP (a) for the ellipse", "yes: between the two kinds"),
    },
}


def print_told() -> None:
    print("\n== What each method is told, for each task; the fitted parameters and the fit times from the scenario")
    print("   runs' console logs (the time's median and range over the task's scenarios, each fitted at its start)")
    header = ["task", "method", "model chosen by hand", "switch written by hand", "fitted parameters", "fit time (s)"]
    body = []
    for task, methods in TOLD.items():
        found = fits(task)
        readout = ReachingEsn.load(esn_path(task)).model.get_readout().getWeights()
        for arm, (model, switch) in methods.items():
            if arm == "esn":
                count = f"{readout.size} (readout {readout.shape[0]} x {readout.shape[1]}, bias included)"
                time = "not recorded"
            else:
                counts, times, tasks = found[arm]
                count = ", ".join(str(c) for c in sorted(counts)) + f" ({tasks} task{'s' if tasks > 1 else ''})"
                time = f"{np.median(times):.1f} ({min(times):.1f} to {max(times):.1f}), {len(times)} fits"
            body.append([task, ARM_NAMES[arm], model, switch, count, time])
    print_table(header, body)
    print(
        "  (the ESN's reservoir, 800 neurons, is drawn at random and not fitted; its readout is fitted by ridge"
        " regression;\n   SEDS is not run on E, nor on S, which has the ellipse in every one of its own runs)"
    )


def print_series() -> None:
    print("\n== The runs drawn over time")
    for file, columns in (
        ("series_r.png", series_r()),
        ("series_t.png", series_t()),
        ("series_t_rest.png", series_t_change("at rest")),
        ("series_t_way.png", series_t_change("on the way")),
        ("series_e.png", series_e()),
        ("series_s.png", series_s()),
    ):
        print(f"  {file}:")
        for stem, task, start, title in columns:
            row = rows(stem, "esn", task)[start]
            print(f"    {stem}, {title}: start {start}, {where(stem, row)}")
    failing = first_failing("r_undisturbed", "dmp")
    print(
        "  R's second column: the first start where the ESN holds and DMP (a) does not"
        + ("" if failing is not None else f" (none: {UNSEEN_SHOWN})")
    )
    print("  T's fourth column, if any: the first start, A first, where the ESN holds and SEDS does not")
    print("  E's untaught start: the replay's largest torque from it is the median of the 36 (report 027's rule)")


if __name__ == "__main__":
    main()
