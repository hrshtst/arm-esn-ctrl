# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""Make the summary figures and tables of report 029.

    uv run python reports/029-closed-loop-attractors/make_figures.py

It reads the copies of the four runs under ``results/`` (their configurations, run records, CSV files, and the small
arrays of steps 1, 2, and 5), the arrays of step 3's runs under the storage root, which are not kept in Git, and the
takes the four ESNs were trained on, also under the storage root. It prints the tables of the report and draws into
``results/summary``:

- ``outcomes.png``: step 3's outcome from each start posture of the grid, for each pair of an ESN and a context, with
  step 1's fixed points and the takes' start postures;
- ``settling.png``: over the same grid, when the hand is at the target for good (rests) or on the curve for good
  (cycles);
- ``spectra.png``: the largest eigenvalue moduli at step 1's fixed points, with the arm and on its own;
- ``exponents.png``: step 2's Lyapunov exponents with the arm and on its own, and the hand's paths over the counted
  periods;
- ``continuation.png``: step 5's continued fixed point's largest modulus with the arm, and the run's end, against s;
- ``starts_<pair>.png``: the joint angles and torques over time of three of step 3's runs for each pair: from the
  grid start nearest the first take's start, from the start farthest from every take's start, and the slowest;
- ``cycle.png``: the joint angles over time of step 2's runs, with the arm and on its own;
- ``line_<line>.png``: the joint angles and torques over time of step 5's runs at s = 0, 0.5, and 1 on each line.
"""

from __future__ import annotations

import csv
import functools
import tomllib
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numpy.typing import NDArray
from skelarm import Skeleton

from arm_esn_ctrl.autonomous import Cycle, Setup, load_setups, task_cycle, task_names
from arm_esn_ctrl.demonstrations import endpoint_positions
from arm_esn_ctrl.metrics import distances_to_path
from arm_esn_ctrl.storage import resolve_run_path

REPORT = Path(__file__).resolve().parent
REPO_ROOT = REPORT.parents[1]
RESULTS = REPORT / "results"
SUMMARY = RESULTS / "summary"
ARM_CONFIG = REPO_ROOT / "experiments" / "demonstrations" / "reach_manual_v2_no_limits.toml"  # the robot
EXPERIMENT = "manual_demonstration_v2_closed_loop_attractors"
DT = 0.01  # the ESNs' period (s)
DPI = 90
CURVE_EVERY = 10  # the samples of step 3's runs at which the hand's distance from the curve is taken: every 0.1 s
CUT = 1.0  # the torque axes are cut just above the largest torque after this many seconds of a run (s)
LINE_STEPS = (0.0, 0.5, 1.0)  # the s of step 5's runs drawn over time
SKELETON = Skeleton.from_toml(ARM_CONFIG)

TEXT_COLOR = "#52514e"
TITLE_COLOR = "#0b0b0b"
GRID_COLOR = "#e1e0d9"
SURFACE_COLOR = "#fcfcfb"
TAUGHT_COLOR = "#b9b7b0"
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
GOAL_COLOR = "#7b3fa0"
ROBOT_COLOR, OWN_COLOR = "#1c5cab", "#eb6834"  # with the arm, and the ESN on its own
# The outcomes on the maps: a rest at the context's target in each winding of joint 1, a rest at another target,
# a cycle, and neither.
OUTCOMES = {
    "rest, winding -1": "#9ec5f4",
    "rest, winding 0": "#1c5cab",
    "rest, winding 1": "#0d366b",
    "rest at another target": "#d03b3b",
    "cycles": "#1baf7a",
    "neither": "#eda100",
}
FIXED_COLORS = ["#0b0b0b", "#7b3fa0", "#d03b3b", "#eda100", "#1baf7a"]
SERIES_COLORS = ["#1c5cab", "#d03b3b", "#eda100", "#1baf7a"]  # the distances at the end of step 5's runs
STEP_COLORS = {0.0: "#9ec5f4", 0.5: "#2a78d6", 1.0: "#0d366b"}
RUN_COLORS = ["#6da7ec", "#1c5cab", "#eb6834"]


def main() -> None:
    SUMMARY.mkdir(parents=True, exist_ok=True)
    figures: dict[str, Callable[[], Figure]] = {
        "outcomes.png": plot_outcomes,
        "settling.png": plot_settling,
        "spectra.png": plot_spectra,
        "exponents.png": plot_exponents,
        "continuation.png": plot_continuation,
        "cycle.png": plot_cycle_series,
    }
    for pair in pairs():
        figures[f"starts_{pair}.png"] = functools.partial(plot_start_series, pair)
    for line in lines():
        figures[f"line_{line}.png"] = functools.partial(plot_line_series, line)
    for file, plot in figures.items():
        plot().savefig(SUMMARY / file, dpi=DPI)
    print_tables()
    print(f"\nWrote {', '.join(figures)} to {SUMMARY}")


# ---------------------------------------------------------------------------- reading the runs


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
def run_dir(stem: str) -> Path:
    """The copy of the one run of a configuration under ``results``."""
    matches = sorted(p for p in RESULTS.glob(f"*-{stem}") if p.is_dir())
    if len(matches) != 1:
        msg = f"expected one run of {stem}, found {matches}"
        raise FileNotFoundError(msg)
    return matches[0]


@functools.cache
def config(directory: Path) -> dict[str, Any]:
    with (directory / "config.toml").open("rb") as f:
        return tomllib.load(f)


def esn_tables() -> list[dict[str, Any]]:
    """Step 3's ``[[esn]]`` tables: each ESN's key, label, and model."""
    return config(run_dir("starts"))["esn"]


@functools.cache
def setups(key: str) -> dict[str | None, Setup]:
    """Each task's setup of the ESN ``key``, by its context, or by None for an ESN of one task: its takes as the ESN
    was trained on them, read from the storage root."""
    table = next(table for table in esn_tables() if table["key"] == key)
    esn_path = resolve_run_path(table["model"])
    demonstrations = config(esn_path.parent)["demonstrations"]
    analysis = config(run_dir("starts"))["analysis"]
    evaluation = {
        "duration": 1.0,
        "hold": 0.0,
        "start_offsets_deg": [[0.0, 0.0]],
        "curve_tolerance": analysis["curve_tolerance"],
        "cycle_periods": analysis["cycle_periods"],
        "cycle_turns": analysis["cycle_turns"],
    }
    loaded = load_setups({"demonstrations": demonstrations, "esn": {"dt": DT}, "evaluation": evaluation})
    names: tuple[str | None, ...] = task_names(demonstrations) or (None,)
    return dict(zip(names, loaded, strict=True))


@functools.cache
def pairs() -> dict[str, tuple[str, str | None]]:
    """The pairs of an ESN and a context, by their names in file names (``R``, ``T_A``, ...)."""
    return {
        key if context is None else f"{key}_{context}": (key, context)
        for key in (table["key"] for table in esn_tables())
        for context in setups(key)
    }


def targets(key: str) -> dict[str, NDArray[np.float64]]:
    """The targets of the ESN ``key``'s tasks that have one, by the name its runs' columns give them."""
    return {name or "target": setup.target for name, setup in setups(key).items() if np.all(np.isfinite(setup.target))}


def cycle(key: str) -> Cycle | None:
    """What the ESN ``key``'s runs are measured against for whether they cycle, if it has a periodic task."""
    analysis = config(run_dir("starts"))["analysis"]
    for setup in setups(key).values():
        measured = task_cycle(setup, analysis)
        if measured is not None:
            return measured
    return None


def named_target(pair: str) -> str | None:
    """The target the pair's context names: ``target`` for R, the context for T, ``reach`` for S's reach."""
    key, context = pairs()[pair]
    names = targets(key)
    if context is None:
        return "target" if "target" in names else None
    return context if context in names else None


def take_starts(pair: str) -> NDArray[np.float64]:
    """The start postures of the takes of the pair's task, or of every take for an ESN of one task (deg)."""
    _, context = pairs()[pair]
    setup = setups(pairs()[pair][0])[context]
    return np.degrees(np.array([q[0] for q in setup.demos.values()]))


def starts_rows(pair: str) -> list[dict[str, Any]]:
    return read_csv(run_dir("starts") / f"starts_{pair}.csv")


def fixed_rows(pair: str) -> list[dict[str, Any]]:
    return read_csv(run_dir("fixed_points") / f"fixed_points_{pair}.csv")


def spectra(pair: str) -> Any:
    return np.load(run_dir("fixed_points") / f"spectra_{pair}.npz")


def runs_path(pair: str) -> Path:
    """Step 3's arrays of a pair under the storage root."""
    return resolve_run_path(f"results/{EXPERIMENT}/{run_dir('starts').name}") / f"runs_{pair}.npz"


@functools.cache
def lines() -> tuple[str, ...]:
    """Step 5's lines, by their names in file names (``S_reach_to_ellipse``, ...)."""
    return tuple(f"{line['esn']}_{line['from']}_to_{line['to']}" for line in config(run_dir("continuation"))["line"])


def line_table(line: str) -> dict[str, Any]:
    return next(t for t in config(run_dir("continuation"))["line"] if f"{t['esn']}_{t['from']}_to_{t['to']}" == line)


def line_rows(line: str) -> list[dict[str, Any]]:
    return read_csv(run_dir("continuation") / f"continuation_{line}.csv")


def exponent_rows() -> list[dict[str, Any]]:
    return read_csv(run_dir("exponents") / "exponents.csv")


# ---------------------------------------------------------------------------- measures


def hand(q: NDArray[Any]) -> NDArray[np.float64]:
    """The hand's position for joint angles ``q`` (rad) shaped ``(..., 2)``: the two links' forward kinematics,
    checked against skelarm's in ``check_hand``."""
    upper, forearm = (link.prop.length for link in SKELETON.links[1:])
    q = np.asarray(q, dtype=np.float64)
    first, both = q[..., 0], q[..., 0] + q[..., 1]
    return np.stack(
        [upper * np.cos(first) + forearm * np.cos(both), upper * np.sin(first) + forearm * np.sin(both)], axis=-1
    )


def check_hand() -> None:
    q = np.radians([[0.0, 0.0], [114.0, 74.0], [-246.0, 75.0], [30.0, -120.0]])
    assert np.allclose(hand(q), endpoint_positions(SKELETON, q), atol=1e-9)


def kind(row: dict[str, Any], pair: str) -> str:
    """A step 3 run's outcome as the maps colour it."""
    outcome = row["outcome"]
    if outcome.startswith("rest"):
        if outcome.removeprefix("rest ") != named_target(pair):
            return "rest at another target"
        return f"rest, winding {int(row['final_winding'])}"
    return outcome


@functools.cache
def settling(pair: str) -> NDArray[np.float64]:
    """For each of step 3's runs, when its hand is at the target for good (a rest) or on the curve for good (a
    cycle): the first instant after which it stays within 20 mm of the target, or of the curve, sampled every
    ``CURVE_EVERY`` periods; NaN for a run of neither (s)."""
    key, _ = pairs()[pair]
    analysis = config(run_dir("starts"))["analysis"]
    radius = analysis["rest_radius"]
    rows = starts_rows(pair)
    q = np.load(runs_path(pair))["q"]
    times = DT * np.arange(q.shape[1])
    result = np.full(len(rows), np.nan)
    measured = cycle(key)
    for i, row in enumerate(rows):
        outcome = row["outcome"]
        if outcome.startswith("rest"):
            target = targets(key)[outcome.removeprefix("rest ")]
            off = np.linalg.norm(hand(q[i]) - target, axis=1) > radius
            sampled = times
        elif outcome == "cycles" and measured is not None:
            sampled = times[::CURVE_EVERY]
            off = distances_to_path(hand(q[i, ::CURVE_EVERY]), measured.curve) > analysis["curve_tolerance"]
        else:
            continue
        last = np.flatnonzero(off)
        result[i] = 0.0 if len(last) == 0 else sampled[min(last[-1] + 1, len(sampled) - 1)]
    return result


def representative(pair: str) -> list[tuple[int, str]]:
    """Three of step 3's runs drawn over time: from the grid start nearest the first take's start, from the start
    farthest in joint space from every take's start, and the slowest to its outcome; with a label each."""
    rows = starts_rows(pair)
    grid = np.array([[row["q1_deg"], row["q2_deg"]] for row in rows])
    taken = take_starts(pair)
    near = int(np.argmin(np.linalg.norm(grid - taken[0], axis=1)))
    apart = np.min(np.linalg.norm(grid[:, np.newaxis] - taken[np.newaxis], axis=2), axis=1)
    far = int(np.argmax(apart))
    times = settling(pair)
    slowest = int(np.nanargmax(times)) if np.any(np.isfinite(times)) else far
    return [
        (near, "nearest the first take's start"),
        (far, f"farthest from the takes' starts ({apart[far]:.0f}°)"),
        (slowest, f"slowest, {times[slowest]:.1f} s"),
    ]


def ratio(first: float, second: float) -> float:
    return abs(first) / abs(second)


# ---------------------------------------------------------------------------- figures


def style(ax: Axes) -> None:
    ax.set_facecolor(SURFACE_COLOR)
    ax.grid(color=GRID_COLOR, linewidth=0.8)
    ax.tick_params(colors=TEXT_COLOR, labelcolor=TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)


def title(pair: str) -> str:
    key, context = pairs()[pair]
    return key if context is None else f"{key}, context {context}"


def grid_axes(fig: Figure) -> NDArray[Any]:
    """A panel per pair, two rows of four, the last for the legend."""
    axes = fig.subplots(2, 4, sharex=True, sharey=True)
    for ax in axes[-1]:
        ax.set_xlabel("joint 1 at the start (deg)", color=TEXT_COLOR)
    for ax in axes[:, 0]:
        ax.set_ylabel("joint 2 at the start (deg)", color=TEXT_COLOR)
    return axes


def draw_grid(ax: Axes, pair: str, values: NDArray[np.float64], cmap: Any, norm: Any) -> None:
    """Values over the grid of start postures, joint 1 horizontal, and the fixed points and the takes' starts."""
    rows = starts_rows(pair)
    q1 = np.unique([row["q1_deg"] for row in rows])
    q2 = np.unique([row["q2_deg"] for row in rows])
    step = q1[1] - q1[0]
    ax.pcolormesh(
        np.append(q1, q1[-1] + step) - step / 2,
        np.append(q2, q2[-1] + step) - step / 2,
        values.reshape(len(q2), len(q1)),  # joint 1 the fastest
        cmap=cmap,
        norm=norm,
        zorder=1,
    )
    mark_postures(ax, pair)
    ax.set_title(title(pair), color=TITLE_COLOR, fontsize=10)
    ax.tick_params(colors=TEXT_COLOR, labelcolor=TEXT_COLOR)
    ax.set_xticks(np.arange(-270, 181, 90))
    ax.set_yticks(np.arange(-180, 181, 90))


def mark_postures(ax: Axes, pair: str) -> None:
    for row in fixed_rows(pair):
        attracts = row["system_n_unstable"] == 0
        ax.plot(
            row["q1_deg"],
            row["q2_deg"],
            marker="o",
            markersize=9,
            markeredgewidth=1.8,
            markeredgecolor="white" if attracts else "#0b0b0b",
            markerfacecolor="#0b0b0b" if attracts else "none",
            zorder=4,
        )
    for q1, q2 in take_starts(pair):
        ax.plot(q1, q2, marker="x", color="white", markersize=7, markeredgewidth=3.0, zorder=3)
        ax.plot(q1, q2, marker="x", color="#d03b3b", markersize=6, markeredgewidth=1.5, zorder=3.5)


def posture_handles() -> list[Any]:
    return [
        Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor="#0b0b0b", markeredgecolor="white",
               label="fixed point, attracts with the arm"),
        Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor="none", markeredgecolor="#0b0b0b",
               markeredgewidth=1.8, label="fixed point, unstable with the arm"),
        Line2D([], [], marker="x", linestyle="", markersize=7, color="#d03b3b", markeredgewidth=1.5,
               label="a take's start posture"),
    ]  # fmt: skip


def plot_outcomes() -> Figure:
    fig = Figure(figsize=(17, 8.6), facecolor=SURFACE_COLOR, layout="constrained")
    fig.suptitle(
        "Step 3: the outcome of the 60 s run from rest at each start posture, every 10°, for each pair of an ESN and a"
        " context;\nrests are shaded by the winding of joint 1 at the end",
        color=TITLE_COLOR,
    )
    axes = grid_axes(fig)
    names = list(OUTCOMES)
    cmap = ListedColormap(list(OUTCOMES.values()))
    norm = BoundaryNorm(np.arange(-0.5, len(names)), len(names))
    for ax, pair in zip(axes.flat, pairs(), strict=False):
        values = np.array([names.index(kind(row, pair)) for row in starts_rows(pair)], dtype=np.float64)
        draw_grid(ax, pair, values, cmap, norm)
    legend = axes.flat[-1]
    legend.axis("off")
    handles = [Patch(facecolor=color, label=name) for name, color in OUTCOMES.items()] + posture_handles()
    legend.legend(handles=handles, loc="center", frameon=False, labelcolor=TEXT_COLOR)
    return fig


def plot_settling() -> Figure:
    fig = Figure(figsize=(17, 8.6), facecolor=SURFACE_COLOR, layout="constrained")
    fig.suptitle(
        "Step 3: when the hand is within 20 mm of the target for good (rests) or of the curve for good (cycles, taken"
        " every 0.1 s),\nfrom each start posture; gray: neither",
        color=TITLE_COLOR,
    )
    axes = grid_axes(fig)
    cmap = LinearSegmentedColormap.from_list("blues", BLUES).with_extremes(bad=TAUGHT_COLOR)
    top = 5.0 * np.ceil(max(float(np.nanmax(settling(pair))) for pair in pairs()) / 5.0)
    norm = Normalize(0.0, top)
    for ax, pair in zip(axes.flat, pairs(), strict=False):
        draw_grid(ax, pair, np.ma.masked_invalid(settling(pair)), cmap, norm)
    legend = axes.flat[-1]
    legend.axis("off")
    colorbar = fig.colorbar(
        ScalarMappable(norm, cmap), ax=legend, location="top", fraction=0.1, shrink=0.8, pad=0.0, anchor=(0.5, 0.0)
    )
    colorbar.set_label("time to the outcome (s)", color=TEXT_COLOR)
    colorbar.ax.tick_params(colors=TEXT_COLOR, labelcolor=TEXT_COLOR)
    legend.legend(handles=posture_handles(), loc="center", frameon=False, labelcolor=TEXT_COLOR)
    return fig


def plot_spectra() -> Figure:
    fig = Figure(figsize=(17, 8.6), facecolor=SURFACE_COLOR, layout="constrained")
    fig.suptitle(
        "Step 1 and step 4: the 12 largest eigenvalue moduli at each fixed point, with the arm (dots, solid) and the"
        " ESN on its own (open, dashed);\nabove 1 a mode grows",
        color=TITLE_COLOR,
    )
    axes = fig.subplots(2, 4, sharex=True)
    rank = np.arange(1, 13)
    for ax, pair in zip(axes.flat, pairs(), strict=False):
        style(ax)
        ax.axhline(1.0, color=TEXT_COLOR, linewidth=1.2, zorder=2)
        arrays = spectra(pair)
        handles = []
        for row in fixed_rows(pair):
            j = int(row["fixed_point"])
            color = FIXED_COLORS[j % len(FIXED_COLORS)]
            system = np.abs(arrays[f"system_eigenvalues_{j}"][: len(rank)])
            own = np.abs(arrays[f"eigenvalues_{j}"][: len(rank)])
            ax.plot(rank, system, color=color, marker="o", markersize=4, linewidth=1.2, zorder=3)
            ax.plot(rank, own, color=color, marker="o", markersize=6, markerfacecolor="none", linestyle="--",
                    linewidth=1.0, zorder=3)  # fmt: skip
            attracts = "attracts" if row["system_n_unstable"] == 0 else f"{int(row['system_n_unstable'])} unstable"
            where = f"({row['q1_deg']:.0f}°, {row['q2_deg']:.0f}°)"
            handles.append(Line2D([], [], color=color, marker="o", markersize=4, label=f"{j} {where}: {attracts}"))
        ax.legend(handles=handles, fontsize=8, frameon=False, labelcolor=TEXT_COLOR, loc="upper right")
        ax.set_title(title(pair), color=TITLE_COLOR, fontsize=10)
        ax.set_ylim(0.9, 1.02)
    for ax in axes[-1]:
        ax.set_xlabel("rank by modulus", color=TEXT_COLOR)
    for ax in axes[:, 0]:
        ax.set_ylabel("eigenvalue modulus", color=TEXT_COLOR)
    axes.flat[-1].axis("off")
    return fig


def exponent_pairs() -> list[str]:
    return [f"{t['key']}{'_' + t['context'] if 'context' in t else ''}" for t in config(run_dir("exponents"))["esn"]]


def plot_exponents() -> Figure:
    fig = Figure(figsize=(15, 9.5), facecolor=SURFACE_COLOR, layout="constrained")
    span = config(run_dir("exponents"))["measure"]
    fig.suptitle(
        f"Step 2 and step 4: the ten largest Lyapunov exponents over {span['periods']} taught periods after"
        f" {span['settle']:g} s, and the hand's paths over those periods",
        color=TITLE_COLOR,
    )
    axes = fig.subplots(2, 2)
    by_arm = {(row["esn"], row["arm"]): row for row in exponent_rows()}
    for col, pair in enumerate(exponent_pairs()):
        key, _ = pairs()[pair]
        ax = axes[0, col]
        style(ax)
        ax.axhline(0.0, color=TEXT_COLOR, linewidth=1.0, zorder=2)
        for arm, color, marker, label in (("robot", ROBOT_COLOR, "o", "with the arm"),
                                          ("own", OWN_COLOR, "s", "on its own")):  # fmt: skip
            row = by_arm[(key, arm)]
            values = [row[f"exponent{k}_per_s"] for k in range(1, 11)]
            ax.plot(range(1, 11), values, color=color, marker=marker, linewidth=1.2, label=label, zorder=3)
            ax.annotate(
                f"λ1 {values[0]:+.4f}, λ2 {values[1]:+.3f} /s, |λ1|/|λ2| {ratio(values[0], values[1]):.3f}",
                (0.02, 0.06 if arm == "robot" else 0.14),
                xycoords="axes fraction",
                color=color,
                fontsize=9,
            )
        ax.set_title(title(pair), color=TITLE_COLOR, fontsize=10)
        ax.set_xlabel("exponent", color=TEXT_COLOR)
        ax.set_ylabel("exponent (1/s)", color=TEXT_COLOR)
        ax.set_xticks(range(1, 11))
        ax.legend(frameon=False, labelcolor=TEXT_COLOR, loc="upper right")

        ax = axes[1, col]
        style(ax)
        arrays = np.load(run_dir("exponents") / f"exponents_{pair}.npz")
        measured = cycle(key)
        assert measured is not None
        ax.plot(measured.curve[:, 0], measured.curve[:, 1], color=GOAL_COLOR, linewidth=4.0, alpha=0.35, zorder=2)
        for name, color in (("q_robot", ROBOT_COLOR), ("q_own", OWN_COLOR)):
            q = arrays[name]
            counted = DT * np.arange(len(q)) >= span["settle"]
            points = hand(q[counted])
            ax.plot(points[:, 0], points[:, 1], color=color, linewidth=0.8, alpha=0.8, zorder=3)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)", color=TEXT_COLOR)
        ax.set_ylabel("y (m)", color=TEXT_COLOR)
        ax.set_title(f"{title(pair)}: the hand over the counted periods; the ellipse wide", color=TITLE_COLOR,
                     fontsize=10)  # fmt: skip
    return fig


def plot_continuation() -> Figure:
    names = lines()
    fig = Figure(figsize=(20, 8.6), facecolor=SURFACE_COLOR, layout="constrained")
    fig.suptitle(
        "Step 5: against s, the continued fixed point's largest eigenvalue modulus with the arm (filled: attracts),"
        "\nand the hand at the end of each step's 60 s run: its distance from each target and, for S, the curve RMS"
        " (large marks: the run rests at a target or cycles; gray line: 20 mm)",
        color=TITLE_COLOR,
    )
    axes = fig.subplots(2, len(names), sharex=True)
    for col, line in enumerate(names):
        rows = line_rows(line)
        key = line_table(line)["esn"]
        s = np.array([row["s"] for row in rows])
        ax = axes[0, col]
        style(ax)
        ax.axhline(1.0, color=TEXT_COLOR, linewidth=1.2, zorder=2)
        modulus = np.array([row["system_max_modulus"] for row in rows])
        attracts = np.array([row["system_n_unstable"] == 0 and row["converged"] for row in rows])
        ax.plot(s, modulus, color=ROBOT_COLOR, linewidth=1.0, zorder=3)
        ax.plot(s[attracts], modulus[attracts], "o", color=ROBOT_COLOR, zorder=4)
        ax.plot(s[~attracts], modulus[~attracts], "o", color=ROBOT_COLOR, markerfacecolor="none", zorder=4)
        table = line_table(line)
        ax.set_title(f"{key}, from {table['from']} to {table['to']}", color=TITLE_COLOR, fontsize=10)
        ax.set_ylim(0.975, 1.015)

        ax = axes[1, col]
        style(ax)
        ax.set_yscale("log")
        ax.axhline(20.0, color=TEXT_COLOR, linewidth=1.2, zorder=2)
        series = {f"from {name}": f"distance_{name}_m" for name in targets(key)}
        if cycle(key) is not None:
            series["curve RMS"] = "curve_rms_m"
        for k, (label, column) in enumerate(series.items()):
            color = SERIES_COLORS[k]
            values = 1000 * np.array([row[column] for row in rows])
            ax.plot(s, values, color=color, linewidth=1.0, marker="o", markersize=3, label=label, zorder=3)
            hit = np.array(
                [
                    (column == "curve_rms_m" and row["outcome"] == "cycles")
                    or row["outcome"] == f"rest {column.removeprefix('distance_').removesuffix('_m')}"
                    for row in rows
                ]
            )
            ax.plot(s[hit], values[hit], "o", color=color, markersize=9, zorder=4)
        ax.set_ylim(1.0, 2500.0)
        ax.legend(frameon=False, labelcolor=TEXT_COLOR, fontsize=9, loc="lower center", ncol=2)
        ax.set_xlabel("s", color=TEXT_COLOR)
    axes[0, 0].set_ylabel("largest |λ| with the arm", color=TEXT_COLOR)
    axes[1, 0].set_ylabel("at the run's end (mm)", color=TEXT_COLOR)
    return fig


def series_axes(fig: Figure, columns: int) -> NDArray[Any]:
    """Four rows, the joint angles and torques of joints 1 and 2, a column per run."""
    axes = fig.subplots(4, columns, sharex=True, squeeze=False)
    for ax in axes.flat:
        style(ax)
    for row, label in enumerate(("joint 1 (deg)", "joint 2 (deg)", "joint 1 torque (N m)", "joint 2 torque (N m)")):
        axes[row, 0].set_ylabel(label, color=TEXT_COLOR)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)", color=TEXT_COLOR)
    return axes


def draw_series(axes: NDArray[Any], col: int, q: NDArray[Any], tau: NDArray[Any] | None, color: str) -> str:
    """A run's joint angles (rad, every period from 0) and held torques; each torque axis cut just above the largest
    after the first ``CUT`` seconds. The largest torque's text."""
    times = DT * np.arange(len(q))
    for joint in range(2):
        axes[joint, col].plot(times, np.degrees(q[:, joint]), color=color, linewidth=1.2)
    if tau is None:
        return ""
    held = DT * np.arange(len(tau))
    for joint in range(2):
        ax = axes[2 + joint, col]
        ax.step(held, tau[:, joint], where="post", color=color, linewidth=1.0)
        later = np.abs(tau[held >= CUT, joint])
        top = max(1.15 * float(later.max()), 0.05)
        ax.set_ylim(-top, top)
    peak = np.abs(tau).max(axis=0)
    at = DT * np.argmax(np.abs(tau).max(axis=1))
    return f"peak |τ| {peak[0]:.1f}, {peak[1]:.1f} N m (largest at {at:.2f} s)"


def plot_start_series(pair: str) -> Figure:
    chosen = representative(pair)
    rows = starts_rows(pair)
    with np.load(runs_path(pair)) as arrays:
        q = arrays["q"][[i for i, _ in chosen]]
        tau = arrays["tau"][[i for i, _ in chosen]]
    fig = Figure(figsize=(18, 10.5), facecolor=SURFACE_COLOR, layout="constrained")
    fig.suptitle(
        f"Step 3, {title(pair)}: the joint angles and joint torques of three runs from rest over the 60 s;\neach torque"
        " axis is cut just above the largest torque after the first second: the first second's peak is in each title",
        color=TITLE_COLOR,
    )
    axes = series_axes(fig, len(chosen))
    for col, (i, what) in enumerate(chosen):
        row = rows[i]
        peak = draw_series(axes, col, q[col], tau[col], RUN_COLORS[col])
        axes[0, col].set_title(
            f"from ({row['q1_deg']:.0f}°, {row['q2_deg']:.0f}°), {what}:\n{row['outcome']}; {peak}",
            color=TITLE_COLOR,
            fontsize=10,
        )
        axes[0, col].set_xlim(0.0, DT * (q.shape[1] - 1))
    return fig


def plot_cycle_series() -> Figure:
    names = exponent_pairs()
    fig = Figure(figsize=(16, 6.5), facecolor=SURFACE_COLOR, layout="constrained")
    fig.suptitle(
        "Step 2: the joint angles of the runs from the take's start on the curve, with the arm (blue) and the ESN"
        " on its own (orange);\nthe runs keep no torques: step 3's runs of E and S, context ellipse, from the take's"
        " start show them",
        color=TITLE_COLOR,
    )
    axes = fig.subplots(2, len(names), sharex=True)
    for col, pair in enumerate(names):
        arrays = np.load(run_dir("exponents") / f"exponents_{pair}.npz")
        for name, color in (("q_robot", ROBOT_COLOR), ("q_own", OWN_COLOR)):
            q = arrays[name]
            times = DT * np.arange(len(q))
            for joint in range(2):
                axes[joint, col].plot(times, np.degrees(q[:, joint]), color=color, linewidth=1.0)
        for joint in range(2):
            style(axes[joint, col])
            axes[joint, col].axvline(config(run_dir("exponents"))["measure"]["settle"], color=TEXT_COLOR,
                                     linewidth=1.0)  # fmt: skip
        axes[0, col].set_title(f"{title(pair)}; the exponents are summed after the gray line", color=TITLE_COLOR,
                               fontsize=10)  # fmt: skip
        axes[-1, col].set_xlabel("time (s)", color=TEXT_COLOR)
    for joint in range(2):
        axes[joint, 0].set_ylabel(f"joint {joint + 1} (deg)", color=TEXT_COLOR)
    return fig


def plot_line_series(line: str) -> Figure:
    rows = line_rows(line)
    arrays = np.load(run_dir("continuation") / f"continuation_{line}.npz")
    s = arrays["s"]
    table = line_table(line)
    fig = Figure(figsize=(18, 10.5), facecolor=SURFACE_COLOR, layout="constrained")
    fig.suptitle(
        f"Step 5, {table['esn']} from {table['from']} to {table['to']}: the joint angles and joint torques of the 60 s"
        " runs at three steps,\neach from where the step before's run ended; each torque axis is cut just above the"
        " largest torque after the first second: the first second's peak is in each title",
        color=TITLE_COLOR,
    )
    axes = series_axes(fig, len(LINE_STEPS))
    for col, step in enumerate(LINE_STEPS):
        k = int(np.argmin(np.abs(s - step)))
        peak = draw_series(axes, col, arrays["q"][k], arrays["tau"][k], STEP_COLORS[step])
        row = rows[k]
        axes[0, col].set_title(
            f"s = {s[k]:.2f}: {row['outcome']}, ends at ({row['final_q1_deg']:.0f}°, {row['final_q2_deg']:.0f}°);\n"
            f"{peak}",
            color=TITLE_COLOR,
            fontsize=10,
        )
        axes[0, col].set_xlim(0.0, DT * (arrays["q"].shape[1] - 1))
    return fig


# ---------------------------------------------------------------------------- tables


def print_table(header: list[str], body: list[list[str]]) -> None:
    """Rows of text in columns as wide as their widest cell, the header first."""
    widths = [max(len(line[k]) for line in [header, *body]) for k in range(len(header))]
    for line in [header, *body]:
        print("  " + "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip())


def spread(values: list[float] | NDArray[np.float64], fmt: str, scale: float = 1.0) -> str:
    """The median and the largest of some values, or a dash for none."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return "-"
    return f"{format(scale * np.median(values), fmt)} ({format(scale * values.max(), fmt)})"


def print_tables() -> None:
    check_hand()
    print_parameters()
    print_starts()
    print_fixed_points()
    print_exponents()
    print_continuation()


def print_parameters() -> None:
    print("\n== The ESNs, each as its report trained it (the [esn] table of its esn.toml)")
    names = ("leak_rate", "spectral_radius", "input_scaling", "ridge", "seed", "n_neurons", "sparsity", "bias",
             "warmup", "context_scaling", "teacher_noise_deg")  # fmt: skip
    body = []
    for table in esn_tables():
        esn_path = resolve_run_path(table["model"])
        with esn_path.open("rb") as f:
            settings = tomllib.load(f)["esn"]
        takes = ", ".join(f"{name or 'all'}: {len(setup.demos)}" for name, setup in setups(table["key"]).items())
        body.append([table["key"], esn_path.parent.name, *[f"{settings[name]:g}" for name in names], takes])
    print_table(["ESN", "run", *names, "takes"], body)


def print_starts() -> None:
    print("\n== Step 3: from rest at the 1,620 start postures, 60 s each")
    header = ["pair", "rests (by winding)", "cycles", "neither", "largest torque (N m)", "end distance (mm)",
              "curve RMS (mm)", "to the outcome (s)"]  # fmt: skip
    body = []
    for pair in pairs():
        rows = starts_rows(pair)
        counts = Counter(row["outcome"] for row in rows)
        rests = []
        for outcome in sorted(name for name in counts if name.startswith("rest")):
            windings = Counter(int(row["final_winding"]) for row in rows if row["outcome"] == outcome)
            by = ", ".join(f"{w:+d}: {n}" for w, n in sorted(windings.items()))
            rests.append(f"{outcome} {counts[outcome]} ({by})")
        torque = [max(row["peak_tau1_nm"], row["peak_tau2_nm"]) for row in rows]
        distance = [
            row[f"distance_{row['outcome'].removeprefix('rest ')}_m"]
            for row in rows
            if row["outcome"].startswith("rest")
        ]
        rms = [row["curve_rms_m"] for row in rows if row["outcome"] == "cycles"]
        body.append(
            [
                pair,
                "; ".join(rests) or "0",
                str(counts["cycles"]),
                str(counts["neither"]),
                spread(torque, ".1f"),
                spread(distance, ".1f", 1000.0),
                spread(rms, ".1f", 1000.0),
                spread(settling(pair), ".1f"),
            ]
        )
    print_table(header, body)
    print("  (median (largest); 'to the outcome': when the hand is at the target or on the curve for good)")

    print("\nThe claims of step 3:")
    total = {pair: len(starts_rows(pair)) for pair in pairs()}

    def count(pair: str, outcome: str) -> int:
        return sum(1 for row in starts_rows(pair) if row["outcome"] == outcome)

    print(f"  A6: R rests at the target from {count('R', 'rest target')} of {total['R']} starts")
    for context in ("A", "B", "C"):
        pair = f"T_{context}"
        others = sum(
            1 for row in starts_rows(pair) if row["outcome"].startswith("rest") and row["outcome"] != f"rest {context}"
        )
        print(
            f"  A7: T under {context} rests at a target it does not name from {others} of {total[pair]} starts;"
            f" at {context} from {count(pair, f'rest {context}')}"
        )
    print(f"  A8: E cycles from {count('E', 'cycles')} of {total['E']} starts")
    print(
        f"  A9: S rests at the target under reach from {count('S_reach', 'rest reach')} of {total['S_reach']} starts,"
        f" and cycles under ellipse from {count('S_ellipse', 'cycles')} of {total['S_ellipse']}"
    )

    print("\nThe runs drawn over time (starts_<pair>.png):")
    for pair in pairs():
        rows = starts_rows(pair)
        text = "; ".join(
            f"{what}: ({rows[i]['q1_deg']:.0f}°, {rows[i]['q2_deg']:.0f}°), {rows[i]['outcome']}"
            for i, what in representative(pair)
        )
        print(f"  {pair}: {text}")


def print_fixed_points() -> None:
    print("\n== Step 1 and step 4: the fixed points, the arm at rest at their postures")
    for pair in pairs():
        key, _ = pairs()[pair]
        names = list(targets(key))
        header = ["#", "posture (deg)", "wind.", *[f"from {name} (mm)" for name in names], "with the arm",
                  "on its own", "τ arm (s)", "τ own (s)", "from starts", "from ends", "rest ends"]  # fmt: skip
        body = []
        for row in fixed_rows(pair):
            body.append(
                [
                    str(int(row["fixed_point"])),
                    f"({row['q1_deg']:.1f}, {row['q2_deg']:.1f})",
                    f"{int(row['winding']):+d}",
                    *[f"{1000 * row[f'distance_{name}_m']:.1f}" for name in names],
                    stability(row, "system_"),
                    stability(row, ""),
                    f"{row['system_time_constant_s']:.2f}",
                    f"{row['time_constant_s']:.2f}",
                    str(int(row["from_starts"])),
                    str(int(row["from_ends"])),
                    str(int(row["rest_ends"])),
                ]
            )
        print(f"\n{title(pair)}:")
        print_table(header, body)

    radius = config(run_dir("starts"))["analysis"]["rest_radius"]

    def attracting_near(pair: str, name: str) -> int:
        return sum(
            1 for row in fixed_rows(pair) if row["system_n_unstable"] == 0 and row[f"distance_{name}_m"] <= radius
        )

    print("\nThe claims of step 1 (attracting with the arm, within 20 mm):")
    print(f"  A1: R, at the target: {attracting_near('R', 'target')}")
    for context in ("A", "B", "C"):
        others = {name: attracting_near(f"T_{context}", name) for name in ("A", "B", "C") if name != context}
        text = ", ".join(f"at {name}: {n}" for name, n in others.items())
        print(f"  A2: T under {context}, at {context}: {attracting_near(f'T_{context}', context)}; {text}")
    print(f"  A3: S under reach, at the target: {attracting_near('S_reach', 'reach')}")
    for pair in ("E", "S_ellipse"):
        attracting = sum(1 for row in fixed_rows(pair) if row["system_n_unstable"] == 0)
        print(f"  A4: {title(pair)}: {attracting} of {len(fixed_rows(pair))} fixed points attract with the arm")


def stability(row: dict[str, Any], prefix: str) -> str:
    unstable = int(row[f"{prefix}n_unstable"])
    text = "attracts" if unstable == 0 else f"{unstable} unstable"
    return f"{text}, |λ| {row[f'{prefix}max_modulus']:.5f}"


def print_exponents() -> None:
    print("\n== Step 2 and step 4: the ten largest Lyapunov exponents (1/s) along the cycle")
    header = ["pair", "arm", "exponents", "|λ1|/|λ2|", "A5", "outcome", "turns", "curve RMS (mm)"]
    body = []
    for row in exponent_rows():
        values = [row[f"exponent{k}_per_s"] for k in range(1, 11)]
        holds = values[1] < 0.0 and ratio(values[0], values[1]) < 0.1
        body.append(
            [
                row["esn"] + (f", {row['context']}" if row["context"] else ""),
                "with the arm" if row["arm"] == "robot" else "on its own",
                " ".join(f"{v:+.4f}" for v in values),
                f"{ratio(values[0], values[1]):.3f}",
                "holds" if holds else "fails",
                row["outcome"],
                f"{row['turns']:.2f}",
                f"{1000 * row['curve_rms_m']:.1f}",
            ]
        )
    print_table(header, body)
    print("  (A5: the second exponent negative and |λ1| below a tenth of |λ2|; A5 is claimed with the arm)")


def print_continuation() -> None:
    print("\n== Step 5: the context moved along a line, 21 steps")
    for line in lines():
        table = line_table(line)
        key = table["esn"]
        names = list(targets(key))
        rms = cycle(key) is not None
        header = ["s", "fixed point (deg)", "its hand (m)", "with the arm", "run's outcome", "end (deg)",
                  "end hand (m)", *[f"from {name} (mm)" for name in names], *(["RMS (mm)"] if rms else []),
                  "end speed (deg/s)", "peak τ (N m)"]  # fmt: skip
        body = []
        for row in line_rows(line):
            converged = row["converged"]
            body.append(
                [
                    f"{row['s']:.2f}",
                    f"({row['fixed_q1_deg']:.1f}, {row['fixed_q2_deg']:.1f})" if converged else "not found",
                    f"({row['fixed_hand_x_m']:.3f}, {row['fixed_hand_y_m']:.3f})" if converged else "-",
                    stability(row, "system_") if converged else "-",
                    row["outcome"],
                    f"({row['final_q1_deg']:.1f}, {row['final_q2_deg']:.1f})",
                    f"({row['final_hand_x_m']:.3f}, {row['final_hand_y_m']:.3f})",
                    *[f"{1000 * row[f'distance_{name}_m']:.1f}" for name in names],
                    *([f"{1000 * row['curve_rms_m']:.1f}"] if rms else []),
                    f"{row['final_speed_dps']:.3g}",
                    f"{row['peak_tau1_nm']:.2f}, {row['peak_tau2_nm']:.2f}",
                ]
            )
        print(f"\n{key}, from {table['from']} to {table['to']} (from the fixed point nearest {table['target']}):")
        print_table(header, body)


if __name__ == "__main__":
    main()
