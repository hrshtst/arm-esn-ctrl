# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""Make the figures of the IEEE Access draft.

    uv run python manuscripts/IEEE_ACCESS/figures/make_figures.py

or ``make figures`` in ``manuscripts/IEEE_ACCESS``. It reads the copies of the runs under the
reports' ``results/`` (023, 025, 027, 028, 029, and 030), the takes under their ``data/``,
and the robot runs' logs under the storage root, which are not kept in Git. It reads
nothing else and writes only the figures, as PDF, into this directory. It prints the
numbers the captions quote.

- ``loop.pdf``: the closed loop of the ESN, the joint PD, and the arm;
- ``tasks.pdf``: the taught hand paths of R, T, and E;
- ``reaches.pdf``: R's and T's hand paths from the 36 unseen starts;
- ``ellipse.pdf``: E and S joining the ellipse from the 36 untaught starts;
- ``switching.pdf``: T's changes of context and S's back-and-forth, over time;
- ``disturbances.pdf``: R and E under the pushes, and E's block, over time;
- ``attractors.pdf``: report 029's basins, fixed points, cycles, and Lyapunov exponents;
- ``context.pdf``: report 029's rest against the context between taught values;
- ``baselines.pdf``: report 030's runs that pass, by claim and arm;
- ``takes.pdf``: report 030's fewer takes, R from the 36 unseen starts.
"""

from __future__ import annotations

import csv
import functools
import itertools
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from numpy.typing import NDArray
from skelarm import Skeleton, StateLog

from arm_esn_ctrl.autonomous import CURVE_SIDES
from arm_esn_ctrl.demonstrations import endpoint_positions, resample_joint_angles, task_path
from arm_esn_ctrl.metrics import distances_to_path
from arm_esn_ctrl.storage import resolve_run_path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
REPORTS = REPO_ROOT / "reports"
DEMOS = REPO_ROOT / "experiments" / "demonstrations"
ARM_CONFIG = DEMOS / "reach_manual_v2_no_limits.toml"  # the robot of every task
TRACKER = "pd_w20_z0.4"  # the one tracker's directory in a robot run
DT = 0.01  # the ESNs' period (s)
HOLD = 2.0  # the hold window after arrival (s)

R, T, E, S = (
    "023-one-target-from-many-starts",
    "025-three-targets-by-context",
    "027-a-periodic-motion-by-hand",
    "028-a-reach-and-a-periodic-motion-in-one-esn",
)
ATTRACTORS, BASELINES = "029-closed-loop-attractors", "030-dmp-and-seds-baselines"
EXPERIMENTS = {  # each report's experiment under the storage root
    R: "manual_demonstration_v2_many_starts",
    T: "manual_demonstration_v2_targets",
    E: "manual_demonstration_v2_periodic",
    S: "manual_demonstration_v2_reach_and_ellipse",
}
TAKES = {  # the takes as the ESNs were trained on them, the reports' copies
    "R": [
        REPORTS / R / "data" / "20261117-164658-reach_manual_v2_no_limits" / f"demo_{i:02d}_filtered.sklog.npz"
        for i in range(9)
    ],
    **{
        label: [
            next((REPORTS / T / "data").glob(f"*-reach_manual_v2_targets_{label.lower()}"))
            / f"demo_{i:02d}_filtered.sklog.npz"
            for i in range(9)
        ]
        for label in "ABC"
    },
    "E": [REPORTS / E / "data" / "20261119-093746-ellipse_manual_v2_no_limits" / "demo_00_filtered.sklog.npz"],
}

with ARM_CONFIG.open("rb") as _f:
    _ARM = tomllib.load(_f)
with (DEMOS / "reach_manual_v2_targets.toml").open("rb") as _f:
    _TARGETS = tomllib.load(_f)
with (DEMOS / "ellipse_manual_v2_no_limits.toml").open("rb") as _f:
    _ELLIPSE = tomllib.load(_f)
SKELETON = Skeleton.from_toml(ARM_CONFIG)
LINKS = tuple(float(link.prop.length) for link in SKELETON.links[1:])  # upper arm, forearm (m)
TARGET = np.array(_ARM["task"]["target"]["pos"])  # R's and S's target (m)
TOLERANCE = float(_ARM["task"]["target"]["tolerance"])  # the goal's radius (m)
TARGETS = {t["label"]: np.array(t["pos"]) for t in _TARGETS["task"]["targets"]}  # T's targets (m)


def _ellipse_curve() -> NDArray[np.float64]:
    curve = task_path(_ELLIPSE["task"], CURVE_SIDES)
    assert curve is not None
    return curve


CURVE = _ellipse_curve()  # the ellipse of E and S (m)

# ---------------------------------------------------------------------------- style

WIDTH_1, WIDTH_2 = 3.5, 7.16  # IEEE column and page widths (in)
ARM_COLORS = {"esn": "#1c5cab", "replay": "#e8743b", "dmp": "#c2387f", "dmp_b": "#5e8c1f", "seds": "#7a52b8"}
ARM_MARKERS = {"esn": "o", "replay": "v", "dmp": "s", "dmp_b": "D", "seds": "^"}
ARM_NAMES = {"esn": "ESN", "replay": "Replay", "dmp": "DMP (a)", "dmp_b": "DMP (b)", "seds": "SEDS"}
TARGET_COLORS = {"A": "#7b3fa0", "B": "#1baf7a", "C": "#eda100"}
INK, MUTED, FAINT, BAND = "#1a1a1a", "#666666", "#c8c8c8", "#e4e4e4"
CURVE_INK = "#555555"  # the ellipse and the distance from it

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 0.7,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


def main() -> None:
    check_hand()
    figures: dict[str, Callable[[], Figure]] = {
        "loop": plot_loop,
        "tasks": plot_tasks,
        "reaches": plot_reaches,
        "ellipse": plot_ellipse,
        "switching": plot_switching,
        "disturbances": plot_disturbances,
        "attractors": plot_attractors,
        "context": plot_context,
        "baselines": plot_baselines,
        "takes": plot_takes,
    }
    for name, plot in figures.items():
        plot().savefig(HERE / f"{name}.pdf")
        print(f"wrote {name}.pdf")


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
def run_dir(report: str, stem: str) -> Path:
    """The copy of the one run of a configuration under a report's ``results/``."""
    matches = sorted(p for p in (REPORTS / report / "results").glob(f"*-{stem}") if p.is_dir())
    if len(matches) != 1:
        msg = f"expected one run of {stem} in report {report}, found {matches}"
        raise FileNotFoundError(msg)
    return matches[0]


@functools.cache
def config(report: str, stem: str) -> dict[str, Any]:
    with (run_dir(report, stem) / "config.toml").open("rb") as f:
        return tomllib.load(f)


def rows(report: str, stem: str, arm: str, task: str | None = None, file: str = "metrics.csv") -> list[dict[str, Any]]:
    """One arm's runs of a robot run, those with ``task``'s first context if given, in the order of their starts."""
    table = read_csv(run_dir(report, stem) / file)
    return [row for row in table if row["arm"] == arm and (task is None or row["task"] == task)]


@functools.cache
def series(report: str, stem: str, task: str | None, start: int, arm: str = "esn") -> dict[str, NDArray[np.float64]]:
    """A robot run's log under the storage root, every ESN period from the task's start: the times (s), the joint
    angles (rad), the hand (m), and whether a force acts on the tip."""
    path = resolve_run_path(f"results/{EXPERIMENTS[report]}/{run_dir(report, stem).name}")
    if task is not None:
        path = path / task
    state = StateLog.load(path / TRACKER / f"{arm}_{start:02d}.sklog.npz")
    stride = round(DT / float(state.times[1] - state.times[0]))
    every = np.flatnonzero(state.times > -1e-9)[::stride]
    q = state.channel("q")[every]
    force = state.channel("ext_force")[every] if "ext_force" in state.channel_names else np.zeros_like(q)
    return {
        "t": state.times[every],
        "q": q,
        "hand": hand(q),
        "forced": (np.linalg.norm(force, axis=1) > 0.0).astype(np.float64),
    }


@functools.cache
def take(path: Path) -> NDArray[np.float64]:
    """A take as the ESNs were trained on it, every 10 ms: its joint angles (rad)."""
    return resample_joint_angles(StateLog.load(path), DT)[1]


def hand(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """The hand for joint angles ``q`` (rad) shaped ``(..., 2)``, checked against skelarm's in ``check_hand``."""
    q = np.asarray(q, dtype=np.float64)
    first, both = q[..., 0], q[..., 0] + q[..., 1]
    upper, forearm = LINKS
    return np.stack(
        [upper * np.cos(first) + forearm * np.cos(both), upper * np.sin(first) + forearm * np.sin(both)], -1
    )


def elbow(q: NDArray[np.float64]) -> NDArray[np.float64]:
    return LINKS[0] * np.array([np.cos(q[0]), np.sin(q[0])])


def check_hand() -> None:
    q = np.radians([[0.0, 0.0], [114.0, 74.0], [-246.0, 75.0], [30.0, -120.0]])
    assert np.allclose(hand(q), endpoint_positions(SKELETON, q))


def stretches(t: NDArray[np.float64], mask: NDArray[np.float64]) -> list[tuple[float, float]]:
    """The first and last time of each stretch where ``mask`` is set."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0.0], mask, [0.0]))))
    return [(float(t[a]), float(t[min(b, len(t) - 1)])) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def holds(row: dict[str, Any]) -> bool:
    """A reach that arrives within the goal and stays for the 2 s after (reports 023, 025, and 028)."""
    return bool(row["success"]) and row["hold_observed_s"] >= HOLD - 1e-9


# ---------------------------------------------------------------------------- drawing helpers


def label_panels(axes: list[Axes], x: float = -0.02, y: float = 1.02) -> None:
    for k, ax in enumerate(axes):
        ax.text(x, y, f"({chr(ord('a') + k)})", transform=ax.transAxes, ha="right", va="bottom", fontsize=8)


def workspace(ax: Axes, view: tuple[tuple[float, float], tuple[float, float]], ring: bool = True) -> None:
    """Equal scales, the hand's reach, and the base."""
    if ring:
        for radius in (abs(LINKS[0] - LINKS[1]), sum(LINKS)):
            ax.add_patch(Circle((0.0, 0.0), radius, fill=False, edgecolor=FAINT, linewidth=0.5, zorder=0))
    ax.plot(0.0, 0.0, marker="s", color=INK, markersize=3, zorder=6)
    ax.set_aspect("equal")
    ax.set_xlim(*view[0])
    ax.set_ylim(*view[1])
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("$y$ (m)", labelpad=1)


def goal(ax: Axes, position: NDArray[np.float64], color: str = INK, text: str = "") -> None:
    ax.add_patch(Circle(tuple(position), TOLERANCE, fill=False, edgecolor=color, linewidth=0.8, zorder=6))
    ax.plot(*position, marker="+", color=color, markersize=5, markeredgewidth=0.8, zorder=6)
    if text:
        ax.annotate(
            text,
            (float(position[0]), float(position[1])),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
            color=INK,
            zorder=7,
        )


def arm_sketch(ax: Axes, q: NDArray[np.float64]) -> None:
    """The arm at joint angles ``q`` (rad): its two links and joints, in grey under the paths."""
    points = np.array([[0.0, 0.0], elbow(q), hand(q)])
    ax.plot(points[:, 0], points[:, 1], color="#9a9a9a", linewidth=2.6, solid_capstyle="round", zorder=1)
    ax.plot(
        points[:2, 0],
        points[:2, 1],
        linestyle="",
        marker="o",
        markersize=3,
        markerfacecolor="white",
        markeredgecolor="#7a7a7a",
        markeredgewidth=0.6,
        zorder=1.5,
    )


def ellipse(ax: Axes) -> None:
    ax.plot(CURVE[:, 0], CURVE[:, 1], color=CURVE_INK, linewidth=0.8, linestyle=(0, (3, 1.5)), zorder=5)


def log_mm(ax: Axes, low: float = 1.0, high: float = 2000.0) -> None:
    """A logarithmic axis of distances (mm) with the 20 mm line."""
    ax.set_yscale("log")
    ax.set_ylim(low, high)
    ax.axhline(1e3 * TOLERANCE, color=INK, linewidth=0.6, linestyle=(0, (4, 2)), zorder=4)


def bands(ax: Axes, spans: list[tuple[float, float]], alpha: float = 1.0) -> None:
    for onset, end in spans:
        ax.axvspan(onset, end, color=BAND, alpha=alpha, linewidth=0, zorder=0)


def box(ax: Axes, xy: tuple[float, float], size: tuple[float, float], text: str, dashed: bool = False) -> None:
    ax.add_patch(
        FancyBboxPatch(
            xy,
            *size,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor="white",
            edgecolor=INK,
            linewidth=0.7,
            linestyle=(0, (3, 2)) if dashed else "-",
            zorder=2,
        )
    )
    ax.text(
        xy[0] + size[0] / 2, xy[1] + size[1] / 2, text, ha="center", va="center", fontsize=7, zorder=3, linespacing=1.15
    )


def arrow(ax: Axes, points: list[tuple[float, float]], dashed: bool = False) -> None:
    """A polyline arrow through ``points``, its head at the last."""
    style = (0, (3, 2)) if dashed else "-"
    for a, b in itertools.pairwise(points[:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, linewidth=0.7, linestyle=style, zorder=1)
    ax.add_patch(
        FancyArrowPatch(
            points[-2],
            points[-1],
            arrowstyle="-|>",
            mutation_scale=7,
            color=INK,
            linewidth=0.7,
            linestyle=style,
            shrinkA=0,
            shrinkB=0,
            zorder=1,
        )
    )


# ---------------------------------------------------------------------------- loop


def plot_loop() -> Figure:
    """The closed loop, from the code: the ESN is fed the measured joint angles, normalized by the range each joint
    covers in the takes, and, for T and S, the one-hot context; it gives the next reference, which is interpolated
    linearly over 10 ms, so its velocity is the step over 10 ms; the joint PD's torque is computed every 10 ms and
    held; the arm is simulated every 2 ms."""
    fig = Figure(figsize=(WIDTH_1, 2.55), layout="constrained")
    ax = fig.subplots()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.3)
    ax.axis("off")
    # Offline: the readout fitted to the takes.
    box(ax, (0.1, 6.0), (3.0, 1.0), "Demonstrations\n(hand-taught takes)", dashed=True)
    box(ax, (4.3, 6.0), (2.9, 1.0), "Ridge regression\n(offline, $\\beta$)", dashed=True)
    arrow(ax, [(3.1, 6.5), (4.3, 6.5)], dashed=True)
    # The ESN.
    ax.add_patch(
        Rectangle((1.75, 3.05), 7.2, 2.3, fill=False, edgecolor=MUTED, linewidth=0.5, linestyle=(0, (1, 1.5)), zorder=0)
    )
    ax.text(1.9, 5.25, "ESN, every $\\Delta = 10$ ms", ha="left", va="top", fontsize=6.5, color=MUTED)
    box(
        ax,
        (2.0, 3.3),
        (3.3, 1.5),
        "Reservoir $\\boldsymbol{x}_k$\n$N = 800$, $\\boldsymbol{W}$, $\\boldsymbol{W}^{\\mathrm{in}}$\nrandom, fixed",
    )
    box(ax, (6.4, 3.4), (2.3, 1.3), "Readout\n$\\boldsymbol{W}^{\\mathrm{out}}$ (linear)")
    arrow(ax, [(5.75, 6.0), (5.75, 5.6), (7.55, 5.6), (7.55, 4.7)], dashed=True)
    arrow(ax, [(5.3, 4.05), (6.4, 4.05)])
    ax.text(5.85, 4.15, "$\\boldsymbol{x}_k$", ha="center", va="bottom", fontsize=7)
    # The context.
    arrow(ax, [(0.3, 4.45), (2.0, 4.45)])
    ax.text(0.3, 4.55, "context $\\boldsymbol{c}$", ha="left", va="bottom", fontsize=7)
    # The tracker and the arm.
    box(ax, (5.6, 0.25), (3.9, 1.5), "Joint PD ($\\omega$, $\\zeta$)\ntorque every 10 ms,\nheld (zero-order hold)")
    box(ax, (1.3, 0.35), (2.7, 1.3), "Arm (two links)\nsimulated every 2 ms")
    arrow(ax, [(8.7, 4.05), (9.6, 4.05), (9.6, 1.0), (9.5, 1.0)])
    ax.text(
        9.55,
        2.75,
        "$\\boldsymbol{q}^{\\mathrm{ref}}_{k+1}$,\n$\\dot{\\boldsymbol{q}}^{\\mathrm{ref}}$",
        ha="right",
        va="center",
        fontsize=7,
    )
    arrow(ax, [(5.6, 1.0), (4.0, 1.0)])
    ax.text(4.8, 1.1, "$\\boldsymbol{\\tau}$", ha="center", va="bottom", fontsize=7)
    arrow(ax, [(1.3, 1.0), (0.6, 1.0), (0.6, 3.8), (2.0, 3.8)])
    ax.text(0.7, 2.15, "measured $\\boldsymbol{q}$,\nnormalized", ha="left", va="center", fontsize=7)
    arrow(ax, [(4.0, 1.3), (4.6, 1.3), (4.6, 1.95), (6.0, 1.95), (6.0, 1.75)])
    ax.text(4.65, 2.05, "$\\boldsymbol{q}$, $\\dot{\\boldsymbol{q}}$", ha="left", va="bottom", fontsize=7)
    return fig


# ---------------------------------------------------------------------------- tasks

WHOLE = ((-0.95, 0.95), (-0.95, 0.95))


def plot_tasks() -> Figure:
    fig = Figure(figsize=(WIDTH_2, 2.55), layout="constrained")
    axes = list(fig.subplots(1, 3))
    # R: nine takes to one target.
    ax = axes[0]
    workspace(ax, WHOLE)
    arm_sketch(ax, take(TAKES["R"][0])[0])
    for path in TAKES["R"]:
        points = hand(take(path))
        ax.plot(points[:, 0], points[:, 1], color=INK, linewidth=0.8, zorder=3)
        ax.plot(*points[0], marker="o", color=INK, markersize=2.5, zorder=4)
    goal(ax, TARGET, text="target")
    ax.set_title("R: reaching from many starts (9 takes)")
    # T: nine takes to each of three targets.
    ax = axes[1]
    workspace(ax, WHOLE)
    arm_sketch(ax, take(TAKES["A"][0])[0])
    for label, position in TARGETS.items():
        for path in TAKES[label]:
            points = hand(take(path))
            ax.plot(points[:, 0], points[:, 1], color=TARGET_COLORS[label], linewidth=0.8, zorder=3)
            ax.plot(*points[0], marker="o", color=TARGET_COLORS[label], markersize=2.5, zorder=4)
        goal(ax, position, text=label)
    ax.set_title("T: target selection by context (27 takes)")
    # E: one take of ten loops along the ellipse.
    ax = axes[2]
    workspace(ax, ((-0.7, 0.5), (-0.15, 0.95)))
    q = take(TAKES["E"][0])
    arm_sketch(ax, q[0])
    points = hand(q)
    ax.plot(points[:, 0], points[:, 1], color=INK, linewidth=0.5, zorder=3)
    ax.plot(*points[0], marker="o", color=INK, markersize=2.5, zorder=4)
    ellipse(ax)
    goal(ax, TARGET, color=MUTED, text="R's target")
    ax.set_title("E: the ellipse (1 take, 10 loops)")
    label_panels(axes)
    print(f"tasks: E's take lasts {len(q) * DT:.1f} s")
    return fig


# ---------------------------------------------------------------------------- reaches


def draw_paths(ax: Axes, runs: list[dict[str, NDArray[np.float64]]], color: str, end: float) -> None:
    for run in runs:
        shown = run["t"] <= end + 1e-9
        points = run["hand"][shown]
        ax.plot(points[:, 0], points[:, 1], color=color, linewidth=0.5, alpha=0.85, zorder=3)
        ax.plot(
            *points[0],
            marker="o",
            markersize=2.2,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=0.5,
            zorder=4,
        )


def unseen_runs(report: str, task: str | None) -> list[dict[str, NDArray[np.float64]]]:
    chosen = [row for row in rows(report, "robot_esn1", "esn", task) if str(row["origin"]).startswith("unseen")]
    holding = sum(holds(row) for row in chosen)
    print(f"reaches: report {report[:3]} {task or ''}: {holding} of {len(chosen)} unseen runs hold")
    return [series(report, "robot_esn1", task, int(row["start"])) for row in chosen]


def plot_reaches() -> Figure:
    fig = Figure(figsize=(WIDTH_2, 2.15), layout="constrained")
    axes = list(fig.subplots(1, 4, sharey=True))
    workspace(axes[0], WHOLE)
    draw_paths(axes[0], unseen_runs(R, None), ARM_COLORS["esn"], 24.0)
    goal(axes[0], TARGET)
    axes[0].set_title("R")
    for ax, label in zip(axes[1:], "ABC", strict=True):
        workspace(ax, WHOLE)
        draw_paths(ax, unseen_runs(T, label), TARGET_COLORS[label], 24.0)
        for other, position in TARGETS.items():
            goal(ax, position, color=INK if other == label else FAINT, text=other)
        ax.set_title(f"T, context {label}")
        ax.set_ylabel("")
    label_panels(axes)
    return fig


# ---------------------------------------------------------------------------- ellipse


def off_curve(run: dict[str, NDArray[np.float64]]) -> NDArray[np.float64]:
    """The hand's distance from the ellipse at each sample (m)."""
    return distances_to_path(run["hand"], CURVE)


def off_curve_envelope(run: dict[str, NDArray[np.float64]]) -> NDArray[np.float64]:
    """The hand's largest distance from the ellipse over the preceding ``ENVELOPE`` (m): the distance itself dips to
    zero wherever the hand crosses the curve, which hides how far from it the hand goes."""
    distance = off_curve(run)
    n = round(ENVELOPE / DT)
    padded = np.concatenate([np.full(n - 1, distance[0]), distance])
    return np.lib.stride_tricks.sliding_window_view(padded, n).max(axis=1)


ENVELOPE = 1.0  # the window of off_curve_envelope (s)


def plot_ellipse() -> Figure:
    fig = Figure(figsize=(WIDTH_2, 2.0), layout="constrained")
    axes = list(fig.subplots(1, 4, width_ratios=[1, 1, 1.15, 1.15]))
    groups = {
        "E": [
            series(E, "untaught_robot_esn1", None, int(row["start"])) for row in rows(E, "untaught_robot_esn1", "esn")
        ],
        "S": [
            series(S, "robot_esn1", "ellipse", int(row["start"]))
            for row in rows(S, "robot_esn1", "esn", "ellipse")
            if str(row["origin"]).startswith("untaught")
        ],
    }
    end = 20.0
    starts = np.vstack([run["hand"][0] for runs in groups.values() for run in runs])
    view = (
        (min(starts[:, 0].min(), CURVE[:, 0].min()) - 0.05, max(starts[:, 0].max(), CURVE[:, 0].max()) + 0.05),
        (min(starts[:, 1].min(), CURVE[:, 1].min()) - 0.05, max(starts[:, 1].max(), CURVE[:, 1].max()) + 0.05),
    )
    for ax, (name, runs) in zip(axes[:2], groups.items(), strict=True):
        workspace(ax, view, ring=False)
        draw_paths(ax, runs, ARM_COLORS["esn"], end)
        ellipse(ax)
        ax.set_title(f"{name}{', context ellipse' if name == 'S' else ''}: 0 to {end:g} s")
    for ax, (name, runs) in zip(axes[2:], groups.items(), strict=True):
        for run in runs:
            ax.plot(run["t"], 1e3 * off_curve_envelope(run), color=ARM_COLORS["esn"], linewidth=0.4, alpha=0.6)
        log_mm(ax)
        ax.set_xlim(0.0, 60.0)
        ax.set_xlabel("time (s)")
        ax.set_title(f"{name}: distance from the ellipse")
        last = [float(off_curve(run)[run["t"] > 20.0].max()) for run in runs]
        print(f"ellipse: {name}: {len(runs)} untaught runs, largest distance after 20 s {1e3 * max(last):.1f} mm")
    axes[2].set_ylabel("from the ellipse (mm)", labelpad=1)
    print(
        "ellipse: E untaught cycle:",
        sum(bool(r["cycles"]) for r in rows(E, "untaught_robot_esn1", "esn")),
        "S untaught cycle:",
        sum(
            bool(r["cycles"])
            for r in rows(S, "robot_esn1", "esn", "ellipse")
            if str(r["origin"]).startswith("untaught")
        ),
    )
    label_panels(axes)
    return fig


# ---------------------------------------------------------------------------- switching

TIMINGS = {"at rest": "switch_to", "on the way": "switch_early_to"}


def plot_switching() -> Figure:
    fig = Figure(figsize=(WIDTH_2, 2.1), layout="constrained")
    axes = list(fig.subplots(1, 3, width_ratios=[1, 1, 1.7]))
    for ax, (timing, base) in zip(axes[:2], TIMINGS.items(), strict=True):
        count = passing = 0
        time = float(config(T, f"{base}_a_robot_esn1")["switch"][0]["time"])
        end = float(config(T, f"{base}_a_robot_esn1")["evaluation"]["duration"])
        for new in "ABC":
            stem = f"{base}_{new.lower()}_robot_esn1"
            assert float(config(T, stem)["switch"][0]["time"]) == time
            assert float(config(T, stem)["evaluation"]["duration"]) == end
            for first in "ABC":
                if first == new:
                    continue
                for row in rows(T, stem, "esn", first):
                    run = series(T, stem, first, int(row["start"]))
                    after = run["t"] >= time - 1e-9
                    distance = 1e3 * np.linalg.norm(run["hand"][after] - TARGETS[new], axis=1)
                    ax.plot(run["t"][after] - time, distance, color=TARGET_COLORS[new], linewidth=0.4, alpha=0.7)
                    count += 1
                    passing += bool(row["switch_success"])
        print(f"switching: T changed {timing} at {time:g} s: {passing} of {count} pass")
        log_mm(ax)
        ax.set_xlim(0.0, end - time)
        ax.set_xlabel("time from the change (s)")
        ax.set_title(f"T, changed {timing} ({time:g} s)")
    axes[0].set_ylabel("to the new target (mm)", labelpad=1)
    axes[1].legend(
        handles=[Line2D([], [], color=TARGET_COLORS[k], label=f"to {k}") for k in "ABC"],
        loc="upper right",
        handlelength=1.2,
    )
    # S: back and forth, from the ellipse's eight starts.
    ax = axes[2]
    stem = "back_and_forth_robot_esn1"
    changes = [(float(s["time"]), str(s["task"])) for s in config(S, stem)["switch"]]
    chosen = rows(S, stem, "esn", "ellipse")
    for row in chosen:
        run = series(S, stem, "ellipse", int(row["start"]))
        ax.plot(run["t"], 1e3 * np.linalg.norm(run["hand"] - TARGET, axis=1), color=INK, linewidth=0.4, alpha=0.75)
        ax.plot(
            run["t"], 1e3 * off_curve_envelope(run), color="#9a9a9a", linewidth=0.4, alpha=0.75, linestyle=(0, (2, 1))
        )
    end = float(config(S, stem)["evaluation"]["duration"])
    log_mm(ax)
    ax.set_xlim(0.0, end)
    edges = [0.0] + [t for t, _ in changes] + [end]
    names = ["ellipse"] + [task for _, task in changes]
    for (a, b), name in zip(itertools.pairwise(edges), names, strict=True):
        if a > 0:
            ax.axvline(a, color=MUTED, linewidth=0.6, zorder=1)
        ax.text((a + b) / 2, 1.0, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
    ax.set_xlabel("time (s)")
    ax.set_title("S, context back and forth", pad=10)
    ax.legend(
        handles=[
            Line2D([], [], color=INK, label="to the target"),
            Line2D([], [], color="#9a9a9a", linestyle=(0, (2, 1)), label="from the ellipse"),
        ],
        loc="lower left",
        ncol=2,
        handlelength=1.6,
        bbox_to_anchor=(0.0, -0.02),
    )
    print(
        f"switching: S back and forth, changes {changes}: "
        f"{sum(bool(r['cycles_before_switch_3']) and holds_after(r) for r in chosen)} of {len(chosen)} pass"
    )
    label_panels(axes)
    return fig


def holds_after(row: dict[str, Any]) -> bool:
    """After the last change of context, to the reach: the hand arrives and stays for the 2 s after (028)."""
    return bool(row["switch_success"]) and row["switch_hold_observed_s"] >= HOLD - 1e-9


# ---------------------------------------------------------------------------- disturbances

SIZES = (1, 2, 4)


def plot_disturbances() -> Figure:
    fig = Figure(figsize=(WIDTH_2, 3.3), layout="constrained")
    grid = fig.subplots(2, 4, sharey="row")
    axes: list[Axes] = []
    for col, k in enumerate(SIZES):
        ax = grid[0, col]
        stem = f"pushes{k}x_60s_robot_esn1"
        chosen = rows(R, stem, "esn")
        for row in chosen:
            run = series(R, stem, None, int(row["start"]))
            bands(ax, stretches(run["t"], run["forced"]), alpha=0.35)
            ax.plot(
                run["t"],
                1e3 * np.linalg.norm(run["hand"] - TARGET, axis=1),
                color=ARM_COLORS["esn"],
                linewidth=0.45,
                alpha=0.8,
            )
        passed = sum(bool(r["arrived"]) and r["final_distance_m"] <= TOLERANCE for r in chosen)
        print(f"disturbances: R pushes x{k}: {passed} of {len(chosen)} end within 20 mm")
        log_mm(ax)
        ax.set_xlim(0.0, 60.0)
        ax.set_title(f"R, pushes $\\times${k}")
        axes.append(ax)
    grid[0, 0].set_ylabel("to the target (mm)", labelpad=1)
    grid[0, 3].axis("off")
    grid[0, 3].legend(
        handles=[
            Line2D([], [], color=ARM_COLORS["esn"], label="ESN, one run a start"),
            Rectangle((0, 0), 1, 1, color=BAND, label="force on the hand"),
            Line2D([], [], color=INK, linestyle=(0, (4, 2)), label="20 mm"),
        ],
        loc="center",
    )
    scenarios = [(f"pushes{k}x_robot_esn1", f"E, pushes $\\times${k}") for k in SIZES]
    scenarios.append(("block_robot_esn1", "E, block"))
    for col, (stem, title) in enumerate(scenarios):
        ax = grid[1, col]
        tables = config(E, stem).get("disturbance", [])
        tables = tables if isinstance(tables, list) else [tables]
        spans = [(d["onset"], d["release"] if d["type"] == "block" else d["onset"] + d["duration"]) for d in tables]
        bands(ax, spans)
        chosen = rows(E, stem, "esn")
        for row in chosen:
            run = series(E, stem, None, int(row["start"]))
            ax.plot(run["t"], 1e3 * off_curve_envelope(run), color=ARM_COLORS["esn"], linewidth=0.4, alpha=0.7)
        print(f"disturbances: {title}: spans {spans}, {sum(bool(r['cycles']) for r in chosen)} of {len(chosen)} cycle")
        log_mm(ax)
        ax.set_xlim(0.0, float(config(E, stem)["evaluation"]["duration"]))
        ax.set_xlabel("time (s)")
        ax.set_title(title)
        axes.append(ax)
    grid[1, 0].set_ylabel("from the ellipse (mm)", labelpad=1)
    label_panels(axes)
    return fig


# ---------------------------------------------------------------------------- attractors

WINDING_COLORS = {-1: "#a9cbf2", 0: "#1c5cab", 1: "#0d2f5c"}


def attractor_dir(stem: str) -> Path:
    return run_dir(ATTRACTORS, stem)


def basins(ax: Axes, pair: str) -> None:
    """Step 3's grid: each start's outcome, shaded by the winding of joint 1 where the arm rests, and step 1's fixed
    points, filled where they attract with the arm."""
    table = read_csv(attractor_dir("starts") / f"starts_{pair}.csv")
    q1 = np.array(sorted({row["q1_deg"] for row in table}))
    q2 = np.array(sorted({row["q2_deg"] for row in table}))
    image = np.full((len(q2), len(q1), 3), 1.0)
    for row in table:
        assert str(row["outcome"]) in ("rest target", "rest reach")
        color = to_rgb(WINDING_COLORS[int(row["final_winding"])])
        image[np.searchsorted(q2, row["q2_deg"]), np.searchsorted(q1, row["q1_deg"])] = color
    step = q1[1] - q1[0]
    ax.imshow(
        image,
        origin="lower",
        extent=(q1[0] - step / 2, q1[-1] + step / 2, q2[0] - step / 2, q2[-1] + step / 2),
        aspect="auto",
        interpolation="nearest",
    )
    for row in read_csv(attractor_dir("fixed_points") / f"fixed_points_{pair}.csv"):
        attracts = int(row["system_n_unstable"]) == 0
        ax.plot(
            row["q1_deg"],
            row["q2_deg"],
            marker="o",
            markersize=4,
            markeredgewidth=0.8,
            markeredgecolor="white" if attracts else INK,
            markerfacecolor=INK if attracts else "white",
            zorder=5,
        )
    ax.set_xticks([-270, -180, -90, 0, 90, 180])
    ax.set_yticks([-180, -90, 0, 90, 180])
    ax.set_xlabel("joint 1 at the start (deg)")
    ax.set_ylabel("joint 2 at the start (deg)", labelpad=1)
    counts = {w: sum(int(r["final_winding"]) == w for r in table) for w in (-1, 0)}
    print(f"attractors: {pair}: {len(table)} starts, rests by winding {counts}")


def plot_attractors() -> Figure:
    fig = Figure(figsize=(WIDTH_2, 2.25), layout="constrained")
    axes = list(fig.subplots(1, 4, width_ratios=[1, 1, 1, 1]))
    basins(axes[0], "R")
    axes[0].set_title("R: outcome from rest")
    basins(axes[1], "S_reach")
    axes[1].set_title("S, reach: outcome from rest")
    axes[1].set_ylabel("")
    axes[1].legend(
        handles=[
            Rectangle((0, 0), 1, 1, color=WINDING_COLORS[0], label="rest, $q_1$ near 114°"),
            Rectangle((0, 0), 1, 1, color=WINDING_COLORS[-1], label="rest, $q_1$ near $-246$°"),
            Line2D(
                [],
                [],
                linestyle="",
                marker="o",
                markerfacecolor=INK,
                markeredgecolor="white",
                label="attracting fixed point",
            ),
            Line2D(
                [],
                [],
                linestyle="",
                marker="o",
                markerfacecolor="white",
                markeredgecolor=INK,
                label="unstable fixed point",
            ),
        ],
        loc="lower left",
        fontsize=6,
        handlelength=1.0,
        borderaxespad=0.2,
        facecolor="white",
        frameon=True,
        framealpha=0.85,
        edgecolor="none",
    )
    # The cycles: the hand over the counted periods, with the arm, and the fixed point inside.
    ax = axes[2]
    view = ((-0.36, 0.16), (0.36, 0.74))
    workspace(ax, view, ring=False)
    styles = {"E": (ARM_COLORS["esn"], "-"), "S_ellipse": ("#c2387f", (0, (2, 1)))}
    for pair, (color, line) in styles.items():
        data = np.load(attractor_dir("exponents") / f"exponents_{pair}.npz")
        counted = data["times"] >= 10.0
        points = hand(data["q_robot"][counted])
        ax.plot(points[:, 0], points[:, 1], color=color, linewidth=0.5, linestyle=line, zorder=3)
        for row in read_csv(attractor_dir("fixed_points") / f"fixed_points_{pair}.csv"):
            ax.plot(
                row["hand_x_m"],
                row["hand_y_m"],
                marker="o",
                markersize=4,
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=0.8,
                zorder=5,
            )
        print(f"attractors: {pair}: counted from {data['times'][counted][0]:.2f} to {data['times'][-1]:.2f} s")
    ellipse(ax)
    ax.set_title("Cycles with the arm")
    ax.legend(
        handles=[
            Line2D([], [], color=ARM_COLORS["esn"], label="E"),
            Line2D([], [], color="#c2387f", linestyle=(0, (2, 1)), label="S, ellipse"),
            Line2D([], [], color=CURVE_INK, linestyle=(0, (3, 1.5)), label="ellipse"),
        ],
        loc="upper left",
        ncol=3,
        fontsize=6,
        handlelength=1.4,
        columnspacing=0.8,
    )
    # The Lyapunov exponents along each cycle, with the arm.
    ax = axes[3]
    table = {(r["esn"], r["context"], r["arm"]): r for r in read_csv(attractor_dir("exponents") / "exponents.csv")}
    order = np.arange(1, 11)
    for (key, context), (color, marker) in {
        ("E", ""): (ARM_COLORS["esn"], "o"),
        ("S", "ellipse"): ("#c2387f", "s"),
    }.items():
        row = table[(key, context, "robot")]
        values = [row[f"exponent{i}_per_s"] for i in order]
        ax.plot(
            order,
            values,
            color=color,
            marker=marker,
            markersize=2.5,
            linewidth=0.6,
            label="E" if key == "E" else "S, ellipse",
        )
        print(f"attractors: exponents {key} {context} with the arm: {', '.join(f'{v:.4f}' for v in values[:3])}")
    ax.axhline(0.0, color=MUTED, linewidth=0.5)
    ax.set_xticks([1, 2, 4, 6, 8, 10])
    ax.set_xlabel("index $i$")
    ax.set_ylabel("Lyapunov exponent $\\lambda_i$ (1/s)", labelpad=1)
    ax.set_title("Exponents along the cycle")
    ax.legend(loc="upper right")
    label_panels(axes)
    return fig


# ---------------------------------------------------------------------------- context


def plot_context() -> Figure:
    fig = Figure(figsize=(WIDTH_1, 3.0), layout="constrained")
    axes = list(fig.subplots(2, 1))
    ax = axes[0]
    for offset, line in enumerate(("T_A_to_B", "T_B_to_C", "T_C_to_A")):
        table = read_csv(attractor_dir("continuation") / f"continuation_{line}.csv")
        s = np.array([row["s"] for row in table]) + offset
        for label in "ABC":
            distance = 1e3 * np.array([row[f"distance_{label}_m"] for row in table])
            ax.plot(
                s,
                distance,
                color=TARGET_COLORS[label],
                marker="o",
                markersize=1.6,
                linewidth=0.6,
                label=f"to {label}" if offset == 0 else None,
            )
            rest = distance <= 1e3 * TOLERANCE
            ax.plot(s[rest], distance[rest], linestyle="", marker="o", markersize=4, color=TARGET_COLORS[label])
        outcomes = [str(row["outcome"]) for row in table]
        print(f"context: {line}: outcomes {outcomes[0]} .. {outcomes[-1]}, between: {sorted(set(outcomes[1:-1]))}")
        if offset:
            ax.axvline(offset, color=FAINT, linewidth=0.5, zorder=0)
    log_mm(ax)
    ax.set_xlim(-0.08, 3.08)
    ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3], ["A", "", "B", "", "C", "", "A"])
    ax.set_xlabel("context, moved in steps of 0.05 between taught values")
    ax.set_ylabel("at the end (mm)", labelpad=1)
    ax.set_title("T: the hand's rest from each target")
    ax.legend(loc="lower left", bbox_to_anchor=(0.06, 0.0), handlelength=1.2, labelspacing=0.2)
    ax = axes[1]
    table = read_csv(attractor_dir("continuation") / "continuation_S_reach_to_ellipse.csv")
    s = np.array([row["s"] for row in table])
    distance = 1e3 * np.array([row["distance_reach_m"] for row in table])
    rms = 1e3 * np.array([row["curve_rms_m"] for row in table])
    ax.plot(s, distance, color=INK, marker="o", markersize=1.6, linewidth=0.6, label="to the target")
    ax.plot(
        s,
        rms,
        color="#9a9a9a",
        marker="s",
        markersize=1.6,
        linewidth=0.6,
        linestyle=(0, (2, 1)),
        label="RMS from the ellipse",
    )
    print(f"context: S reach to ellipse: outcomes {[str(row['outcome']) for row in table]}")
    log_mm(ax)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["reach", "", "", "", "ellipse"])
    ax.set_xlabel("context $s$, from reach ($s = 0$) to ellipse ($s = 1$)")
    ax.set_ylabel("at the end (mm)", labelpad=1)
    ax.set_title("S: the hand from the target and from the ellipse")
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.05), handlelength=1.6)
    label_panels(axes)
    return fig


# ---------------------------------------------------------------------------- baselines (report 030)

ARMS = ("esn", "replay", "dmp", "dmp_b", "seds")
LABELS = ("A", "B", "C")
Runs = Callable[[str], list[dict[str, Any]]]


def base_rows(stem: str, arm: str, task: str | None = None) -> list[dict[str, Any]]:
    return rows(BASELINES, stem, arm, task)


def scenario(stem: str) -> Runs:
    return lambda arm: base_rows(stem, arm)


def to_target(label: str) -> Runs:
    return lambda arm: base_rows("t_undisturbed", arm, label)


def changed(base: str) -> Runs:
    """T's runs with the context changed: the six changes, each from the nine takes' starts."""
    return lambda arm: [
        row for label in LABELS for row in base_rows(f"{base}_{label.lower()}", arm) if row["task"] != label
    ]


def reach_alone(arm: str) -> list[dict[str, Any]]:
    """S with the context reach alone: report 028's runs of the ESN, and R's baselines' runs of B1."""
    if arm == "esn":
        return rows(S, "robot_esn1", "esn", "reach")
    return base_rows("r_undisturbed", arm)


def ends_in_goal(row: dict[str, Any]) -> bool:
    return bool(row["arrived"]) and row["final_distance_m"] <= TOLERANCE


def cycles(row: dict[str, Any]) -> bool:
    return bool(row["cycles"])


def switch_holds(row: dict[str, Any]) -> bool:
    return bool(row["switch_success"])


def switch_cycles(row: dict[str, Any]) -> bool:
    return bool(row["switch_cycles"])


def back_and_forth(row: dict[str, Any]) -> bool:
    return bool(row["cycles_before_switch_3"]) and holds_after(row)


AFTER_A_CHANGE = (switch_holds, holds_after, switch_cycles, back_and_forth)  # the replay is not measured after one


def splits() -> list[tuple[str, str, Runs, Callable[[dict[str, Any]], bool]]]:
    """Report 030's claims and their splits, each with its runs and what makes a run pass."""
    return [
        ("B1", "R", scenario("r_undisturbed"), holds),
        *(("B2", f"$\\times${k}", scenario(f"r_pushes{k}x"), ends_in_goal) for k in SIZES),
        *(("B3", label, to_target(label), holds) for label in LABELS),
        ("B4", "rest", changed("t_switch_to"), switch_holds),
        ("B4", "way", changed("t_switch_early_to"), switch_holds),
        ("B5", "curve", scenario("e_undisturbed"), cycles),
        ("B5", "untaught", scenario("e_untaught"), cycles),
        *(("B6", f"$\\times${k}", scenario(f"e_pushes{k}x"), cycles) for k in SIZES),
        ("B6", "block", scenario("e_block"), cycles),
        ("B7", "ell.", scenario("s_ellipse"), cycles),
        ("B7", "to R", scenario("s_to_reach"), holds_after),
        ("B7", "to E", scenario("s_to_ellipse"), switch_cycles),
        ("B7", "b&f", scenario("s_back_and_forth"), back_and_forth),
        ("B7", "R", reach_alone, holds),
    ]


def tally(runs: Runs, passes: Callable[[dict[str, Any]], bool], arm: str) -> tuple[int, int] | None:
    chosen = runs(arm)
    if not chosen or (arm == "replay" and passes in AFTER_A_CHANGE):
        return None
    return sum(passes(row) for row in chosen), len(chosen)


def plot_baselines() -> Figure:
    columns = splits()
    fig = Figure(figsize=(WIDTH_2, 1.75), layout="constrained")
    ax = fig.subplots()
    cmap = LinearSegmentedColormap.from_list("passes", ["#ffffff", "#cde2fb", "#6da7ec", "#1c5cab"])
    print("baselines: claim, split, then each arm's passes")
    totals: list[int] = []
    for x, (claim, split, runs, passes) in enumerate(columns):
        line = []
        for y, arm in enumerate(ARMS):
            tallied = tally(runs, passes, arm)
            if tallied is None:
                ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor="#f2f2f2", edgecolor="white", linewidth=1))
                ax.text(x, y, "\u2013", ha="center", va="center", fontsize=7, color=MUTED)
                line.append(f"{ARM_NAMES[arm]} -")
                continue
            passed, total = tallied
            share = passed / total
            shade = share**3  # the shades of 38 and 45 of 45 apart
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=cmap(shade), edgecolor="white", linewidth=1))
            ax.text(x, y, str(passed), ha="center", va="center", fontsize=7, color="white" if shade > 0.6 else INK)
            line.append(f"{ARM_NAMES[arm]} {passed}/{total}")
        total = tallied[1] if (tallied := tally(runs, passes, "esn")) else 0
        totals.append(total)
        print(f"  {claim} {split}: {', '.join(line)}")
    ax.set_xlim(-0.5, len(columns) - 0.5)
    ax.set_ylim(len(ARMS) - 0.5, -0.5)
    ax.set_yticks(range(len(ARMS)), [ARM_NAMES[arm] for arm in ARMS])
    ax.set_xticks(
        range(len(columns)),
        [f"{split}\n/{n}" for (_, split, _, _), n in zip(columns, totals, strict=True)],
        fontsize=6.5,
    )
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    claims = [column[0] for column in columns]
    for claim in dict.fromkeys(claims):
        first = claims.index(claim)
        last = len(claims) - 1 - claims[::-1].index(claim)
        ax.text((first + last) / 2, -0.75, claim, ha="center", va="bottom", fontsize=8)
        ax.plot([first - 0.4, last + 0.4], [-0.62, -0.62], color=INK, linewidth=0.5, clip_on=False)
        if first:
            ax.axvline(first - 0.5, color=INK, linewidth=0.8)
    return fig


# ---------------------------------------------------------------------------- takes (report 030)

TAKE_COUNTS = (1, 3, 6, 9)
ESN_SETTING = (0.055, 1.2, 1.0, 1.0)  # R's setting: leak rate, spectral radius, input scaling, ridge


def plot_takes() -> Figure:
    fig = Figure(figsize=(WIDTH_1, 2.1), layout="constrained")
    ax = fig.subplots()
    x = np.arange(len(TAKE_COUNTS))
    for baseline in ("dmp", "dmp_b", "seds"):
        values = [
            sum(not r["failed"] for r in read_csv(run_dir(BASELINES, f"takes{n}_{baseline}") / "runs.csv"))
            for n in TAKE_COUNTS
        ]
        ax.plot(
            x,
            values,
            color=ARM_COLORS[baseline],
            marker=ARM_MARKERS[baseline],
            markersize=3.5,
            linewidth=0.8,
            label=ARM_NAMES[baseline],
        )
        print(f"takes: {ARM_NAMES[baseline]}: {values} of 36")
    means = []
    for k, n in enumerate(TAKE_COUNTS):
        runs = [
            r
            for r in read_csv(run_dir(R, f"takes{n}") / "runs.csv")
            if (r["leak_rate"], r["spectral_radius"], r["input_scaling"], r["ridge"]) == ESN_SETTING
            and str(r["origin"]).startswith("unseen")
        ]
        seeds = sorted({int(r["seed"]) for r in runs})
        each = [sum(not r["failed"] for r in runs if int(r["seed"]) == seed) for seed in seeds]
        assert all(sum(int(r["seed"]) == seed for r in runs) == 36 for seed in seeds)
        means.append(float(np.mean(each)))
        offsets = np.linspace(-0.12, 0.12, len(each))
        ax.plot(
            k + offsets,
            each,
            linestyle="",
            marker="o",
            markersize=2.2,
            markerfacecolor="white",
            markeredgecolor=ARM_COLORS["esn"],
            markeredgewidth=0.6,
            zorder=4,
        )
        print(f"takes: ESN, {n} takes, seeds {seeds}: {each}, total {sum(each)} of {36 * len(each)}")
    ax.plot(
        x,
        means,
        color=ARM_COLORS["esn"],
        marker=ARM_MARKERS["esn"],
        markersize=3.5,
        linewidth=0.8,
        label="ESN (mean of 5 seeds)",
        zorder=3,
    )
    ax.set_xticks(x, [str(n) for n in TAKE_COUNTS])
    ax.set_xlabel("takes")
    ax.set_ylabel("runs that hold, of 36", labelpad=1)
    ax.set_ylim(-2, 38)
    ax.set_yticks([0, 9, 18, 27, 36])
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42))
    return fig


if __name__ == "__main__":
    main()
