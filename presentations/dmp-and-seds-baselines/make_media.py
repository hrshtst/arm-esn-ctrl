# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""Videos and figures of report 030, DMP and SEDS baselines against the four multi-task ESNs, for slides.

    uv run python presentations/dmp-and-seds-baselines/make_media.py [--workers 8] [--only FOLDER ...]
        [--starts N ...]

From the robot runs of report 030 (``reports/030-dmp-and-seds-baselines/README.md``, Section 3), under the storage
root, it writes into ``presentations/dmp-and-seds-baselines/`` there a folder per section:

- ``3_passes``: the runs that pass, by claim, split, and arm;
- ``3.1_r_undisturbed``: R's figure over time, and every run of every arm on R's task undisturbed, from the takes'
  starts and from the unseen starts, alone and one after another;
- ``3.2_r_pushes``: the same under the pushes at each size, the progress replay's runs too;
- ``3.3_t_undisturbed``: T's figure over time, and every run of every arm with each target's context;
- ``3.4_t_changes``: the figures of the changes of target, and every run of every arm whose context changes, at rest
  and on the way, at one, five, and ten times its speed;
- ``3.5_e``: E's figure over time, and every run of every arm on the ellipse, from the starts on the curve, from the
  untaught starts, under the pushes, and with the block, each over a window of it;
- ``3.6_s``: S's figure over time, and every run of every arm with the context ellipse alone, over a window of it,
  and with the changes of context, whole, at one, five, and ten times its speed;
- ``3.7_fewer_takes``: the runs that hold against the number of takes.

The figures are the report's, drawn by its ``make_figures.py`` at a higher resolution. A video is a log in skelarm's
player (``--export --panel``), with each task drawn as its earlier slides draw it: R's target, T's three targets with
the named one emphasised, E's ellipse, and S's ellipse and target, the target emphasised while the reach is named. The
speed, the arm, the start, and the task named at each frame are written in the side panel. The ESN's log records its
context; a baseline's does not, and the task it is given at each step is read from its scenario's configuration and
checked against the ESN's context in the same run. Each run's video is kept under ``parts/``; the videos one after
another join them without encoding them again. The folder's ``README.md`` explains them, and ``media.csv`` lists every
file with the logs it shows. ``--workers`` sets the number of processes that render. ``--only`` renders the named
folders alone, and ``--starts`` the runs from the named starts alone, by their index in each scenario's runs, and the
videos one after another of those runs alone. The README and ``media.csv`` are always written in full. It overwrites
its own files and deletes nothing.
"""

from __future__ import annotations

import argparse
import csv
import functools
import importlib.util
import multiprocessing
import os
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter
from collections.abc import Collection
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any, NamedTuple

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from matplotlib.font_manager import FontProperties, findfont
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from skelarm import StateLog, Task

from arm_esn_ctrl.demonstrations import trained_tasks
from arm_esn_ctrl.storage import REPO_ROOT, resolve_run_path, storage_root
from arm_esn_ctrl.tracking import scheduled_task

OUT = storage_root() / "presentations" / "dmp-and-seds-baselines"
PLAYER = REPO_ROOT / "third_party" / "skelarm" / "tools" / "player.py"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# Report 030's figure script, whose helpers find the runs and whose functions draw the figures.
_SPEC = importlib.util.spec_from_file_location(
    "make_figures_030", REPO_ROOT / "reports" / "030-dmp-and-seds-baselines" / "make_figures.py"
)
assert _SPEC is not None and _SPEC.loader is not None
report: Any = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(report)

FOLDERS = (
    "3_passes",
    "3.1_r_undisturbed",
    "3.2_r_pushes",
    "3.3_t_undisturbed",
    "3.4_t_changes",
    "3.5_e",
    "3.6_s",
    "3.7_fewer_takes",
)
LABELS: tuple[str, ...] = report.LABELS  # T's targets
SIZES: tuple[int, ...] = report.SIZES  # the pushes' sizes, times report 007's forces
ONE_TASK = {"r": "reach", "e": "ellipse"}  # the one task of R's and E's runs, by the first letter of their scenario
REPLAYS = ("replay", "progress")  # the arms that keep to their take, whatever the context does
CONTEXTUAL = ("esn", "dmp", "dmp_b", "seds")  # the arms whose task follows the context in T and S


def esn_model(stem: str) -> Path:
    """The ``esn.toml`` of a scenario's ESN, under the storage root."""
    return resolve_run_path(report.config_of(stem)["esn"]["model"])


with (REPO_ROOT / "experiments" / "demonstrations" / "reach_manual_v2_targets.toml").open("rb") as _f:
    T_TASK = tomllib.load(_f)["task"]  # T's three targets, as the player draws them, in the contexts' order
# S's two tasks, by their contexts: the player draws the ellipse with the reach's target added.
_S_TASKS = trained_tasks(esn_model("s_ellipse"))
S_TASK = _S_TASKS["ellipse"] | {"target": _S_TASKS["reach"]["target"]}
# What the player draws in each task's videos, by the first letter of its scenario: the task it is given (None: the
# log's own, R's target or E's ellipse), and the channel active_target at each task named (None: none recorded).
SCENES: dict[str, tuple[dict[str, Any] | None, dict[str, int] | None]] = {
    "r": (None, None),
    "t": (T_TASK, {label: k for k, label in enumerate(LABELS)}),
    "e": (None, None),
    "s": (S_TASK, {"reach": 0, "ellipse": 1}),
}
# Each task's name in the side panel's last line: a target in the color the player draws it with, the ellipse in a
# gray darker than the player's curve, (120, 120, 120), which reads faint on the panel.
TASK_COLORS = {
    "reach": Task.from_dict(S_TASK).color,
    "ellipse": "#555555",
    **{target["label"]: target["color"] for target in T_TASK["targets"]},
}

# The windows of the long runs that their videos show (s), as the earlier slides cut them: E's runs as report 027's
# slides do, and S's with the context ellipse alone as report 028's do.
WINDOWS = {
    "e_undisturbed": (-1.0, 12.0),  # from the starts on the curve, 120 s: the start and three loops
    "e_untaught": (-1.0, 12.0),  # from the untaught starts, 60 s: joining the curve, and over a loop after
    **{f"e_pushes{k}x": (6.0, 40.0) for k in SIZES},  # 80 s: the three pushes, at 8, 20.5, and 33 s, and 7 s after
    "e_block": (8.0, 20.0),  # 60 s: the tip held from 10 s to 13 s, and 7 s after
    "s_ellipse": (-1.0, 24.0),  # 60 s: as long as a reach's run
}
# The sets of starts, by start_set's names: the end of their joined videos' names, and what they are.
SETS = {
    "takes'": ("takes_starts", "the takes' starts"),
    "unseen": ("unseen_starts", "the unseen starts"),
    "on the curve": ("on_curve", "the starts on the curve"),
    "untaught": ("untaught_starts", "the untaught starts"),
}
FPS = 30.0
SPEEDS = (5, 10)  # the speeds of the runs with one context
CHANGE_SPEEDS = (1, 5, 10)  # the speeds of the runs whose context changes
DPI = 200  # the figures', where the report draws them at 90
# imageio's quality of the videos with their text: CRF 10 of libx264. Its top, 10, is lossless in the profile
# High 4:4:4 Predictive, which PowerPoint does not play.
QUALITY = 8
# The text in the side panel, which starts at x = 800 px; its readouts end above y = 250 px.
TEXT_COLOR = "#0b0b0b"
TEXT_X, SPEED_Y, LINES_Y, LINE_STEP = 816, 270, 400, 42  # px
SPEED_SIZE, LINE_SIZE = 110, 26  # px: "on the curve, 270°" fits in the panel's 304 px


class Medium(NamedTuple):
    """A file of the output: its path in the output folder, what it shows, the logs it shows, and how it is made."""

    path: str
    shows: str
    logs: list[Path]
    make: functools.partial[None]  # called with ``out``, the file to write


# ---------------------------------------------------------------------------- the runs


def stored(stem: str) -> Path:
    """A scenario run of the report under the storage root, by its configuration's name."""
    return resolve_run_path(f"results/{report.EXPERIMENT}/{report.run_name(stem)}")


def robot_log(stem: str, arm: str, task: str | None, start: int) -> Path:
    """One arm's log from a scenario run, by the run's first context (None for R's and E's), under the storage
    root."""
    run = stored(stem) if task is None else stored(stem) / task
    return run / report.TRACKER / f"{arm}_{start:02d}.sklog.npz"


def first_task(stem: str, task: str | None) -> str:
    """The task a run starts with: its first context, or R's and E's one task."""
    return task if task is not None else ONE_TASK[stem[0]]


@functools.cache
def contexts(stem: str) -> list[str]:
    """The tasks of the columns of the ESN's ``context`` in a scenario, in their order: its ESN's ``contexts``."""
    with esn_model(stem).open("rb") as f:
        return list(tomllib.load(f)["contexts"])


@functools.cache
def t_takes() -> dict[str, list[str]]:
    """T's takes to each target as recorded, ``take 001``, in the order of demo_00 to demo_08: from the runs of the
    takes the ESN was trained on."""
    with (esn_model("t_undisturbed").parent / "config.toml").open("rb") as f:
        tables = tomllib.load(f)["demonstrations"]
    names = {}
    for table in tables:
        with (resolve_run_path(table["run"]) / "metrics.csv").open(newline="") as f:
            rows = {row["demo"]: row for row in csv.DictReader(f)}
        names[table["context"]] = [
            Path(rows[file.removesuffix(".sklog.npz")]["take"]).name.split(".")[0].replace("_", " ")
            for file in table["train"]
        ]
    return names


def start_set(first: str, origin: str) -> str:
    """The set of starts a run's start is in, by the task the run starts with: ``takes'``, ``unseen``, ``on the
    curve`` (a take's start being on it with the ellipse), or ``untaught``."""
    group = origin.split()[0]
    if group in ("unseen", "untaught"):
        return group
    return "on the curve" if first == "ellipse" else "takes'"


@functools.cache
def on_curve() -> int:
    """How many starts on the curve E's runs have, an equal angle of the ellipse apart."""
    return len(report.rows("e_undisturbed", "esn"))


def start_names(first: str, origin: str) -> tuple[str, str]:
    """A run's start, by the task it starts with, as the end of a file name and as a line of text, in the earlier
    slides' names: ``take_start_03`` and "take 03's start" for the start of a reach's take demo_03, "take 012's start"
    for T's, its take as recorded; ``on_curve_2`` and "on the curve, 90°" for start 2 on the curve, the ellipse take's
    start being 0; and ``unseen_07`` and "unseen 7", ``untaught_14`` and "untaught 14"."""
    kind, _, number = origin.partition(" ")
    if kind in ("unseen", "untaught"):
        return f"{kind}_{int(number):02d}", origin
    if first == "ellipse":
        index = 0 if origin.startswith("demo_") else int(number) + 1  # on_curve 0 is start 1, an eighth of a loop on
        return f"on_curve_{index}", f"on the curve, {index * 360 // on_curve()}°"
    take = origin.split("_")[1]
    name = t_takes()[first][int(take)] if first in LABELS else f"take {take}"
    return f"take_start_{take}", f"{name}'s start"


def take_text(first: str, replayed: str) -> str:
    """The take a replay plays, by the task its run starts with and its ``replayed``: "take 03", T's "take 012"."""
    if first == "ellipse":
        return "E's take"
    take = int(replayed.split("_")[1])
    return t_takes()[first][take] if first in LABELS else f"take {take:02d}"


def duration(stem: str, task: str | None) -> float:
    """How long a scenario's runs with the first context ``task`` last after the warm-up (s)."""
    evaluation = report.config_of(stem)["evaluation"]
    return float(evaluation.get("tasks", {}).get(task, {}).get("duration", evaluation.get("duration")))


def change_text(stem: str, first: str) -> str:
    """A run's changes of context: ``ellipse → reach at 16 s``."""
    steps = [f"{task} at {time:g} s" for time, task in report.changes(stem)]
    return " \N{RIGHTWARDS ARROW} ".join([first, *steps])


def recorded(state: StateLog, stem: str) -> list[str]:
    """The task the ESN's log names at each step: the largest of its ``context``'s columns, its ESN's ``contexts``."""
    names = contexts(stem)
    return [names[column] for column in np.argmax(state.channel("context"), axis=1)]


def named_tasks(state: StateLog, stem: str, task: str | None, arm: str, start: int) -> list[str]:
    """The task named at each step of an arm's log from a start.

    In R and E, the one task. In T and S, the replays keep to the take of the run's first context, ``task``; the ESN's
    log records its context; a baseline's does not, and it follows the scenario's schedule, its first context from the
    warm-up on and then its ``[[switch]]`` tables, at each step as the runner gives it to the ESN and the baselines
    alike (``arm_esn_ctrl.tracking.scheduled_task``). That schedule is checked against the context the ESN's log of
    the same run records, step for step.

    Raises
    ------
    ValueError
        If the schedule and the ESN's recorded context differ.
    """
    first = first_task(stem, task)
    if task is None or arm in REPLAYS:
        return [first] * len(state)
    if arm == "esn":
        return recorded(state, stem)
    schedule = [(0.0, first), *report.changes(stem)]
    named = [str(scheduled_task(schedule, float(time))) for time in state.times]
    esn = StateLog.load(robot_log(stem, "esn", task, start))
    if not np.array_equal(esn.times, state.times) or recorded(esn, stem) != named:
        msg = f"the schedule of {stem} differs from the context the ESN records from {task}'s start {start}"
        raise ValueError(msg)
    return named


# ---------------------------------------------------------------------------- the files


def report_figure(name: str, *args: str, out: Path) -> None:
    """One of report 030's figures, drawn by its function ``name`` and saved at ``DPI``."""
    getattr(report, name)(*args).savefig(out, dpi=DPI)


def series_figure(title: str, columns: str, *args: str, out: Path) -> None:
    """One of report 030's figures over time, drawn by its ``plot_series`` with the columns its function ``columns``
    gives, and saved at ``DPI``."""
    report.plot_series(title, getattr(report, columns), *args).savefig(out, dpi=DPI)


def for_player(
    state: StateLog, scene: str, named: list[str], window: tuple[float, float] | None, *, out: Path
) -> tuple[NDArray[np.float64], list[str]]:
    """Save a copy of a log for the player, which draws the task of ``SCENES[scene]``.

    The copy's ``extra.playback.task`` is that task, or the log's own, and with T's targets or S's target its channel
    ``active_target`` is the index of the task ``named`` at each step. With ``window``, the copy keeps the steps within
    it (s). The other channels are copied as they are. Returns the copy's times and the task named at each."""
    drawn, active = SCENES[scene]
    extra = state.extra if drawn is None else state.extra | {"playback": {"task": drawn}}
    copy = StateLog(state.build_skeleton(), producer=state.producer, channel_meta=state.channel_meta, extra=extra)
    channels = {name: state.channel(name) for name in state.channel_names}
    times = state.times
    kept = np.arange(len(state))
    if window is not None:
        kept = np.flatnonzero((times >= window[0] - 1e-9) & (times <= window[1] + 1e-9))
    for k in kept:
        marks = {} if active is None else {"active_target": active[named[k]]}
        copy.record(float(times[k]), **{name: values[k] for name, values in channels.items()}, **marks)
    copy.save(out)
    return times[kept], [named[k] for k in kept]


def player_export(log: Path, speed: float, *, out: Path) -> None:
    """Render a log into an MP4 with skelarm's player and its side panel, without a window, at ``speed`` times."""
    command = [sys.executable, str(PLAYER), str(log), "--export", str(out), "--fps", f"{FPS:g}", "--panel"]
    subprocess.run(
        [*command, "--speed", f"{speed:g}"],
        check=True,
        capture_output=True,
        env=os.environ | {"QT_QPA_PLATFORM": "offscreen"},
    )


def clip(
    log: Path,
    stem: str,
    task: str | None,
    arm: str,
    start: int,
    speed: int,
    lines: tuple[str, ...],
    window: tuple[float, float] | None,
    *,
    out: Path,
) -> None:
    """An arm's log from a start of a scenario run in skelarm's player at ``speed`` times, its task drawn, with the
    speed big and below it ``lines`` and the task named at each frame, written in the side panel: ``context: A`` for
    the ESN and the baselines in T and S, ``task: A`` for the replays there and for every arm in R and E. ``window`` is
    ``for_player``'s."""
    bold = findfont(FontProperties(family="DejaVu Sans", weight="bold"))
    big, small = ImageFont.truetype(bold, SPEED_SIZE), ImageFont.truetype(bold, LINE_SIZE)
    head = "context: " if task is not None and arm in CONTEXTUAL else "task: "
    named_y = LINES_Y + len(lines) * LINE_STEP
    state = StateLog.load(log)
    with tempfile.TemporaryDirectory() as tmp:
        shown, raw = Path(tmp) / "shown.sklog.npz", Path(tmp) / "raw.mp4"
        times, named = for_player(state, stem[0], named_tasks(state, stem, task, arm, start), window, out=shown)
        player_export(shown, speed, out=raw)
        reader: Any = imageio.get_reader(raw)
        writer: Any = imageio.get_writer(out, fps=FPS, codec="libx264", quality=QUALITY, macro_block_size=16)
        with writer:
            for k, frame in enumerate(reader):
                # The step the player shows at frame k, found as it finds it.
                at = int(
                    np.clip(np.searchsorted(times, times[0] + (k / FPS) * speed, side="right") - 1, 0, len(times) - 1)
                )
                image = Image.fromarray(frame)
                draw = ImageDraw.Draw(image)
                draw.text((TEXT_X, SPEED_Y), f"\N{MULTIPLICATION SIGN}{speed}", fill=TEXT_COLOR, font=big)
                for row, line in enumerate(lines):
                    draw.text((TEXT_X, LINES_Y + row * LINE_STEP), line, fill=TEXT_COLOR, font=small)
                draw.text((TEXT_X, named_y), head, fill=TEXT_COLOR, font=small)
                x = TEXT_X + draw.textlength(head, font=small)
                draw.text((x, named_y), named[at], fill=TASK_COLORS[named[at]], font=small)
                writer.append_data(np.asarray(image))
        reader.close()


def join(parts: list[Path], *, out: Path) -> None:
    """Clips one after another, joined by ffmpeg's concat demuxer without encoding them again: they share their
    encoder's settings, frame size, and rate."""
    with tempfile.TemporaryDirectory() as tmp:
        listing = Path(tmp) / "parts.txt"
        listing.write_text("".join(f"file '{part}'\n" for part in parts))
        command = [FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing)]
        subprocess.run([*command, "-c", "copy", "-movflags", "+faststart", str(out)], check=True, capture_output=True)


def joined(path: str, shows: str, parts: list[Medium]) -> Medium:
    logs = [log for part in parts for log in part.logs]
    return Medium(path, shows, logs, functools.partial(join, [OUT / part.path for part in parts]))


def speed_text(speed: int) -> str:
    return "at its own speed" if speed == 1 else f"at {speed} times its speed"


def window_text(window: tuple[float, float]) -> str:
    return f"{window[0]:g} s to {window[1]:g} s".replace("-", "\N{MINUS SIGN}")


# ---------------------------------------------------------------------------- the media


def figure(path: str, shows: str, logs: list[Path], make: functools.partial[None]) -> Medium:
    return Medium(path, f"{shows}: the report's figure", logs, make)


def series_logs(columns: str, *args: str) -> list[Path]:
    """The logs of every arm in each column of one of the report's figures over time."""
    chosen = getattr(report, columns)(*args)
    return [robot_log(stem, arm, task, start) for stem, task, start, _ in chosen for arm in report.arms_of(stem)]


def series_media(folder: str, file: str, title: str, columns: str, *args: str) -> Medium:
    """One of the report's figures over time, of each arm's joint angles and torques, a column per run."""
    titles = "; ".join(column[3] for column in getattr(report, columns)(*args))
    return figure(
        f"{folder}/{file}",
        f"{title}: each arm's joint angles and torques over time, {titles}",
        series_logs(columns, *args),
        functools.partial(series_figure, title, columns, *args),
    )


def runs_media(
    folder: str,
    stem: str,
    task: str | None,
    name: str,
    about: str,
    line: str,
    speeds: tuple[int, ...],
    starts: Collection[int] | None,
) -> list[Medium]:
    """Every arm's runs of a scenario run with the first context ``task`` (None for R's and E's), each alone and
    each arm's runs from each set of starts one after another, at each of ``speeds``; with ``starts``, from those
    starts alone.

    ``name`` begins the files' names after the arm's, ``about`` says what the runs are, and ``line``, if any, is
    written in the side panel under the start. The runs of ``WINDOWS`` are shown over their window, the others whole.
    A joined video's name ends with its set of starts unless ``name`` names the runs and they have one set."""
    first = first_task(stem, task)
    window = WINDOWS.get(stem)
    when = "whole" if window is None else f"from {window_text(window)}"
    prefix = f"{name}_" if name else ""
    items = []
    for arm in report.arms_of(stem):
        label = report.ARM_NAMES[arm]
        runs = report.rows(stem, arm, task)
        sets = list(dict.fromkeys(start_set(first, row["origin"]) for row in runs))
        for kind in sets:
            chosen = [
                row
                for row in runs
                if start_set(first, row["origin"]) == kind and (starts is None or int(row["start"]) in starts)
            ]
            if not chosen:
                continue
            end, heading = SETS[kind]
            ending = f"{end}_" if not name or len(sets) > 1 else ""
            for speed in speeds:
                parts = []
                for row in chosen:
                    start = int(row["start"])
                    file_end, start_text = start_names(first, row["origin"])
                    log = robot_log(stem, arm, task, start)
                    what = f"the {label} of {take_text(first, row['replayed'])}" if arm in REPLAYS else label
                    lines = (label, start_text, line) if line else (label, start_text)
                    parts.append(
                        Medium(
                            f"{folder}/parts/x{speed}/{arm}_{prefix}{file_end}.mp4",
                            f"{what} {about}, from {start_text}, {when}, {speed_text(speed)}",
                            [log],
                            functools.partial(clip, log, stem, task, arm, start, speed, lines, window),
                        )
                    )
                shows = (
                    f"{label}'s {len(parts)} runs {about}, from {heading}, {when}, one after another, at {speed} times"
                )
                items += [*parts, joined(f"{folder}/{arm}_{prefix}{ending}x{speed}.mp4", shows, parts)]
    return items


def passes_media() -> list[Medium]:
    """The runs that pass: its logs are the scenarios' tables, and report 028's of S with the context reach alone."""
    name, stem = report.REACH_ALONE
    reach_alone = esn_model("s_ellipse").parents[1] / report.run_name(stem, report.REPORTS / name / "results")
    return [
        figure(
            f"{FOLDERS[0]}/passes.png",
            "the share of runs that pass, for each claim, each split of it, and each arm, the count above each bar",
            [stored(stem) / "metrics.csv" for stem in report.SCENARIOS] + [reach_alone / "metrics.csv"],
            functools.partial(report_figure, "plot_passes"),
        )
    ]


def r_media(starts: Collection[int] | None) -> list[Medium]:
    items = [series_media(FOLDERS[1], "series_r.png", "R", "series_r")]
    items += runs_media(FOLDERS[1], "r_undisturbed", None, "", "on R's task, undisturbed", "", SPEEDS, starts)
    for k in SIZES:
        pushes = f"pushes \N{MULTIPLICATION SIGN}{k}"
        items += runs_media(
            FOLDERS[2], f"r_pushes{k}x", None, f"pushes{k}x", f"on R's task, {pushes}", pushes, SPEEDS, starts
        )
    return items


def t_media(starts: Collection[int] | None) -> list[Medium]:
    items = [series_media(FOLDERS[3], "series_t.png", "T", "series_t")]
    for label in LABELS:
        about = f"with the context {label}"
        items += runs_media(FOLDERS[3], "t_undisturbed", label, f"context_{label}", about, "", SPEEDS, starts)
    folder = FOLDERS[4]
    items += [
        series_media(folder, "series_t_rest.png", "T, the context changed at rest", "series_t_change", "at rest"),
        series_media(folder, "series_t_way.png", "T, the context changed on the way", "series_t_change", "on the way"),
    ]
    # The six changes of each timing. The runs from the new target's own takes change nothing; the report does not
    # count them, and they have no videos.
    for timing, base in report.TIMINGS.items():
        for first in LABELS:
            for new in LABELS:
                if new == first:
                    continue
                stem = f"{base}_{new.lower()}"
                (time, _), *_ = report.changes(stem)
                change = f"{first} \N{RIGHTWARDS ARROW} {new} at {time:g} s"
                name = f"{first}_to_{new}_{timing.replace(' ', '_')}"
                about = f"with the context {first}, changed {timing} to {new} at {time:g} s"
                items += runs_media(folder, stem, first, name, about, change, CHANGE_SPEEDS, starts)
    return items


def e_media(starts: Collection[int] | None) -> list[Medium]:
    folder = FOLDERS[5]
    items = [series_media(folder, "series_e.png", "E", "series_e")]
    for stem in ("e_undisturbed", "e_untaught"):
        items += runs_media(folder, stem, None, "", "on E's ellipse, undisturbed", "", SPEEDS, starts)
    for k in SIZES:
        pushes = f"pushes \N{MULTIPLICATION SIGN}{k}"
        about = f"on E's ellipse, {pushes}"
        items += runs_media(folder, f"e_pushes{k}x", None, f"pushes{k}x", about, pushes, SPEEDS, starts)
    items += runs_media(folder, "e_block", None, "block", "on E's ellipse, with the block", "the block", SPEEDS, starts)
    return items


def s_media(starts: Collection[int] | None) -> list[Medium]:
    folder = FOLDERS[6]
    items = [series_media(folder, "series_s.png", "S", "series_s")]
    items += runs_media(folder, "s_ellipse", "ellipse", "ellipse", "with the context ellipse", "", SPEEDS, starts)
    for stem in ("s_to_reach", "s_to_ellipse", "s_back_and_forth"):
        (task,) = {row["task"] for row in report.rows(stem, "esn")}
        about = f"with the context {change_text(stem, task)}"
        items += runs_media(folder, stem, task, stem.removeprefix("s_"), about, "", CHANGE_SPEEDS, starts)
    return items


def fewer_takes_media() -> list[Medium]:
    """The runs with fewer takes: its logs are their tables, and those of report 023's runs of R's setting."""
    name = report.ESN_TAKES[0]
    ours = [
        stored(f"takes{n}_{baseline}") / "runs.csv" for n in report.TAKE_COUNTS for baseline in report.TAKE_BASELINES
    ]
    theirs = [
        esn_model("r_undisturbed").parents[1] / report.run_name(f"takes{n}", report.REPORTS / name / "results")
        for n in report.TAKE_COUNTS
    ]
    return [
        figure(
            f"{FOLDERS[7]}/takes.png",
            "R from the 36 unseen starts against the number of takes: the runs that hold and the median detour ratio",
            ours + [run / "runs.csv" for run in theirs],
            functools.partial(report_figure, "plot_takes"),
        )
    ]


def media(starts: Collection[int] | None) -> list[Medium]:
    """Every file of the output; with ``starts``, the runs from those starts alone."""
    return passes_media() + r_media(starts) + t_media(starts) + e_media(starts) + s_media(starts) + fewer_takes_media()


# ---------------------------------------------------------------------------- the README


README = """\
# DMP and SEDS baselines against the four multi-task ESNs, for slides

Videos and figures of report 030 of the arm-esn-ctrl repository
(`reports/030-dmp-and-seds-baselines/README.md`): two standard ways of learning a motion
from demonstrations, the dynamic movement primitive (DMP) and the stable estimator of
dynamical systems (SEDS), each in the place of the ESN of each task of the multi-task
study, as the reference of the same tracker. The folders follow the report's Section 3.
They are not kept in Git; `presentations/dmp-and-seds-baselines/make_media.py` there
makes them.

## What they show

- **The arm:** a two-link arm on a horizontal plane, its links {lengths} m long and of
  {masses} kg, with no joint limits, simulated every {sim_ms:g} ms.
- **The four tasks**, each with its ESN, its report's ESN #1 as trained there:
{tasks}

  The four ESNs have {neurons} tanh neurons, sparsity {sparsity:g}, a bias per neuron, a
  {warmup:g} s warm-up on the held start posture, and a {period_ms:g} ms period. Their input is
  the arm's two joint angles every {period_ms:g} ms and, for T and S, the context: 1 for the
  task to do and 0 for the others, fed in divided by the input scaling.
- **The takes,** all by hand, filtered at 2 Hz: R's {r_takes} reaches, `take 00` to
  `take {r_last}`; T's {t_takes}, {t_each} to each target, named as recorded, `take 001` to
  `take {t_last}`; E's one take, ten loops; S learns R's and E's.
- **The start postures:** with a reach, the takes' starts and {unseen} unseen starts,
  `unseen 0` to `unseen {last_unseen}`, from which no search ran; with the ellipse, {on_curve} starts on
  the curve, the hand on the ellipse at its angles 0°, {step}°, …, {last_angle}°, numbered 0 to
  {last_on_curve}, start 0 being E's take's, and {untaught} untaught starts, `untaught 0` to
  `untaught {last_untaught}`.
- **The arms**, each giving the reference of the same tracker, named as in the report:
  - **ESN:** the task's ESN.
  - **replay:** the take that starts nearest the run's start (in T, of the first
    target's takes), played by time; with the ellipse, E's take from its start wherever
    the arm is, and on through its taught loop without end. It keeps to its take,
    whatever the context does.
  - **progress replay**, under R's pushes alone: the same take played by time, but never
    more than {lead:g}° ahead of the arm along the take's joint path (a window of {lead_window:g} s).
  - **DMP (a):** with a reach, the discrete DMP of the take that starts nearest, with
    phase stopping, R's at {r_dmp} and T's at {t_dmp}. At a change of target, the
    DMP of the new target's take that starts nearest the arm takes over from the old
    reference's posture and velocity. With the ellipse, the rhythmic DMP of E's taught
    loops, with phase stopping, at {e_dmp}. In S, R's discrete DMP under the context
    reach and E's rhythmic DMP under the context ellipse, the one taking over at a change
    from the other's posture and velocity: a switch written by hand.
  - **DMP (b):** the discrete DMP whose state is set to the arm's every {period_ms:g} ms, R's at
    {r_dmp_b} and T's at {t_dmp_b}; in S, R's under the context reach and E's rhythmic DMP (a)
    under the context ellipse. At a change, the DMP taking over starts from the arm's
    state. It is not run on E.
  - **SEDS:** fed the arm's posture every {period_ms:g} ms, as the ESN is: one model of R's takes
    and one of each of T's targets, chosen by the context, at {seds}. It is not run on E
    or S.
- **The tracker** of every arm: joint PD at ω = {omega:g} rad/s and a damping ratio of {damping:g},
  given the reference's velocity, its torque computed every {control_ms:g} ms and held between.
- **The disturbances:**
  - R's pushes (`3.2_r_pushes`) are report 007's three, at the hand, each for
    {r_push_s:g} s: {r_pushes}. A push's direction is measured from the direction toward
    the target. They are run at those forces (×1), at twice (×2: {r_2x}), and at four
    times (×4: {r_4x}).
  - E's pushes (`3.5_e`), each for {e_push_s:g} s: {e_pushes}, their direction measured from the
    direction from the hand at the run's start toward the ellipse's center; at ×2 {e_2x}, at ×4
    {e_4x}.
  - E's block (`3.5_e`): a stiff spring-damper ({stiffness:,g} N/m, {block_damping:g} N s/m) holds
    the tip from t = {onset:g} s to {release:g} s where it was at {onset:g} s.
- **Time:** every run holds its start posture for the {warmup:g} s warm-up, from
  t = −{warmup:g} s; the task begins at t = 0. The runs end:
{durations}

## The windows

E's runs and S's with the context ellipse alone are long. Their videos show a window
of them, as reports 027's and 028's slides do: a copy of the log cut to the window, with
every step in it at its own time, so that the side panel's clock is the run's. The other
videos show their runs whole.

| Runs | Length | Window |
| --- | --- | --- |
{windows}

## The tasks and the context in the videos

Each task is drawn as its earlier slides draw it:

- **R** (`3.1_…`, `3.2_…`): the target, a filled dot in a ring of {tol_mm:g} mm, as the log's own task.
- **T** (`3.3_…`, `3.4_…`): the three targets in their colors, A purple, B teal, and C
  orange. The one named is emphasised, a solid ring with a filled center, the other two
  dashed. The panel's "Active target" counts from 1: 1 is A, 2 is B, and 3 is C.
- **E** (`3.5_e`): the ellipse, a thin gray curve, as the log's own task.
- **S** (`3.6_s`): the ellipse and the target, the target emphasised while the reach is
  named and a small dashed ring while the ellipse is. The panel's "Active target" reads
  1 while the reach is named and 2 while the ellipse is; there is no second target.

For T and S, the player is given a copy of each log, written to a temporary folder and
never beside the original, whose task is the targets or the ellipse and the target, and
whose channel `active_target` is the target or task named at each step; skelarm's player
emphasises it frame by frame.

Each video is played at a speed, written big in the side panel (`×5`). Below it are the
arm, the start, what the scenario does where the folder has several (`pushes ×2`,
`the block`, `A → B at 16 s`), and the task named:

- In T and S, the ESN and the baselines follow the context: `context: A` in the
  target's color, `context: reach` in purple, `context: ellipse` in a dark gray. The
  line follows the run frame by frame, as the emphasis does: both change at the first
  frame that shows a step of the log after the change.
- The ESN's log records its context at every step. A baseline's does not: the task it is
  given at each step is read from its scenario's configuration, the first context and
  its `[[switch]]` tables, by the rule the runner gives the ESN and the baselines alike.
  Before each baseline's video is made, that schedule is checked against the context
  the ESN's log of the same scenario and start records, step for step.
- The replay and the progress replay keep to their take: their line names its task,
  `task: A` or `task: ellipse`, throughout.
- R and E have one task and no context: every arm's line is `task: reach` or
  `task: ellipse`.

## The folders

| Folder | What it holds |
| --- | --- |
| `3_passes` | The runs that pass (Section 3): `passes.png`. |
| `3.1_r_undisturbed` | R undisturbed, claim B1 (Section 3.1): `series_r.png`, each arm's runs one after another, and in `parts/x5` and `parts/x10` each run alone. |
| `3.2_r_pushes` | R under the pushes, claim B2 (Section 3.2): the same, the progress replay's runs too. Their figure over time is `3.1_r_undisturbed/series_r.png`, where the report shows it. |
| `3.3_t_undisturbed` | T undisturbed with each target's context, claim B3 (Section 3.3): `series_t.png`, the runs one after another, and each alone. |
| `3.4_t_changes` | T with the context changed at rest, at {rest:g} s, and on the way, at {way:g} s, claim B4 (Section 3.4): `series_t_rest.png`, `series_t_way.png`, each arm's nine runs of each change one after another, and in `parts/x1`, `parts/x5`, and `parts/x10` each run alone. |
| `3.5_e` | E undisturbed and disturbed, claims B5 and B6 (Section 3.5): `series_e.png`, and the runs from the starts on the curve, from the untaught starts, under the pushes, and with the block, over their windows. |
| `3.6_s` | S, claim B7 (Section 3.6): `series_s.png`, the runs with the context ellipse alone over their window at `x5` and `x10`, and the runs whose context changes, whole, at `x1`, `x5`, and `x10`. |
| `3.7_fewer_takes` | Fewer takes (Section 3.7): `takes.png`. |

## The figures

| File | What it shows |
| --- | --- |
| `3_passes/passes.png` | the share of runs that pass, for each claim and each split of it, a bar per arm, the count above it |
{series}
| `3.7_fewer_takes/takes.png` | R from the 36 unseen starts against the number of takes: the runs that hold, and the median detour ratio of those that arrive; the baselines at their settings chosen at nine takes, the ESNs of report 023 a dot per reservoir |

Each figure over time has a column per run and shows every arm's joint angles and
torques, the ESN's lines over the others', gray bands while a force acts on the ESN's
arm's tip, and purple lines at the changes of context. They are the report's, drawn by
its `make_figures.py`, at {dpi} dpi where the report's are at 90.

## The videos

The parts are named after their arm, as the runs' logs are: `esn`, `replay`, `progress`
(the progress replay), `dmp` (DMP (a), the rhythmic DMP in E), `dmp_b` (DMP (b)), and
`seds`.

| File | What it shows |
| --- | --- |
| `3.1_…/parts/x5/esn_take_start_00.mp4`, `seds_unseen_07.mp4`, … | a run from the start of take 00 to take {r_last} (`take_start_00` to `take_start_{r_last}`) or from an unseen start (`unseen_00` to `unseen_{last_unseen}`), whole |
| `3.1_…/esn_takes_starts_x5.mp4`, `seds_unseen_starts_x5.mp4`, … | an arm's runs from the takes' starts, or from the unseen starts, one after another in their order |
| `3.2_…/parts/x5/esn_pushes1x_take_start_00.mp4`, … | a run under the pushes at ×1, ×2 (`pushes2x`), or ×4 (`pushes4x`), whole |
| `3.2_…/esn_pushes1x_x5.mp4`, … | an arm's runs at one size, one after another |
| `3.3_…/parts/x5/esn_context_A_take_start_00.mp4`, `esn_context_A_unseen_07.mp4`, … | a run with the context `A`, `B`, or `C`, from the start of that target's take demo_00 to demo_{r_last}, or from an unseen start, whole |
| `3.3_…/esn_context_A_takes_starts_x5.mp4`, `esn_context_A_unseen_starts_x5.mp4`, … | an arm's runs with a context from the takes' starts, or from the unseen starts, one after another |
| `3.4_…/parts/x1/esn_A_to_B_at_rest_take_start_00.mp4`, `esn_A_to_B_on_the_way_take_start_00.mp4`, … | a run from the start of the first target's take demo_00 to demo_{r_last}, its context changed to the new target at rest or on the way, whole |
| `3.4_…/esn_A_to_B_at_rest_x1.mp4`, … | an arm's runs of a change, one after another |
| `3.5_e/parts/x5/esn_on_curve_0.mp4`, `esn_untaught_14.mp4`, `esn_pushes1x_on_curve_0.mp4`, `esn_block_on_curve_0.mp4`, … | a run from a start on the curve (`on_curve_0` to `on_curve_{last_on_curve}`) or from an untaught start (`untaught_00` to `untaught_{last_untaught}`), undisturbed, under the pushes, or with the block, over its window |
| `3.5_e/esn_on_curve_x5.mp4`, `esn_untaught_starts_x5.mp4`, `esn_pushes1x_x5.mp4`, `esn_block_x5.mp4`, … | an arm's runs of a scenario, one after another |
| `3.6_s/parts/x5/esn_ellipse_on_curve_0.mp4`, `esn_ellipse_untaught_14.mp4`, … | a run with the context ellipse alone, over its window |
| `3.6_s/esn_ellipse_on_curve_x5.mp4`, `esn_ellipse_untaught_starts_x5.mp4`, … | an arm's runs from the starts on the curve, or from the untaught starts, one after another |
| `3.6_s/parts/x1/esn_to_reach_on_curve_0.mp4`, `esn_to_ellipse_take_start_03.mp4`, `esn_back_and_forth_on_curve_0.mp4`, … | a run whose context changes, whole |
| `3.6_s/esn_to_reach_x1.mp4`, `esn_to_ellipse_x1.mp4`, `esn_back_and_forth_x1.mp4`, … | an arm's runs of a scenario, one after another |

The suffix `x1`, `x5`, or `x10` is the speed: one, five, or ten times as fast as the run.

## Notes

- **The windows and the joining.** {late} The figures over time show the whole runs.
- **Runs whose context does not change are left out.** In T's runs with the context
  changed to a target, those from that target's own takes keep their context. The report
  does not count them, as their configurations say, and they have no videos.
- **S with the context reach alone has no videos here.** The report sets report 028's
  ESN's runs against R's baselines' runs of claim B1: the baselines' are in
  `3.1_r_undisturbed`, and the ESN's in `presentations/reach-and-periodic-motion/3.2_reach`.
- **The runs with fewer takes keep no logs,** so `3.7_fewer_takes` has its figure alone.
- **The report's names and these.** The report and these file names count each target's
  takes in T as demo_00 to demo_{r_last}: `take_start_04` with the context B is the start of
  B's take demo_04, the report's "take 04". The side panel names them as recorded, as
  report 025's slides do: "take 012's start". The starts on the curve are numbered 0 to
  {last_on_curve} here, start 0 the take's, as report 028's slides number them; the report's
  `on_curve k`, its configurations' name, is `on_curve_{{k + 1}}` here, so that its "start on
  the curve 6" is `on_curve_7`.
- **A push lasts {r_push_s:g} s.** The player shows the log every 1/{fps:g} s of the video, so at ×10 a
  push shows in one or two frames. The force at the hand is drawn as a red arrow, as long
  as 40% of the arm's reach at the largest force of the log, whatever the pushes' size.
- **The videos** are H.264 (High profile, yuv420p) at {fps:g} fps, 1104 x 800 px. Each
  part is the player's export with the text drawn on it, encoded again by libx264 at a
  CRF of {crf}. The videos one after another join their parts with ffmpeg's concat
  demuxer, copying the streams without encoding them again.
- [`media.csv`](media.csv) lists every file with the logs it shows, relative to the
  storage root; for `passes.png` and `takes.png`, the runs' tables.

## Reproducing them

From the repository, at commit `{commit}`{dirty}:

    uv run python presentations/dmp-and-seds-baselines/make_media.py --workers 30

It reads the runs under the storage root and overwrites the files here, this README
included; `--only` renders the named folders alone, and `--starts` the runs from the
named starts alone. This README was written on {day}.
"""  # noqa: E501, RUF001


def commit_state() -> tuple[str, str]:
    """The repository's commit, and `` (with uncommitted changes)`` if it has any, else nothing."""
    git = [["git", "rev-parse", "--short", "HEAD"], ["git", "status", "--porcelain"]]
    commit, changes = (subprocess.run(c, cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout for c in git)
    return commit.strip(), " (with uncommitted changes)" if changes.strip() else ""


def point(values: list[float]) -> str:
    return "({:g}, {:g})".format(*values).replace("-", "\N{MINUS SIGN}")


def signed(text: str) -> str:
    return text.replace("-", "\N{MINUS SIGN}")


ALPHA = "\N{GREEK SMALL LETTER ALPHA}"


def dmp_text(table: dict[str, Any]) -> str:
    """A DMP's settings as the report writes them: ``N 30, K 450, alpha_e 1000``, alpha the Greek letter."""
    parts = [f"N {table['n_basis']:g}"]
    parts += [f"K {table['stiffness']:g}"] if "stiffness" in table else [f"{ALPHA}_z {table['alpha_z']:g}"]
    parts += [f"{ALPHA}_e {table['alpha_e']:g}"] if "alpha_e" in table else []
    return ", ".join(parts)


def listed(parts: list[str]) -> str:
    return "; ".join(parts[:-1]) + f"; and {parts[-1]}"


def check_settings() -> dict[str, dict[str, Any]]:
    """The baselines' tables of each task, ``R``, ``T``, ``E``, and ``S``, checked to be the same in all its scenarios,
    and S's to be R's discrete DMPs and E's rhythmic DMP."""
    tables: dict[str, dict[str, Any]] = {}
    for letter in "rtes":
        stems = [stem for stem in report.SCENARIOS if stem.startswith(f"{letter}_")]
        each = [{arm: report.config_of(stem).get(arm) for arm in report.BASELINES} for stem in stems]
        if any(settings != each[0] for settings in each):
            msg = f"the baselines' settings differ between the scenarios of {letter.upper()}"
            raise ValueError(msg)
        tables[letter.upper()] = each[0]
    r, e, s = tables["R"], tables["E"], tables["S"]
    if (
        s["dmp"] != r["dmp"] | e["dmp"]
        or s["dmp_b"] != r["dmp_b"] | e["dmp"]
        or s["seds"] is not None
        or e["dmp_b"] is not None
        or e["seds"] is not None
    ):
        msg = "S's DMPs are not R's discrete and E's rhythmic, or E or S has a baseline the README says it has not"
        raise ValueError(msg)
    return tables


def write_readme() -> None:
    """The output folder's README.md, its numbers read from the runs' configurations and tables."""
    esns = {}
    for letter in "RTES":
        with report.esn_path(letter).open("rb") as f:
            esns[letter] = tomllib.load(f)["esn"]
    fixed = ("n_neurons", "sparsity", "bias", "warmup", "dt", "context_scaling")
    first = esns["R"]
    if any(esn[key] != first[key] for esn in esns.values() for key in fixed) or any(
        esns[letter].get("context_times_input_scaling", True) for letter in "TS"
    ):
        msg = f"the ESNs differ in what the README gives as fixed: {fixed}, or T's or S's context is not divided"
        raise ValueError(msg)
    if contexts("t_undisturbed") != list(LABELS) or [t["label"] for t in T_TASK["targets"]] != list(LABELS):
        msg = "T's ESN's contexts or the targets drawn are not in the report's order"
        raise ValueError(msg)
    targets = [f"{t['label']} at {point(t['pos'])} m" for t in T_TASK["targets"]]
    goals = {
        "R": f"one target, at {point(list(report.TARGET))} m within {1e3 * report.TOLERANCE:g} mm, from many starts",
        "T": f"three targets, {', '.join(targets[:-1])}, and {targets[-1]}, the one to reach named by a context",
        "E": f"the hand around the ellipse centered at {point(S_TASK['center'])} m, with semi-axes of {S_TASK['a']:g} m"
        f" and {S_TASK['b']:g} m, counterclockwise, without end",
        "S": "R's reach or E's ellipse, named by a context",
    }
    tasks = "\n".join(
        f"  - **{letter}** (report {report.ORIGINAL[report.ESN_OF_TASK[letter]][0][:3]}): {goals[letter]}. Its ESN:"
        f" leak rate {esn['leak_rate']:g}, spectral radius {esn['spectral_radius']:g}, input scaling"
        f" {esn['input_scaling']:g}, ridge {esn['ridge']:g}, seed {esn['seed']}."
        for letter, esn in esns.items()
    )
    settings = check_settings()
    t_names = t_takes()
    counts = Counter(start_set("reach", row["origin"]) for row in report.rows("r_undisturbed", "esn"))
    counts |= Counter(start_set("ellipse", row["origin"]) for row in report.rows("s_ellipse", "esn", "ellipse"))
    r_pushes = report.config_of("r_pushes1x")
    e_pushes = report.config_of("e_pushes1x")["disturbance"]
    block = report.config_of("e_block")["disturbance"]
    forces = {
        stem: ", ".join(f"{t['force']:g}" for t in report.config_of(stem)["disturbance"]) + " N"
        for stem in (*(f"r_pushes{k}x" for k in SIZES), *(f"e_pushes{k}x" for k in SIZES))
    }
    rest, way = (report.changes(f"{base}_a")[0][0] for base in report.TIMINGS.values())
    s_changes = [
        f"{change_text(stem, task)}, at {duration(stem, task):g} s"
        for stem in ("s_to_reach", "s_to_ellipse", "s_back_and_forth")
        for task in {row["task"] for row in report.rows(stem, "esn")}
    ]
    durations = [
        f"  - R: undisturbed at {duration('r_undisturbed', None):g} s, under the pushes at"
        f" {duration('r_pushes1x', None):g} s;",
        f"  - T: undisturbed at {duration('t_undisturbed', 'A'):g} s; changed at rest at"
        f" {duration('t_switch_to_a', 'B'):g} s; changed on the way at {duration('t_switch_early_to_a', 'B'):g} s;",
        f"  - E: from the starts on the curve at {duration('e_undisturbed', None):g} s, from the untaught at"
        f" {duration('e_untaught', None):g} s, under the pushes at {duration('e_pushes1x', None):g} s, with the block"
        f" at {duration('e_block', None):g} s;",
        f"  - S: with the context ellipse alone at {duration('s_ellipse', 'ellipse'):g} s; {'; '.join(s_changes)}.",
    ]
    shown = {
        "e_undisturbed": "E, from the starts on the curve",
        "e_untaught": "E, from the untaught starts",
        **{f"e_pushes{k}x": f"E, under the pushes \N{MULTIPLICATION SIGN}{k}" for k in SIZES},
        "e_block": "E, with the block",
        "s_ellipse": "S, with the context ellipse alone",
    }
    windows = "\n".join(
        f"| {shown[stem]} | {duration(stem, 'ellipse' if stem.startswith('s_') else None):g} s |"
        f" {window_text(window)} |"
        for stem, window in WINDOWS.items()
    )
    # The runs from the untaught starts, which join the curve late if any does: when they join it, by arm.
    late, latest = [], []
    for stem in ("e_untaught", "s_ellipse"):
        times = []
        for arm in report.arms_of(stem):
            for row in report.rows(stem, arm, "ellipse" if stem.startswith("s_") else None):
                if start_set("ellipse", row["origin"]) != "untaught":
                    continue
                joining = float(row["joining_time_s"])
                times.append(joining)
                if np.isnan(joining) or joining > WINDOWS[stem][1]:
                    when = "does not join it" if np.isnan(joining) else f"joins it only at {joining:.1f} s"
                    late.append(f"{shown[stem]}: {report.ARM_NAMES[arm]}'s run from {row['origin']} {when}")
        latest.append(
            f"by {np.nanmax(times):.1f} s in {shown[stem].split(',')[0]}, whose window ends at {WINDOWS[stem][1]:g} s"
        )
    late_text = (
        f"Every arm's runs from the untaught starts join the curve within their window: {', and '.join(latest)}."
        if not late
        else "These runs from the untaught starts join the curve after their window ends: " + "; ".join(late) + "."
    )
    series = [
        ("3.1_r_undisturbed/series_r.png", "R over time", "series_r", ()),
        ("3.3_t_undisturbed/series_t.png", "T over time", "series_t", ()),
        (
            "3.4_t_changes/series_t_rest.png",
            "T over time, the context changed at rest",
            "series_t_change",
            ("at rest",),
        ),
        (
            "3.4_t_changes/series_t_way.png",
            "T over time, the context changed on the way",
            "series_t_change",
            ("on the way",),
        ),
        ("3.5_e/series_e.png", "E over time", "series_e", ()),
        ("3.6_s/series_s.png", "S over time", "series_s", ()),
    ]
    series_rows = "\n".join(
        f"| `{file}` | {whose}: {'; '.join(column[3] for column in getattr(report, columns)(*args))} |"
        for file, whose, columns, args in series
    )
    tracker = report.config_of("r_undisturbed")["tracker"]
    links = report.SKELETON.links[1:]
    commit, dirty = commit_state()
    (OUT / "README.md").write_text(
        README.format(
            lengths=" and ".join(f"{link.prop.length:g}" for link in links),
            masses=" and ".join(f"{link.prop.m:g}" for link in links),
            sim_ms=1e3 * report._ARM["simulator"]["dt"],
            tasks=tasks,
            neurons=first["n_neurons"],
            sparsity=first["sparsity"],
            warmup=first["warmup"],
            period_ms=1e3 * first["dt"],
            r_takes=counts["takes'"],
            r_last=f"{counts["takes'"] - 1:02d}",
            t_takes=sum(len(names) for names in t_names.values()),
            t_each=len(t_names[LABELS[0]]),
            t_last=max(name.split()[1] for names in t_names.values() for name in names),
            unseen=counts["unseen"],
            last_unseen=counts["unseen"] - 1,
            on_curve=counts["on the curve"],
            step=360 // counts["on the curve"],
            last_angle=360 - 360 // counts["on the curve"],
            last_on_curve=counts["on the curve"] - 1,
            untaught=counts["untaught"],
            last_untaught=counts["untaught"] - 1,
            lead=r_pushes["progress"]["lead_deg"],
            lead_window=r_pushes["progress"]["window"],
            r_dmp=dmp_text(settings["R"]["dmp"]["discrete"]),
            t_dmp=dmp_text(settings["T"]["dmp"]["discrete"]),
            e_dmp=dmp_text(settings["E"]["dmp"]["rhythmic"]),
            r_dmp_b=dmp_text(settings["R"]["dmp_b"]["discrete"]),
            t_dmp_b=dmp_text(settings["T"]["dmp_b"]["discrete"]),
            seds=" and ".join(f"{letter}'s K {settings[letter]['seds']['components']:g}" for letter in "RT"),
            omega=tracker["omegas"][0],
            damping=tracker["dampings"][0],
            control_ms=1e3 * tracker["control_period"],
            r_push_s=r_pushes["disturbance"][0]["duration"],
            r_pushes=listed(
                [
                    signed(f"{t['force']:g} N at {t['angle_deg']:g}°")
                    + (f" where the take's hand is {t['way']:.0%} of the way to the target" if "way" in t else "")
                    + (f" at t = {t['onset']:g} s" if "onset" in t else "")
                    for t in r_pushes["disturbance"]
                ]
            ),
            r_2x=forces["r_pushes2x"],
            r_4x=forces["r_pushes4x"],
            e_push_s=e_pushes[0]["duration"],
            e_pushes=listed(
                [signed(f"{t['force']:g} N at {t['angle_deg']:g}° at t = {t['onset']:g} s") for t in e_pushes]
            ),
            e_2x=forces["e_pushes2x"],
            e_4x=forces["e_pushes4x"],
            stiffness=block["stiffness"],
            block_damping=block["damping"],
            onset=block["onset"],
            release=block["release"],
            durations="\n".join(durations),
            windows=windows,
            tol_mm=1e3 * report.TOLERANCE,
            rest=rest,
            way=way,
            series=series_rows,
            dpi=DPI,
            late=late_text,
            fps=FPS,
            crf=int((1 - QUALITY / 10) * 51),  # as imageio-ffmpeg sets it
            commit=commit,
            dirty=dirty,
            day=date.today().isoformat(),
        )
    )


def write_media_csv(items: list[Medium]) -> None:
    root = storage_root()
    with (OUT / "media.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["folder", "file", "shows", "logs"])
        for item in items:
            folder, _, name = item.path.rpartition("/")
            writer.writerow([folder, name, item.shows, "; ".join(str(p.relative_to(root)) for p in item.logs)])


# ---------------------------------------------------------------------------- the whole


def render(items: list[Medium], workers: int) -> None:
    """Make the files of ``items`` in ``workers`` processes: the videos first, the longest, at one times, before the
    others, and the videos one after another last, once their parts are made."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # for the processes started from here on
    for item in items:
        (OUT / item.path).parent.mkdir(parents=True, exist_ok=True)
    first = sorted(
        (item for item in items if item.make.func is not join),
        key=lambda item: (not item.path.endswith(".mp4"), "/x1/" not in item.path),
    )
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for batch in (first, [item for item in items if item.make.func is join]):
            futures = {pool.submit(item.make, out=OUT / item.path): item for item in batch}
            for done, future in enumerate(as_completed(futures), start=1):
                if future.exception() is not None:
                    print(f"failed: {futures[future].path}", flush=True)
                    pool.shutdown(cancel_futures=True)
                    future.result()
                if done % 50 == 0 or done == len(futures):
                    print(f"made {done} of {len(futures)} files", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8, help="processes that render the files (default: 8)")
    parser.add_argument(
        "--only", nargs="+", choices=FOLDERS, metavar="FOLDER", help=f"render these folders alone, of {FOLDERS}"
    )
    parser.add_argument(
        "--starts",
        nargs="+",
        type=int,
        metavar="N",
        help="render the runs from these starts alone, by their index in each scenario's runs, and the videos one"
        " after another of those runs alone",
    )
    args = parser.parse_args()
    items = media(None)
    chosen = [item for item in media(args.starts) if args.only is None or item.path.split("/")[0] in args.only]
    print(f"{len(chosen)} of {len(items)} files to make into {OUT}", flush=True)
    render(chosen, args.workers)
    write_media_csv(items)
    write_readme()
    print(f"wrote media.csv and README.md to {OUT}")


if __name__ == "__main__":
    main()
