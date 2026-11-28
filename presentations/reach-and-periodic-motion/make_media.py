# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""Videos and figures of report 028, a reach and a periodic motion in one ESN, for slides.

    uv run python presentations/reach-and-periodic-motion/make_media.py [--workers 8] [--only FOLDER ...]

From the takes and the robot runs of report 028
(``reports/028-a-reach-and-a-periodic-motion-in-one-esn/README.md``, Sections 2 and 3), under the storage root, it
writes into ``presentations/reach-and-periodic-motion/`` there a folder per section:

- ``00_tasks``: the target, the ellipse, the takes, and the start postures, and each of the ten takes at five and ten
  times its speed, alone and one after another;
- ``3.1_search``: the search by each task's runs that pass;
- ``3.2_reach``: the report's figures with the context reach, and every run of the two ESNs and of the replay with it,
  from the reach takes' starts and from the unseen starts, alone and one after another;
- ``3.2_ellipse``: the same with the context ellipse, from the starts on the curve and from the untaught starts, each
  run from -1 s to 24 s of its 60 s;
- ``3.3_ellipse_to_reach``: the report's figures of the change from the ellipse to the reach, and every run of the two
  ESNs whose context changes so, at one, five, and ten times its speed, alone and one after another;
- ``3.4_reach_to_ellipse``: the same with the change from the reach to the ellipse;
- ``3.5_back_and_forth``: the same with the three changes back and forth.

The figures are the report's, drawn by its ``make_figures.py`` at a higher resolution. A video is a log in skelarm's
player (``--export --panel``), with the ellipse and the target drawn and the target emphasised while the context names
the reach, and the speed, what it shows, and the context at each frame written in the side panel. Each run's or
take's video is kept under ``parts/``; the videos one after another join them without encoding them again. The
folder's ``README.md`` explains them, and ``media.csv`` lists every file with the logs it shows. The replays do not
depend on the ESN: they are taken from ESN #1's runs. ``--workers`` sets the number of processes that render;
``--only`` renders the named folders alone, while the README and ``media.csv`` are always written in full. It
overwrites its own files and deletes nothing.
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

OUT = storage_root() / "presentations" / "reach-and-periodic-motion"
PLAYER = REPO_ROOT / "third_party" / "skelarm" / "tools" / "player.py"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# Report 028's figure script, whose helpers find the runs and whose functions draw the figures.
_SPEC = importlib.util.spec_from_file_location(
    "make_figures_028", REPO_ROOT / "reports" / "028-a-reach-and-a-periodic-motion-in-one-esn" / "make_figures.py"
)
assert _SPEC is not None and _SPEC.loader is not None
report: Any = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(report)

with report.ARM_CONFIG.open("rb") as _f:
    _ARM = tomllib.load(_f)
# ESN #1's takes, its [[demonstrations]] (the README checks that ESN #2's are the same), and the [task] of each task's
# takes, by the task's name.
_TRAINING = report.config(report.RESULTS / report.esn_run("1"))["demonstrations"]
_TASKS = trained_tasks(resolve_run_path(report.config_of(f"{report.EACH_TASK}1")["esn"]["model"]))
# The one task the player draws: the ellipse, with the reach's target, which it emphasises while the channel
# active_target is ACTIVE["reach"] and draws as a dashed ring otherwise.
TASK = _TASKS["ellipse"] | {"target": _TASKS["reach"]["target"]}
ACTIVE = {"reach": 0, "ellipse": 1}
TAKES = [
    (table["context"], resolve_run_path(f"{table['run']}/{name}")) for table in _TRAINING for name in table["train"]
]

FOLDERS = (
    "00_tasks",
    "3.1_search",
    "3.2_reach",
    "3.2_ellipse",
    "3.3_ellipse_to_reach",
    "3.4_reach_to_ellipse",
    "3.5_back_and_forth",
)
TASK_FOLDERS = {"reach": FOLDERS[2], "ellipse": FOLDERS[3]}
CHANGE_FOLDERS = {"to_reach": FOLDERS[4], "to_ellipse": FOLDERS[5], "back_and_forth": FOLDERS[6]}  # by scenario
# The sets of starts of each task, by report.start_set's names: the end of their joined videos' names, and what they
# are.
SETS = {
    "reach": {"takes'": ("takes_starts", "the reach takes' starts"), "unseen": ("unseen_starts", "the unseen starts")},
    "ellipse": {
        "on the curve": ("on_curve", "the starts on the curve"),
        "untaught": ("untaught_starts", "the untaught starts"),
    },
}
# The arms of the videos with one context: their label, the number of the robot run they are taken from, and their arm.
ARMS = {"esn1": ("ESN #1", "1", "esn"), "esn2": ("ESN #2", "2", "esn"), "replay": ("replay", "1", "replay")}
# The runs with the context ellipse last 60 s; their videos show this window of them (s), as long as a reach's run.
ELLIPSE_WINDOW = (-1.0, 24.0)
FPS = 30.0
SPEEDS = (5, 10)  # the speeds of the takes' videos and of the runs with one context
CHANGE_SPEEDS = (1, 5, 10)
DPI = 200  # the figures', where the report draws them at 90
# imageio's quality of the videos with their text: CRF 10 of libx264. Its top, 10, is lossless in the profile
# High 4:4:4 Predictive, which PowerPoint does not play.
QUALITY = 8
# The text in the side panel, which starts at x = 800 px; its readouts end above y = 250 px.
TEXT_COLOR = "#0b0b0b"
TEXT_X, SPEED_Y, LINES_Y, LINE_STEP = 816, 270, 400, 42  # px
SPEED_SIZE, LINE_SIZE = 110, 26  # px: "on the curve, 270°" fits in the panel's 304 px
# Each task's name in the line of the context: the reach in the color the player draws the target with, the ellipse
# in a gray darker than the player's curve, (120, 120, 120), which reads faint on the panel, as if disabled.
TASK_COLORS = {"reach": Task.from_dict(TASK).color, "ellipse": "#555555"}


class Medium(NamedTuple):
    """A file of the output: its path in the output folder, what it shows, the logs it shows, and how it is made."""

    path: str
    shows: str
    logs: list[Path]
    make: functools.partial[None]  # called with ``out``, the file to write


# ---------------------------------------------------------------------------- the runs


def stored(stem: str) -> Path:
    """A run of this report under the storage root, by its configuration's name."""
    return resolve_run_path(f"results/{report.EXPERIMENT}/{report.run_name(stem)}")


def robot_log(stem: str, arm: str, task: str, start: int) -> Path:
    """One arm's log from a robot run, by the task the run starts with, under the storage root."""
    return stored(stem) / task / report.TRACKER / f"{arm}_{start:02d}.sklog.npz"


def task_logs(runs: list[tuple[str, str]], task: str) -> list[Path]:
    """The logs of every run with the context ``task`` of each (robot run, arm)."""
    return [robot_log(stem, arm, task, int(row["start"])) for stem, arm in runs for row in report.rows(stem, arm, task)]


def series_logs(scenario: str) -> list[Path]:
    """The logs of the ESNs' arms and the replay's that the report's figures over time draw in a scenario."""
    task = report.SCENARIOS[scenario][1]
    columns = report.series_columns(scenario)
    return [robot_log(stem, arm, task, start) for _, stem, start, _ in columns for arm in ("esn", "replay")]


def contexts(log: Path) -> list[str]:
    """The tasks of the columns of an ESN's log's ``context``, in their order: its ESN's ``contexts``."""
    with (log.parents[2] / "config.toml").open("rb") as f:
        model = resolve_run_path(tomllib.load(f)["esn"]["model"])
    with model.open("rb") as f:
        return list(tomllib.load(f)["contexts"])


def take_names(task: str, take: Path) -> tuple[str, str]:
    """A take as a file name and as a line of text, in the report's names: ``reach_take_03`` and "take 03" for the
    reach's demo_03, ``ellipse_take`` and "the ellipse take" for the ellipse's one take."""
    if task == "ellipse":
        return "ellipse_take", "the ellipse take"
    index = take.name.split("_")[1]
    return f"reach_take_{index}", f"take {index}"


def start_names(task: str, origin: str) -> tuple[str, str]:
    """A run's start as the end of a file name and as a line of text, in the report's names. With the reach,
    ``take_start_03`` and "take 03's start" for the start of the take demo_03; with the ellipse, ``on_curve_2`` and
    "on the curve, 90°" for start 2 on the curve, the ellipse take's start being 0; and ``unseen_07`` and "unseen 7",
    ``untaught_14`` and "untaught 14"."""
    kind, _, number = origin.partition(" ")
    if kind in ("unseen", "untaught"):
        return f"{kind}_{int(number):02d}", origin
    if task == "reach":
        take = origin.split("_")[1]
        return f"take_start_{take}", f"take {take}'s start"
    index = 0 if origin.startswith("demo_") else int(number) + 1  # on_curve 0 is start 1, an eighth of a loop on
    return f"on_curve_{index}", f"on the curve, {index * 360 // report.ON_CURVE}°"


def change_stem(scenario: str, n: str) -> str:
    """The robot run of ESN #``n`` whose context changes in a scenario of the report, by its configuration's name."""
    return f"{report.SCENARIOS[scenario][0]}{n}"


def change_text(stem: str) -> str:
    """A run's changes of context: ``ellipse → reach at 16 s``."""
    steps = [f"{task} at {time:g} s" for time, task in report.changes(stem)]
    return " \N{RIGHTWARDS ARROW} ".join([report.first_task(stem), *steps])


# ---------------------------------------------------------------------------- the files


def report_figure(name: str, *args: str, out: Path) -> None:
    """One of report 028's figures, drawn by its function ``name`` and saved at ``DPI``."""
    getattr(report, name)(*args).savefig(out, dpi=DPI)


def for_player(
    log: Path, task: str | None, window: tuple[float, float] | None, *, out: Path
) -> tuple[NDArray[np.float64], list[str]]:
    """Save a copy of a log for the player that draws both tasks and emphasises the target while the reach is named.

    The copy's ``extra.playback.task`` is ``TASK``, and its channel ``active_target`` is ``ACTIVE`` of the task named
    at each step: with ``task`` None the task the log's ``context`` names, the largest of its columns, which are its
    ESN's ``contexts``; else ``task`` throughout, for a take or a replay, which have no context. With ``window``, the
    copy keeps the steps within it (s). The other channels are copied as they are. Returns the copy's times and the
    task named at each."""
    state = StateLog.load(log)
    extra = state.extra | {"playback": {"task": TASK}}
    copy = StateLog(state.build_skeleton(), producer=state.producer, channel_meta=state.channel_meta, extra=extra)
    channels = {name: state.channel(name) for name in state.channel_names}
    if task is None:
        names = contexts(log)
        named = [names[column] for column in np.argmax(channels["context"], axis=1)]
    else:
        named = [task] * len(state)
    times = state.times
    kept = np.arange(len(state))
    if window is not None:
        kept = np.flatnonzero((times >= window[0] - 1e-9) & (times <= window[1] + 1e-9))
    for k in kept:
        copy.record(
            float(times[k]), **{name: values[k] for name, values in channels.items()}, active_target=ACTIVE[named[k]]
        )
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
    task: str | None,
    speed: int,
    lines: tuple[str, ...],
    window: tuple[float, float] | None = None,
    *,
    out: Path,
) -> None:
    """A log in skelarm's player at ``speed`` times, the ellipse and the target drawn and the target emphasised while
    the reach is named, with the speed big and below it ``lines`` and the task named, written in the side panel: with
    ``task`` None the context at each frame, else ``task``, which a take or a replay plays. ``window`` is
    ``for_player``'s."""
    bold = findfont(FontProperties(family="DejaVu Sans", weight="bold"))
    big, small = ImageFont.truetype(bold, SPEED_SIZE), ImageFont.truetype(bold, LINE_SIZE)
    head = "context: " if task is None else "task: "
    named_y = LINES_Y + len(lines) * LINE_STEP
    with tempfile.TemporaryDirectory() as tmp:
        shown, raw = Path(tmp) / "shown.sklog.npz", Path(tmp) / "raw.mp4"
        times, named = for_player(log, task, window, out=shown)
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


def tasks_media() -> list[Medium]:
    folder = FOLDERS[0]
    items = [
        Medium(
            f"{folder}/starts.png",
            "the target and its 20 mm, the ellipse, the ten takes' hand paths, and the four sets of start postures:"
            " the report's Section 2 figure",
            [take for _, take in TAKES],
            functools.partial(report_figure, "plot_starts"),
        )
    ]
    for speed in SPEEDS:
        parts = []
        for task, take in TAKES:
            end, name = take_names(task, take)
            parts.append(
                Medium(
                    f"{folder}/parts/x{speed}/{end}.mp4",
                    f"{name} ({take.name.split('_filtered')[0]}, the {task}), filtered at 2 Hz, {speed_text(speed)}",
                    [take],
                    functools.partial(clip, take, task, speed, (name,)),
                )
            )
        shows = f"the {len(TAKES)} takes one after another, the reach's, then the ellipse's, at {speed} times"
        items += [*parts, joined(f"{folder}/all_takes_x{speed}.mp4", shows, parts)]
    return items


def search_media() -> list[Medium]:
    return [
        Medium(
            f"{FOLDERS[1]}/search.png",
            "the fine search's settings by their reaches that hold and their ellipse runs that cycle, and the 100 ESNs"
            " scored again with the untaught starts: the report's Section 3.1 figure",
            [stored(search) / "runs.csv" for search in ("fine_search", "untaught_search")],
            functools.partial(report_figure, "plot_search"),
        )
    ]


def task_figures(task: str) -> list[Medium]:
    """The report's figures of the runs with one context, ``task``, over the whole runs."""
    folder = TASK_FOLDERS[task]
    arms = [(f"{report.EACH_TASK}{n}", arm) for _, n, arm in ARMS.values()]  # the ESNs and the replay beside ESN #1
    both = [(f"{report.EACH_TASK}{n}", arm) for n in report.ESNS.values() for arm in ("esn", "replay")]
    figures = {
        "reach": [
            ("reach_paths", "plot_reach_paths", arms, "the hand's paths with the context reach, and around the target"),
            ("reach_distance", "plot_reach_distance", arms, "the hand's distance to the target with the context reach"),
        ],
        "ellipse": [
            ("ellipse_paths", "plot_ellipse_paths", arms, "the hand's paths with the context ellipse"),
            ("ellipse_off_curve", "plot_ellipse_off_curve", both, "the hand's distance from the ellipse over time"),
        ],
    }
    items = [
        Medium(
            f"{folder}/{name}.png",
            f"{shows}: the report's Section 3.2 figure",
            task_logs(runs, task),
            functools.partial(report_figure, function),
        )
        for name, function, runs, shows in figures[task]
    ]
    items += [
        Medium(
            f"{folder}/{task}_{channel}.png",
            f"the joint {what} of the ESNs' arms and the replay's over time with the context {task}: the report's"
            " Section 3.2 figure",
            series_logs(task),
            functools.partial(report_figure, "plot_series", task, channel),
        )
        for channel, what in (("joints", "angles"), ("torques", "torques"))
    ]
    return items


def task_media(task: str) -> list[Medium]:
    """The report's figures with one context, ``task``, and the runs of ESN #1, ESN #2, and the replay with it."""
    items = task_figures(task)
    for key, (label, n, arm) in ARMS.items():
        runs = report.rows(f"{report.EACH_TASK}{n}", arm, task)
        for starts, (kind, heading) in SETS[task].items():
            for speed in SPEEDS:
                parts = [task_part(key, task, row, speed) for row in runs if report.start_set(row) == starts]
                shows = f"{label}'s {len(parts)} runs with the context {task} from {heading}, one after another, at"
                shows += f" {speed} times"
                items += [*parts, joined(f"{TASK_FOLDERS[task]}/{key}_{kind}_x{speed}.mp4", shows, parts)]
    return items


def task_part(key: str, task: str, row: dict[str, Any], speed: int) -> Medium:
    """The video of a run of an arm of ``ARMS`` with the context ``task``: the whole run with the reach, the window
    ``ELLIPSE_WINDOW`` of it with the ellipse."""
    label, n, arm = ARMS[key]
    end, start = start_names(task, row["origin"])
    log = robot_log(f"{report.EACH_TASK}{n}", arm, task, int(row["start"]))
    what = label if arm == "esn" else f"the replay of {take_names(task, Path(row['replayed']))[1]}"
    window = ELLIPSE_WINDOW if task == "ellipse" else None
    when = "whole" if window is None else f"from {window_text(window)}"
    return Medium(
        f"{TASK_FOLDERS[task]}/parts/x{speed}/{key}_{end}.mp4",
        f"{what} with the context {task} from {start}, {when}, {speed_text(speed)}",
        [log],
        functools.partial(clip, log, None if arm == "esn" else task, speed, (label, start), window),
    )


def change_media(scenario: str) -> list[Medium]:
    """The report's figures of the runs whose context changes in a scenario, and those runs of the two ESNs."""
    folder = CHANGE_FOLDERS[scenario]
    base = report.SCENARIOS[scenario][0]
    stems = [change_stem(scenario, n) for n in report.ESNS.values()]
    task = report.first_task(stems[0])
    items = [
        Medium(
            f"{folder}/{scenario}.png",
            "the hand's paths and, over time, its distance to the target and from the ellipse when the context changes,"
            f" {change_text(stems[0])}: the report's figure",
            task_logs([(stem, "esn") for stem in stems], task),
            functools.partial(report_figure, "plot_change", base),
        )
    ]
    items += [
        Medium(
            f"{folder}/{scenario}_{channel}.png",
            f"the joint {what} of the ESNs' arms and the replay's over time when the context changes: the report's"
            " figure",
            series_logs(scenario),
            functools.partial(report_figure, "plot_series", scenario, channel),
        )
        for channel, what in (("joints", "angles"), ("torques", "torques"))
    ]
    for (name, n), stem in zip(report.ESNS.items(), stems, strict=True):
        for speed in CHANGE_SPEEDS:
            parts = []
            for row in report.rows(stem, "esn", task):
                end, start = start_names(task, row["origin"])
                log = robot_log(stem, "esn", task, int(row["start"]))
                parts.append(
                    Medium(
                        f"{folder}/parts/x{speed}/esn{n}_{end}.mp4",
                        f"{name} from {start}, the context {change_text(stem)}, whole, {speed_text(speed)}",
                        [log],
                        functools.partial(clip, log, None, speed, (name, start)),
                    )
                )
            shows = f"{name}'s {len(parts)} runs, the context {change_text(stem)}, one after another, at {speed} times"
            items += [*parts, joined(f"{folder}/esn{n}_x{speed}.mp4", shows, parts)]
    return items


# ---------------------------------------------------------------------------- the README


README = """\
# A reach and a periodic motion in one ESN, for slides

Videos and figures of report 028 of the arm-esn-ctrl repository
(`reports/028-a-reach-and-a-periodic-motion-in-one-esn/README.md`), of the multi-task
study: one ESN that reaches a target or goes around an ellipse, told by a context which.
The folders follow the report's Sections 2 and 3.1 to 3.5. They are not kept in Git;
`presentations/reach-and-periodic-motion/make_media.py` there makes them.

## What they show

- **The arm:** a two-link arm on a horizontal plane, its links {lengths} m long and of
  {masses} kg, with no joint limits, simulated every {sim_ms:g} ms.
- **The two tasks**, each named by a context:
  - `reach`: the hand to the target at {target} m, within {tol_mm:g} mm, and to stay there;
  - `ellipse`: the hand around the ellipse centered at {center} m, with semi-axes of
    {a:g} m and {b:g} m, counterclockwise, without end. Its taught period is {period:.2f} s.
- **The takes,** all by hand: {n_reach} of the reach, one from each of {n_reach} start postures,
  named `take 00` to `take {last_take}` (demo_00 to demo_{last_take}), and the ellipse take, ten loops.
  The ESNs learn them filtered at 2 Hz, and the replays play them filtered. The videos
  show them filtered.
- **The start postures:**
  - with `reach`: the {takes_starts} reach takes' starts, and {unseen} unseen starts, from which no
    search ran, `unseen 0` to `unseen {last_unseen}`;
  - with `ellipse`: {on_curve} starts on the curve, the hand on the ellipse at its angles 0°,
    {step}°, …, {last_angle}°, numbered 0 to {last_on_curve} as in the report; start 0 is the
    ellipse take's. And {untaught} untaught starts, from which the search's last step ran,
    `untaught 0` to `untaught {last_untaught}`.
- **The arms**, each giving the reference of the same tracker:
{arms}
  - **Replay:** with `reach`, the take that starts nearest the run's start, played by
    time; with `ellipse`, the ellipse take, from its start wherever the arm is, and on
    through its taught loop without end. A replay keeps to its take, whatever the
    context does.

  Both ESNs have {neurons} tanh neurons, sparsity {sparsity:g}, a bias per neuron drawn
  uniformly from [−1, 1], a {warmup:g} s warm-up on the held start posture with the run's
  first context, and a {period_ms:g} ms period, and are trained by teacher forcing without
  noise on the reach's takes with the context `reach` and on the ellipse's take with the
  context `ellipse`. Their input is the arm's two joint angles every {period_ms:g} ms and
  the context, one value per task: 1 for the task to do and 0 for the other, fed in
  divided by the input scaling, so that its weights have the scale 1.
- **The tracker** of every arm: joint PD at ω = {omega:g} rad/s and a damping ratio of {damping:g},
  given the reference's velocity, its torque computed every {control_ms:g} ms and held between.
- **Time:** every robot run holds its start posture for the {warmup:g} s warm-up, from
  t = −{warmup:g} s; the task begins at t = 0. With the context `reach` alone the runs end at
  {reach_end:g} s. With `ellipse` alone they end at {ellipse_end:g} s, and the videos show them from
  {window}. When the context changes:
{changes}

## The target, the ellipse, and the context in the videos

Every video draws both tasks: the ellipse as a thin gray curve, and the target. While
the task is the reach, the target is emphasised: a filled dot in a ring of {tol_mm:g} mm. While
it is the ellipse, the target is a small dashed ring. The ellipse is drawn alike
throughout. The player is given a copy of each log, written to a temporary folder and
never beside the original, whose task is the ellipse of the ellipse take's configuration
with the reach's target added, and whose channel `active_target` is 0 at each step where
the log's `context` names the reach and 1 where it names the ellipse; skelarm's player
emphasises the target at 0 and not at 1, frame by frame. So the emphasis changes when
the context changes. The takes and the replays have no context: they are given their own
task throughout.

The side panel's "Active target" reads that channel counted from 1: `Active target: 1`
while the reach is named, and `Active target: 2` while the ellipse is. There is no second
target: 2 says only that the target is not the task.

Each video is played at a speed, written big in the side panel (`×5`). Below it are the
arm or the take, the start, and the task: `context: reach` with the reach in the
target's purple, `context: ellipse` with the ellipse in a dark gray. This line follows
the log's context frame by frame, as the emphasis of the target does: both change at the
first frame that shows a step of the log after the change. That frame's time readout is
the change's time or up to a frame's step later, since a step logged at the change's
time can be stored a hair after it. A take or a replay has no context: its line names
the task it plays, `task: reach` or `task: ellipse`, throughout.

## The folders

| Folder | What it holds |
| --- | --- |
| `00_tasks` | The tasks, the takes, and the starts (Section 2): `starts.png`, `all_takes_x5.mp4`, `all_takes_x10.mp4`, and `parts/x5` and `parts/x10`, each take alone. |
| `3.1_search` | The search (Section 3.1): `search.png`. |
| `3.2_reach` | ESN #1, ESN #2, and the replay with the context `reach` alone (Section 3.2): the report's four figures of the reach, the runs one after another, and in `parts/x5` and `parts/x10` each run alone. |
| `3.2_ellipse` | The same with the context `ellipse` alone (Section 3.2), each run from {window}. |
| `3.3_ellipse_to_reach` | The context changed from `ellipse` to `reach` (Section 3.3): the report's three figures, each ESN's runs one after another, and in `parts/x1`, `parts/x5`, and `parts/x10` each run alone. |
| `3.4_reach_to_ellipse` | The same with the context changed from `reach` to `ellipse` (Section 3.4). |
| `3.5_back_and_forth` | The same with the context changed three times (Section 3.5). |

## The figures

| File | What it shows |
| --- | --- |
| `00_tasks/starts.png` | the target and its {tol_mm:g} mm, the ellipse, the {n_takes} takes' hand paths in gray, and the four sets of start postures by their hands; right, around the ellipse, the starts on it numbered |
| `3.1_search/search.png` | the fine search's settings by their reaches that hold and their ellipse runs that cycle, and the 100 ESNs scored again with the untaught starts, the two chosen as stars |
| `3.2_reach/reach_paths.png` | the hand's paths with the context `reach` of ESN #1, ESN #2, and the replay, from the takes' and the unseen starts, the reaches that do not hold yellow and thick; below, around the target |
| `3.2_reach/reach_distance.png` | the hand's distance to the target over time in those runs |
| `3.2_reach/reach_joints.png`, `reach_torques.png` | the joint angles or torques over time, each ESN's arm in blue over the replay's in orange, from {series[reach]} |
| `3.2_ellipse/ellipse_paths.png` | the hand's paths with the context `ellipse` over {ellipse_end:g} s, from the starts on the curve above and the untaught starts below |
| `3.2_ellipse/ellipse_off_curve.png` | the hand's distance from the ellipse over time in those runs, the ESN's arm over the replay's |
| `3.2_ellipse/ellipse_joints.png`, `ellipse_torques.png` | the same as the reach's over the first {series_end:g} s, from {series[ellipse]} |
| `3.3_…/to_reach.png`, `3.4_…/to_ellipse.png`, `3.5_…/back_and_forth.png` | the hand's paths of each ESN when the context changes, faint before the first change and strong after it, a diamond where the hand is at each change; and over time its distance to the target and from the ellipse, gray lines at the changes. In `to_ellipse.png` the green paths are from the takes that rest with joint 1 a whole turn below the others |
| `3.3_…/to_reach_joints.png`, `to_reach_torques.png` | the joint angles or torques over time, the ESN's arm over the replay's, which keeps to its take, from {series[to_reach]} |
| `3.4_…/to_ellipse_joints.png`, `to_ellipse_torques.png` | the same from {series[to_ellipse]} |
| `3.5_…/back_and_forth_joints.png`, `back_and_forth_torques.png` | the same from {series[back_and_forth]}, over the whole {back_end:g} s |

They are the report's, drawn by its `make_figures.py`, at {dpi} dpi where the report's
are at 90.

## The videos

| File | What it shows |
| --- | --- |
| `00_tasks/parts/x5/reach_take_00.mp4`, …, `ellipse_take.mp4` | a take: the reach's `take 00` to `take {last_take}`, or the ellipse's |
| `00_tasks/all_takes_x5.mp4`, `all_takes_x10.mp4` | the {n_takes} takes one after another: the reach's, take 00 first, then the ellipse's |
| `3.2_reach/parts/x5/esn1_take_start_00.mp4`, `esn1_unseen_07.mp4`, … | a run of `esn1`, `esn2`, or `replay` with the context `reach`, from the start of take 00 to take {last_take} (`take_start_00` to `take_start_{last_take}`) or from an unseen start (`unseen_00` to `unseen_{last_unseen}`), whole |
| `3.2_reach/esn1_takes_starts_x5.mp4`, `esn1_unseen_starts_x5.mp4`, … | the runs from the takes' starts, or those from the unseen starts, one after another in their order |
| `3.2_ellipse/parts/x5/esn1_on_curve_0.mp4`, `esn1_untaught_00.mp4`, … | a run with the context `ellipse`, from a start on the curve (`on_curve_0` to `on_curve_{last_on_curve}`) or from an untaught start (`untaught_00` to `untaught_{last_untaught}`), from {window} |
| `3.2_ellipse/esn1_on_curve_x5.mp4`, `esn1_untaught_starts_x5.mp4`, … | the runs from the starts on the curve, or those from the untaught starts, one after another in their order |
| `3.3_…/parts/x5/esn1_on_curve_0.mp4`, … | a run of ESN #1 (or #2) from a start on the curve, whole, its context changed as the folder says |
| `3.4_…/parts/x5/esn1_take_start_03.mp4`, … | a run from the start of a take of the reach, whole |
| `3.5_…/parts/x5/esn1_on_curve_0.mp4`, … | a run from a start on the curve, whole |
| `3.3_…`, `3.4_…`, `3.5_…`: `esn1_x1.mp4`, `esn1_x5.mp4`, `esn1_x10.mp4`, and ESN #2's | the runs of the folder one after another, in the order of their starts |

The suffix `x1`, `x5`, or `x10` is the speed: one, five, or ten times as fast as the run.

## Notes

- **The replays** do not depend on the ESN. They are taken from ESN #1's runs; the
  report checks that ESN #2's are the same.
- **No replay when the context changes.** A replay keeps to its take, whatever the
  context does, so `3.3_…`, `3.4_…`, and `3.5_…` have the ESNs' runs alone; their figures
  draw the replay as the report does.
- **The runs with the context `ellipse` alone are cut.** They go on to {ellipse_end:g} s, and the
  videos show them from {window}, as long as a run with the reach.
  {late}
  The ESNs' other runs join it by {latest:.1f} s. The folder's figures
  `ellipse_paths.png` and `ellipse_off_curve.png` show the whole {ellipse_end:g} s.
- **The videos** are H.264 (High profile, yuv420p) at {fps:g} fps, 1104 x 800 px. Each
  part is the player's export with the text drawn on it, encoded again by libx264 at a
  CRF of {crf}. The videos one after another join their parts with ffmpeg's concat
  demuxer, copying the streams without encoding them again.
- [`media.csv`](media.csv) lists every file with the logs it shows, relative to the
  storage root; for `search.png`, the two searches' `runs.csv`.

## Reproducing them

From the repository, at commit `{commit}`{dirty}:

    uv run python presentations/reach-and-periodic-motion/make_media.py --workers 8

It reads the takes and the runs under the storage root and overwrites the files here, this
README included; `--only` renders the named folders alone. This README was written on
{day}.
"""  # noqa: E501, RUF001


def commit_state() -> tuple[str, str]:
    """The repository's commit, and `` (with uncommitted changes)`` if it has any, else nothing."""
    git = [["git", "rev-parse", "--short", "HEAD"], ["git", "status", "--porcelain"]]
    commit, changes = (subprocess.run(c, cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout for c in git)
    return commit.strip(), " (with uncommitted changes)" if changes.strip() else ""


def esn_of(n: str) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """The ``[esn]`` table of ESN #``n``, as saved with it, the ``[[demonstrations]]`` it was trained on, and its
    ``contexts``."""
    model = resolve_run_path(report.config_of(f"{report.EACH_TASK}{n}")["esn"]["model"])
    with model.open("rb") as f:
        saved = tomllib.load(f)
    with (model.parent / "config.toml").open("rb") as f:
        return saved["esn"], tomllib.load(f)["demonstrations"], saved["contexts"]


def point(values: list[float]) -> str:
    return "({:g}, {:g})".format(*values).replace("-", "\N{MINUS SIGN}")


def write_readme() -> None:
    """The output folder's README.md, its numbers read from the runs' configurations and tables."""
    esns = {name: esn_of(n) for name, n in report.ESNS.items()}
    fixed = ["n_neurons", "sparsity", "bias", "bias_scaling", "warmup", "dt", "teacher_noise_deg"]
    fixed += ["context_scaling", "context_times_input_scaling"]
    first = next(iter(esns.values()))[0]
    if any(esn[key] != first[key] for esn, _, _ in esns.values() for key in fixed):
        msg = f"the ESNs differ in what the README gives as fixed: {fixed}"
        raise ValueError(msg)
    if not (
        first["bias"]
        and first["bias_scaling"] == 1.0
        and first["teacher_noise_deg"] == 0.0
        and first["context_scaling"] == 1.0
        and not first["context_times_input_scaling"]
    ):
        msg = "the README's bias, training, or context does not match the ESNs'"
        raise ValueError(msg)
    if any(trained != _TRAINING or set(names) != set(ACTIVE) for _, trained, names in esns.values()):
        msg = "the ESNs are not trained on the same takes of the reach and of the ellipse, each with its context"
        raise ValueError(msg)
    arms = "\n".join(
        f"  - **Two-task {name}:** leak rate {esn['leak_rate']:g}, spectral radius {esn['spectral_radius']:g}, input"
        f" scaling {esn['input_scaling']:g},\n    ridge {esn['ridge']:g}, seed {esn['seed']}."
        for name, (esn, _, _) in esns.items()
    )
    each = f"{report.EACH_TASK}1"
    counts = Counter(report.start_set(row) for task in SETS for row in report.rows(each, "esn", task))
    changes = []
    for scenario, folder in CHANGE_FOLDERS.items():
        stem = change_stem(scenario, "1")
        end = report.duration(stem, report.first_task(stem))
        changes.append(f"  - in `{folder}`, {change_text(stem)}; the runs end at {end:g} s.")
    joining = [
        (name, row)
        for name, n in report.ESNS.items()
        for row in report.rows(f"{report.EACH_TASK}{n}", "esn", "ellipse")
    ]
    late = " ".join(
        f"{name}'s run from {row['origin']} joins the curve only at {row['joining_time_s']:.1f} s, after the window."
        for name, row in joining
        if row["joining_time_s"] > ELLIPSE_WINDOW[1]
    )
    latest = max(row["joining_time_s"] for _, row in joining if row["joining_time_s"] <= ELLIPSE_WINDOW[1])
    series = {  # the starts each figure over time draws, and the ESN, if it draws one alone
        scenario: "; ".join(
            what if len(labels) > 1 else f"{what} ({labels[0]})" for _, labels, what in report.series_starts(scenario)
        )
        for scenario in report.SCENARIOS
    }
    tracker = report.config_of(each)["tracker"]
    links = report.SKELETON.links[1:]
    reach_takes = [take for task, take in TAKES if task == "reach"]
    commit, dirty = commit_state()
    (OUT / "README.md").write_text(
        README.format(
            lengths=" and ".join(f"{link.prop.length:g}" for link in links),
            masses=" and ".join(f"{link.prop.m:g}" for link in links),
            sim_ms=1e3 * _ARM["simulator"]["dt"],
            target=point(TASK["target"]["pos"]),
            tol_mm=1e3 * TASK["target"]["tolerance"],
            center=point(TASK["center"]),
            a=TASK["a"],
            b=TASK["b"],
            period=report.cycle().period,
            n_takes=len(TAKES),
            n_reach=len(reach_takes),
            last_take=reach_takes[-1].name.split("_")[1],
            takes_starts=counts["takes'"],
            unseen=counts["unseen"],
            last_unseen=counts["unseen"] - 1,
            on_curve=counts["on the curve"],
            step=360 // report.ON_CURVE,
            last_angle=360 - 360 // report.ON_CURVE,
            last_on_curve=counts["on the curve"] - 1,
            untaught=counts["untaught"],
            last_untaught=counts["untaught"] - 1,
            arms=arms,
            neurons=first["n_neurons"],
            sparsity=first["sparsity"],
            warmup=first["warmup"],
            period_ms=1e3 * first["dt"],
            omega=tracker["omegas"][0],
            damping=tracker["dampings"][0],
            control_ms=1e3 * tracker["control_period"],
            reach_end=report.duration(each, "reach"),
            ellipse_end=report.duration(each, "ellipse"),
            window=window_text(ELLIPSE_WINDOW),
            changes="\n".join(changes),
            series=series,
            series_end=report.SCENARIOS["ellipse"][2][1],
            back_end=report.duration(change_stem("back_and_forth", "1"), "ellipse"),
            late=late,
            latest=latest,
            dpi=DPI,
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
    args = parser.parse_args()
    items = tasks_media() + search_media() + task_media("reach") + task_media("ellipse")
    items += [item for scenario in CHANGE_FOLDERS for item in change_media(scenario)]
    chosen = [item for item in items if args.only is None or item.path.split("/")[0] in args.only]
    print(f"{len(chosen)} of {len(items)} files to make into {OUT}", flush=True)
    render(chosen, args.workers)
    write_media_csv(items)
    write_readme()
    print(f"wrote media.csv and README.md to {OUT}")


if __name__ == "__main__":
    main()
