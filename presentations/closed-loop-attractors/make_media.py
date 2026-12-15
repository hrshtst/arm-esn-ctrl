# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""Videos and figures of report 029, closed-loop attractors, for slides.

    uv run python presentations/closed-loop-attractors/make_media.py [--workers 8] [--only FOLDER ...]

From the runs of report 029 (``reports/029-closed-loop-attractors/README.md``, Section 3), under the storage root, it
writes into ``presentations/closed-loop-attractors/`` there a folder per section:

- ``3.1_fixed_points``: the eigenvalue moduli at the fixed points;
- ``3.2_cycle``: the Lyapunov exponents along the ellipse, and the runs they are measured on;
- ``3.3_from_rest_anywhere``: the report's figures of the runs from rest at the grid of start postures, and the runs
  of each pair of an ESN and a context from the starts every 90° and from the starts its figure draws over time, at
  five and ten times their speed, alone and one after another;
- ``3.5_context``: the report's figures of the context moved along a line, and the run of each step of each line at
  five and ten times its speed, alone and the line's steps one after another.

The figures are the report's, drawn by its ``make_figures.py`` at a higher resolution. The runs of Sections 3.3 and
3.5 keep no simulator logs, only arrays sampled every 10 ms from t = 0, after the warm-up: a video is a log built from
them for skelarm's player (``--export --panel``), with the ESN's task drawn and the target the context names
emphasised, and the speed, what it shows, and the context written in the side panel. Each run's video is kept under
``parts/``; the videos one after another join them without encoding them again. The folder's ``README.md`` explains
them, and ``media.csv`` lists every file with the stored runs it shows. ``--workers`` sets the number of processes
that render; ``--only`` renders the named folders alone, while the README and ``media.csv`` are always written in
full. It overwrites its own files and deletes nothing.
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

OUT = storage_root() / "presentations" / "closed-loop-attractors"
PLAYER = REPO_ROOT / "third_party" / "skelarm" / "tools" / "player.py"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# Report 029's figure script, whose helpers find the runs and whose functions draw the figures.
_SPEC = importlib.util.spec_from_file_location(
    "make_figures_029", REPO_ROOT / "reports" / "029-closed-loop-attractors" / "make_figures.py"
)
assert _SPEC is not None and _SPEC.loader is not None
report: Any = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(report)

with report.ARM_CONFIG.open("rb") as _f:
    _ARM = tomllib.load(_f)
_STARTS = report.config(report.run_dir("starts"))  # step 3's configuration
_CONTINUATION = report.config(report.run_dir("continuation"))  # step 5's
# Each ESN's saved model by its key, and the [task] of each of its tasks, by the task's name ("" for an ESN of one).
_MODELS = {table["key"]: resolve_run_path(table["model"]) for table in report.esn_tables()}
_TASKS = {key: trained_tasks(model) for key, model in _MODELS.items()}

FOLDERS = ("3.1_fixed_points", "3.2_cycle", "3.3_from_rest_anywhere", "3.5_context")
GRID_EVERY = 90.0  # deg: the videos show step 3's runs from the starts of its grid this far apart
FPS = 30.0
SPEEDS = (5, 10)
DPI = 200  # the figures', where the report draws them at 90
# imageio's quality of the videos with their text: CRF 10 of libx264. Its top, 10, is lossless in the profile
# High 4:4:4 Predictive, which PowerPoint does not play.
QUALITY = 8
# The text in the side panel, which starts at x = 800 px; its readouts end above y = 250 px.
TEXT_COLOR = "#0b0b0b"
TEXT_X, SPEED_Y, LINES_Y, LINE_STEP = 816, 270, 400, 42  # px
SPEED_SIZE, LINE_SIZE = 110, 24  # px: "from (-270°, -180°)" fits in the panel's 304 px
# The ellipse's name in the panel: a gray darker than the player's curve, as in report 028's videos.
ELLIPSE_COLOR = "#555555"
# The player's active_target where the context names no task, between two taught contexts: an index no target has,
# so that none is emphasised.
NONE_NAMED = -1

type Line = tuple[tuple[str, str], ...]  # a line of text in the side panel: its pieces, each with its color


class Medium(NamedTuple):
    """A file of the output: its path in the output folder, what it shows, the files it shows, and how it is made."""

    path: str
    shows: str
    logs: list[Path]
    make: functools.partial[None]  # called with ``out``, the file to write


# ---------------------------------------------------------------------------- the runs and the ESNs


def stored(stem: str) -> Path:
    """A run of report 029 under the storage root, by its configuration's name."""
    return resolve_run_path(f"results/{report.EXPERIMENT}/{report.run_dir(stem).name}")


def line_arrays(line: str) -> Path:
    """Step 5's arrays of a line under the storage root."""
    return stored("continuation") / f"continuation_{line}.npz"


@functools.cache
def saved(key: str) -> dict[str, Any]:
    """The ESN ``key``'s model as saved: its ``[esn]`` table and, if it has any, its ``contexts``."""
    with _MODELS[key].open("rb") as f:
        return tomllib.load(f)


def contexts(key: str) -> list[str]:
    """The ESN ``key``'s contexts in their order, the tasks of its context's columns; none for R and E."""
    return list(saved(key).get("contexts", []))


def player_task(key: str) -> dict[str, Any]:
    """The task the player draws for the ESN ``key``, from the ``[task]`` tables of its takes' configurations.

    R's target and E's ellipse as they are. T's three targets as one task of several targets, in the order of its
    contexts, so that a context's index is its target's. S's ellipse with the reach's target added, as report 028's
    videos draw it: the target's index is the context reach's, and the context ellipse's has no target."""
    names = contexts(key)
    tasks = _TASKS[key]
    if not names:
        return tasks[""]
    if all(tasks[name]["type"] == "reaching" for name in names):
        return {"type": "multi_target_reaching", "targets": [tasks[name]["target"] for name in names]}
    return tasks["ellipse"] | {"target": tasks["reach"]["target"]}


def task_word(key: str, name: str) -> str:
    """A task's name as the panel writes it: the context's, or for R's and E's one task, ``reach`` or ``ellipse``."""
    return name or ("ellipse" if _TASKS[key][name]["type"] == "periodic_curve" else "reach")


def task_color(key: str, name: str) -> str:
    """The color of a task's name in the panel: its target's, as the player draws it, or the ellipse's gray."""
    task = _TASKS[key][name]
    return ELLIPSE_COLOR if task["type"] == "periodic_curve" else Task.from_dict(task).color


def plain(text: str) -> Line:
    return ((text, TEXT_COLOR),)


def angles(q1: float, q2: float) -> str:
    return f"({q1:g}°, {q2:g}°)".replace("-", "\N{MINUS SIGN}")


def point(values: list[float]) -> str:
    return "({:g}, {:g})".format(*values).replace("-", "\N{MINUS SIGN}")


def and_list(texts: list[str]) -> str:
    """Texts as a list in a sentence: "a", "a and b", "a, b, and c"."""
    return texts[0] if len(texts) == 1 else f"{', '.join(texts[:-1])}{',' if len(texts) > 2 else ''} and {texts[-1]}"


def outcome_text(outcome: str) -> str:
    """A run's outcome in words: ``rest A`` is "rests at A", ``rest target`` and ``rest reach`` "rests at the
    target"."""
    if outcome.startswith("rest "):
        name = outcome.removeprefix("rest ")
        return "rests at " + ("the target" if name in ("target", "reach") else name)
    return {"cycles": "cycles", "neither": "does neither"}[outcome]


def pair_text(pair: str) -> str:
    """A pair of an ESN and a context in words: "ESN R", "ESN T with the context A"."""
    key, context = report.pairs()[pair]
    return f"ESN {key}" if context is None else f"ESN {key} with the context {context}"


def start_angles(pair: str, index: int) -> tuple[int, int]:
    """A start posture of step 3's grid in whole degrees."""
    row = report.starts_rows(pair)[index]
    return round(row["q1_deg"]), round(row["q2_deg"])


def grid_starts(pair: str) -> list[int]:
    """The starts of step 3's grid every ``GRID_EVERY`` from its first in each joint, in its order: joint 1 the
    faster."""
    grid = _STARTS["grid"]
    first1, first2 = grid["joint1_deg"][0], grid["joint2_deg"][0]
    return [
        i
        for i, row in enumerate(report.starts_rows(pair))
        if (row["q1_deg"] - first1) % GRID_EVERY == 0 and (row["q2_deg"] - first2) % GRID_EVERY == 0
    ]


def figure_starts(pair: str) -> list[tuple[int, str]]:
    """The starts the report's ``starts_<pair>.png`` draws, each once, in its order, with what the figure says of it."""
    labels: dict[int, list[str]] = {}
    for index, label in report.representative(pair):
        labels.setdefault(index, []).append(label)
    return [(index, " and ".join(texts)) for index, texts in labels.items()]


def weights(line: str, k: int) -> list[tuple[str, float]]:
    """The context's weights at step ``k`` of a line, of the line's two contexts, the first first."""
    table, row = report.line_table(line), report.line_rows(line)[k]
    return [(name, float(row[f"context_{name}"])) for name in (table["from"], table["to"])]


def line_text(line: str) -> str:
    table = report.line_table(line)
    return f"{table['from']} \N{RIGHTWARDS ARROW} {table['to']}"


# ---------------------------------------------------------------------------- the logs for the player


def player_log(key: str, channels: dict[str, NDArray[np.float64]], active: int | None) -> StateLog:
    """A log for the player of a run of the ESN ``key``, from its samples every ESN period from t = 0.

    Its ``extra.playback.task`` is ``player_task(key)``, and for an ESN with contexts its channel ``active_target`` is
    ``active`` at every step: the context is held through a run."""
    log = StateLog(
        report.SKELETON, producer="report 029's stored samples", extra={"playback": {"task": player_task(key)}}
    )
    held = {} if active is None else {"active_target": active}
    for k in range(len(channels["q"])):
        log.record(report.DT * k, **{name: values[k] for name, values in channels.items()}, **held)
    return log


def start_log(pair: str, index: int) -> StateLog:
    """Step 3's run of a pair from a start, from its stored joint angles, reference, and torques.

    Its joint velocities are the central differences of the joint angles, one-sided at the last sample, and 0 at the
    first, where the arm rests, held at its start through the warm-up."""
    key, context = report.pairs()[pair]
    with np.load(report.runs_path(pair)) as arrays:
        q, q_ref, tau = (arrays[name][index].astype(np.float64) for name in ("q", "q_ref", "tau"))
    dq = np.gradient(q, report.DT, axis=0)
    dq[0] = 0.0
    active = None if context is None else contexts(key).index(context)
    return player_log(key, {"q": q, "dq": dq, "tau": tau, "q_ref": q_ref}, active)


def step_log(line: str, k: int) -> StateLog:
    """Step 5's run at step ``k`` of a line, from its stored joint angles and torques.

    Its joint velocities are the central differences of the joint angles, one-sided at the first and the last
    sample. Its torque at each sample is the one held from it to the next, none at the last: NaN there. Its
    active_target is the index of the task the context names, or ``NONE_NAMED`` between two taught contexts."""
    key = report.line_table(line)["esn"]
    with np.load(line_arrays(line)) as arrays:
        q, tau = (arrays[name][k].astype(np.float64) for name in ("q", "tau"))
    dq = np.gradient(q, report.DT, axis=0)
    tau = np.vstack([tau, np.full((1, tau.shape[1]), np.nan)])
    named = [name for name, weight in weights(line, k) if weight == 1.0]
    active = contexts(key).index(named[0]) if named else NONE_NAMED
    return player_log(key, {"q": q, "dq": dq, "tau": tau}, active)


# ---------------------------------------------------------------------------- the files


def report_figure(name: str, *args: str, out: Path) -> None:
    """One of report 029's figures, drawn by its function ``name`` and saved at ``DPI``."""
    getattr(report, name)(*args).savefig(out, dpi=DPI)


def player_export(log: Path, speed: float, *, out: Path) -> None:
    """Render a log into an MP4 with skelarm's player and its side panel, without a window, at ``speed`` times."""
    command = [sys.executable, str(PLAYER), str(log), "--export", str(out), "--fps", f"{FPS:g}", "--panel"]
    subprocess.run(
        [*command, "--speed", f"{speed:g}"],
        check=True,
        capture_output=True,
        env=os.environ | {"QT_QPA_PLATFORM": "offscreen"},
    )


def clip(build: functools.partial[StateLog], speed: int, lines: tuple[Line, ...], *, out: Path) -> None:
    """The log that ``build`` makes, saved to a temporary folder, in skelarm's player at ``speed`` times, with the
    speed big and ``lines`` below it written in the side panel."""
    bold = findfont(FontProperties(family="DejaVu Sans", weight="bold"))
    big, small = ImageFont.truetype(bold, SPEED_SIZE), ImageFont.truetype(bold, LINE_SIZE)
    with tempfile.TemporaryDirectory() as tmp:
        shown, raw = Path(tmp) / "shown.sklog.npz", Path(tmp) / "raw.mp4"
        build().save(shown)
        player_export(shown, speed, out=raw)
        reader: Any = imageio.get_reader(raw)
        writer: Any = imageio.get_writer(out, fps=FPS, codec="libx264", quality=QUALITY, macro_block_size=16)
        with writer:
            for frame in reader:
                image = Image.fromarray(frame)
                draw = ImageDraw.Draw(image)
                draw.text((TEXT_X, SPEED_Y), f"\N{MULTIPLICATION SIGN}{speed}", fill=TEXT_COLOR, font=big)
                for row, line in enumerate(lines):
                    x = float(TEXT_X)
                    for text, color in line:
                        draw.text((x, LINES_Y + row * LINE_STEP), text, fill=color, font=small)
                        x += draw.textlength(text, font=small)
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
    logs = list(dict.fromkeys(log for part in parts for log in part.logs))
    return Medium(path, shows, logs, functools.partial(join, [OUT / part.path for part in parts]))


# ---------------------------------------------------------------------------- the media


def fixed_points_media() -> list[Medium]:
    files = [
        stored("fixed_points") / f"{name}_{pair}.{suffix}"
        for pair in report.pairs()
        for name, suffix in (("fixed_points", "csv"), ("spectra", "npz"))
    ]
    return [
        Medium(
            f"{FOLDERS[0]}/spectra.png",
            "the 12 largest eigenvalue moduli at each fixed point of each pair of an ESN and a context, with the arm"
            " and the ESN on its own: the report's Section 3.1 figure",
            files,
            functools.partial(report_figure, "plot_spectra"),
        )
    ]


def cycle_media() -> list[Medium]:
    arrays = [stored("exponents") / f"exponents_{pair}.npz" for pair in report.exponent_pairs()]
    return [
        Medium(
            f"{FOLDERS[1]}/exponents.png",
            "the ten largest Lyapunov exponents of E and of S with the context ellipse, with the arm and on its own,"
            " and the hand's paths over the counted periods: the report's Section 3.2 figure",
            [stored("exponents") / "exponents.csv", *arrays],
            functools.partial(report_figure, "plot_exponents"),
        ),
        Medium(
            f"{FOLDERS[1]}/cycle.png",
            "the joint angles over time of those runs from the take's start on the curve, with the arm and on its own:"
            " the report's Section 3.2 figure",
            arrays,
            functools.partial(report_figure, "plot_cycle_series"),
        ),
    ]


def starts_media() -> list[Medium]:
    """The report's figures of step 3, and the runs of each pair from the starts every ``GRID_EVERY`` and from the
    starts its figure draws, alone and one after another; a start of both sets is made once."""
    folder = FOLDERS[2]
    pairs = list(report.pairs())
    tables = [stored("starts") / f"starts_{pair}.csv" for pair in pairs]
    fixed = [stored("fixed_points") / f"fixed_points_{pair}.csv" for pair in pairs]
    runs = [report.runs_path(pair) for pair in pairs]
    items = [
        Medium(
            f"{folder}/outcomes.png",
            "the outcome of the run from rest at each start of the grid, for each pair of an ESN and a context, with"
            " the fixed points and the takes' starts: the report's Section 3.3 figure",
            [*tables, *fixed],
            functools.partial(report_figure, "plot_outcomes"),
        ),
        Medium(
            f"{folder}/settling.png",
            "when the hand is at the target or on the curve for good, from each start of the grid, for each pair: the"
            " report's Section 3.3 figure",
            [*tables, *runs, *fixed],
            functools.partial(report_figure, "plot_settling"),
        ),
    ]
    items += [
        Medium(
            f"{folder}/starts_{pair}.png",
            f"the joint angles and torques over time of three runs of {pair_text(pair)} from rest: the report's"
            " Section 3.3 figure",
            [table, run],
            functools.partial(report_figure, "plot_start_series", pair),
        )
        for pair, table, run in zip(pairs, tables, runs, strict=True)
    ]
    for pair in pairs:
        for speed in SPEEDS:
            grid = [start_part(pair, index, speed) for index in grid_starts(pair)]
            shows = f"{pair_text(pair)}'s {len(grid)} runs from rest at the starts every {GRID_EVERY:g}°, one after"
            shows += f" another, joint 1 the faster, at {speed} times"
            items += [*grid, joined(f"{folder}/{pair.lower()}_grid_x{speed}.mp4", shows, grid)]
            drawn = [start_part(pair, index, speed) for index, _ in figure_starts(pair)]
            shows = f"{pair_text(pair)}'s {len(drawn)} runs from rest at the starts that starts_{pair}.png draws, one"
            shows += f" after another in its order, at {speed} times"
            items += [*drawn, joined(f"{folder}/{pair.lower()}_figure_starts_x{speed}.mp4", shows, drawn)]
    return list({item.path: item for item in items}.values())


def start_part(pair: str, index: int, speed: int) -> Medium:
    """The video of step 3's run of a pair from a start, whole."""
    key, context = report.pairs()[pair]
    q1, q2 = start_angles(pair, index)
    if context is None:
        named: Line = (("task: ", TEXT_COLOR), (task_word(key, ""), task_color(key, "")))
    else:
        named = (("context: ", TEXT_COLOR), (context, task_color(key, context)))
    lines = (plain(f"ESN {key}"), plain(f"from {angles(q1, q2)}"), named)
    outcome = outcome_text(report.starts_rows(pair)[index]["outcome"])
    return Medium(
        f"{FOLDERS[2]}/parts/x{speed}/{pair.lower()}_start_{q1:+d}_{q2:+d}.mp4",
        f"{pair_text(pair)} from rest at {angles(q1, q2)}, start {index} of the grid, whole, at {speed} times its"
        f" speed; it {outcome}",
        [report.runs_path(pair)],
        functools.partial(clip, functools.partial(start_log, pair, index), speed, lines),
    )


def context_media() -> list[Medium]:
    """The report's figures of step 5, and each line's runs, alone and one after another."""
    folder = FOLDERS[3]
    items = [
        Medium(
            f"{folder}/continuation.png",
            "against s, the continued fixed point's largest eigenvalue modulus with the arm, and the hand at the end of"
            " each step's run, along each line of contexts: the report's Section 3.5 figure",
            [stored("continuation") / f"continuation_{line}.csv" for line in report.lines()],
            functools.partial(report_figure, "plot_continuation"),
        )
    ]
    for line in report.lines():
        key = report.line_table(line)["esn"]
        items.append(
            Medium(
                f"{folder}/line_{line}.png",
                f"the joint angles and torques over time of ESN {key}'s runs at three steps of the line"
                f" {line_text(line)}: the report's Section 3.5 figure",
                [line_arrays(line), stored("continuation") / f"continuation_{line}.csv"],
                functools.partial(report_figure, "plot_line_series", line),
            )
        )
        for speed in SPEEDS:
            parts = [step_part(line, k, speed) for k in range(len(report.line_rows(line)))]
            shows = f"ESN {key}'s {len(parts)} runs along the line {line_text(line)}, s from 0 to 1, one after another,"
            shows += f" each from where the one before ends, at {speed} times"
            items += [*parts, joined(f"{folder}/{line.lower()}_x{speed}.mp4", shows, parts)]
    return items


def step_part(line: str, k: int, speed: int) -> Medium:
    """The video of step 5's run at step ``k`` of a line, whole."""
    key = report.line_table(line)["esn"]
    row = report.line_rows(line)[k]
    lines = (
        plain(f"ESN {key}"),
        plain(line_text(line)),
        plain(f"step {k}, s = {row['s']:.2f}"),
        plain("context:"),
        *(((f"{name} {weight:.2f}", task_color(key, name)),) for name, weight in weights(line, k)),
    )
    context = ", ".join(f"{name} {weight:.2f}" for name, weight in weights(line, k))
    start = "the first context's attractor" if k == 0 else f"where step {k - 1}'s run ends"
    return Medium(
        f"{FOLDERS[3]}/parts/x{speed}/{line.lower()}_step_{k:02d}.mp4",
        f"ESN {key}'s run at step {k} of the line {line_text(line)}, s = {row['s']:.2f}, the context {context}, from"
        f" {start}, whole, at {speed} times its speed; it {outcome_text(row['outcome'])}",
        [line_arrays(line)],
        functools.partial(clip, functools.partial(step_log, line, k), speed, lines),
    )


# ---------------------------------------------------------------------------- the README


README = """\
# Closed-loop attractors, for slides

Videos and figures of report 029 of the arm-esn-ctrl repository
(`reports/029-closed-loop-attractors/README.md`): the four ESNs of the multi-task study,
each read with the arm in the loop as one dynamical system. The folders follow the
report's Sections 3.1, 3.2, 3.3, and 3.5; Section 3.4 has no figures. They are not kept
in Git; `presentations/closed-loop-attractors/make_media.py` there makes them.

## What they show

- **The arm:** a two-link arm on a horizontal plane, its links {lengths} m long and of
  {masses} kg, with no joint limits, simulated every {sim_ms:g} ms.
- **The tasks:**
  - the reach: the hand to the target at {target} m, within {tol_mm:g} mm, and to stay there;
  - three targets, each within {tol_mm:g} mm: {targets};
  - the ellipse: the hand around the ellipse centered at {center} m, with semi-axes of
    {a:g} m and {b:g} m, counterclockwise, without end. Its taught period is {period:.2f} s.
- **The four ESNs,** each its report's ESN #1, as trained there:
{esns}

  All four have {neurons} tanh neurons, sparsity {sparsity:g}, a bias per neuron drawn
  uniformly from [−1, 1], a {warmup:g} s warm-up on the held start posture, and a
  {period_ms:g} ms period, and are trained by teacher forcing without noise. Their input
  is the arm's two joint angles every {period_ms:g} ms and, for T and S, the context, one
  value per task: 1 for the task to do and 0 for the others, fed in divided by the input
  scaling, so that its weights have the scale 1.
- **The pairs** of an ESN and a context, each context held for a whole run: {pairs};
  in file names {pair_files}.
- **The tracker:** joint PD at ω = {omega:g} rad/s and a damping ratio of {damping:g}, given the
  reference's velocity, its torque computed every {control_ms:g} ms and held between.
- **Step 3, from rest anywhere (Section 3.3):** each pair from rest at every posture of a
  grid every {step:g}°, joint 1 from {j1} and joint 2 from {j2}, {n_grid:,}
  starts, the arm held there through the warm-up and then for {duration:g} s. The videos show,
  for each pair, two sets of its runs: from the {n_sub} starts every {every:g}°, joint 1 at
  {sub1} and joint 2 at {sub2}; and from the starts the report's
  figure `starts_<pair>.png` draws over time, in the table below.
- **Step 5, the context as a parameter (Section 3.5):** the context moved along a
  straight line from one taught context to another in {steps} equal steps, s = 0, 1/{steps}, …,
  1: its weights are the first context's times 1 − s and the second's times s. Each
  step's context is held for a {line_duration:g} s run from where the step before's run ended;
  step 0's run starts from the first context's attractor, its fixed point nearest the
  target with the arm at rest there if it attracts, and otherwise the end of step 2's run
  on the cycle. The lines: {lines}.

The starts that each pair's `starts_<pair>.png` draws, in its order, and what it says of
them:

| Pair | Start (joint 1, joint 2) |
| --- | --- |
{figure_rows}

## The task and the context in the videos

Each video draws its ESN's task as skelarm's player draws it, from the `[task]` tables of
the ESN's takes' configurations:

- R: the target, a filled dot in a ring of {tol_mm:g} mm, throughout.
- T: the three targets, in {t_colors}. The one the context names is
  emphasised, a filled dot in a ring of {tol_mm:g} mm, and the other two are dashed rings.
  Between two taught contexts, in Section 3.5, no target is named and all three are
  dashed.
- E: the ellipse, a thin gray curve.
- S: the ellipse and the reach's target. The target is emphasised under `reach`, and a
  dashed ring under `ellipse` and between the two.

For T and S, the log given to the player has a channel `active_target`: the index of the
task the context names among the ESN's contexts ({indices}), or
{none} where the context names none. The player emphasises the target of that index and
none at an index no target has: S's `ellipse`, as in report 028's videos, and {none}.

The side panel's "Active target" reads that channel counted from 1: for T, 1, 2, and 3
under `A`, `B`, and `C`; for S, 1 under `reach` and 2 under `ellipse`, where there is no
second target and 2 says only that the target is not the task; and {none_shown} between two
taught contexts, where no task is named. R and E have no context, and their panel has no
such readout.

Each video is played at a speed, written big in the side panel (`×5`). Below it:

- in Section 3.3, the ESN, the start posture, and the context: `context: A` with the
  name in its target's color, `context: reach` in the target's purple, `context: ellipse`
  in a dark gray; for R and E, which have no context, the task they were trained on:
  `task: reach`, `task: ellipse`;
- in Section 3.5, the ESN, the line (`A → B`), the step and its s, and the context's two
  weights on the line, each in its task's color (`A 0.65` and `B 0.35`). T's third weight is
  0 along each line and is not written.

The context is held through each run, so these lines are the same in every frame of a
run; in the videos one after another they change from one run to the next.

## Drawn from the stored samples

Steps 3 and 5 kept no simulator logs. Step 3's runs keep the arm's joint angles, the
reference, and the joint torques every {period_ms:g} ms from t = 0, after the warm-up, to {duration:g} s;
step 5's runs keep the joint angles at the same instants and the torque held over each
period. The videos are drawn from these samples:

- **They start at t = 0, after the {warmup:g} s warm-up,** and end at {duration:g} s: the time readout
  runs from `t = 0.00 s` to `t = {duration:.2f} s`. The warm-up, through which the arm is held
  at its start, is not shown.
- **The log given to the player,** written to a temporary folder, has the channels `q`,
  the stored joint angles; `dq`, the joint velocities, which were not stored; `tau`, the
  stored torques; and, in step 3, `q_ref`, the stored reference. `dq` is the central
  difference of the joint angles, (q(t + {period_ms:g} ms) − q(t − {period_ms:g} ms)) / {double_ms:g} ms, one-sided at
  a run's last sample and at step 5's first; at step 3's first it is 0, as the arm rests
  there, held through the warm-up. Step 5's torque at its last sample, after which none
  was held, is NaN.
- **What the panel shows:** the time, the joint angles, and the tip's place, from `q`;
  the tip speed, from `dq`, which is thus an estimate; and the active target. The player
  draws the arm from `q` and neither draws nor writes `tau` or `q_ref`.
- **A frame** shows the sample at or before its time: {frames}.

## The folders

| Folder | What it holds |
| --- | --- |
| `3.1_fixed_points` | The fixed points (Section 3.1): `spectra.png`. |
| `3.2_cycle` | The cycle (Section 3.2): `exponents.png` and `cycle.png`. |
| `3.3_from_rest_anywhere` | From rest anywhere (Section 3.3): the report's {n_starts_figures} figures, each pair's runs one after another, and in `parts/x5` and `parts/x10` each run alone. |
| `3.5_context` | The context as a parameter (Section 3.5): the report's {n_line_figures} figures, each line's runs one after another, and in `parts/x5` and `parts/x10` each step's run alone. |

## The figures

| File | What it shows |
| --- | --- |
| `3.1_fixed_points/spectra.png` | for each pair, the 12 largest eigenvalue moduli at each fixed point, with the arm (dots, solid) and the ESN on its own (open, dashed); above 1 a mode grows |
| `3.2_cycle/exponents.png` | for E and for S under `ellipse`, the ten largest Lyapunov exponents with the arm and on its own, over {periods} taught periods after {settle:g} s; below, the hand's paths over those periods on the ellipse |
| `3.2_cycle/cycle.png` | the joint angles over time of those runs, from the take's start on the curve, with the arm and on its own |
| `3.3_…/outcomes.png` | the outcome of the run from rest at each start of the grid, for each pair, the rests shaded by the winding of joint 1, with the fixed points and the takes' starts |
| `3.3_…/settling.png` | when the hand is at the target or on the curve for good, from each start of the grid |
| `3.3_…/starts_R.png`, `starts_T_A.png`, … | the joint angles and torques over time of the pair's runs from the starts in the table above |
| `3.5_context/continuation.png` | against s, along each line, the continued fixed point's largest eigenvalue modulus with the arm, and the hand at the end of each step's run: its distance from each target and, for S, the curve RMS |
| `3.5_context/line_S_reach_to_ellipse.png`, … | the joint angles and torques over time of the runs at s = {line_steps} of a line |

They are the report's, drawn by its `make_figures.py`, at {dpi} dpi where the report's
are at 90.

## The videos

| File | What it shows |
| --- | --- |
| `3.3_…/parts/x5/r_start_-270_-180.mp4`, `t_a_start_-90_+0.mp4`, … | the run of a pair from rest at a start, named by joint 1 and joint 2 in whole degrees with their signs; whole, from 0 s to {duration:g} s |
| `3.3_…/r_grid_x5.mp4`, `r_grid_x10.mp4`, … | the pair's {n_sub} runs from the starts every {every:g}°, one after another, joint 1 the faster: {first_starts}, … |
| `3.3_…/r_figure_starts_x5.mp4`, … | the pair's runs from the starts its figure draws, one after another in the figure's order (the table above) |
| `3.5_context/parts/x5/t_a_to_b_step_00.mp4`, …, `t_a_to_b_step_{last_step:02d}.mp4` | the run at a step of a line, s = step / {steps}, whole |
| `3.5_context/t_a_to_b_x5.mp4`, `t_a_to_b_x10.mp4`, … | the {n_steps} runs of a line one after another, s from 0 to 1, each from where the one before ends; the lines {line_files} |

The suffix `x5` or `x10` is the speed: five or ten times as fast as the run.

## Notes

- **A start in both sets** is made once and shown in both of the pair's videos one after
  another: {shared}.
- **The first moment.** At t = 0 the reference jumps from the held start to the ESN's
  first output, and from a far start the arm swings hard within the first second; the
  report's `starts_<pair>.png` shows the torques. At ×{speed} the first frame after t = 0 is
  at {first_frame:.3g} s.
- **No replay.** Report 029 compares the system with the arm against the ESN on its own,
  which moves no arm; it has no replay arm to show.
- **Step 5's runs** come from the ESN and the arm as one map every {period_ms:g} ms, the arm
  simulated every {sim_ms:g} ms within it, as in step 3.
- **The videos** are H.264 (High profile, yuv420p) at {fps:g} fps, 1104 x 800 px. Each
  part is the player's export with the text drawn on it, encoded again by libx264 at a
  CRF of {crf}. The videos one after another join their parts with ffmpeg's concat
  demuxer, copying the streams without encoding them again.
- [`media.csv`](media.csv) lists every file with the stored runs it shows, relative to the
  storage root: for a video, its step's arrays (`runs_<pair>.npz`,
  `continuation_<line>.npz`), the run's start or step given in the text; for a figure,
  the files its function reads, of which the report keeps copies in its `results/` (all
  but step 3's arrays).

## Reproducing them

From the repository, at commit `{commit}`{dirty}:

    uv run python presentations/closed-loop-attractors/make_media.py --workers 30

It reads the runs under the storage root and overwrites the files here, this README
included; `--only` renders the named folders alone. This README was written on {day}.
"""  # noqa: E501, RUF001


def commit_state() -> tuple[str, str]:
    """The repository's commit, and `` (with uncommitted changes)`` if it has any, else nothing."""
    git = [["git", "rev-parse", "--short", "HEAD"], ["git", "status", "--porcelain"]]
    commit, changes = (subprocess.run(c, cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout for c in git)
    return commit.strip(), " (with uncommitted changes)" if changes.strip() else ""


def check_esns() -> dict[str, Any]:
    """The ``[esn]`` table the four ESNs share in what the README gives as fixed, checked; and that S's two tasks are
    R's and E's."""
    esns = [saved(key)["esn"] for key in _MODELS]
    fixed = ["n_neurons", "sparsity", "bias", "bias_scaling", "warmup", "dt", "teacher_noise_deg", "context_scaling"]
    first = esns[0]
    if any(esn[key] != first[key] for esn in esns for key in fixed):
        msg = f"the ESNs differ in what the README gives as fixed: {fixed}"
        raise ValueError(msg)
    with_contexts = [saved(key)["esn"] for key in _MODELS if contexts(key)]
    if not (
        first["bias"]
        and first["bias_scaling"] == 1.0
        and first["teacher_noise_deg"] == 0.0
        and first["context_scaling"] == 1.0
        and not any(esn["context_times_input_scaling"] for esn in with_contexts)
    ):
        msg = "the README's bias, training, or context does not match the ESNs'"
        raise ValueError(msg)
    if _TASKS["S"] != {"reach": _TASKS["R"][""], "ellipse": _TASKS["E"][""]}:
        msg = "S's tasks are not R's reach and E's ellipse"
        raise ValueError(msg)
    return first


def training_text(key: str) -> str:
    """What an ESN was trained on: its takes, by context."""
    counts = {name: len(setup.demos) for name, setup in report.setups(key).items()}
    if None in counts:
        return "trained on its one take" if counts[None] == 1 else f"trained on its {counts[None]} takes"
    return "trained on its takes, " + and_list([f"{n} with the context `{name}`" for name, n in counts.items()])


def write_readme() -> None:
    """The output folder's README.md, its numbers read from the runs' configurations and tables."""
    first = check_esns()
    esns = "\n".join(
        f"  - **{table['label']}:** leak rate {esn['leak_rate']:g}, spectral radius {esn['spectral_radius']:g},"
        f" input scaling {esn['input_scaling']:g}, ridge {esn['ridge']:g}, seed {esn['seed']};"
        f" {training_text(table['key'])}."
        for table in report.esn_tables()
        for esn in [saved(table["key"])["esn"]]
    )
    reach, ellipse = _TASKS["R"][""], _TASKS["E"][""]
    targets = [f"`{name}` at {point(_TASKS['T'][name]['target']['pos'])} m" for name in contexts("T")]
    pairs = list(report.pairs())
    grid = _STARTS["grid"]
    any_pair = pairs[0]
    sub = [start_angles(any_pair, index) for index in grid_starts(any_pair)]
    figure_rows = "\n".join(
        f"| {report.title(pair)} | "
        + "; ".join(f"{angles(*start_angles(pair, index))}, {label}" for index, label in figure_starts(pair))
        + " |"
        for pair in pairs
    )
    shared: dict[tuple[int, int], list[str]] = {}
    for pair in pairs:
        for index, _ in figure_starts(pair):
            if index in grid_starts(pair):
                shared.setdefault(start_angles(pair, index), []).append(report.title(pair))
    shared_text = "; ".join(
        f"{angles(*start)}, " + ("for every pair" if len(titles) == len(pairs) else f"for {and_list(titles)}")
        for start, titles in shared.items()
    )
    lines = report.lines()
    tracker = _STARTS["tracker"]
    steps = _CONTINUATION["continuation"]["steps"]
    measure = report.config(report.run_dir("exponents"))["measure"]
    links = report.SKELETON.links[1:]
    indices = "; ".join(
        f"for {key}, " + and_list([f"`{name}` {index}" for index, name in enumerate(contexts(key))])
        for key in ("T", "S")
    )
    commit, dirty = commit_state()
    (OUT / "README.md").write_text(
        README.format(
            lengths=" and ".join(f"{link.prop.length:g}" for link in links),
            masses=" and ".join(f"{link.prop.m:g}" for link in links),
            sim_ms=1e3 * _ARM["simulator"]["dt"],
            target=point(reach["target"]["pos"]),
            tol_mm=1e3 * reach["target"]["tolerance"],
            targets=and_list(targets),
            center=point(ellipse["center"]),
            a=ellipse["a"],
            b=ellipse["b"],
            period=report.cycle("E").period,
            esns=esns,
            neurons=first["n_neurons"],
            sparsity=first["sparsity"],
            warmup=first["warmup"],
            period_ms=1e3 * first["dt"],
            double_ms=2e3 * first["dt"],
            pairs=and_list(
                [key if context is None else f"{key} under `{context}`" for key, context in report.pairs().values()]
            ),
            pair_files=and_list([f"`{pair.lower()}`" for pair in pairs]),
            omega=tracker["omegas"][0],
            damping=tracker["dampings"][0],
            control_ms=1e3 * tracker["control_period"],
            step=grid["step_deg"],
            j1=" to ".join(f"{value:g}°" for value in grid["joint1_deg"]).replace("-", "\N{MINUS SIGN}"),
            j2=" to ".join(f"{value:g}°" for value in grid["joint2_deg"]).replace("-", "\N{MINUS SIGN}"),
            n_grid=len(report.starts_rows(any_pair)),
            duration=_STARTS["evaluation"]["duration"],
            n_sub=len(sub),
            every=GRID_EVERY,
            sub1=and_list([f"{q1}°" for q1 in dict.fromkeys(q1 for q1, _ in sub)]).replace("-", "\N{MINUS SIGN}"),
            sub2=and_list([f"{q2}°" for q2 in dict.fromkeys(q2 for _, q2 in sub)]).replace("-", "\N{MINUS SIGN}"),
            figure_rows=figure_rows,
            steps=steps,
            n_steps=steps + 1,
            last_step=steps,
            line_duration=_CONTINUATION["continuation"]["duration"],
            lines=and_list([f"{t['esn']} from `{t['from']}` to `{t['to']}`" for t in map(report.line_table, lines)]),
            indices=indices,
            t_colors=and_list([_TASKS["T"][name]["target"]["color"] for name in contexts("T")]),
            none=f"{NONE_NAMED}".replace("-", "\N{MINUS SIGN}"),
            none_shown=NONE_NAMED + 1,
            n_starts_figures=2 + len(pairs),
            n_line_figures=1 + len(lines),
            periods=measure["periods"],
            settle=measure["settle"],
            line_steps=and_list([f"{s:g}" for s in report.LINE_STEPS]),
            line_files=and_list([f"`{line.lower()}`" for line in lines]),
            frames=", ".join(
                f"at \N{MULTIPLICATION SIGN}{speed} every {speed / FPS:.3g} s of the run" for speed in SPEEDS
            ),
            speed=SPEEDS[0],
            first_frame=SPEEDS[0] / FPS,
            dpi=DPI,
            first_starts=", ".join(angles(*start) for start in sub[:3]),
            shared=shared_text,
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
    """Make the files of ``items`` in ``workers`` processes: the videos first, the longest, at five times, before the
    others, and the videos one after another last, once their parts are made."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # for the processes started from here on
    for item in items:
        (OUT / item.path).parent.mkdir(parents=True, exist_ok=True)
    first = sorted(
        (item for item in items if item.make.func is not join),
        key=lambda item: (not item.path.endswith(".mp4"), "/x5/" not in item.path),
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
    items = fixed_points_media() + cycle_media() + starts_media() + context_media()
    chosen = [item for item in items if args.only is None or item.path.split("/")[0] in args.only]
    print(f"{len(chosen)} of {len(items)} files to make into {OUT}", flush=True)
    render(chosen, args.workers)
    write_media_csv(items)
    write_readme()
    print(f"wrote media.csv and README.md to {OUT}")


if __name__ == "__main__":
    main()
