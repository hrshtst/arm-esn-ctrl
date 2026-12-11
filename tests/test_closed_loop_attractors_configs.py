# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""The closed-loop attractors' configurations read the multi-task study's four ESNs as their reports ran them."""

import sys
import tomllib

import numpy as np

from arm_esn_ctrl.autonomous import start_postures
from arm_esn_ctrl.storage import REPO_ROOT

# The runners import each other as modules of their own directory, as they run.
sys.path.insert(0, str(REPO_ROOT / "experiments"))
from attractor_starts import grid_starts

EXPERIMENT = REPO_ROOT / "experiments/manual_demonstration_v2_closed_loop_attractors"
# The robot runs of each ESN's report: 023's (R), 025's (T), 027's (E), and 028's (S).
REPORTS = {
    "R": REPO_ROOT / "experiments/manual_demonstration_v2_many_starts/robot_esn1.toml",
    "T": REPO_ROOT / "experiments/manual_demonstration_v2_targets/robot_esn1.toml",
    "E": REPO_ROOT / "experiments/manual_demonstration_v2_periodic/robot_esn1.toml",
    "S": REPO_ROOT / "experiments/manual_demonstration_v2_reach_and_ellipse/robot_esn1.toml",
}
ROBOT_LOOP = REPO_ROOT / "experiments/manual_demonstration_v2_consistent_robot_loop"  # report 020's


def load(path):
    with path.open("rb") as f:
        return tomllib.load(f)


def models(config):
    return {table["key"]: table["model"] for table in config["esn"]}


def test_the_four_esns_are_each_reports_esn_1_as_its_robot_runs_had_it():
    config = load(EXPERIMENT / "starts.toml")

    assert models(config) == {key: load(path)["esn"]["model"] for key, path in REPORTS.items()}
    for path in REPORTS.values():
        assert config["tracker"] == load(path)["tracker"]
    readme = (EXPERIMENT / "README.md").read_text()
    for model in models(config).values():
        assert model.removesuffix("/esn.toml") in readme


def test_from_rest_anywhere_the_grid_covers_both_windings_every_10_deg_for_60_s():
    config = load(EXPERIMENT / "starts.toml")
    starts = grid_starts(config["grid"])

    assert starts.shape == (45 * 36, 2)
    np.testing.assert_array_equal(starts[0], [-270.0, -180.0])
    np.testing.assert_array_equal(starts[44], [170.0, -180.0])  # joint 1 the fastest
    np.testing.assert_array_equal(starts[-1], [170.0, 170.0])
    assert config["evaluation"]["duration"] == 60.0


def test_the_outcomes_are_read_as_in_reports_023_to_028_at_report_020s_rest_speed():
    analysis = load(EXPERIMENT / "starts.toml")["analysis"]
    periodic = load(REPORTS["E"])["evaluation"]

    assert analysis["rest_radius"] == 0.02
    assert analysis["rest_speed_dps"] == load(ROBOT_LOOP / "robot_starts.toml")["analysis"]["rest_speed_dps"]
    for key in ("curve_tolerance", "cycle_periods", "cycle_turns"):
        assert analysis[key] == periodic[key]
        assert analysis[key] == load(REPORTS["S"])["evaluation"]["tasks"]["ellipse"][key]


def test_the_cycle_is_es_and_ss_under_the_context_ellipse_with_step_3s_tracker_and_outcomes():
    config, starts = load(EXPERIMENT / "exponents.toml"), load(EXPERIMENT / "starts.toml")

    assert models(config) == {key: models(starts)[key] for key in ("E", "S")}
    assert [table.get("context") for table in config["esn"]] == [None, "ellipse"]
    assert config["tracker"] == starts["tracker"]
    assert config["analysis"].items() >= starts["analysis"].items()
    assert config["analysis"]["n_exponents"] == 10
    assert (config["measure"]["settle"], config["measure"]["periods"]) == (10.0, 20)


def test_the_cycles_run_starts_from_report_027s_first_start_on_the_curve_the_takes_own():
    # Report 027's runs, and report 028's of the ellipse, start first from the take's own start.
    evaluation = load(REPORTS["E"])["evaluation"]
    assert evaluation["start_offsets_deg"] == [[0.0, 0.0]]
    assert load(REPORTS["S"])["evaluation"]["tasks"]["ellipse"]["start_offsets_deg"] == [[0.0, 0.0]]
    take = np.radians([[20.0, 100.0], [21.0, 99.0], [22.0, 98.0]])

    starts = start_postures(evaluation, {"demo_00": take}, (np.full(2, -3600.0), np.full(2, 3600.0)))

    np.testing.assert_array_equal(starts[0].q, take[0])


def test_the_context_moves_in_20_steps_from_reach_to_ellipse_and_back_and_around_the_three_targets():
    config = load(EXPERIMENT / "continuation.toml")

    assert config["continuation"] == {"steps": 20, "duration": 60.0}
    assert [(line["esn"], line["from"], line["to"]) for line in config["line"]] == [
        ("S", "reach", "ellipse"),
        ("S", "ellipse", "reach"),
        ("T", "A", "B"),
        ("T", "B", "C"),
        ("T", "C", "A"),
    ]
    for line in config["line"]:  # from the fixed point of the first context's target, the reach's for the ellipse
        assert line["target"] == ("reach" if line["esn"] == "S" else line["from"])
