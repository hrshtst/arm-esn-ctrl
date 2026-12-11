# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""The closed-loop attractors' runners: the grid, the windings, the outcomes read from the hand, the cycle's start."""

import sys
import tomllib
from typing import Any, cast

import numpy as np
import pytest
from skelarm import Skeleton

from arm_esn_ctrl.autonomous import CURVE_SIDES, Cycle, Setup, Start
from arm_esn_ctrl.demonstrations import endpoint_positions, task_path
from arm_esn_ctrl.storage import REPO_ROOT

# The runners import each other as modules of their own directory, as they run.
sys.path.insert(0, str(REPO_ROOT / "experiments"))
from attractor_exponents import curve_start
from attractor_starts import Trained, grid_starts, pair_name, read_outcome, winding

ELLIPSE = REPO_ROOT / "experiments/demonstrations/ellipse_manual_v2_no_limits.toml"
ANALYSIS = {
    "rest_radius": 0.02,
    "rest_speed_dps": 0.5,
    "curve_tolerance": 0.02,
    "cycle_periods": 5,
    "cycle_turns": [4.0, 6.0],
}
DT = 0.01


def inverse_kinematics(hand):
    """The two-link arm's joint angles (rad) that put the hand at each of ``hand``, joint 2 positive."""
    upper, forearm = 0.5, 0.4
    q2 = np.arccos((np.sum(hand**2, axis=1) - upper**2 - forearm**2) / (2 * upper * forearm))
    q1 = np.arctan2(hand[:, 1], hand[:, 0]) - np.arctan2(forearm * np.sin(q2), upper + forearm * np.cos(q2))
    return np.column_stack([q1, q2])


@pytest.fixture(scope="module")
def trained():
    """An ESN of a reach to (-0.6, 0.4) m and the ellipse, as the runners read its runs; no ESN is needed."""
    with ELLIPSE.open("rb") as f:
        task = tomllib.load(f)["task"]
    curve = task_path(task, CURVE_SIDES)
    assert curve is not None
    cycle = Cycle(np.array(task["center"]), curve, 4.0, (0, 400), 0.02, 5, (4.0, 6.0), 2.0)
    return Trained(
        cast(Any, None),
        ("reach", "ellipse"),
        {"reach": np.array([-0.6, 0.4])},
        cycle,
        None,
        Skeleton.from_toml(ELLIPSE),
        {"dt": 0.002},
        cast(Any, None),
        (np.zeros(2), np.zeros(2)),
    )


def test_the_grid_runs_joint_1_fastest_from_each_ranges_low_end_to_its_high_end():
    starts = grid_starts({"joint1_deg": [-270.0, 170.0], "joint2_deg": [-180.0, 170.0], "step_deg": 110.0})

    np.testing.assert_array_equal(starts[:5, 0], [-270.0, -160.0, -50.0, 60.0, 170.0])
    np.testing.assert_array_equal(starts[::5, 1], [-180.0, -70.0, 40.0, 150.0])  # 150 + 110 is past 170


def test_joint_1_at_114_and_at_minus_246_deg_is_one_posture_a_winding_apart():
    assert winding(114.0) == 0
    assert winding(-246.0) == -1
    assert winding(-180.0) == 0
    assert winding(180.0) == 1
    assert winding(474.0) == 1


def test_a_pair_is_named_by_its_esn_and_its_context():
    assert pair_name("T", "A") == "T_A"
    assert pair_name("R", None) == "R"


def test_a_run_whose_hand_ends_still_at_the_target_rests_there_at_either_winding(trained):
    at_target = inverse_kinematics(np.array([[-0.6, 0.4]]))[0]
    q = np.tile(at_target, (6001, 1))
    q[:100] += 0.5  # it moved before it came to rest

    rest = read_outcome(q, DT, trained, ANALYSIS)
    turned = read_outcome(q - [2 * np.pi, 0.0], DT, trained, ANALYSIS)

    assert rest["outcome"] == turned["outcome"] == "rest reach"
    assert (rest["final_winding"], turned["final_winding"]) == (0, -1)
    assert rest["distance_reach_m"] < 1e-9


def test_a_run_that_still_moves_or_rests_too_far_from_the_target_rests_at_none(trained):
    near = inverse_kinematics(np.array([[-0.6, 0.43]]))[0]  # 30 mm from the target
    q = np.tile(near, (6001, 1))
    assert read_outcome(q, DT, trained, ANALYSIS)["outcome"] == "neither"

    at_target = inverse_kinematics(np.array([[-0.6, 0.4]]))[0]
    drifting = at_target + np.radians(0.6) * (DT * np.arange(6001) - 60.0)[:, np.newaxis] * [1.0, 0.0]
    assert read_outcome(drifting, DT, trained, ANALYSIS)["outcome"] == "neither"  # 0.6 deg/s at its end


def test_a_run_whose_hand_goes_around_the_ellipse_at_its_pace_cycles(trained):
    times = DT * np.arange(6001)
    center, a, b = trained.cycle.center, 0.2, 0.12
    angle = 2 * np.pi * times / 4.0
    hand = center + np.column_stack([a * np.cos(angle), b * np.sin(angle)])
    q = inverse_kinematics(hand)
    np.testing.assert_allclose(endpoint_positions(trained.skeleton, q), hand, atol=1e-9)

    outcome = read_outcome(q, DT, trained, ANALYSIS)

    assert outcome["outcome"] == "cycles"
    assert outcome["turns"] == pytest.approx(5.0, abs=0.01)


def test_the_cycles_run_starts_at_the_first_posture_of_the_periodic_take():
    take = np.radians([[20.0, 100.0], [21.0, 99.0]])
    setup = Setup(
        demos={"demo_00": take},
        demo_hands={},
        starts=[Start("demo_00", take[0], "demonstrated")],
        demonstrator_logs=[],
        q_refs=None,
        hand_refs=None,
        skeleton=cast(Any, None),
        task={},
        target=np.full(2, np.nan),
        radius=float("nan"),
        hold=float("nan"),
        times=np.zeros(1),
    )

    np.testing.assert_array_equal(curve_start(setup), take[0])
