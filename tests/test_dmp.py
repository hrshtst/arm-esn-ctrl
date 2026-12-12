# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the dynamic movement primitives, the discrete and the rhythmic, in joint space."""

import numpy as np
import pytest

from arm_esn_ctrl.dmp import discrete_advance, fit_discrete_dmp, fit_rhythmic_dmp, rhythmic_advance
from arm_esn_ctrl.metrics import distances_to_path

DT = 0.01  # the takes' and the reference's period (s)
# The values the baselines' configurations fix.
DISCRETE = {"phase_end": 0.01, "step": 0.001}
RHYTHMIC = {"width_factor": 2.5, "step": 0.001}


def reach_take() -> np.ndarray:
    """A take of two joints: a minimum-jerk reach of 3 s from (0.2, 1.0) to (1.5, 0.6) rad, then 1 s at rest."""
    tau = np.minimum(np.arange(401) * DT / 3.0, 1.0)
    profile = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    return np.array([0.2, 1.0]) + profile[:, np.newaxis] * np.array([1.3, -0.4])


def loop_take(period: float = 2.0, loops: int = 4) -> np.ndarray:
    """A take of two joints going around an ellipse in joint space, ``loops`` times at ``period`` (s)."""
    phase = 2 * np.pi * np.arange(round(loops * period / DT) + 1) * DT / period
    return np.array([0.8, 1.2]) + np.column_stack([0.4 * np.cos(phase), 0.25 * np.sin(phase)])


def run_discrete(dmp, start, steps, arm=None):
    """The DMP's posture every period from ``start``, the arm's joint angles ``arm(y)`` or None (no stopping)."""
    y, v, s = start.copy(), np.zeros_like(start), 1.0
    out = [y]
    for _ in range(steps):
        y, v, s = discrete_advance(dmp, y, v, s, start, None if arm is None else arm(y), DT)
        out.append(y)
    return np.array(out), s


def test_a_discrete_dmp_reproduces_its_take_from_the_takes_start():
    take = reach_take()
    dmp = fit_discrete_dmp(take, DT, n_basis=30, stiffness=150.0, alpha_e=100.0, **DISCRETE)

    run, _ = run_discrete(dmp, take[0], len(take) - 1)

    assert np.degrees(np.sqrt(np.mean((run - take) ** 2))) < 0.5
    np.testing.assert_allclose(run[-1], take[-1], atol=np.radians(0.2))
    assert dmp.tau == (len(take) - 1) * DT
    np.testing.assert_array_equal(dmp.goal, take[-1])


def test_a_discrete_dmp_reaches_its_goal_from_another_start_without_mirroring():
    take = reach_take()
    dmp = fit_discrete_dmp(take, DT, n_basis=30, stiffness=150.0, alpha_e=100.0, **DISCRETE)
    other = np.array([2.5, 0.2])  # past the goal in joint 1, short of it in joint 2

    taught, _ = run_discrete(dmp, take[0], 1200)
    run, _ = run_discrete(dmp, other, 1200)

    np.testing.assert_allclose(run[-1], dmp.goal, atol=np.radians(0.1))
    # The forcing term is not scaled by g - y0: the run is the taught one plus the start's offset, fading
    # alike in both joints and never turned around.
    fading = (run - taught) / (other - take[0])
    np.testing.assert_allclose(fading[:, 0], fading[:, 1], atol=1e-9)
    assert fading[0, 0] == 1.0
    assert fading[:, 0].min() > -1e-3
    assert abs(fading[-1, 0]) < 1e-3


def test_phase_stopping_slows_the_phase_while_the_arm_lags():
    take = reach_take()
    dmp = fit_discrete_dmp(take, DT, n_basis=30, stiffness=150.0, alpha_e=100.0, **DISCRETE)

    _, free = run_discrete(dmp, take[0], 100)
    _, keeping_up = run_discrete(dmp, take[0], 100, arm=lambda y: y)
    _, held = run_discrete(dmp, take[0], 100, arm=lambda y: take[0])  # the arm held at the start

    assert keeping_up == pytest.approx(free, rel=1e-3)  # within a period, the DMP moves on from the arm
    assert held > free + 0.1  # 0.45 against 0.32 after 1 s


def test_a_rhythmic_dmp_reproduces_the_fitted_loop():
    take = loop_take()
    loops = [(200, 400), (400, 600), (600, 800)]
    dmp = fit_rhythmic_dmp(take, DT, loops, period=2.0, n_basis=30, alpha_z=25.0, alpha_e=100.0, **RHYTHMIC)
    y, z, phi = dmp.loop[0].copy(), np.zeros(2), 0.0

    for _ in range(800):  # four periods, past the start from z = 0
        y, z, phi = rhythmic_advance(dmp, y, z, phi, None, DT)
    run = []
    for _ in range(200):
        y, z, phi = rhythmic_advance(dmp, y, z, phi, None, DT)
        run.append(y)

    np.testing.assert_allclose(dmp.goal, [0.8, 1.2], atol=1e-3)
    np.testing.assert_allclose(dmp.loop, take[200:400], atol=1e-9)
    np.testing.assert_allclose(np.array(run), np.roll(take[200:400], -1, axis=0), atol=np.radians(0.5))


def test_a_rhythmic_dmp_converges_to_its_loop_from_off_the_loop():
    take = loop_take()
    dmp = fit_rhythmic_dmp(
        take, DT, [(200, 400), (400, 600)], period=2.0, n_basis=30, alpha_z=25.0, alpha_e=100.0, **RHYTHMIC
    )
    start = np.array([-1.0, 2.5])
    y, z, phi = start, np.zeros(2), dmp.phase_nearest(start)

    run = []
    for _ in range(1200):
        y, z, phi = rhythmic_advance(dmp, y, z, phi, None, DT)
        run.append(y)

    assert distances_to_path(np.array(run[-200:]), np.vstack([dmp.loop, dmp.loop[:1]])).max() < np.radians(0.5)


def test_a_rhythmic_dmp_starts_at_the_phase_of_its_loops_sample_nearest_the_posture():
    take = loop_take()
    dmp = fit_rhythmic_dmp(take, DT, [(200, 400)], period=2.0, n_basis=10, alpha_z=25.0, alpha_e=100.0, **RHYTHMIC)

    assert dmp.phase_nearest(take[250] + 1e-4) == 2 * np.pi * 50 / 200
