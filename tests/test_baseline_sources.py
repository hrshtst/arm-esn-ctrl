# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the baselines as reference sources: the DMPs and SEDS, and how they follow the context."""

from typing import Any

import numpy as np
import pytest

from arm_esn_ctrl.dmp import discrete_advance, fit_discrete_dmp, fit_rhythmic_dmp, rhythmic_advance
from arm_esn_ctrl.seds import fit_seds
from arm_esn_ctrl.tracking import DmpSource, SedsSource

DT = 0.01
# The fit's values the baselines' configurations fix.
SEDS: dict[str, Any] = {
    "epsilon": 1e-6,
    "seed": 0,
    "kmeans_steps": 300,
    "em_regularization": 1e-6,
    "em_tolerance": 1e-8,
    "em_steps": 500,
    "lbfgs_steps": 10000,
}


def reach(start, goal, seconds=3.0, rest=1.0):
    """A minimum-jerk take from ``start`` to ``goal`` (rad), then at rest."""
    tau = np.minimum(np.arange(round((seconds + rest) / DT) + 1) * DT / seconds, 1.0)
    profile = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    return np.asarray(start) + profile[:, np.newaxis] * (np.asarray(goal) - np.asarray(start))


def loop(period=2.0, loops=3):
    phase = 2 * np.pi * np.arange(round(loops * period / DT) + 1) * DT / period
    return np.array([0.8, 1.2]) + np.column_stack([0.4 * np.cos(phase), 0.25 * np.sin(phase)])


def discrete(*takes, alpha_e: float | None = 100.0):
    """The discrete DMPs of the takes, with phase stopping, or fed the arm's state (``alpha_e=None``)."""
    return {name: fit_discrete_dmp(take, DT, 30, 150.0, alpha_e, 0.01, 0.001) for name, take in takes}


def follow(source, start, steps):
    """The source's postures every period from ``start``, the arm tracking it perfectly."""
    source.reset(start)
    q, out = start.copy(), []
    for k in range(steps):
        q = source.next_posture(k, q)
        out.append(q)
    return np.array(out)


@pytest.fixture(scope="module")
def targets():
    """The discrete DMPs of two targets, each of two takes from different starts."""
    to_a = discrete(("a_0", reach([0.0, 1.0], [1.5, 0.5])), ("a_1", reach([2.5, 1.0], [1.5, 0.5])))
    to_b = discrete(("b_0", reach([0.0, 1.0], [0.3, 2.0])), ("b_1", reach([2.5, 1.0], [0.3, 2.0])))
    return [to_a, to_b]


def test_a_dmp_source_gives_the_start_through_the_warmup_and_runs_the_dmp_of_the_take_starting_nearest(targets):
    source = DmpSource(targets, DT)
    start = np.array([2.3, 1.1])

    source.reset(start)

    np.testing.assert_array_equal(source.next_posture(-1, start), start)
    assert source.take == "a_1"
    run = follow(source, start, 1500)
    np.testing.assert_allclose(run[-1], [1.5, 0.5], atol=np.radians(0.1))


def test_a_change_of_target_starts_the_new_targets_take_nearest_the_arm_from_the_references_posture_and_speed(
    targets,
):
    source = DmpSource(targets, DT, [(0.0, 0), (1.0, 1)])  # to target b after 1 s, on the way
    start = np.array([0.1, 1.0])

    run = follow(source, start, 1500)

    assert source.take == "b_0"  # nearest the arm where it is then, near a_0's and b_0's start
    steps = np.diff(run, axis=0)
    # The reference goes on from its posture and velocity (its first step after the change, run[100] - run[99],
    # as its last before), then turns to b.
    np.testing.assert_allclose(steps[99], steps[98], atol=np.radians(0.06))
    assert np.linalg.norm(steps[98]) > np.radians(0.3)
    np.testing.assert_allclose(run[-1], [0.3, 2.0], atol=np.radians(0.1))


def test_a_schedule_that_names_the_same_target_again_changes_nothing(targets):
    start = np.array([0.1, 1.0])

    alone = follow(DmpSource(targets, DT), start, 300)
    again = follow(DmpSource(targets, DT, [(0.0, 0), (1.0, 0)]), start, 300)

    np.testing.assert_array_equal(again, alone)


def test_a_change_to_the_ellipse_starts_its_rhythmic_dmp_from_the_reference_and_joins_the_loop(targets):
    take = loop()
    rhythmic = fit_rhythmic_dmp(take, DT, [(200, 400), (400, 600)], 2.0, 30, 25.0, 100.0, 2.5, 0.001)
    source = DmpSource([targets[0], rhythmic], DT, [(0.0, 0), (5.0, 1)])
    start = np.array([0.1, 1.0])

    run = follow(source, start, 1500)

    assert source.take == ""
    # From the reference's posture at the change, at rest at a's goal, and the phase of the loop's sample nearest it.
    reference = run[499]
    first = rhythmic_advance(rhythmic, reference, np.zeros(2), rhythmic.phase_nearest(reference), reference, DT)[0]
    np.testing.assert_allclose(run[500], first, atol=1e-4)  # nearly: the discrete DMP still creeps
    last = run[-200:]
    distance = np.linalg.norm(last[:, np.newaxis] - rhythmic.loop, axis=2).min(axis=1)
    assert distance.max() < np.radians(0.5)


def test_a_dmp_fed_the_arms_state_steps_a_period_from_the_arm_and_never_stops_its_phase():
    dmps = discrete(("a_0", reach([0.0, 1.0], [1.5, 0.5])), ("a_1", reach([2.5, 1.0], [1.5, 0.5])), alpha_e=None)
    dmp = dmps["a_0"]
    source = DmpSource([dmps], DT)
    start = np.array([0.1, 1.0])
    rng = np.random.default_rng(0)
    arm = start + np.cumsum(rng.normal(0.0, 0.01, (50, 2)), axis=0)  # an arm that wanders off the reference

    source.reset(start)

    np.testing.assert_array_equal(source.next_posture(-1, start), start)
    s, last = 1.0, start
    for k, q in enumerate(arm):
        # From the arm's posture and its change over the last period, none at the first, the phase never slowed.
        velocity = np.zeros(2) if k == 0 else dmp.tau * (q - last) / DT
        y, _, s = discrete_advance(dmp, q, velocity, s, start, None, DT)
        np.testing.assert_allclose(source.next_posture(k, q), y, atol=1e-12)
        last = q
    free = discrete_advance(dmp, start, np.zeros(2), 1.0, start, None, 50 * DT)[2]
    assert s == pytest.approx(free)  # the phase runs as it would without the arm


def test_a_change_of_target_of_dmps_fed_the_arms_state_starts_from_the_arms_posture_and_speed():
    to_a = discrete(("a_0", reach([0.0, 1.0], [1.5, 0.5])), ("a_1", reach([2.5, 1.0], [1.5, 0.5])), alpha_e=None)
    to_b = discrete(("b_0", reach([0.0, 1.0], [0.3, 2.0])), ("b_1", reach([2.5, 1.0], [0.3, 2.0])), alpha_e=None)
    source = DmpSource([to_a, to_b], DT, [(0.0, 0), (1.0, 1)])
    start = np.array([0.1, 1.0])

    run = follow(source, start, 101)

    assert source.take == "b_0"
    # At the change, b_0 starts with y0 and y the arm's posture, v from its last step, and s = 1.
    q, last = run[99], run[98]
    first = discrete_advance(to_b["b_0"], q, to_b["b_0"].tau * (q - last) / DT, 1.0, q, None, DT)[0]
    np.testing.assert_allclose(run[100], first, atol=1e-12)


def test_a_seds_source_steps_from_the_measured_posture_by_its_model_of_the_scheduled_task():
    to_a = fit_seds([reach([0.0, 1.0], [1.5, 0.5]), reach([2.5, 1.0], [1.5, 0.5])], DT, 1, **SEDS)
    to_b = fit_seds([reach([0.0, 1.0], [0.3, 2.0]), reach([2.5, 1.0], [0.3, 2.0])], DT, 1, **SEDS)
    source = SedsSource([to_a, to_b], DT, [(0.0, 0), (1.0, 1)])
    start, q = np.array([0.1, 1.0]), np.array([0.7, 0.9])

    source.reset(start)

    np.testing.assert_array_equal(source.next_posture(-3, q), start)
    np.testing.assert_allclose(source.next_posture(99, q), q + DT * to_a.velocity(q))
    np.testing.assert_allclose(source.next_posture(100, q), q + DT * to_b.velocity(q))
