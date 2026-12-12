# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for SEDS, a velocity field whose one attractor is the target, globally asymptotically stable."""

from typing import Any

import numpy as np
import pytest

from arm_esn_ctrl.seds import fit_seds

DT = 0.01
# The fit's values the baselines' configurations fix.
FIT: dict[str, Any] = {
    "epsilon": 1e-6,
    "seed": 0,
    "kmeans_steps": 300,
    "em_regularization": 1e-6,
    "em_tolerance": 1e-8,
    "em_steps": 500,
    "lbfgs_steps": 10000,
}
TARGET = np.array([1.0, 0.5])


def linear_takes(matrix: np.ndarray, starts: list[list[float]], steps: int = 1000) -> list[np.ndarray]:
    """Takes of the linear system q̇ = matrix (q - TARGET) from ``starts``, sampled every DT exactly."""
    values, vectors = np.linalg.eig(matrix * DT)
    step = np.real(vectors @ np.diag(np.exp(values)) @ np.linalg.inv(vectors))
    takes = []
    for start in starts:
        q = [np.asarray(start, dtype=np.float64)]
        for _ in range(steps):
            q.append(TARGET + step @ (q[-1] - TARGET))
        takes.append(np.array(q))
    return takes


@pytest.fixture(scope="module")
def curved():
    """A SEDS model of three components fitted to curved takes: each arcs around before it reaches the target."""
    takes = []
    for angle in (0.0, 2.0, 4.0):
        t = np.linspace(0.0, 1.0, 301)[:, np.newaxis]
        start = TARGET + 1.5 * np.array([np.cos(angle), np.sin(angle)])
        bend = 0.6 * np.sin(np.pi * t) * np.array([-np.sin(angle), np.cos(angle)])
        smooth = 3 * t**2 - 2 * t**3
        takes.append(start + smooth * (TARGET - start) + bend)
    return fit_seds(takes, DT, components=3, **FIT), takes


def test_seds_matrices_meet_the_negative_definite_condition(curved):
    model, _ = curved

    for matrix in model.matrices:
        assert np.linalg.eigvalsh(matrix + matrix.T).max() < 0.0


def test_seds_has_no_velocity_at_its_target_the_mean_of_the_takes_last_postures(curved):
    model, takes = curved

    np.testing.assert_allclose(model.target, np.mean([take[-1] for take in takes], axis=0))
    np.testing.assert_allclose(model.velocity(model.target), 0.0, atol=1e-12)


def test_seds_brings_every_start_to_its_target(curved):
    model, _ = curved
    starts = np.array([[x, y] for x in np.linspace(-4.0, 6.0, 6) for y in np.linspace(-4.0, 5.0, 6)])

    q = starts.copy()
    for _ in range(20000):
        q = q + DT * model.velocity(q)

    np.testing.assert_allclose(q, np.broadcast_to(model.target, q.shape), atol=1e-3)


def test_seds_fits_a_stable_linear_system_with_one_component():
    matrix = np.array([[-1.0, 0.5], [-0.5, -2.0]])  # its symmetric part negative definite
    takes = linear_takes(matrix, [[3.0, 0.0], [-1.0, 2.0], [0.0, -2.5], [2.0, 2.0]])

    model = fit_seds(takes, DT, components=1, **FIT)

    np.testing.assert_allclose(model.target, TARGET, atol=1e-3)
    np.testing.assert_allclose(model.matrices[0], matrix, atol=0.02)
