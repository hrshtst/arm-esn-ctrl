# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""Dynamic movement primitives (DMPs) in joint space: a baseline reference generator.

A DMP is a spring-damper pulled to a goal and shaped by a learned forcing term, which
a phase drives and lets fade. Each joint has its own, all driven by one phase.

- **The discrete DMP** reaches a goal, in Hoffmann et al. (2009)'s form:
  τ v̇ = K (g - y) - D v - K (g - y₀) s + K f(s), τ ẏ = v, and the phase
  τ ṡ = -alpha_s s from s = 1. Its forcing term is not scaled by g - y₀, so a start on the
  other side of the goal does not mirror the motion. One DMP is fitted to one take
  (:func:`fit_discrete_dmp`): τ is the take's length, g its last posture, alpha_s such
  that s falls to a given fraction at the take's end (alpha_s = ln 100 for 1%), and
  D = 2√K, critically damped.
- **The rhythmic DMP** goes around a loop without end, in Ijspeert et al. (2013)'s form:
  τ ż = alpha_z (β_z (g - y) - z) + f(φ), τ ẏ = z, τ φ̇ = 1, with β_z = alpha_z / 4. It is
  fitted to the taught loops of a periodic take (:func:`fit_rhythmic_dmp`).

Both slow their phase while the arm lags them (phase stopping, variant (a) of the
baselines' README; Ijspeert et al., 2002; 2013): τ ṡ = -alpha_s s / (1 + alpha_e ‖q - y‖²)
and τ φ̇ = 1 / (1 + alpha_e ‖q - y‖²), with q the arm's measured joint angles (rad).
Otherwise they run on their own state. A discrete DMP without alpha_e is fed the arm's
state instead (variant (b)): every period, y and v are set from the arm (see
:class:`arm_esn_ctrl.tracking.DmpSource`), and its phase runs without stopping.
:func:`discrete_advance` and :func:`rhythmic_advance` integrate the state by Euler's
method in steps of the DMP's ``step``.

A rhythmic DMP fed the arm's state is not built: its phase stopping passed its search.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class DiscreteDmp:
    """A discrete DMP fitted to one take, a forcing term for each joint."""

    start: NDArray[np.float64]  # the take's first posture, by which a run chooses its take (rad)
    goal: NDArray[np.float64]  # g: the take's last posture (rad)
    tau: float  # τ: the take's length (s)
    stiffness: float  # K
    centers: NDArray[np.float64]  # the basis functions' centers in the phase s
    widths: NDArray[np.float64]  # their widths h_i: exp(-h_i (s - c_i)²)
    weights: NDArray[np.float64]  # the forcing term's weights, one column per joint
    alpha_e: float | None  # phase stopping (rad⁻²), or None: fed the arm's state, the phase never stopped
    alpha_s: float  # the phase's rate: τ ṡ = -alpha_s s
    step: float  # Euler's method's step (s)

    @property
    def damping(self) -> float:
        """D = 2√K: critically damped."""
        return 2.0 * float(np.sqrt(self.stiffness))

    def forcing(self, s: float | NDArray[np.float64]) -> NDArray[np.float64]:
        """The forcing term f(s) of every joint, for one phase or many (rows)."""
        return discrete_features(np.atleast_1d(s), self.centers, self.widths) @ self.weights


@dataclass(frozen=True)
class RhythmicDmp:
    """A rhythmic DMP fitted to the taught loops of a periodic take, a forcing term for each joint."""

    goal: NDArray[np.float64]  # g: the mean posture over the taught loops (rad)
    tau: float  # τ: the taught period over 2π (s)
    alpha_z: float
    centers: NDArray[np.float64]  # the basis functions' centers in the phase φ, evenly over a turn
    width: float  # h: a multiple of their number
    weights: NDArray[np.float64]  # the forcing term's weights, one column per joint
    alpha_e: float  # phase stopping (rad⁻²)
    loop: NDArray[np.float64]  # the mean of the resampled loops, sample j at the phase 2π j / len(loop)
    step: float  # Euler's method's step (s)

    @property
    def beta_z(self) -> float:
        """β_z = alpha_z / 4: critically damped."""
        return self.alpha_z / 4.0

    def forcing(self, phi: float | NDArray[np.float64]) -> NDArray[np.float64]:
        """The forcing term f(φ) of every joint, with the amplitude 1, for one phase or many (rows)."""
        return rhythmic_features(np.atleast_1d(phi), self.centers, self.width) @ self.weights

    def phase_nearest(self, q: NDArray[np.float64]) -> float:
        """The phase of the resampled loop's sample whose posture is nearest ``q``."""
        j = int(np.argmin(np.linalg.norm(self.loop - q, axis=1)))
        return 2.0 * np.pi * j / len(self.loop)


def discrete_features(s: NDArray[np.float64], centers: NDArray[np.float64], widths: NDArray[np.float64]):
    """The discrete forcing term's features at the phases ``s``: ψ_i(s) s / Σ_j ψ_j(s), one row a phase."""
    psi = np.exp(-widths * (s[:, np.newaxis] - centers) ** 2)
    return psi * s[:, np.newaxis] / psi.sum(axis=1, keepdims=True)


def rhythmic_features(phi: NDArray[np.float64], centers: NDArray[np.float64], width: float):
    """The rhythmic forcing term's features at the phases ``phi``: ψ_i(φ) / Σ_j ψ_j(φ), one row a phase."""
    psi = np.exp(width * (np.cos(phi[:, np.newaxis] - centers) - 1.0))
    return psi / psi.sum(axis=1, keepdims=True)


def fit_discrete_dmp(
    q: NDArray[np.float64],
    dt: float,
    n_basis: int,
    stiffness: float,
    alpha_e: float | None,
    phase_end: float,
    step: float,
) -> DiscreteDmp:
    """Fit a discrete DMP to one take, its joint angles ``q`` sampled every ``dt`` (shape ``(n, joints)``).

    τ is the take's length, g its last posture, and y₀ its first. The phase falls to
    ``phase_end`` at the take's end: alpha_s = -ln(phase_end). The DMP is integrated in
    Euler steps of ``step`` (s). ``alpha_e`` is its phase stopping, or None for a DMP
    fed the arm's state. The ``n_basis``
    Gaussians of the forcing term have their centers evenly spaced in time over the
    take, at s = exp(-alpha_s t / τ), each one's width set by the distance to the next,
    h_i = 1 / (c_{i+1} - c_i)², the last's as the one before. Their weights are fitted
    by least squares to the forcing that makes the DMP follow the take, its velocity
    and acceleration taken by finite differences:
    f = (τ² ÿ + D τ ẏ) / K - (g - y) + (g - y₀) s.
    """
    tau = (len(q) - 1) * dt
    t = dt * np.arange(len(q))
    alpha_s = -float(np.log(phase_end))
    s = np.exp(-alpha_s * t / tau)
    centers = np.exp(-alpha_s * np.linspace(0.0, 1.0, n_basis))
    gaps = np.diff(centers)
    widths = 1.0 / np.append(gaps, gaps[-1]) ** 2
    dq = np.gradient(q, dt, axis=0)
    ddq = np.gradient(dq, dt, axis=0)
    goal, start = q[-1], q[0]
    damping = 2.0 * np.sqrt(stiffness)
    target = (tau**2 * ddq + damping * tau * dq) / stiffness - (goal - q) + (goal - start) * s[:, np.newaxis]
    weights = np.linalg.lstsq(discrete_features(s, centers, widths), target, rcond=None)[0]
    return DiscreteDmp(
        start.copy(),
        goal.copy(),
        tau,
        float(stiffness),
        centers,
        widths,
        weights,
        None if alpha_e is None else float(alpha_e),
        alpha_s,
        float(step),
    )


def fit_rhythmic_dmp(
    q: NDArray[np.float64],
    dt: float,
    loops: list[tuple[int, int]],
    period: float,
    n_basis: int,
    alpha_z: float,
    alpha_e: float,
    width_factor: float,
    step: float,
) -> RhythmicDmp:
    """Fit a rhythmic DMP to the taught ``loops`` of a periodic take, its joint angles ``q`` sampled every ``dt``.

    Each loop, given by its first and last sample (see
    :func:`arm_esn_ctrl.metrics.taught_loops`), is resampled in time to the taught
    ``period``: ``round(period / dt)`` samples, the j-th at the phase 2π j / that many,
    its velocity and acceleration (finite differences of the whole take) scaled to its
    new pace. g is the mean posture over the resampled loops and τ = period / 2π. The
    weights of the ``n_basis`` von Mises basis functions, exp(h (cos(φ - c_i) - 1)) with
    h = ``width_factor`` times their number, are fitted to all the loops
    together by least squares, to the forcing that makes the DMP follow them:
    f = τ² ÿ - alpha_z (β_z (g - y) - τ ẏ). The DMP is integrated in Euler steps of
    ``step`` (s).
    """
    samples = round(period / dt)
    phases = 2.0 * np.pi * np.arange(samples) / samples
    times = dt * np.arange(len(q))
    dq = np.gradient(q, dt, axis=0)
    ddq = np.gradient(dq, dt, axis=0)

    def resampled(values: NDArray[np.float64], at: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.column_stack([np.interp(at, times, values[:, j]) for j in range(values.shape[1])])

    ys, dys, ddys = [], [], []
    for first, last in loops:
        length = (last - first) * dt
        at = first * dt + length * np.arange(samples) / samples
        pace = length / period  # the loop's time over the taught period
        ys.append(resampled(q, at))
        dys.append(resampled(dq, at) * pace)
        ddys.append(resampled(ddq, at) * pace**2)
    y, dy, ddy = np.concatenate(ys), np.concatenate(dys), np.concatenate(ddys)
    goal = y.mean(axis=0)
    tau = period / (2.0 * np.pi)
    beta_z = alpha_z / 4.0
    target = tau**2 * ddy - alpha_z * (beta_z * (goal - y) - tau * dy)
    centers = 2.0 * np.pi * np.arange(n_basis) / n_basis
    width = width_factor * n_basis
    features = rhythmic_features(np.tile(phases, len(loops)), centers, width)
    weights = np.linalg.lstsq(features, target, rcond=None)[0]
    loop = np.mean(ys, axis=0)
    return RhythmicDmp(goal, tau, float(alpha_z), centers, width, weights, float(alpha_e), loop, float(step))


def stopping(alpha_e: float | None, q: NDArray[np.float64] | None, y: NDArray[np.float64]) -> float:
    """How much phase stopping slows the phase: 1 / (1 + alpha_e ‖q - y‖²), or 1 without ``alpha_e`` or ``q``."""
    if alpha_e is None or q is None:
        return 1.0
    return 1.0 / (1.0 + alpha_e * float(np.sum((q - y) ** 2)))


def discrete_advance(
    dmp: DiscreteDmp,
    y: NDArray[np.float64],
    v: NDArray[np.float64],
    s: float,
    start: NDArray[np.float64],
    q: NDArray[np.float64] | None,
    duration: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Advance a discrete DMP's state ``(y, v, s)`` by ``duration`` (s), in Euler steps of its ``step``.

    ``start`` is y₀, where the motion began; ``q`` the arm's measured joint angles,
    held over the duration, which slow the phase while the arm lags (None: no phase
    stopping). Returns the new ``(y, v, s)``.
    """
    damping, step = dmp.damping, dmp.step
    for _ in range(round(duration / step)):
        f = dmp.forcing(s)[0]
        dv = dmp.stiffness * (dmp.goal - y) - damping * v - dmp.stiffness * (dmp.goal - start) * s + dmp.stiffness * f
        ds = -dmp.alpha_s * s * stopping(dmp.alpha_e, q, y)
        y, v, s = y + step * v / dmp.tau, v + step * dv / dmp.tau, s + step * ds / dmp.tau
    return y, v, s


def rhythmic_advance(
    dmp: RhythmicDmp,
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    phi: float,
    q: NDArray[np.float64] | None,
    duration: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Advance a rhythmic DMP's state ``(y, z, φ)`` by ``duration`` (s), in Euler steps of its ``step``.

    ``q`` is the arm's measured joint angles, held over the duration, which slow the
    phase while the arm lags (None: no phase stopping). Returns the new ``(y, z, φ)``.
    """
    step = dmp.step
    for _ in range(round(duration / step)):
        f = dmp.forcing(phi)[0]
        dz = dmp.alpha_z * (dmp.beta_z * (dmp.goal - y) - z) + f
        dphi = stopping(dmp.alpha_e, q, y)
        y, z, phi = y + step * z / dmp.tau, z + step * dz / dmp.tau, phi + step * dphi / dmp.tau
    return y, z, phi
