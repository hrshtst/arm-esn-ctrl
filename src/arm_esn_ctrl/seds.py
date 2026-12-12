# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""The stable estimator of dynamical systems (SEDS) in joint space: a baseline reference generator.

Khansari-Zadeh and Billard (2011): the velocity q̇ = f(q) is the regression of a
Gaussian mixture over (q, q̇) of K components, under conditions that make the target
q* its one attractor, globally asymptotically stable. The regression is

    f(q) = Σ_k h_k(q) A_k (q - q*),

with h_k(q) the components' weights from their priors and their Gaussian marginals on
q, and each A_k + A_kᵀ negative definite: then V = ‖q - q*‖² decreases along every
motion but at q*.

:func:`fit_seds` initializes the mixture by expectation-maximization on the takes'
(q, q̇), from k-means, and then fits its priors, its means and covariances on q, and
the A_k by SEDS's mean-square-error objective on the takes' velocities, with L-BFGS.
The conditions are kept by the parametrization A_k = -(L_k L_kᵀ + εI) + (W_k - W_kᵀ):
SEDS's model and conditions, fitted through another parametrization than the paper's
constrained optimization.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize


@dataclass(frozen=True)
class Seds:
    """A fitted SEDS model: f(q) = Σ_k h_k(q) A_k (q - q*)."""

    target: NDArray[np.float64]  # q*, the one attractor (rad)
    priors: NDArray[np.float64]  # (K,)
    means: NDArray[np.float64]  # the components' means on q, (K, d)
    covariances: NDArray[np.float64]  # their covariances on q, (K, d, d)
    matrices: NDArray[np.float64]  # the A_k, (K, d, d)

    def velocity(self, q: NDArray[np.float64]) -> NDArray[np.float64]:
        """f(q), for one posture or many (rows)."""
        points = np.atleast_2d(q)
        weights = mixture_weights(points, self.priors, self.means, self.covariances)
        motion = np.einsum("kij,nj->nki", self.matrices, points - self.target)
        f = np.einsum("nk,nki->ni", weights, motion)
        return f if np.ndim(q) == 2 else f[0]


def log_gaussians(points: NDArray[np.float64], means: NDArray[np.float64], covariances: NDArray[np.float64]):
    """The log densities of each of the Gaussians at each point, shape ``(n, K)``."""
    d = points.shape[1]
    factors = np.linalg.cholesky(covariances)
    offsets = points[:, np.newaxis, :] - means  # (n, K, d)
    solved = np.linalg.solve(factors[np.newaxis], offsets[..., np.newaxis])[..., 0]
    log_det = 2.0 * np.log(np.diagonal(factors, axis1=1, axis2=2)).sum(axis=1)
    return -0.5 * (np.sum(solved**2, axis=2) + log_det + d * np.log(2.0 * np.pi))


def mixture_weights(
    points: NDArray[np.float64],
    priors: NDArray[np.float64],
    means: NDArray[np.float64],
    covariances: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Each component's weight h_k at each point: its prior times its density, over their sum, shape ``(n, K)``."""
    log_weights = np.log(priors) + log_gaussians(points, means, covariances)
    log_weights -= log_weights.max(axis=1, keepdims=True)
    weights = np.exp(log_weights)
    return weights / weights.sum(axis=1, keepdims=True)


def kmeans(data: NDArray[np.float64], k: int, rng: np.random.Generator, steps: int) -> NDArray[np.intp]:
    """The labels of k-means on the rows of ``data``, from ``k`` rows drawn by ``rng``, for at most ``steps``."""
    centers = data[rng.choice(len(data), size=k, replace=False)]
    labels = np.zeros(len(data), dtype=int)
    for _ in range(steps):
        labels = np.argmin(((data[:, np.newaxis] - centers) ** 2).sum(axis=2), axis=1)
        moved = np.array([data[labels == j].mean(axis=0) if np.any(labels == j) else centers[j] for j in range(k)])
        if np.allclose(moved, centers):
            break
        centers = moved
    return labels


def gaussian_mixture(
    data: NDArray[np.float64],
    k: int,
    seed: int,
    kmeans_steps: int,
    regularization: float,
    tolerance: float,
    steps: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """A Gaussian mixture of ``k`` components fitted to the rows of ``data`` by EM from k-means.

    k-means draws its first centers with ``seed`` and runs for at most
    ``kmeans_steps``. EM adds ``regularization`` to the covariances' diagonals, and stops
    when the mean log-likelihood gains less than ``tolerance``, or after ``steps``.
    Returns the priors, means, and covariances.
    """
    labels = kmeans(data, k, np.random.default_rng(seed), kmeans_steps)
    responsibilities = np.eye(k)[labels]
    diagonal = regularization * np.eye(data.shape[1])
    last = -np.inf
    priors = means = covariances = np.empty(0)
    for _ in range(steps):
        counts = responsibilities.sum(axis=0) + 1e-12
        priors = counts / len(data)
        means = (responsibilities.T @ data) / counts[:, np.newaxis]
        offsets = data[:, np.newaxis, :] - means
        covariances = (
            np.einsum("nk,nki,nkj->kij", responsibilities, offsets, offsets) / counts[:, np.newaxis, np.newaxis]
        )
        covariances = covariances + diagonal
        log_weights = np.log(priors) + log_gaussians(data, means, covariances)
        top = log_weights.max(axis=1, keepdims=True)
        log_likelihood = top[:, 0] + np.log(np.exp(log_weights - top).sum(axis=1))
        responsibilities = np.exp(log_weights - log_likelihood[:, np.newaxis])
        mean = float(log_likelihood.mean())
        if mean - last < tolerance:
            break
        last = mean
    return priors, means, covariances


def fit_seds(
    takes: list[NDArray[np.float64]],
    dt: float,
    components: int,
    *,
    epsilon: float,
    seed: int,
    kmeans_steps: int,
    em_regularization: float,
    em_tolerance: float,
    em_steps: int,
    lbfgs_steps: int,
) -> Seds:
    """Fit SEDS of ``components`` Gaussians to the ``takes``, each its joint angles sampled every ``dt``.

    q* is the mean of the takes' last postures. The takes' velocities are their finite
    differences. The mixture over (q, q̇) is initialized by EM from k-means (see
    :func:`gaussian_mixture` for ``seed``, ``kmeans_steps``, and the ``em_`` values);
    each A_k starts as its component's regression Σ_q̇q Σ_qq⁻¹, its symmetric part made
    negative definite. Then the priors (by softmax), the means on q, the covariances on
    q (by Cholesky factors with log diagonals), and each A_k (by L_k and W_k, see the
    module docstring) are fitted together by L-BFGS to the mean-square error
    ½ ‖q̇ - f(q)‖² over the takes' samples, for at most ``lbfgs_steps``. ``epsilon`` is
    ε in A_k = -(L_k L_kᵀ + εI) + (W_k - W_kᵀ), the margin of the symmetric part's
    negative definiteness.
    """
    points = np.concatenate(takes)
    velocities = np.concatenate([np.gradient(q, dt, axis=0) for q in takes])
    target = np.mean([q[-1] for q in takes], axis=0)
    d = points.shape[1]
    priors, means, covariances = gaussian_mixture(
        np.hstack([points, velocities]), components, seed, kmeans_steps, em_regularization, em_tolerance, em_steps
    )
    covariances_q = covariances[:, :d, :d]
    regressions = covariances[:, d:, :d] @ np.linalg.inv(covariances_q)
    lower = np.tril_indices(d)
    diagonal = lower[0] == lower[1]

    def pack(log_priors, means_q, factors, ls, ws) -> NDArray[np.float64]:
        chol = factors[:, lower[0], lower[1]].copy()
        chol[:, diagonal] = np.log(chol[:, diagonal])
        return np.concatenate(
            [log_priors, means_q.ravel(), chol.ravel(), ls[:, lower[0], lower[1]].ravel(), ws.ravel()]
        )

    def unpack(theta: NDArray[np.float64]):
        k, m = components, len(lower[0])
        sizes = [k, k * d, k * m, k * m, k * d * d]
        parts = np.split(theta, np.cumsum(sizes)[:-1])
        logits = parts[0]
        means_q = parts[1].reshape(k, d)
        chol = parts[2].reshape(k, m)
        factors = np.zeros((k, d, d))
        factors[:, lower[0], lower[1]] = np.where(diagonal, np.exp(chol), chol)
        ls = np.zeros((k, d, d))
        ls[:, lower[0], lower[1]] = parts[3].reshape(k, m)
        ws = parts[4].reshape(k, d, d)
        return logits, means_q, factors, ls, ws

    def matrices_of(ls, ws):
        return -(ls @ ls.transpose(0, 2, 1) + epsilon * np.eye(d)) + (ws - ws.transpose(0, 2, 1))

    errors = points - target
    n = len(points)

    def objective(theta: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        logits, means_q, factors, ls, ws = unpack(theta)
        log_priors = logits - np.log(np.sum(np.exp(logits - logits.max()))) - logits.max()
        covariances_now = factors @ factors.transpose(0, 2, 1)
        h = mixture_weights(points, np.exp(log_priors), means_q, covariances_now)  # (n, K)
        a = matrices_of(ls, ws)
        motion = np.einsum("kij,nj->nki", a, errors)  # g_k = A_k (q - q*)
        f = np.einsum("nk,nki->ni", h, motion)
        r = f - velocities
        value = 0.5 * float(np.sum(r**2)) / n
        # The gradient: through each A_k, and through each component's log weight l_k = log π_k + log N_k.
        grad_a = np.einsum("nk,ni,nj->kij", h, r, errors) / n
        grad_ls = -(grad_a + grad_a.transpose(0, 2, 1)) @ ls
        grad_ws = grad_a - grad_a.transpose(0, 2, 1)
        c = h * np.einsum("ni,nki->nk", r, motion - f[:, np.newaxis, :]) / n  # dJ/dl_k at each sample
        grad_logits = c.sum(axis=0)
        inverses = np.linalg.inv(covariances_now)
        offsets = points[:, np.newaxis, :] - means_q
        whitened = np.einsum("kij,nkj->nki", inverses, offsets)  # Σ_k⁻¹ (q - μ_k)
        grad_means = np.einsum("nk,nki->ki", c, whitened)
        grad_cov = 0.5 * (np.einsum("nk,nki,nkj->kij", c, whitened, whitened) - c.sum(axis=0)[:, None, None] * inverses)
        grad_factors = 2.0 * grad_cov @ factors
        grad_chol = grad_factors[:, lower[0], lower[1]]
        grad_chol[:, diagonal] *= factors[:, lower[0], lower[1]][:, diagonal]
        grad = np.concatenate(
            [
                grad_logits,
                grad_means.ravel(),
                grad_chol.ravel(),
                grad_ls[:, lower[0], lower[1]].ravel(),
                grad_ws.ravel(),
            ]
        )
        return value, grad

    ls0, ws0 = np.zeros((components, d, d)), np.zeros((components, d, d))
    for k, regression in enumerate(regressions):
        symmetric = 0.5 * (regression + regression.T)
        values, vectors = np.linalg.eigh(-symmetric)
        ls0[k] = np.linalg.cholesky(vectors @ np.diag(np.maximum(values, 1e-3)) @ vectors.T)
        ws0[k] = 0.25 * (regression - regression.T)
    theta0 = pack(np.log(priors), means[:, :d], np.linalg.cholesky(covariances_q), ls0, ws0)
    result = minimize(objective, theta0, jac=True, method="L-BFGS-B", options={"maxiter": lbfgs_steps})
    logits, means_q, factors, ls, ws = unpack(result.x)
    fitted_priors = np.exp(logits - logits.max())
    return Seds(
        target=target,
        priors=fitted_priors / fitted_priors.sum(),
        means=means_q,
        covariances=factors @ factors.transpose(0, 2, 1),
        matrices=matrices_of(ls, ws),
    )
