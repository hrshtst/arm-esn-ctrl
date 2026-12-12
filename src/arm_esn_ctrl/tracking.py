# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""A robot arm tracking a reference generated step by step from its measured state (Stage 2).

Every reference period Δ (the ESN's sampling period), a reference source receives
the arm's measured joint angles q(t_k) and gives the posture the arm should have
one period later, q̂_{k+1}. Between two such instants, the reference moves in a
straight line from q̂_k to q̂_{k+1}, so its velocity is (q̂_{k+1} - q̂_k)/Δ; its
acceleration is the change of that velocity per period, low-pass filtered. A
tracking law of skelarm, computed torque or joint PD, turns the reference into
joint torques at every simulation step. The tracking law can instead be given a
zero reference velocity (``reference_velocity = False``): then its derivative term
damps the arm's own velocity, as in PD control of a fixed posture, rather than the
velocity error. With a control period (``control_period``), the tracking law's
torque is computed only at its instants and held between them, as by a controller
slower than the simulation; the reference is still logged at every step. Joint PD's
gains scale each joint's by its own inertia, or, with ``mass_matrix``, are the whole
mass matrix scaled (see :func:`tracking_gains`), for an arm whose joints couple
strongly.

There are five sources:

- :class:`EsnSource`: the ESN, driven by the measured joint angles. If the arm
  tracked its reference perfectly, the ESN would generate its autonomous run of
  Stage 1; otherwise it generates from wherever the arm actually is.
- :class:`ReplaySource`: a demonstration replayed by time (the time-indexed
  baseline), which ignores the measured state.
- :class:`ProgressReplaySource`: a demonstration replayed by time, but never far
  ahead of the arm's progress along it (the progress-based baseline): it waits for
  a held arm, and falls back, at the demonstration's pace, with an arm pushed back
  along the path.
- :class:`DmpSource`: dynamic movement primitives (see :mod:`arm_esn_ctrl.dmp`), a
  discrete DMP of the take that starts nearest for a reach and a rhythmic DMP for a
  periodic motion, each running on its own state and slowing its phase while the arm
  lags it, or, a discrete DMP, fed the arm's state.
- :class:`SedsSource`: a SEDS model (see :mod:`arm_esn_ctrl.seds`), a velocity field
  fed the measured joint angles, whose one attractor is the target.

All start alike. The arm holds its start posture for the ESN's warm-up, during
which the ESN is driven by the measured (held) posture, and the task starts at
t = 0, when the warm-up ends. :func:`track` returns logs on this task clock, so
the warm-up is at negative times.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from skelarm import (
    ComputedTorque,
    Controller,
    JointPD,
    Skeleton,
    StateLog,
    compute_forward_kinematics,
    compute_mass_matrix,
    simulate_controlled,
)
from skelarm.dynamics import StopModel

from arm_esn_ctrl.demonstrations import load_joint_angles
from arm_esn_ctrl.dmp import DiscreteDmp, RhythmicDmp, discrete_advance, rhythmic_advance
from arm_esn_ctrl.esn import ReachingEsn
from arm_esn_ctrl.seds import Seds
from arm_esn_ctrl.storage import resolve_run_path

# The tracking laws of skelarm that a tracker can use, by their configuration name.
LAWS = {"computed_torque": ComputedTorque, "pd": JointPD}


@dataclass(frozen=True)
class TrackerConfig:
    """How the arm tracks its reference, read from the ``[tracker]`` table of a configuration file."""

    law: str  # "computed_torque" or "pd"
    omega: float | None  # natural frequency of the tracking error (rad/s); None if the gains are given directly
    acceleration_filter: float  # time constant of the low-pass filter on the reference acceleration (s)
    damping: float = 1.0  # damping ratio of the tracking error: 1 is critically damped, less oscillates
    reference_velocity: bool = True  # False gives the tracking law a zero reference velocity
    # How often the tracking law's torque is computed, then held (s): a whole number of simulation steps. None
    # computes it at every simulation step.
    control_period: float | None = None
    mass_matrix: bool = False  # joint PD's gains: the whole mass matrix scaled, rather than each joint's inertia


def gain_posture(demonstrations: Iterable[NDArray[np.float64]]) -> NDArray[np.float64]:
    """Where joint PD's gains are set (see :func:`tracking_gains`): the mean of the demonstrations' final postures.

    ``demonstrations`` are joint angle sequences, such as the takes an ESN was trained
    on: their reaches end near the target, where the gains are set.
    """
    return np.mean([np.asarray(q, dtype=np.float64)[-1] for q in demonstrations], axis=0)


def gains_posture(
    tracker: dict[str, Any], demonstrations: Iterable[NDArray[np.float64]], dt: float
) -> NDArray[np.float64]:
    """Where a ``[tracker]`` table sets joint PD's gains: where its ``gains_from`` take ends, or else the reaches.

    ``gains_from`` names a demonstration file under the storage root, sampled every
    ``dt``: the gains are then set at its final posture, whatever the ESN was trained
    on, so that ESNs trained on other takes, or on several tasks, are tracked with
    the same gains. Without it, they are set where the ``demonstrations`` end (see
    :func:`gain_posture`).
    """
    if "gains_from" in tracker:
        return load_joint_angles(resolve_run_path(tracker["gains_from"]), dt)[1][-1]
    return gain_posture(demonstrations)


def tracking_gains(
    config: TrackerConfig, skeleton: Skeleton, posture: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The gains ``(kp, kd)`` that give the tracking error the natural frequency ω and damping ratio ζ.

    Computed torque cancels the arm's dynamics, so the error obeys
    ``ë + kd ė + kp e = 0``, a second-order system ``ë + 2ζω ė + ω² e = 0`` with
    ``kp = ω²`` and ``kd = 2ζω``; ζ = 1 (``config.damping``'s default) makes it
    critically damped, and a smaller ζ makes it oscillate as it decays. Joint PD
    does not cancel the dynamics, so each joint's gains are scaled by its inertia,
    the diagonal ``M_ii`` of the mass matrix at ``posture`` (such as the target
    posture): ``kp = M_ii ω²`` and ``kd = 2ζ M_ii ω``. That is only approximate,
    since the inertia changes with the posture and couples the joints.

    With ``config.mass_matrix``, joint PD's gains are instead the whole mass matrix M
    at ``posture``, scaled: ``Kp = ω² M`` and ``Kd = 2ζω M``, square matrices. At
    ``posture``, the error then obeys ``ë + 2ζω ė + ω² e = 0`` in every joint, however
    the joints couple; with each joint's own inertia, a joint that couples strongly
    to the others feels far less inertia than ``M_ii`` and rings far faster than ω.
    Computed torque's gains are the same either way.
    """
    if config.omega is None:
        msg = "the tracker has no natural frequency omega; its gains must be given directly"
        raise ValueError(msg)
    if config.mass_matrix and config.law == "pd":
        inertia = mass_matrix_at(skeleton, posture)
        return inertia * config.omega**2, 2 * config.damping * inertia * config.omega
    scale = gain_scale(config.law, skeleton, posture)
    return scale * config.omega**2, 2 * config.damping * scale * config.omega


def error_dynamics(
    law: str, gains: tuple[NDArray[np.float64], NDArray[np.float64]], skeleton: Skeleton, posture: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The natural frequency (rad/s) and damping ratio of each joint's tracking error under ``gains``.

    The inverse of :func:`tracking_gains`: with ``s`` the joint's scale (1 for
    computed torque, ``M_ii`` at ``posture`` for joint PD), the error obeys
    ``s ë + kd ė + kp e = 0``, so ``ω = sqrt(kp / s)`` and ``ζ = kd / (2 sqrt(kp s))``.
    A damping ratio below 1 makes the error oscillate as it decays. Joint PD's gain
    matrices (``mass_matrix``) give the error's modes at ``posture`` instead, ω² the
    eigenvalues of ``M⁻¹ Kp`` and 2ζω those of ``M⁻¹ Kd``, which share their modes when
    the gains are the mass matrix scaled.
    """
    kp, kd = gains
    if np.ndim(kp) == 2:
        inertia = mass_matrix_at(skeleton, posture)
        omega = np.sqrt(np.sort(np.real(np.linalg.eigvals(np.linalg.solve(inertia, kp)))))
        return omega, np.sort(np.real(np.linalg.eigvals(np.linalg.solve(inertia, kd)))) / (2 * omega)
    scale = gain_scale(law, skeleton, posture)
    return np.sqrt(kp / scale), kd / (2 * np.sqrt(kp * scale))


def gain_scale(law: str, skeleton: Skeleton, posture: NDArray[np.float64]) -> NDArray[np.float64]:
    """Each joint's gain scale: 1 for computed torque, its inertia ``M_ii`` at ``posture`` for joint PD."""
    if law == "computed_torque":
        return np.ones(skeleton.num_joints)
    if law == "pd":
        return np.diag(mass_matrix_at(skeleton, posture)).copy()
    msg = f"unknown tracking law {law!r}; choose from {', '.join(LAWS)}"
    raise ValueError(msg)


def mass_matrix_at(skeleton: Skeleton, posture: NDArray[np.float64]) -> NDArray[np.float64]:
    """The arm's mass matrix at ``posture`` (rad)."""
    model = skeleton.clone()
    for link, angle in zip(model.links[1:], posture, strict=True):
        link.q = float(angle)
    compute_forward_kinematics(model)
    return compute_mass_matrix(model)


class MatrixPD(JointPD):
    """Joint PD with square gain matrices: ``τ = Kp(q_r - q) + Kd(q̇_r - q̇)`` (see :func:`tracking_gains`)."""

    def control(self, t: float, skeleton: Skeleton) -> NDArray[np.float64]:
        """The PD torque for the current state."""
        q_r, dq_r, _ = self.reference.sample(t)
        error = q_r - skeleton.q
        self._store(q_r, error)
        return self.kp @ error + self.kd @ (dq_r - skeleton.dq)


class ReferenceSource(Protocol):
    """Gives the posture the arm should have one reference period later."""

    def reset(self, start_q: NDArray[np.float64]) -> None:
        """Prepare a run from the start posture ``start_q``."""
        ...

    def next_posture(self, k: int, q: NDArray[np.float64]) -> NDArray[np.float64]:
        """The posture for time ``(k + 1) Δ``, given the measured joint angles ``q`` at time ``k Δ``.

        ``k`` counts reference periods from the start of the task; it is negative
        during the warm-up, when the tracker ignores the result.
        """
        ...


class EsnSource:
    """The ESN, driven by the arm's measured joint angles.

    An ESN of several tasks (see :mod:`arm_esn_ctrl.esn`) is given its context by a
    ``schedule``: pairs of a time on the task clock (s) and a task (its index or
    name, or the context's weights), in the order of their times. Each task is the
    ESN's from its time on; the first is also the warm-up's, whatever its time.
    Without a schedule, the ESN keeps the context it has.
    """

    def __init__(self, esn: ReachingEsn, schedule: Sequence[tuple[float, Any]] | None = None) -> None:
        self.esn = esn
        self.schedule = [] if schedule is None else [(float(time), task) for time, task in schedule]
        if any(later[0] < earlier[0] for earlier, later in itertools.pairwise(self.schedule)):
            msg = "the context schedule must be in the order of its times"
            raise ValueError(msg)

    def reset(self, start_q: NDArray[np.float64]) -> None:
        self.esn.reset()

    def next_posture(self, k: int, q: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.schedule:
            self.esn.set_context(self.task_at(k * self.esn.config.dt))
        return self.esn.step(q)

    def task_at(self, time: float) -> Any:
        """The scheduled task at ``time`` on the task clock: the last one whose time has come, or else the first."""
        return scheduled_task(self.schedule, time)


def scheduled_task(schedule: Sequence[tuple[float, Any]], time: float) -> Any:
    """The task of a context ``schedule`` at ``time`` on the task clock: the last whose time has come, or the first."""
    task = schedule[0][1]
    for start, later in schedule[1:]:
        if start <= time + 1e-9:
            task = later
    return task


# A DMP of each task: the discrete DMPs of a reach's takes, by the takes' names, or a periodic motion's rhythmic DMP.
TaskDmps = dict[str, DiscreteDmp] | RhythmicDmp


class DmpSource:
    """Dynamic movement primitives as the reference generator, each running on its own state.

    ``dmps`` gives each task's DMPs, in the order of the tasks (one for a single
    task): a reach's discrete DMPs, one for each of its takes by the take's name, or a
    periodic motion's rhythmic DMP (see :mod:`arm_esn_ctrl.dmp`). Every ``period``
    (s), the DMP is advanced by a period, its phase slowed while the measured joint
    angles lag it, and its posture is the reference's. A discrete DMP without
    ``alpha_e`` is fed the arm's state instead: before it is advanced, y is set to the
    measured joint angles and v to τ times their change over the last period (v = 0 at
    the task's first period, the arm held at rest through the warm-up), and its phase
    runs without stopping.

    A run starts at the arm: with a reach, the DMP of the take that starts nearest the
    start posture, from y₀ the start posture, v = 0, and s = 1; with a periodic
    motion, the rhythmic DMP from y the start posture, z = 0, and φ the phase of its
    loop's sample nearest the start posture (see :meth:`RhythmicDmp.phase_nearest`).
    Through the warm-up, the source gives the start posture.

    A ``schedule`` of tasks, as :class:`EsnSource`'s by their indices, changes the task
    during a run: at a change, the new task's DMP takes over from the reference's
    posture and velocity. With a reach, it is the DMP of the take that starts nearest
    the arm's posture at the change, from y₀ the reference's posture and s = 1; with a
    periodic motion, the rhythmic DMP from the phase of its loop's sample nearest the
    reference's posture. When the DMP running or the one taking over is fed the arm's
    state, the reference's state at the change is the arm's: its measured joint angles
    and their change over the last period. Without a schedule, the first task is run.
    """

    def __init__(
        self, dmps: Sequence[TaskDmps], period: float, schedule: Sequence[tuple[float, int]] | None = None
    ) -> None:
        self.dmps = list(dmps)
        self.period = period
        self.schedule = [(0.0, 0)] if schedule is None else [(float(time), task) for time, task in schedule]
        self.task = self.schedule[0][1]
        self.take = ""  # the name of the take whose discrete DMP runs, or empty for a rhythmic DMP
        self._start = np.zeros(0)
        self._y = self._v = self._y0 = self._q = np.zeros(0)
        self._phase = 1.0  # s of a discrete DMP, φ of a rhythmic one

    def reset(self, start_q: NDArray[np.float64]) -> None:
        self._start = np.asarray(start_q, dtype=np.float64).copy()
        self._begin(self.schedule[0][1], self._start, np.zeros_like(self._start), self._start)

    def next_posture(self, k: int, q: NDArray[np.float64]) -> NDArray[np.float64]:
        if k < 0:
            return self._start
        q = np.asarray(q, dtype=np.float64)
        velocity = np.zeros_like(q) if k == 0 else (q - self._q) / self.period  # the arm's, over the last period
        self._q = q.copy()
        task = scheduled_task(self.schedule, k * self.period)
        if task != self.task:
            if self._fed(self.task) or self._fed(task):
                self._begin(task, q, velocity, q)
            else:
                self._begin(task, self._y, self._velocity(), q)
        dmp = self.dmps[self.task]
        if isinstance(dmp, RhythmicDmp):
            self._y, self._v, self._phase = rhythmic_advance(dmp, self._y, self._v, self._phase, q, self.period)
        else:
            discrete = dmp[self.take]
            if discrete.alpha_e is None:  # fed the arm's state
                self._y, self._v = q.copy(), discrete.tau * velocity
            self._y, self._v, self._phase = discrete_advance(
                discrete, self._y, self._v, self._phase, self._y0, q, self.period
            )
        return self._y.copy()

    def _fed(self, task: int) -> bool:
        """Whether ``task``'s DMPs are fed the arm's state: a reach's discrete DMPs without ``alpha_e``."""
        dmp = self.dmps[task]
        return not isinstance(dmp, RhythmicDmp) and next(iter(dmp.values())).alpha_e is None

    def _velocity(self) -> NDArray[np.float64]:
        """The reference's velocity ẏ: v / τ of a discrete DMP, z / τ of a rhythmic one."""
        dmp = self.dmps[self.task]
        tau = dmp.tau if isinstance(dmp, RhythmicDmp) else dmp[self.take].tau
        return self._v / tau

    def _begin(
        self, task: int, posture: NDArray[np.float64], velocity: NDArray[np.float64], arm: NDArray[np.float64]
    ) -> None:
        """Start ``task``'s DMP at the reference's ``posture`` and ``velocity``, a reach's take the nearest ``arm``."""
        self.task = task
        dmp = self.dmps[task]
        if isinstance(dmp, RhythmicDmp):
            self.take = ""
            self._phase = dmp.phase_nearest(posture)
            tau = dmp.tau
        else:
            self.take = min(dmp, key=lambda name: float(np.linalg.norm(dmp[name].start - arm)))
            self._phase = 1.0
            tau = dmp[self.take].tau
        self._y, self._y0 = posture.copy(), posture.copy()
        self._v = tau * velocity


class SedsSource:
    """SEDS as the reference generator, fed the arm's measured joint angles.

    ``models`` gives each task's SEDS model, in the order of the tasks (one for a
    single task). Every ``period`` (s), the posture for the next period is
    q + period f(q), with q the measured joint angles and f the model of the task the
    ``schedule`` gives then, as :class:`DmpSource`'s; without one, the first task's.
    Through the warm-up, the source gives the start posture.
    """

    def __init__(
        self, models: Sequence[Seds], period: float, schedule: Sequence[tuple[float, int]] | None = None
    ) -> None:
        self.models = list(models)
        self.period = period
        self.schedule = [(0.0, 0)] if schedule is None else [(float(time), task) for time, task in schedule]
        self._start = np.zeros(0)

    def reset(self, start_q: NDArray[np.float64]) -> None:
        self._start = np.asarray(start_q, dtype=np.float64).copy()

    def next_posture(self, k: int, q: NDArray[np.float64]) -> NDArray[np.float64]:
        if k < 0:
            return self._start
        model = self.models[scheduled_task(self.schedule, k * self.period)]
        return q + self.period * model.velocity(q)


class ReplaySource:
    """A demonstration ``q_demo``, sampled every reference period, replayed by time.

    After its last sample, the demonstration's final posture is held. A periodic
    demonstration is replayed without end instead, given the samples of its
    ``loop``, the first and one past the last (see :func:`loop_sample`): after the
    loop's last sample, the replay goes on from its first, where the taught motion
    came back to after one or several turns.
    """

    def __init__(self, q_demo: NDArray[np.float64], loop: tuple[int, int] | None = None) -> None:
        self.q_demo = q_demo
        self.loop = loop

    def reset(self, start_q: NDArray[np.float64]) -> None:
        pass

    def next_posture(self, k: int, q: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.loop is not None:
            return self.q_demo[loop_sample(max(k + 1, 0), self.loop)]
        return self.q_demo[min(max(k + 1, 0), len(self.q_demo) - 1)]


def loop_sample(index: int, loop: tuple[int, int]) -> int:
    """The sample of a periodic demonstration at ``index``, counted on without end through its ``loop``.

    ``loop`` is the loop's first sample and one past its last: up to the last, the
    sample is ``index`` itself; beyond, the samples of the loop again and again.
    """
    first, end = loop
    return index if index < end else first + (index - first) % (end - first)


class ProgressReplaySource:
    """A demonstration ``q_demo``, sampled every reference period, replayed by time but never far ahead of the arm.

    Every reference period, the arm's progress is the length of the demonstration's
    joint path (rad) up to its sample nearest the measured joint angles, searched
    within ``window`` samples of the last one found. The replayed sample advances by
    one each period, as :class:`ReplaySource`'s does, but never to where the path is
    more than ``lead`` (rad) past the arm's progress: it waits for an arm that is
    held, and falls back with an arm pushed back along the path, by at most one
    sample each period, the demonstration's own pace in reverse, so that the
    reference does not jump when the nearest sample does. Where the demonstration
    rests, its path does not lengthen, so the replayed sample passes through the
    rest as the replay's does. After its last sample, the demonstration's final
    posture is held.

    A periodic demonstration is replayed without end, given its ``loop`` (see
    :class:`ReplaySource`): its samples are counted on through the loop, and the
    path goes on from the loop's last sample to its first, so that the progress and
    the lead carry over from one turn to the next.
    """

    def __init__(
        self, q_demo: NDArray[np.float64], lead: float, window: int, loop: tuple[int, int] | None = None
    ) -> None:
        if lead <= 0.0 or window < 1:
            msg = f"the lead ({lead} rad) and the window ({window} samples) must be positive"
            raise ValueError(msg)
        self.q_demo = q_demo
        self.lead = lead
        self.window = window
        self.loop = loop
        # The length of the joint path up to each sample.
        self.length = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q_demo, axis=0), axis=1))])
        self._nearest = 0
        self._index = 0

    def reset(self, start_q: NDArray[np.float64]) -> None:
        self._nearest = 0
        self._index = 0

    def next_posture(self, k: int, q: NDArray[np.float64]) -> NDArray[np.float64]:
        if k < 0:
            return self.q_demo[0]
        if self.loop is not None:
            return self._next_in_loop(q, self.loop)
        low = max(self._nearest - self.window, 0)
        high = min(self._nearest + self.window + 1, len(self.q_demo))
        self._nearest = low + int(np.argmin(np.linalg.norm(self.q_demo[low:high] - q, axis=1)))
        # The last sample at most `lead` along the path past the arm's progress, reached by one sample a period.
        allowed = int(np.searchsorted(self.length, self.length[self._nearest] + self.lead, side="right")) - 1
        self._index = max(min(self._index + 1, allowed, len(self.q_demo) - 1), self._index - 1)
        return self.q_demo[self._index]

    def _next_in_loop(self, q: NDArray[np.float64], loop: tuple[int, int]) -> NDArray[np.float64]:
        """As :meth:`next_posture`, with the samples counted on without end through the loop."""
        candidates = np.arange(max(self._nearest - self.window, 0), self._nearest + self.window + 1)
        samples = np.array([loop_sample(int(i), loop) for i in candidates])
        self._nearest = int(candidates[np.argmin(np.linalg.norm(self.q_demo[samples] - q, axis=1))])
        limit = self._length_at(self._nearest, loop) + self.lead
        allowed = self._nearest
        while self._length_at(allowed + 1, loop) <= limit:
            allowed += 1
        self._index = max(min(self._index + 1, allowed), self._index - 1, 0)
        return self.q_demo[loop_sample(self._index, loop)]

    def _length_at(self, index: int, loop: tuple[int, int]) -> float:
        """The length of the joint path up to the sample counted ``index``, each turn of the loop adding its own."""
        first, end = loop
        if index < end:
            return float(self.length[index])
        closing = float(np.linalg.norm(self.q_demo[first] - self.q_demo[end - 1]))  # from the last sample to the first
        turn = float(self.length[end - 1] - self.length[first]) + closing
        turns, within = divmod(index - first, end - first)
        return float(self.length[first + within]) + turns * turn


class _CurrentReference:
    """The reference at the current simulation step, as skelarm's tracking laws sample it."""

    def __init__(self, q: NDArray[np.float64]) -> None:
        self.q = q
        self.dq = np.zeros_like(q)
        self.ddq = np.zeros_like(q)

    def sample(self, t: float) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        return self.q, self.dq, self.ddq


class ReferenceTracker(Controller):
    """A skelarm controller that tracks the reference a source generates from the measured state.

    Parameters
    ----------
    source : ReferenceSource
        Gives the next posture every reference period.
    config : TrackerConfig
        The tracking law and its filter.
    kp, kd : NDArray[np.float64]
        Per-joint gains of the tracking law, or joint PD's gain matrices (see :func:`tracking_gains`).
    period : float
        Reference period Δ (s); a whole number of simulation steps.
    warmup_steps : int
        Reference periods of the warm-up, during which the arm holds its start posture.
    """

    def __init__(
        self,
        source: ReferenceSource,
        config: TrackerConfig,
        kp: NDArray[np.float64],
        kd: NDArray[np.float64],
        *,
        period: float,
        warmup_steps: int,
    ) -> None:
        if config.law not in LAWS:
            msg = f"unknown tracking law {config.law!r}; choose from {', '.join(LAWS)}"
            raise ValueError(msg)
        if np.ndim(kp) == 2 and config.law != "pd":
            msg = "only joint PD takes gain matrices"
            raise ValueError(msg)
        self.source = source
        self.config = config
        self.period = period
        self.warmup_steps = warmup_steps
        self.reference = _CurrentReference(np.zeros(len(kp)))
        self.law = (MatrixPD if np.ndim(kp) == 2 else LAWS[config.law])(self.reference, kp, kd)
        self._filter_gain = period / (config.acceleration_filter + period)
        self._step = 0  # simulation steps since the start of the warm-up
        self._start = np.zeros(len(kp))
        self._q_from = self._q_to = self._start  # the current segment of the reference
        self._velocity = np.zeros(len(kp))
        self._q = self._start  # the arm's joint angles at the current step
        self._due = True  # whether the tracking law's torque is computed at the current step
        self._torque: NDArray[np.float64] | None = None  # the torque held since the last control instant

    def reset(self, skeleton: Skeleton) -> None:
        """Start a run from the arm's current posture."""
        self._start = skeleton.q.copy()
        self.source.reset(self._start)
        self._step = 0
        self._q_from = self._q_to = self._start
        self._velocity = np.zeros_like(self._start)
        self.reference.q = self._start
        self.reference.dq = np.zeros_like(self._start)
        self.reference.ddq = np.zeros_like(self._start)
        self._q = self._start
        self._due = True
        self._torque = None

    def update(self, t: float, skeleton: Skeleton, dt: float) -> None:
        """Ask the source for the next posture at each reference instant, and move along the segment."""
        steps_per_period = round(self.period / dt)
        if steps_per_period < 1 or not np.isclose(steps_per_period * dt, self.period):
            msg = f"the reference period {self.period} s must be a whole number of simulation steps of {dt} s"
            raise ValueError(msg)
        within = self._step % steps_per_period
        if self.config.control_period is not None:
            steps_per_control = round(self.config.control_period / dt)
            if steps_per_control < 1 or not np.isclose(steps_per_control * dt, self.config.control_period):
                msg = (
                    f"the control period {self.config.control_period} s must be a whole number of simulation steps"
                    f" of {dt} s"
                )
                raise ValueError(msg)
            self._due = self._step % steps_per_control == 0
        if within == 0:
            k = self._step // steps_per_period - self.warmup_steps
            q_next = self.source.next_posture(k, skeleton.q.copy())
            if k < 0:
                q_next = self._start  # the arm holds its start posture through the warm-up
            self._q_from, self._q_to = self._q_to, np.asarray(q_next, dtype=np.float64)
            velocity = (self._q_to - self._q_from) / self.period
            acceleration = (velocity - self._velocity) / self.period
            self.reference.ddq = self.reference.ddq + self._filter_gain * (acceleration - self.reference.ddq)
            self._velocity = velocity
            if self.config.reference_velocity:
                self.reference.dq = velocity
        self.reference.q = self._q_from + (within / steps_per_period) * (self._q_to - self._q_from)
        self._step += 1

    def control(self, t: float, skeleton: Skeleton) -> NDArray[np.float64]:
        """The tracking law's torque for the current reference, or, with a control period, the one held."""
        if self.config.control_period is None:
            return self.law.control(t, skeleton)
        self._q = skeleton.q.copy()
        if self._due or self._torque is None:
            self._torque = np.asarray(self.law.control(t, skeleton), dtype=np.float64)
        return self._torque

    def log_channels(self) -> dict[str, Any]:
        """The reference ``q_ref`` and the tracking error ``error = q_ref - q``, at every step.

        With an ESN of several tasks as the source, also its ``context`` then, one weight per task.
        """
        if self.config.control_period is None:
            channels = dict(self.law.log_channels())
        else:
            channels = {"q_ref": self.reference.q.copy(), "error": self.reference.q - self._q}
        esn = getattr(self.source, "esn", None)
        if esn is not None and esn.contexts:
            channels["context"] = esn.context.copy()
        return channels


def track(
    skeleton: Skeleton,
    source: ReferenceSource,
    config: TrackerConfig,
    gains: tuple[NDArray[np.float64], NDArray[np.float64]],
    *,
    period: float,
    warmup_steps: int,
    duration: float,
    dt: float,
    enforce_limits: bool = True,
    stops: StopModel = "projected",
    extra: dict[str, Any] | None = None,
    external_force: Callable[[float, Skeleton], NDArray[np.float64]] | None = None,
) -> StateLog:
    """Simulate the arm tracking ``source`` from its current posture: the warm-up, then ``duration`` of the task.

    Returns the log on the task clock: the warm-up at negative times, the task from 0.
    Besides skelarm's ``q``, ``dq``, and ``tau``, it records the reference ``q_ref``
    and the tracking error ``error`` at every simulation step of ``dt`` seconds.
    An ``external_force`` at the tip (see :mod:`arm_esn_ctrl.disturbances`) is
    called with the time on the task clock and recorded as ``ext_force``. ``stops``
    is skelarm's model of the joints' hard stops, ``"projected"`` or ``"locked"``
    (``[simulator] stops``).
    """
    tracker = ReferenceTracker(source, config, *gains, period=period, warmup_steps=warmup_steps)
    warmup = warmup_steps * period
    force = None if external_force is None else _delayed(external_force, warmup)
    log = simulate_controlled(
        skeleton,
        tracker,
        duration=warmup + duration,
        dt=dt,
        enforce_limits=enforce_limits,
        stops=stops,
        extra=extra,
        external_force=force,
    )
    return shift_times(log, -warmup)


def _delayed(
    external_force: Callable[[float, Skeleton], NDArray[np.float64]], delay: float
) -> Callable[[float, Skeleton], NDArray[np.float64]]:
    """``external_force`` on skelarm's clock, which starts ``delay`` seconds before the task."""
    return lambda t, state: external_force(t - delay, state)


def shift_times(log: StateLog, offset: float) -> StateLog:
    """A copy of ``log`` with every time shifted by ``offset``."""
    shifted = StateLog(log.build_skeleton(), producer=log.producer, channel_meta=log.channel_meta, extra=log.extra)
    channels = {name: log.channel(name) for name in log.channel_names}
    for i, t in enumerate(log.times):
        shifted.record(float(t) + offset, **{name: values[i] for name, values in channels.items()})
    return shifted


def task_joint_angles(log: StateLog, period: float, duration: float, channel: str = "q") -> NDArray[np.float64]:
    """The joint angles of a log on the task clock, sampled every ``period`` from 0 to ``duration``.

    ``channel`` is the arm's (``q``) or, for a tracked run, its reference's (``q_ref``).
    """
    times = period * np.arange(round(duration / period) + 1)
    q = log.channel(channel).reshape(len(log.times), -1)
    return np.column_stack([np.interp(times, log.times, q[:, j]) for j in range(q.shape[1])])


def nearest_demonstration(start_q: NDArray[np.float64], demos: dict[str, NDArray[np.float64]]) -> str:
    """The name of the demonstration whose start posture is nearest ``start_q`` (in joint space)."""
    return min(demos, key=lambda name: float(np.linalg.norm(demos[name][0] - start_q)))
