# Manual-demonstration baselines, v2: DMP and SEDS

The four ESNs of the multi-task study, one for each task, against two standard ways of
learning a motion from demonstrations as a dynamical system: the dynamic movement
primitive (DMP) and the stable estimator of dynamical systems (SEDS). Each baseline takes
the ESN's place as the reference generator, with the same takes, tracker, period,
starts, and disturbances. This is the second analysis of the planned paper on closed-loop
neural attractors learned from demonstration, after
[the closed-loop attractors](../manual_demonstration_v2_closed_loop_attractors/README.md)
(report 029). Results: report 030, when it is written.

**What the comparison is for.** A DMP is built for one kind of motion: a discrete DMP
for a reach to a goal, a rhythmic DMP for a periodic motion. SEDS learns point
attractors only. Each starts where the arm is by design. So the ESN is not expected to
do better than them task by task. What the comparison shows is whether the ESN does its
four tasks as well as the baseline built for each, with one model and one training,
where the baselines need their kind chosen for each task, a switch written by hand
between kinds, and, for SEDS, a task it can learn at all.

## The ESNs, the tasks, and the takes

The ESNs are those of report 029, each its report's ESN #1, the first choice of its
search's rule, as trained there:

| ESN | Task | Takes | Report | Leak rate | Spectral radius | Input scaling | Ridge | Seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R | one target from many starts | the nine reach takes | 023 | 0.055 | 1.2 | 1 | 1 | 4 |
| T | three targets A, B, C by context | 27 takes, nine to each target | 025 | 0.17 | 1.05 | 1 | 10 | 1 |
| E | the ellipse | one take by hand, ten loops | 027 | 0.055 | 1.05 | 0.5 | 10 | 1 |
| S | the reach and the ellipse by context | R's nine and E's one | 028 | 0.17 | 1.65 | 0.22 | 10 | 4 |

The rest of each ESN is its report's: 800 neurons, sparsity 0.05, a bias, a warm-up of
1 s, 10 ms, and for T and S the context fed at the scale 1. Their run directories are
listed in [report 029's experiment](../manual_demonstration_v2_closed_loop_attractors/README.md).
The baselines learn from the same takes, as their imports filtered them (2 Hz), sampled
every 10 ms.

**The robot** is the two-link arm without joint limits of reports 023 to 028, simulated
every 2 ms. **The tracker** is report 017's: joint PD at ω = 20 rad/s and ζ = 0.4, given
the reference's velocity, its torque computed every 10 ms and held, with the gains of
reports 023 to 028. A baseline gives the posture for the next 10 ms, as the ESN does,
and the tracker interpolates it alike. During the ESN's 1 s warm-up, with the arm held
at its start, a baseline gives the start posture.

## The baselines

Both are fitted in joint space, to the joint angles of the takes, as the ESN is.

### The discrete DMP (reaches)

Hoffmann et al. (2009)'s form, for each joint: the spring–damper
τ v̇ = K (g − y) − D v − K (g − y₀) s + K f(s), τ ẏ = v, driven by the phase
τ ṡ = −α_s s, from s = 1. Unlike Ijspeert et al. (2013)'s classic form, its forcing term
is not scaled by g − y₀, so a start on the other side of the goal does not mirror the
motion, and y₀ near g does not squash it. Hoffmann's form suits starts anywhere.

- **The forcing term** f(s) is a sum of N Gaussians in s, weighted by s, their centers
  evenly spaced in time over the take, each one's width set by the distance to the next.
  Its weights are fitted to one take by least squares.
- **One DMP for each take.** τ is the take's length, g its last posture, and α_s = ln 100,
  so that s falls to 1% at the take's end. D = 2√K, critically damped.
- **In a run,** the DMP of the take that starts nearest the run's start in joint space is
  used, as the replay chooses its take (for T, among the takes to the target the context
  names). It starts at the arm: y₀ is the start posture, and v = 0.
- **Feedback, variant (a): phase stopping** (Ijspeert et al., 2002; 2013). The phase
  slows while the arm lags the DMP: τ ṡ = −α_s s / (1 + α_e ‖q − y‖²), with q the measured
  joint angles (rad). The DMP otherwise runs on its own state, and the tracker pulls the
  arm to it.
- **Feedback, variant (b): fed the arm's state.** Every 10 ms, y is set to the measured
  joint angles and v to τ times their change over the last 10 ms, and the phase runs
  without stopping. Variant (b) is built and run only if variant (a) fails (see the
  search).
- **A change of the target** (T): the DMP of the new target's take that starts nearest
  the arm's posture at the change takes over, starting from the reference's posture and
  velocity at the change, with s = 1.

The DMP's state is integrated by Euler's method in steps of 1 ms within each 10 ms.

### The rhythmic DMP (the ellipse)

Ijspeert et al. (2013)'s rhythmic form, for each joint: τ ż = α_z (β_z (g − y) − z) + f(φ),
τ ẏ = z, τ φ̇ = 1, with β_z = α_z / 4. The forcing term f(φ) is a sum of N von Mises
basis functions exp(h (cos(φ − c_i) − 1)), their centers evenly spaced over a turn and
h = 2.5 N, with the amplitude 1.

- **Fitting.** The take's taught loops, as report 027 defines them (its whole loops
  after the first), are each resampled in time to the taught period, 5.12 s, and the
  forcing term's weights are fitted to all of them together by least squares. g is the
  mean posture over the taught loops and τ = 5.12 s / 2π.
- **In a run,** the DMP starts at the arm: y is the start posture, z = 0, and φ is the
  phase of the resampled loop's sample whose posture is nearest the start posture.
- **Feedback** as for the discrete DMP: variant (a) slows the phase,
  τ φ̇ = 1 / (1 + α_e ‖q − y‖²); variant (b) sets y and z from the arm every 10 ms and
  runs the phase without stopping.

### SEDS (the reaches)

Khansari-Zadeh and Billard (2011): the velocity q̇ = f(q) is the regression of a Gaussian
mixture over (q, q̇) with K components, under the conditions that make the target q* its
one attractor, globally asymptotically stable. As in the paper, the regression is
f(q) = Σ_k h_k(q) A_k (q − q*), with h_k the components' weights from their marginals on
q, and each A_k with A_k + A_kᵀ negative definite.

- **Fitting.** The mixture is initialized by expectation–maximization on the takes'
  (q, q̇) (k-means start, seed 0). Its priors, means, and covariances on q, and the A_k,
  are then fitted by SEDS's mean-square-error objective on the takes' velocities, with
  L-BFGS. The conditions are kept by the parametrization A_k = −(L_k L_kᵀ + εI) + (W_k − W_kᵀ),
  with ε = 10⁻⁶. This is SEDS's model and its conditions, fitted through another
  parametrization than the paper's constrained optimization.
- **In joint space,** not in the hand's space of the original. q* is the mean of the
  takes' last postures. SEDS has one attractor, so takes 03 and 04 of the reach, which
  end with joint 1 at −246°, are shifted a whole turn up to end at 114°, as the other
  seven do. The ESN and the DMP use them as recorded.
- **One model for R's task; one model for each of T's targets,** fitted to that
  target's nine takes and chosen by the context. A change of context changes the model.
- **In a run,** SEDS is fed the arm's measured joint angles, as the ESN is: the posture
  for the next 10 ms is q + Δ f(q), with Δ = 10 ms.

SEDS has no periodic motion, so it is not run on the ellipse.

### Each task's baselines

| Task | DMP | SEDS |
| --- | --- | --- |
| R | the discrete DMP of the nearest take | one model of the nine takes |
| T | the discrete DMP of the nearest take to the named target; on a change of target, the new target's | one model for each target, chosen by the context |
| E | the rhythmic DMP | none |
| S | R's discrete DMP under the context reach and E's rhythmic DMP under the context ellipse, the switch between them written by hand: a change of context starts the other DMP from the reference's posture and velocity | R's model under the context reach; none under the context ellipse |

S's runs with the context reach alone are R's: the same takes, starts, and length. So
S's baselines under the context reach are R's runs, and S's own runs are those with the
ellipse or a change of context.

## The search

Each baseline's hyperparameters are chosen by a small search with its task's score, the
score of its report's last search step, from the same runs: undisturbed, from the takes'
starts and from the 36 untaught starts, never from the unseen starts.

| Baseline | Task, and its search's runs | Grid |
| --- | --- | --- |
| discrete DMP (a) | R: the nine takes' starts and the 36 untaught, 24 s (report 023's last step: 45 runs) | N: 10, 30, 100; K: 50, 150, 450; α_e: 10, 100, 1000 rad⁻² |
| discrete DMP (a) | T: the 27 takes' starts with their contexts, and the 36 untaught with each of the three, 24 s (report 025's step 8: 135 runs) | the same |
| rhythmic DMP (a) | E: the eight starts on the curve and the 36 untaught, 40 s (report 027's last step: 44 runs) | N: 10, 30, 100; α_z: 10, 25, 50; α_e: 10, 100, 1000 rad⁻² |
| SEDS | R, as the discrete DMP's | K: 1, 2, 4, 6, 8 |
| SEDS | T, as the discrete DMP's; one K for the three targets' models | the same |

- **The score** is the task's. R and T: the runs that hold, the most first, then the
  median detour ratio of those that arrive, the smallest first. E: the runs that cycle,
  the most first, then the median curve RMS of those that cycle, the smallest first.
  A run holds and cycles as in reports 023, 025, and 027.
- **The chosen setting** is the best. Settings that score alike are taken in the grid's
  order, the fewest basis functions or components first.
- **S has no search:** it uses R's and E's chosen DMPs.
- **Variant (b).** Variant (a) of a DMP fails for a task if its chosen setting does not
  pass every run of its search. Variant (b) is then searched on the same runs and grid
  without α_e, and it runs in every scenario of that task, beside variant (a). Both are
  reported.

## The scenarios

Each scenario is its report's, from the same starts, for as long, with the same
disturbances and changes of context. Every run has the ESN, the replay, and the
baselines as its arms. The ESN's runs repeat its report's, which the simulation makes
alike; any difference from the report is reported.

| Task | Scenario | Runs |
| --- | --- | --- |
| R | undisturbed | the nine takes' starts and the 36 unseen, 24 s (report 023's claims 1 to 4) |
| R | pushes | report 007's three pushes at their forces, at twice, and at four times, from the nine takes' starts, 60 s, the progress replay also run (report 023's claim 5, over 60 s) |
| T | undisturbed | the 27 takes' starts with their contexts and the 36 unseen with each of the three, 24 s (report 025's claims 1 to 3) |
| T | a change at rest | from each take's start with its target's context, the context changes at 16 s to each of the other two, 40 s (claim 4) |
| T | a change on the way | the same with the change at 4 s, 28 s (claim 5) |
| E | undisturbed | the eight starts on the curve, 120 s, and the 36 untaught, 60 s (report 027's claims 1 to 3) |
| E | pushes | the three pushes at 1, 2, and 4 times their forces, from the eight starts on the curve, 80 s (claim 4) |
| E | the block | the tip held for 3 s, from the eight starts on the curve, 60 s (claim 5) |
| S | the ellipse alone | the context ellipse from the eight starts on the curve and the 36 untaught, 60 s (report 028's claim 6, its ellipse part) |
| S | to the reach | the context ellipse, changed to reach at 16 s, from the eight starts on the curve, 40 s (claim 7) |
| S | to the ellipse | the context reach, changed to ellipse at 20 s, from the nine reach takes' starts, 60 s (claim 8) |
| S | back and forth | ellipse, reach at 16 s, ellipse at 36 s, reach at 76 s, from the eight starts on the curve, 100 s (claim 9) |

T and S have no pushes. The measures are their reports': a run holds, its detour ratio,
it cycles, its curve RMS and period, the joining time, after a change the time to arrive
or to join, the reference's fastest joint speed, and the largest joint torque. A run
passes if it does its task as its report's claim counts it: holds with the context reach
or at a target, ends within 20 mm of the target after arriving under pushes (023's
claim 5), cycles at the end with the ellipse; after the changes, as report 028 counts
them.

## The claims

Each claim compares the ESN with each baseline the task has, and with variant (b) where
it runs. The ESN passes in at least as many runs as the baseline:

1. **B1.** R, undisturbed: of the 45 runs.
2. **B2.** R, under the pushes: of the nine runs at each of the three sizes.
3. **B3.** T, undisturbed: of the runs to each of the three targets.
4. **B4.** T, the changes of context: of the 54 runs with the change at rest, and of the
   54 with the change on the way.
5. **B5.** E, undisturbed: of the eight runs from the starts on the curve, and of the 36
   from the untaught starts.
6. **B6.** E, disturbed: of the eight runs under the pushes at each size, and of the
   eight with the block.
7. **B7.** S: of the 44 runs with the ellipse alone, of the eight to the reach, of the
   nine to the ellipse, and of the eight back and forth. With the context reach alone:
   of the 45 runs from the nine takes' starts and the 36 unseen, 24 s, S's runs of
   report 028 against R's baselines' runs of B1, from the same starts.

## Reported, without a claim

- Each scenario's other measures, for every arm: the detour ratio, the curve RMS and the
  period, the joining time, the time to the new target or the curve after a change, the
  reference's fastest joint speed, and the largest joint torque; under the pushes and
  the block, how far the hand is sent and how long it takes to come back.
- **Fewer takes.** R's task with one, three, and six takes as report 023 chose them (take
  00; takes 00, 02, and 04; takes 00 to 05) and with all nine: the discrete DMP and SEDS
  with their settings chosen at nine takes, undisturbed, from the 36 unseen starts, 24 s.
  Beside them, report 023's runs of R's setting with as many takes (claim 7: seeds 1 to
  5). The DMP of a subset uses its nearest take; SEDS is fitted to the subset.
- **What each method is told.** For each task: the kind of model chosen by hand, the
  switch written by hand, the number of fitted parameters, and the time to fit.

## The configurations and commands

Added with the code, before any run.
