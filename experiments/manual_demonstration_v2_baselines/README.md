# Manual-demonstration baselines, v2: DMP and SEDS

The four ESNs of the multi-task study, one for each task, against two standard ways of
learning a motion from demonstrations as a dynamical system: the dynamic movement
primitive (DMP) and the stable estimator of dynamical systems (SEDS). Each baseline takes
the ESN's place as the reference generator, with the same takes, tracker, period,
starts, and disturbances. This is the second analysis of the planned paper on closed-loop
neural attractors learned from demonstration, after
[the closed-loop attractors](../manual_demonstration_v2_closed_loop_attractors/README.md)
(report 029). Results: [report 030](../../reports/030-dmp-and-seds-baselines/README.md).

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

*Added after the searches had run:* variant (a) of the discrete DMP failed R's and T's
searches, and the rhythmic DMP passed E's. So variant (b) of the discrete DMP runs as a
second DMP arm, `dmp_b` (the `[dmp_b]` table of the configurations), beside variant (a)
in every scenario of R and T, and in S's, where it is R's discrete DMP (b) under the
context reach and E's rhythmic DMP (a) under the context ellipse.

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

### The searches' outcome

Added after the searches, 2026-12-12. Each run is in the storage root under
`results/manual_demonstration_v2_baselines/`.

| Baseline | Run | Chosen | Its runs that pass | Median detour ratio or curve RMS |
| --- | --- | --- | --- | --- |
| R, discrete DMP (a) | `20261212-221239-r_dmp_search` | N 30, K 450, α_e 1000 | 39 of 45 | 1.058 |
| T, discrete DMP (a) | `20261212-222106-t_dmp_search` | N 10, K 450, α_e 1000 | 126 of 135 | 1.081 |
| E, rhythmic DMP (a) | `20261212-224623-e_dmp_search` | N 100, α_z 10, α_e 1000 | 44 of 44 | 10.23 mm |
| R, SEDS | `20261212-230114-r_seds_search` | K 6 | 45 of 45 | 1.098 |
| T, SEDS | `20261212-230537-t_seds_search` | K 6 | 126 of 135 | 1.029 |
| R, discrete DMP (b) | `20261212-233243-r_dmp_b_search` | N 100, K 150 | 0 of 45 | 1.032 |
| T, discrete DMP (b) | `20261212-233925-t_dmp_b_search` | N 30, K 450 | 2 of 135 | 1.050 |

- **Variant (a) of the discrete DMP fails on R and on T,** so variant (b) was searched.
  The six runs of R's chosen setting that fail all arrive, leave the 20 mm within the
  2 s after, and end within 13 mm of the target.
- **Variant (b) does not reach the target with this tracker.** Its reference is the
  arm's posture advanced by the DMP for one 10 ms period from the arm's own state, so
  it leads the arm by little more than the arm's own motion over 10 ms, and the
  tracker turns little of it into acceleration. The arm creeps, while the phase runs
  on without the arm and falls to 1% at the take's length. In a dry run from R's
  starts its hand moved at 0.04 m/s at most. Its chosen settings are those the rule
  gives, by the detour ratio of the runs that arrive, and it runs in the scenarios as
  the rule says.
- **E's rhythmic DMP:** every setting cycles in all 44 runs, so the curve RMS decides;
  N 100 and N 30 differ by 0.001 mm.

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

Added with the code, before any run. The searches run first, one after another; the
setting each chooses is then written into the scenarios' and the fewer takes' runs,
which hold the grid's first setting until then, each marked as set from its search's
run. *Added after the searches had run:* the settings they chose, each marked by the
run that chose it, and variant (b)'s configurations: its two searches, its arm in R's,
T's, and S's scenarios, and its fewer takes' runs.

- **The searches** run with [`sweep_baselines.py`](../sweep_baselines.py). Each copies
  its task's last search step's takes, tracker, starts, length, and score (its
  `[demonstrations]`, `[tracker]`, `[evaluation]`, and `[ranking]`), and keeps the
  ESN's period and warm-up (`[reference]`). `[baseline]` names the baseline, and
  `[sweep]` its grid, the fewest basis functions or components first, so that the
  settings that score alike are taken in that order. Each writes `scores.csv`, the
  best first, `runs.csv`, and `sweep.csv`.
- **The scenarios** run with [`robot_esn.py`](../robot_esn.py). Each is its report's
  configuration of ESN #1, the same file but for the baselines' tables, `[dmp]` and
  `[seds]`, each of which adds its arm: the baseline is fitted at the start of the run
  to the takes the ESN was trained on, which its run's `config.toml` names, and runs
  beside the ESN, the replay, and, under R's pushes, the progress replay. Its rows in
  `metrics.csv` and its lines in the figures over time are the other arms'. Its task
  follows the context, as the ESN's does, so after a change of context its runs are
  measured as the ESN's are. S's runs with the context ellipse alone set
  `start_tasks = ["ellipse"]` in `[evaluation]`: its runs with the context reach alone
  are R's. S has no `[seds]`: SEDS has no model of the ellipse, and every one of S's own
  runs has the context ellipse in it.
- **The fewer takes' runs** run with `sweep_baselines.py`, one setting each: the
  setting chosen at nine takes, fitted to report 023's takes for one, three, six, and
  nine takes (`manual_demonstration_v2_many_starts/takes1.toml` to `takes9.toml`),
  undisturbed, from the 36 unseen starts alone. The ESN's runs beside them are report
  023's runs of those configurations, from the same starts, read from their `runs.csv`;
  no ESN is run again.
- **Variant (b)**, the discrete DMP fed the arm's state, is the configurations'
  `feedback = "state"` in a discrete DMP's table, variant (a) being
  `feedback = "phase_stopping"` with its `alpha_e`. It is built for the discrete DMP
  alone, which failed its searches; the rhythmic DMP passed its search.
- **Fixed in every configuration**, as the sections above fix them, and the same in
  all of a baseline's (`tests/test_baselines_configs.py`): the discrete DMP's phase
  falling to 1% at the take's end (`phase_end = 0.01`, α_s = ln 100) and the rhythmic
  DMP's h = 2.5 N (`width_factor`), both integrated in Euler steps of 1 ms (`step`);
  SEDS's ε = 10⁻⁶, its k-means from seed 0 for at most 300 steps, its EM adding 10⁻⁶ to
  the covariances' diagonals and stopping at a gain below 10⁻⁸ or after 500 steps, and
  L-BFGS for at most 10,000 steps. The forms are the code's
  ([`dmp.py`](../../src/arm_esn_ctrl/dmp.py),
  [`seds.py`](../../src/arm_esn_ctrl/seds.py)): D = 2√K, β_z = α_z / 4, the discrete
  DMP's widths h_i = 1 / (c_{i+1} − c_i)², the last's as the one before, and each A_k
  starting from its component's regression, its symmetric part's eigenvalues held at
  or below −10⁻³. The rhythmic DMP starts at the phase of the sample nearest the start
  posture of the mean of the resampled taught loops.

The times are estimates from shortened dry runs, scaled to the full runs; the scenarios run one process each.

| Claim | Configuration | What it runs |
| --- | --- | --- |
| search | `r_dmp_search.toml` | R's discrete DMP, the 27 settings of the grid, each from the nine takes' starts and the 36 untaught, 24 s, 45 runs a setting; about 5 minutes with 30 workers |
| search | `t_dmp_search.toml` | T's discrete DMP, the 27 settings, each with each target's context from its nine takes' starts and the 36 untaught, 24 s, 135 runs a setting; about 20 minutes with 30 workers |
| search | `e_dmp_search.toml` | E's rhythmic DMP, the 27 settings, each from the eight starts on the curve and the 36 untaught, 40 s, 44 runs a setting; about 8 minutes with 30 workers |
| search | `r_seds_search.toml` | R's SEDS, the five numbers of components, takes 03 and 04 shifted a turn up, each from the nine takes' starts and the 36 untaught, 24 s; about 10 minutes with 30 workers |
| search | `r_dmp_b_search.toml` | R's discrete DMP fed the arm's state, variant (b), the 9 settings of the grid without α_e, on r_dmp_search.toml's runs; about 3 minutes with 30 workers |
| search | `t_dmp_b_search.toml` | T's discrete DMP fed the arm's state, the 9 settings, on t_dmp_search.toml's runs; about 7 minutes with 30 workers |
| search | `t_seds_search.toml` | T's SEDS, a model for each target with the same number of components, the five numbers, each with each target's context from its nine takes' starts and the 36 untaught, 24 s; about 30 minutes with 30 workers |
| B1, B7 | `r_undisturbed.toml` | R: the ESN, the replay, the discrete DMP (a) and (b), and SEDS, undisturbed, from the nine takes' starts and the 36 unseen, 24 s; about 25 minutes |
| B2 | `r_pushes1x.toml`, `r_pushes2x.toml`, `r_pushes4x.toml` | R: the same and the progress replay, under report 007's pushes at their forces, at twice, and at four times, from the nine takes' starts, 60 s; about 20 minutes each |
| B3 | `t_undisturbed.toml` | T: the ESN, the replay, the discrete DMP (a) and (b), and SEDS, undisturbed, with each target's context from its nine takes' starts and from the 36 unseen, 24 s; about an hour and a quarter |
| B4 | `t_switch_to_a.toml`, `t_switch_to_b.toml`, `t_switch_to_c.toml` | T: the same, from each take's start with its target's context, changed at 16 s to A, B, or C, 40 s; about 20 minutes each |
| B4 | `t_switch_early_to_a.toml`, `t_switch_early_to_b.toml`, `t_switch_early_to_c.toml` | T: the same with the change at 4 s, 28 s; about 15 minutes each |
| B5 | `e_undisturbed.toml` | E: the ESN, the replay, and the rhythmic DMP, undisturbed, from the eight starts on the curve, 120 s; about 20 minutes |
| B5 | `e_untaught.toml` | E: the same from the 36 untaught starts, 60 s; about 30 minutes |
| B6 | `e_pushes1x.toml`, `e_pushes2x.toml`, `e_pushes4x.toml` | E: the same under report 007's pushes at 1, 2, and 4 times their forces, from the eight starts on the curve, 80 s; about 15 minutes each |
| B6 | `e_block.toml` | E: the same with the tip held from 10 s to 13 s, from the eight starts on the curve, 60 s; about 10 minutes |
| B7 | `s_ellipse.toml` | S: the ESN, the replay, and the DMP (a) and (b), with the context ellipse from the eight starts on the curve and the 36 untaught, 60 s; about an hour |
| B7 | `s_to_reach.toml` | S: the same with the context ellipse, changed to reach at 16 s, from the eight starts on the curve, 40 s; about 5 minutes |
| B7 | `s_to_ellipse.toml` | S: the same with the context reach, changed to ellipse at 20 s, from the nine reach takes' starts, 60 s; about 9 minutes |
| B7 | `s_back_and_forth.toml` | S: the same with the context ellipse, reach at 16 s, ellipse at 36 s, and reach at 76 s, from the eight starts on the curve, 100 s; about 13 minutes |
| fewer takes | `takes1_dmp.toml`, `takes3_dmp.toml`, `takes6_dmp.toml`, `takes9_dmp.toml` | R's discrete DMP of take 00, takes 00, 02, and 04, takes 00 to 05, and all nine, at the setting chosen at nine, from the 36 unseen starts, 24 s; about 4 minutes each with 30 workers |
| fewer takes | `takes1_dmp_b.toml`, `takes3_dmp_b.toml`, `takes6_dmp_b.toml`, `takes9_dmp_b.toml` | R's discrete DMP fed the arm's state, of the same takes, at the setting chosen at nine, from the 36 unseen starts, 24 s; about 4 minutes each with 30 workers |
| fewer takes | `takes1_seds.toml`, `takes3_seds.toml`, `takes6_seds.toml`, `takes9_seds.toml` | R's SEDS fitted to the same takes, at the number of components chosen at nine, from the 36 unseen starts, 24 s; about 4 minutes each with 30 workers |

```bash
uv run python experiments/sweep_baselines.py experiments/manual_demonstration_v2_baselines/<search>.toml --workers 30
uv run python experiments/robot_esn.py experiments/manual_demonstration_v2_baselines/<scenario>.toml
uv run python experiments/sweep_baselines.py experiments/manual_demonstration_v2_baselines/takes<n>_<baseline>.toml --workers 30
```
