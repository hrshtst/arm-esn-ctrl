# 029 Closed-loop attractors: each ESN, with the arm, rests at its target or cycles on the ellipse from every start, and the context switches between attractors but does not blend them

**Summary.** Reports 023 to 028 showed four ESNs doing their tasks on the robot: one
target from many starts (R, report 023), three targets by context (T, report 025), the
ellipse taught by hand (E, report 027), and the reach and the ellipse by context (S,
report 028). This report reads each of them, with the arm in the loop, as one dynamical
system: the reservoir, the joint PD tracker, and the arm, sampled every 10 ms, with the
context held. It finds the system's fixed points and their stability, measures the
Lyapunov exponents along the ellipse, runs the robot from rest at 1,620 postures over
the workspace with each context, compares the system with the ESN on its own, and moves
the context step by step from one task to another. Nine claims were fixed before the
runs.

Eight claims hold and one fails in part. The findings:

- **Each reach is an attracting fixed point at its target (claims A1 to A3 hold).** R's
  system has two, one at each winding of joint 1 (114° and −246°), 3.2 and 5.9 mm from
  the target. Under each context, T's has one attracting fixed point, 2.9 to 3.5 mm from
  the named target, and none near the other two. S under the context reach has two, 4.2
  and 5.7 mm from the target.
- **The ellipse has no resting point (claim A4 holds).** E and S under the context
  ellipse each have one fixed point, inside the ellipse, with two unstable modes.
- **E's ellipse is an attracting cycle with a neutral phase (claim A5 holds for E).**
  Along the cycle, the largest Lyapunov exponent is −0.001 /s and the second −0.880 /s:
  a shift along the cycle neither grows nor decays, and a change across it decays with a
  time constant of about 1.1 s.
- **S's cycle fails the claim's threshold (claim A5 fails for S).** Its exponents are
  −0.030 and −0.237 /s, a ratio of 0.128 against the claim's 0.1. S's hand was still
  joining the curve during the first 7 s of the 20 counted periods.
- **From every start of the grid, each system does its task (claims A6 to A9 hold).** In
  all 11,340 runs, R and S under reach rest at the target, T rests at the target its
  context names, and E and S under ellipse cycle. No run rests at a target the context
  does not name, and none ends doing neither.
- **The arm changes little (step 4).** Every fixed point keeps its stability with the
  arm, and the slowest time constants with the arm and on the ESN's own differ by at
  most 13%, also at T's and S's leak rate of 0.17.
- **The context switches between the taught attractors and does not blend them (step 5).**
  At the contexts between two taught ones, the arm rests at postures no take reaches,
  hundreds of millimeters from every target, mostly with joint 2 beyond 180°. T's rest
  jumps; it does not move from one target to the next. S cycles only at the context
  ellipse itself.
- **From far starts, the first moment costs a large torque.** The median of each run's
  largest joint torque is 58 to 114 N m for the reaches and 255 and 309 N m for the
  ellipse, nearly all in the first 10 ms, when the reference jumps to the ESN's first
  output.

## 1. Question

1. **What has each ESN learned, read with the arm in the loop?** Where does the system
   rest, and does each rest attract?
2. **Is the ellipse an attracting cycle,** and is its phase neutral, as reports 026 and
   027 suggested ("the ESN keeps the place, not the time")?
3. **From where is each attractor reached?** Reports 023 to 028 ran from 36 to 45
   starts; here every posture of a grid over the workspace.
4. **What does the arm change,** against the ESN on its own?
5. **What does the context do between taught values?** Does it move an attractor, or
   switch between attractors?

## 2. Setup

The rule, the steps, and the claims are in the
[experiment's README](../../experiments/manual_demonstration_v2_closed_loop_attractors/README.md),
fixed before any run (commit `8961668`); the code and the configurations were added
before the runs (`e6eb14c`).

### The system

On the robot, the ESN is fed the arm's measured joint angles and its context, and joint
PD makes the arm follow the ESN's output. Sampled every 10 ms, the ESN and the arm are
one system, as in [report 020](../020-the-esn-and-the-robot-as-one-system/README.md): its
state is the reservoir's 800 values and the arm's two joint angles and two joint
velocities. With a context held, the system is autonomous. Its fixed points are the ESN's
own under that context, with the arm at rest at their postures. **The ESN on its own** is
the ESN fed its own output. Here "closed loop" means the loop through the arm.

### The ESNs

Each is its report's ESN #1, the first choice of its search's rule, as trained there:

| | R | T | E | S |
| --- | --- | --- | --- | --- |
| Report | 023 | 025 | 027 | 028 |
| Task | one target from many starts | three targets by context | the ellipse | the reach and the ellipse by context |
| Leak rate | 0.055 | 0.17 | 0.055 | 0.17 |
| Spectral radius | 1.2 | 1.05 | 1.05 | 1.65 |
| Input scaling | 1 | 1 | 0.5 | 0.22 |
| Ridge | 1 | 10 | 10 | 10 |
| Seed | 4 | 1 | 1 | 4 |
| Training | teacher forcing on the nine reach takes | on the 27 takes, nine to each target, each with its target's context | on the one take of the ellipse by hand | on the nine reach takes (context reach) and the take of the ellipse (context ellipse) |

Fixed for all: 800 tanh neurons, sparsity 0.05, a bias per neuron drawn uniformly from
[−1, 1], a context scale of 1, no training noise, a 1 s warm-up on the held start
posture, and a 10 ms period. The input is the arm's two joint angles, each normalized by
the training takes' range of it, and the context.

### The robot, the tracker, and the outcomes

- **The robot** is the two-link arm without joint limits of reports 023 to 028, in a
  plane without gravity, simulated every 2 ms.
- **The tracker** is report 017's: joint PD at ω = 20 rad/s and a damping ratio of 0.4,
  given the reference's velocity, its torque computed every 10 ms and held.
- **A run rests at a target** if, at its end, the hand is within 20 mm of it and the
  joints move slower than 0.5 °/s over the last second. **It cycles** if, over its last
  five taught periods, the hand goes around the ellipse's center four to six times with
  a curve RMS of at most 20 mm (report 026's measure). Otherwise it does neither.
- **The two windings,** joint 1 at 114° and at −246°, are one posture of the arm and two
  inputs to the ESN. The outcomes are read from the hand, so they count as one. Which
  winding a run ends at is reported, not claimed.

### The steps

1. **The fixed points** under each context, sought by Newton's method from the
   reservoir's states at the start and the end of step 3's runs. At each, the
   eigenvalues of the system's Jacobian tell whether it attracts.
2. **The cycle:** for E, and for S under ellipse, a run from the take's own start on the
   curve, 10 s and then 20 taught periods of 5.118 s. Over those periods, the ten
   largest Lyapunov exponents, by the QR method, the basis turned through the first 10 s
   without counting.
3. **From rest anywhere:** each of the seven pairs of an ESN and a context from rest at
   a grid every 10°, joint 1 from −270° to 170° and joint 2 from −180° to 170°, 1,620
   starts, for 60 s each. Joint 1 spans −251° to 174° over all takes, so the grid covers
   both windings of every taught posture.
4. **The arm's part:** steps 1 and 2 also on the ESN on its own.
5. **The context as a parameter:** the context moved along a straight line from one
   taught value to another in 20 steps, held at each; at each step the fixed point
   continued by Newton's method and a 60 s run from where the previous step's run ended.
   S from reach to ellipse and back; T from A to B, B to C, and C to A.

### The claims

Fixed before the runs. A1 to A4 are tested by step 1, A5 by step 2, A6 to A9 by step 3.

1. **A1.** R's system has an attracting fixed point whose hand is within 20 mm of the
   target.
2. **A2.** Under each of A, B, and C, T's system has an attracting fixed point within
   20 mm of the target the context names, and none within 20 mm of either other target.
3. **A3.** Under the context reach, S's system has an attracting fixed point within
   20 mm of the target.
4. **A4.** None of the fixed points found for E, or for S under the context ellipse,
   attracts with the arm.
5. **A5.** For E and for S under ellipse, the second Lyapunov exponent is negative and
   the largest is smaller in size than a tenth of the second's.
6. **A6.** From every start, R rests at the target.
7. **A7.** Under each of A, B, and C, no run of T rests at a target the context does not
   name.
8. **A8.** From every start, E cycles.
9. **A9.** From every start, S rests at the target under reach and cycles under ellipse.

### Reproducing the results

The configurations are in
[`manual_demonstration_v2_closed_loop_attractors`](../../experiments/manual_demonstration_v2_closed_loop_attractors/README.md),
written below as `$D`. Every run's commit is in its `run.toml`.

| Step | Run | Command | Commit |
| --- | --- | --- | --- |
| 3 | `20261212-060433-starts` | `uv run python experiments/attractor_starts.py $D/starts.toml --workers 30` | `e6eb14c` |
| 1, 4 | `20261212-081510-fixed_points` | `uv run python experiments/attractor_fixed_points.py $D/fixed_points.toml --workers 30` | `a49b15d` |
| 2, 4 | `20261212-083218-exponents` | `uv run python experiments/attractor_exponents.py $D/exponents.toml --workers 30` | `a49b15d` |
| 5 | `20261212-083639-continuation` | `uv run python experiments/attractor_continuation.py $D/continuation.toml --workers 30` | `7278904` |
| | [`summary`](results/summary) | `uv run python reports/029-closed-loop-attractors/make_figures.py` | |

- **Running time** with 30 workers: step 3 about 2 h, step 1 17 min, step 2 4 min, and step
  5 a few minutes.
- **What is kept here:** each run's configuration and run record, its tables, and the
  small arrays of steps 1, 2, and 5. Step 3's runs (1.1 GB) stay in the storage root,
  where [`make_figures.py`](make_figures.py) reads them. It prints every table of
  Section 3.

## 3. Results

### 3.1 The fixed points (claims A1 to A4 hold)

![The eigenvalue moduli at each fixed point](results/summary/spectra.png)

The fixed points found, with the arm at rest at their postures:

| Pair | Fixed point (joint 1, joint 2) | Its hand from the target | With the arm | Slowest time constant, with the arm and on its own (s) | Runs of step 3 that rest there |
| --- | --- | --- | --- | --- | --- |
| R | (113.7°, 74.7°) | 3.2 mm | attracts | 1.31, 1.30 | 377 |
| R | (−246.2°, 75.2°) | 5.9 mm | attracts | 2.05, 2.10 | 1,243 |
| R | three others | 0.87 to 1.14 m | 1 or 2 unstable modes | | 0 |
| T, A | (114.1°, 74.4°) | 2.9 mm from A | attracts | 2.81, 3.06 | 1,620 |
| T, A | two others | 0.54 m from A | 1 or 2 unstable modes | | 0 |
| T, B | (55.7°, 78.4°) | 3.4 mm from B | attracts | 1.38, 1.49 | 1,620 |
| T, C | (−24.0°, 114.8°) | 3.5 mm from C | attracts | 1.42, 1.45 | 1,620 |
| E | (56.8°, 102.9°) | inside the ellipse | 2 unstable modes | | 0 |
| S, reach | (114.2°, 74.5°) | 4.2 mm | attracts | 1.83, 1.62 | 1,002 |
| S, reach | (−246.5°, 75.2°) | 5.7 mm | attracts | 1.74, 1.67 | 618 |
| S, reach | (−205.4°, 152.0°) | 0.64 m | 1 unstable mode | | 0 |
| S, ellipse | (51.4°, 101.7°) | inside the ellipse | 2 unstable modes | | 0 |

- **Each reach rests at an attracting fixed point at its target.** R and S under reach
  have one at each winding. T's, under each context, is at the named target alone: no
  fixed point of T lies within 20 mm of a target its context does not name.
- **The other fixed points are saddles.** R's three lie 0.87 to 1.14 m from the target,
  with joint 2 folded at 125° to 158°; T's two under A lie beside each other, 0.54 m
  from A.
- **The ellipse's single fixed point lies inside the curve and repels,** by a pair of
  modes that turn as they grow: the structure of a cycle born around an unstable focus.
- **The slowest time constants are 1.3 to 3.1 s.** They set how slowly the hand settles
  at the end of a reach.

### 3.2 The cycle (claim A5 holds for E and fails for S)

![The exponents and the hand's paths over the counted periods](results/summary/exponents.png)

The ten largest Lyapunov exponents (/s) over the 20 counted periods:

| | λ1 | λ2 | λ3 | λ4 | \|λ1\|/\|λ2\| | Curve RMS (mm) |
| --- | --- | --- | --- | --- | --- | --- |
| E, with the arm | −0.0008 | −0.880 | −0.904 | −0.913 | 0.001 | 5.1 |
| E, on its own | −0.0013 | −0.776 | −0.779 | −0.988 | 0.002 | 12.0 |
| S, ellipse, with the arm | −0.030 | −0.237 | −1.138 | −1.241 | 0.128 | 4.1 |
| S, ellipse, on its own | −0.009 | −0.214 | −1.199 | −1.348 | 0.042 | 17.9 |

- **E's cycle attracts and its phase is neutral.** The largest exponent is zero to
  within 0.001 /s, and every other decays. This is why reports 026 and 027 saw the ESN
  keep the place and not the time: a push or a block shifts the hand along the cycle,
  and nothing pulls it back to its old schedule; a push off the cycle decays in about
  1.1 s (1/0.880).
- **S's cycle fails the threshold.** Its slowest decay across the cycle is 0.237 /s, a
  time constant of 4.2 s, and its largest exponent, −0.030 /s, is not small beside it.
  From the take's start, S's hand spirals onto the curve and is last more than 20 mm
  from it at 17.4 s, 7.4 s into the counted periods. Whether λ1 is nearer 0 over a
  later window was not tested.
- **On its own, each ESN cycles too,** with exponents close to those with the arm, but
  farther from the ellipse: 12.0 and 17.9 mm RMS, against 5.1 and 4.1 mm. With the arm
  in the loop, the hand draws the ellipse closer than the ESN does alone.

### 3.3 From rest anywhere (claims A6 to A9 hold)

![The outcome from each start](results/summary/outcomes.png)

Over the 1,620 starts of each pair, medians (the largest in parentheses):

| Pair | Outcome | By winding | Largest joint torque (N m) | End from the target or curve RMS (mm) | At the target or on the curve for good from (s) |
| --- | --- | --- | --- | --- | --- |
| R | rests at the target, 1,620 | −1: 1,243, 0: 377 | 67.1 (724.0) | 5.9 (5.9) | 11.1 (20.1) |
| T, A | rests at A, 1,620 | 0: 1,620 | 113.5 (1,001.9) | 2.9 (2.9) | 9.8 (18.2) |
| T, B | rests at B, 1,620 | 0: 1,620 | 99.4 (1,007.0) | 3.4 (3.4) | 8.4 (16.6) |
| T, C | rests at C, 1,620 | 0: 1,620 | 102.9 (982.4) | 3.5 (3.5) | 6.5 (14.5) |
| E | cycles, 1,620 | | 309.1 (1,361.3) | 5.1 (5.3) | 2.4 (8.9) |
| S, reach | rests at the target, 1,620 | −1: 618, 0: 1,002 | 58.0 (583.6) | 4.2 (5.7) | 10.3 (31.7) |
| S, ellipse | cycles, 1,620 | | 254.9 (800.2) | 4.1 (4.1) | 8.1 (13.9) |

![When each run is at its outcome for good](results/summary/settling.png)

- **Every run does what its context names.** All 11,340 end at the named attractor. The
  basins of these attractors, within the grid, are the whole workspace.
- **R and S under reach split the workspace between the two windings.** The border
  runs through joint 1 at about −90° to 0°: R ends at −246° from 77% of the starts, S
  from 38%. The two windings are one posture of the arm.
- **The first moment costs a large torque.** The largest torque comes in the first
  10 ms, where the reference jumps from the held start to the ESN's first output, and
  it fades within about 0.5 s. It is largest for the ellipse, whose one take teaches
  nothing about getting to the curve, as reports 026 and 027 found.
- **The slowest reaches take 14.5 to 31.7 s.** S's slowest, from (−50°, −130°), is 31.7 s.

Joint angles and torques over time, from the start nearest a take's start, from the
start farthest from every take's start, and the slowest run of each pair:

![R](results/summary/starts_R.png)

![T, context A](results/summary/starts_T_A.png)

![T, context B](results/summary/starts_T_B.png)

![T, context C](results/summary/starts_T_C.png)

![E](results/summary/starts_E.png)

![S, context reach](results/summary/starts_S_reach.png)

![S, context ellipse](results/summary/starts_S_ellipse.png)

The torque axes are cut above the largest torque after the first second; each column's
title gives the first second's peak. The runs of step 2, joint angles only:

![The cycle's runs](results/summary/cycle.png)

### 3.4 What the arm changes (step 4)

- **No fixed point changes its stability with the arm.** Every fixed point that
  attracts on its own attracts with the arm, and every unstable one has as many
  unstable modes.
- **The slowest time constants change by 13% at most:** R's 1.30 s on its own against
  1.31 s with the arm, T's under A 3.06 s against 2.81 s, S's under reach 1.62 against
  1.83 s. Report 020 found the arm turning some attracting fixed points unstable from a
  leak rate of 0.1 up. At T's and S's 0.17, it turns none of these.
- **On the cycle, the arm changes the exponents by 0.02 to 0.11 /s** and brings the hand
  nearer the ellipse (Section 3.2).

### 3.5 The context as a parameter (step 5)

![Along each line of contexts](results/summary/continuation.png)

- **Between taught contexts the arm rests where no take goes.** At every intermediate
  step of the five lines, the run ends doing neither: the arm rests, mostly at a fixed
  point that attracts, 0.17 to 1.5 m from every target. Many of those rests have joint 2
  beyond 180°, a fold no take shows.
- **T's rest jumps between targets.** From A to B, the rest leaves A at the first step
  (s = 0.05) and sits near (0.6, 0.65) m, beside neither target, until B's own context.
  From B to C, B's fixed point loses its stability at s = 0.10 and the arm rests near
  (−0.5 to −0.8, −0.5 to 0) m and then (0.6, 0.65) m. No line moves the rest from one target to the
  next.
- **S cycles only at the context ellipse.** From reach to ellipse the arm rests, at
  s = 0.85 to 0.95 inside the ellipse, 15 to 67 mm RMS from it, and cycles only at
  s = 1. From ellipse to reach, the cycle ends at the first step.
- **Both directions visit the same rests.** S's lines from reach to ellipse and back end
  at the same postures at many steps: the rest at each context is set by the context,
  and seldom by where the arm came from.
- **The continuation follows no single branch.** The fixed point found at a step is
  often another than the run ends at, at s = 0.90 on S's line Newton's method found
  none, and on T's line from C to A it ends at A's saddle while the run rests at A. The
  fixed-point columns of the printed tables are read with this in mind.

Joint angles and torques at s = 0, 0.5, and 1 of each line:

![S, from reach to ellipse](results/summary/line_S_reach_to_ellipse.png)

![S, from ellipse to reach](results/summary/line_S_ellipse_to_reach.png)

![T, from A to B](results/summary/line_T_A_to_B.png)

![T, from B to C](results/summary/line_T_B_to_C.png)

![T, from C to A](results/summary/line_T_C_to_A.png)

## 4. Observations

- **What each ESN learned is an attractor of the closed loop, of the kind its task
  needs.** A reach is a fixed point at the target whose basin covers the workspace; the
  ellipse is a cycle that attracts with a neutral phase, around an unstable fixed point.
  No task-specific structure was built in: the same network and training give both kinds.
- **The neutral phase explains the ellipse's behaviour under disturbances.** Reports 026
  and 027 found the hand rejoining the curve after a push and going on behind its
  undisturbed run. A cycle with one zero exponent and the rest negative does exactly
  that.
- **The context selects an attractor; it does not interpolate.** The taught contexts
  give the taught attractors. Between them the system has other attractors, rests at
  postures no take shows. A context is therefore a label, not a coordinate: what it
  names is only what was taught.
- **The arm keeps the ESN's attractors at these four settings.** The closed-loop
  attractors are, to within 13% in their slowest rates, the ESN's own. The arm brings the
  cycle nearer the taught ellipse.
- **The ESN tells the two windings apart.** For R and S, a large share of the workspace
  rests at −246°. For the arm the two are one; for a robot with joint limits or cables
  they would not be.
- **Limits.**
  - One reservoir per task, one tracker, one simulated arm without gravity, noise, or
    joint limits.
  - The fixed points are those Newton's method found from the runs' states; others may
    exist. The grid's runs found no attractor that the fixed points miss.
  - A5's window for S included part of the approach to the curve.
  - This analysis has no replay arm: the comparison is between the system with the arm
    and the ESN on its own.
  - Step 5 holds each context for 60 s from where the previous step ended; its rests
    depend on that path.

## 5. Next steps

Proposals; none is started.

1. **S's exponents over a later window,** for example from 30 s, to see whether λ1 is
   near 0 once the hand is on the curve. This would be a measure added after the claim,
   and the claim stays failed as stated.
2. **Stage B of the paper's plan:** the DMP and SEDS baselines, as agreed.
