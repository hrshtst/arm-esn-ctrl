# Manual-demonstration closed-loop attractors, v2

The four ESNs of the multi-task study, one for each task, read as dynamical systems with
the arm in the loop: where they rest, whether the ellipse is an attracting cycle, from
where each attractor is reached, what the arm changes, and how the attractors change
with the context. This is the analysis of the planned paper on closed-loop neural
attractors learned from demonstration. Results: report 029, when it is written.

**The closed loop.** On the robot, the ESN is fed the arm's measured joint angles and its
context, and joint PD, its torque computed every 10 ms and held, makes the arm follow the
ESN's output. Sampled every 10 ms, the ESN and the arm are one system, as in
[report 020](../../reports/020-the-esn-and-the-robot-as-one-system/README.md): its state
z = (x, q, q̇) holds the reservoir's 800 values and the arm's two joint angles and two
velocities ([`RobotLoop`](../../src/arm_esn_ctrl/dynamics.py)). With a context held, the
context is a constant input, and the system is autonomous. Its fixed points are the
ESN's own under that context, the arm at rest at their postures. **The ESN on its own**
is the ESN fed its own output ([`ClosedLoop`](../../src/arm_esn_ctrl/dynamics.py), whose
name in the code means that loop). Here "closed loop" means the loop through the arm, and
the ESN fed its own output is "the ESN on its own".

- **The ESNs,** each its report's ESN #1, the first choice of its search's rule, as
  trained there:
  - **R,** one target from many starts (report 023): leak rate 0.055, spectral radius
    1.2, input scaling 1, ridge 1, seed 4
    (`results/manual_demonstration_v2_many_starts/20261118-003541-esn1_lr0.055_sr1.2_is1_ridge1_seed4`);
  - **T,** three targets by context (report 025): leak rate 0.17, spectral radius 1.05,
    input scaling 1, ridge 10, seed 1
    (`results/manual_demonstration_v2_targets/20261119-000048-esn1_lr0.17_sr1.05_is1_ridge10_seed1`);
  - **E,** the ellipse taught by hand (report 027): leak rate 0.055, spectral radius
    1.05, input scaling 0.5, ridge 10, seed 1
    (`results/manual_demonstration_v2_periodic/20261119-124535-esn1_lr0.055_sr1.05_is0.5_ridge10_seed1`);
  - **S,** the reach and the ellipse by context (report 028): leak rate 0.17, spectral
    radius 1.65, input scaling 0.22, ridge 10, seed 4
    (`results/manual_demonstration_v2_reach_and_ellipse/20261119-222323-esn1_lr0.17_sr1.65_is0.22_ridge10_seed4`).
- **The contexts:** R and E have none. T has A, B, and C, and S has reach and ellipse,
  each held for a whole run unless step 5 says otherwise. Seven pairs of an ESN and a
  context in all.
- **The robot** is the two-link arm without joint limits of reports 023 to 028
  (`reach_manual_v2_no_limits.toml`), simulated every 2 ms.
- **The tracker** is report 017's: joint PD at ω = 20 rad/s and ζ = 0.4, given the
  reference's velocity, its torque computed every 10 ms and held, with the gains of
  reports 023 to 028.

**The two windings.** Without joint limits, joint 1 at 114° and at −246° is one posture
of the arm, and two of the nine reach takes end at −246°. The ESN is fed the joint
angles, so to the ESN they are two postures. Here they count as one: every outcome is
read from the hand, and a fixed point's place is its hand's distance from a target.
Which winding a fixed point or a run ends at is reported, not claimed.

**The outcomes of a run,** read from the hand, as in reports 023 to 028:

- **it rests at a target** if, at the run's end, the hand is within 20 mm of that target
  and the joints move slower than the rest speed of report 020's runs from rest;
- **it cycles** if it cycles by report 026's measure over the last five taught periods
  of the ellipse: four to six turns about the ellipse's center and a curve RMS of at most
  20 mm;
- **otherwise neither.**

Every step and claim below is fixed before its runs.

## Step 1: the fixed points under each context

For each pair of an ESN and a context, Newton's method seeks a fixed point of the ESN on
its own, that context held, from the reservoir's states along step 3's runs: at the start
of the task and at the end of each run. Fixed points closer than a set distance are one.
At each, the arm at rest at its posture, the eigenvalues of the closed loop's Jacobian
tell whether it attracts (every modulus below 1), and how fast: the slowest mode's time
constant. Each fixed point is reported with its posture, its hand's distance from each
target, and the number of runs that end at it.

The claims:

1. **A1.** R's closed loop has an attracting fixed point whose hand is within 20 mm of
   the target.
2. **A2.** Under each of the contexts A, B, and C, T's closed loop has an attracting fixed
   point whose hand is within 20 mm of the target the context names, and none whose hand
   is within 20 mm of either other target.
3. **A3.** Under the context reach, S's closed loop has an attracting fixed point whose
   hand is within 20 mm of the target.
4. **A4.** None of the fixed points found for E, or for S under the context ellipse,
   attracts with the arm.

## Step 2: the cycle

For E, and for S under the context ellipse: a run of the robot from the first start on
the curve of report 027, for 20 taught periods after the first 10 s. Along it, the
largest ten Lyapunov exponents of the closed loop, by the QR method over the Jacobians of
every step, the arm's joint angles and velocities weighed as in report 020. An exponent
r means a small change grows as exp(r t): negative ones decay.

The claim, for each of the two:

5. **A5.** The second exponent is negative, and the largest is smaller in size than a
   tenth of the second's: a shift along the cycle neither grows nor decays, and a change
   across it decays. The cycle attracts, and its phase is neutral.

## Step 3: from rest anywhere, on the robot

For each pair of an ESN and a context, the robot from rest at every posture of a grid,
the arm held there through the ESN's 1 s warm-up, for 60 s. The grid takes joint 1 from
−270° to 170° and joint 2 from −180° to 170°, every 10°: 45 × 36 = 1,620 starts. Joint 1
spans −251° to 174° over all takes of the four ESNs, so the grid covers both windings of
every taught posture.

The claims:

6. **A6.** From every start, R rests at the target.
7. **A7.** Under each of the contexts A, B, and C, no run of T rests at a target the
   context does not name. How many rest at the named target is reported.
8. **A8.** From every start, E cycles.
9. **A9.** From every start, S rests at the target under the context reach and cycles
   under the context ellipse.

## Step 4: what the arm changes

Measured, not claimed. At each fixed point of step 1, the eigenvalues with the arm
against those of the ESN on its own: whether it attracts in each, and the slowest
mode's time constant. For the cycle of step 2, the same exponents along a run of the
ESN on its own from the same start, against the closed loop's. Report 020 found that the
arm changes almost nothing at a leak rate of 0.03 and turns some attracting fixed points
unstable from 0.1 up. R and E have 0.055, T and S 0.17.

## Step 5: the context as a parameter

Measured, not claimed. The context is moved in 20 equal steps along a straight line
between two contexts, and held at each step:

- **S,** from reach to ellipse, and back from ellipse to reach;
- **T,** from A to B, from B to C, and from C to A.

At each step, the fixed point is continued by Newton's method from the step before, from
the target's fixed point of step 1 at the first, and its eigenvalues with the arm are
computed. The robot runs for 60 s from the state the previous step's run ended in, from
the first step's attractor at the first, and its outcome is read as above. For T, the
hand's place at rest is also reported. This shows where a rest loses its stability and
a cycle appears, whether the two overlap, and whether T's rest moves from one target to
the next or jumps.

## The commands

The configurations and their commands are added with the code, before any run. The
steps run in the order 3, 1, 2, 5: step 1 seeks its fixed points from step 3's states,
and step 5 starts from step 1's fixed points and step 2's cycle. A configuration that
reads an earlier step's run names it in `[runs]`, set when that step has run. Step 4 is
printed by steps 1 and 2.

| Step | Configuration | What it runs |
| --- | --- | --- |
| 3 | `starts.toml` | each of the seven pairs from rest at the 1,620 postures of the grid for 60 s on the robot, the outcome of each run read from the hand, and the reservoir's state at the start of the task and the system's state at the run's end kept ([`attractor_starts.py`](../attractor_starts.py)); about 1.5 hours with 30 workers |
| 1 | `fixed_points.toml` | for each pair, Newton's method from step 3's states, fixed points within 10⁻⁶ of each other one; at each, the eigenvalues with the arm and on its own ([`attractor_fixed_points.py`](../attractor_fixed_points.py)); about 10 minutes |
| 2 | `exponents.toml` | E, and S under the context ellipse, from the take's own start on the curve, the first of report 027's starts, for 10 s and 20 taught periods; the ten largest Lyapunov exponents over those periods with the arm, and on its own along its own run from the same start ([`attractor_exponents.py`](../attractor_exponents.py)); about 5 minutes |
| 5 | `continuation.toml` | the five lines of 20 steps, the first context held at step 0, the fixed point continued and a 60 s run on the robot at each step ([`attractor_continuation.py`](../attractor_continuation.py)); about 5 minutes, a process per line |

```bash
uv run python experiments/attractor_starts.py experiments/manual_demonstration_v2_closed_loop_attractors/starts.toml --workers 30
uv run python experiments/attractor_fixed_points.py experiments/manual_demonstration_v2_closed_loop_attractors/fixed_points.toml --workers 30
uv run python experiments/attractor_exponents.py experiments/manual_demonstration_v2_closed_loop_attractors/exponents.toml --workers 30
uv run python experiments/attractor_continuation.py experiments/manual_demonstration_v2_closed_loop_attractors/continuation.toml --workers 30
```

How the steps read what the plan above leaves open:

- **A fixed point's runs.** A run ends at a fixed point if its joints move slower than
  the rest speed at its end and Newton's method reaches that fixed point from its end
  state.
- **The exponents** are measured by the QR method, its basis at first the state's first
  ten values. The basis is carried along the run from its start: over the first 10 s,
  as the run settles onto the cycle, it turns toward the changes that grow the most,
  and nothing is summed; the logarithms are summed over the 20 taught periods alone.
- **Step 5's steps.** The first context is held at step 0 and the second at step 20: 21
  contexts. The continuation starts, under the first context, from step 1's fixed point
  whose hand is nearest the line's target: the first context's own for T, the target of
  the reach for S, under the context ellipse too. The first run starts from that fixed
  point, the arm at rest at its posture, if it attracts with the arm, and otherwise from
  step 2's last state, on the cycle. Each step's run is the system's map iterated, as
  report 020 checked it against the robot's runs, so that it starts from a state of the
  reservoir and the arm. If Newton's method does not converge at a step, the next
  starts from the last fixed point found.
