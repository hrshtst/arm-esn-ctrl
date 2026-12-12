# 030 DMP and SEDS baselines: one ESN for each task passes as many runs as the baseline built for it, in every claim but one

**Summary.** Reports 023 to 028 trained four ESNs, one for each task. R reaches one target
from many starts (report 023). T reaches three targets by context (report 025). E draws
the ellipse taught by hand (report 027). S does the reach and the ellipse by context
(report 028). This report sets two standard ways of learning a motion from
demonstrations beside them, in each ESN's place as the arm's reference generator:

- **the dynamic movement primitive (DMP):** discrete for the reaches, rhythmic for the
  ellipse;
- **the stable estimator of dynamical systems (SEDS):** for the reaches only.

The baselines learn from the same takes and run with the same tracker, starts,
disturbances, and changes of context. Each baseline's settings were chosen by a small
search with its task's score. Seven claims, B1 to B7, were fixed before the runs
([the experiment](../../experiments/manual_demonstration_v2_baselines/README.md),
3371f0a). Each says that the ESN passes in at least as many runs as each baseline.

Six claims hold against every baseline. B7 fails against SEDS on one comparison. The
findings:

- **The standard DMP, with phase stopping (variant (a)), fails some reaches where the ESN
  does not (B1, B3, B4, B7).** On R's task it holds in 38 of 45 runs undisturbed, against
  the ESN's 45. On T's it holds in 42, 41, and 43 of 45 for the three targets, against
  45 each. It also fails 2 of 54 changes of target on the way and 1 of 8 changes from
  the ellipse to the reach. Most of its failing runs reach the target but leave it again.
- **The DMP fed the arm's state (variant (b)) does not do the reaches with this tracker.**
  It holds in 0 of 45 runs on R's task and in 2 of 135 on T's. Its reference leads the
  arm by little more than the arm's own motion over 10 ms, so the arm creeps. Under the
  pushes the arm spins through whole turns.
- **SEDS does R's reach as well as the ESN, and T's less well.** It holds in 45 of 45 on
  R's task and passes every pushed run. On T's it holds in 38, 43, and 45 of 45; the
  seven failures to A all start at the far side of the workspace.
- **B7 fails against SEDS on the reach alone: 43 of 45 for S against 45 of 45.** S's two
  failing runs are the two of report 028's claim 6, which failed there too.
- **Under the pushes, every arm but DMP (b) passes every run.** On R's task the ESN,
  DMP (a), and SEDS each pass 9 of 9 at every size. On E's, the ESN and the rhythmic DMP
  each cycle in 8 of 8 under every push and under the block.
- **The ellipse is a tie (B5, B6).** The rhythmic DMP cycles in every run, as the ESN
  does, about 10.2 mm from the curve against the ESN's 5.1 mm.
- **With fewer takes, the ESN holds from more of the unseen starts than either
  baseline.** From one take, report 023's five ESNs of R's setting hold in 176 of 180
  runs (36 starts × 5 seeds). DMP (a) holds in 26 of 36, SEDS in 7 of 36. At nine takes,
  SEDS holds in 36 of 36 and the ESNs in 179 of 180.
- **The ESN does the four tasks with one kind of model and no switch written by hand.**
  The baselines need one model per take or per target, a kind chosen for each task, and,
  on S, a hand-written switch between a discrete and a rhythmic DMP. SEDS cannot learn
  the ellipse at all.

## 1. Question

1. **Does each ESN do its task as well as the standard method built for that task?** It
   is not expected to do better task by task: a DMP starts where the arm is by design,
   and SEDS's target is a globally stable attractor by construction.
2. **What does each baseline need to be told** that the ESN is not: the kind of model,
   the switch between kinds, and the takes it is fitted to?
3. **How do they compare with fewer takes?**

## 2. Setup

The experiment's README gives the rule in full. In short:

### The ESNs

Each is its report's ESN #1, as trained there. None is trained again. All have 800 tanh
neurons, sparsity 0.05, a bias, a ridge readout, a 1 s warm-up, and a 10 ms period. T
and S are fed the one-hot context at the scale 1.

| ESN | Task | Takes | Report | Leak rate | Spectral radius | Input scaling | Ridge | Seed | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R | one target from many starts | the nine reach takes | 023 | 0.055 | 1.2 | 1 | 1 | 4 | `manual_demonstration_v2_many_starts/20261118-003541-esn1_lr0.055_sr1.2_is1_ridge1_seed4` |
| T | three targets by context | 27 takes, nine to each target | 025 | 0.17 | 1.05 | 1 | 10 | 1 | `manual_demonstration_v2_targets/20261119-000048-esn1_lr0.17_sr1.05_is1_ridge10_seed1` |
| E | the ellipse | one take by hand, ten loops | 027 | 0.055 | 1.05 | 0.5 | 10 | 1 | `manual_demonstration_v2_periodic/20261119-124535-esn1_lr0.055_sr1.05_is0.5_ridge10_seed1` |
| S | the reach and the ellipse by context | R's nine and E's one | 028 | 0.17 | 1.65 | 0.22 | 10 | 4 | `manual_demonstration_v2_reach_and_ellipse/20261119-222323-esn1_lr0.17_sr1.65_is0.22_ridge10_seed4` |

**The robot** is the two-link arm without joint limits of reports 023 to 028, simulated
every 2 ms. **The tracker** is report 017's joint PD at ω = 20 rad/s and ζ = 0.4. It is
given the reference's velocity, and its torque is computed every 10 ms and held. Each
reference generator gives the posture for the next 10 ms.

### The baselines and their searches

All are fitted in joint space, to the takes' joint angles, as the ESN is.

- **Discrete DMP** (Hoffmann et al., 2009). One DMP is fitted to each take, and a run
  uses the DMP of the take that starts nearest.
  - Variant (a), phase stopping: the phase slows while the arm lags.
  - Variant (b), fed the arm's state: every 10 ms the DMP's state is set to the arm's.
    The rule required variant (b) only if variant (a) failed its search, and it did.
- **Rhythmic DMP** (Ijspeert et al., 2013). It is fitted to the taught loops of E's
  take, with phase stopping.
- **SEDS** (Khansari-Zadeh and Billard, 2011). It is fitted in joint space:
  - one model for R's task, one model for each of T's targets;
  - takes 03 and 04 shifted a whole turn, so that all of R's takes end at 114°;
  - fed the arm's posture every 10 ms, as the ESN is.
- **S** uses R's discrete DMP under the context reach and E's rhythmic DMP under the
  context ellipse, with the switch between them written by hand. S has no SEDS, since
  every one of its own runs has the ellipse in it.

Each search scored its task's runs from the takes' starts and the 36 untaught starts,
never from the unseen ones. It used the score of its report's last search step.

| Baseline | Search run | Grid | Chosen | Its runs that pass | Median detour ratio or curve RMS |
| --- | --- | --- | --- | --- | --- |
| R, discrete DMP (a) | `20261212-221239-r_dmp_search` | N 10, 30, 100; K 50, 150, 450; α_e 10, 100, 1000 | N 30, K 450, α_e 1000 | 39 of 45 | 1.058 |
| T, discrete DMP (a) | `20261212-222106-t_dmp_search` | the same | N 10, K 450, α_e 1000 | 126 of 135 | 1.081 |
| E, rhythmic DMP (a) | `20261212-224623-e_dmp_search` | N 10, 30, 100; α_z 10, 25, 50; α_e 10, 100, 1000 | N 100, α_z 10, α_e 1000 | 44 of 44 | 10.23 mm |
| R, SEDS | `20261212-230114-r_seds_search` | K 1, 2, 4, 6, 8 | K 6 | 45 of 45 | 1.098 |
| T, SEDS | `20261212-230537-t_seds_search` | the same | K 6 | 126 of 135 | 1.029 |
| R, discrete DMP (b) | `20261212-233243-r_dmp_b_search` | N and K as (a) | N 100, K 150 | 0 of 45 | 1.031 |
| T, discrete DMP (b) | `20261212-233925-t_dmp_b_search` | the same | N 30, K 450 | 2 of 135 | 1.050 |

No setting of the discrete DMP (a) passes every search run, on R's task or on T's. All
27 settings of the rhythmic DMP do.

### The scenarios and the claims

Each scenario is its report's, from the same starts, for as long, and with the same
disturbances and changes of context. Each run has the ESN, the replay, and the
baselines as its arms; under R's pushes it also has the progress replay. A run passes
as its report's claim counts it:

- **holds** at the target with the context reach or a target (023, 025);
- **under pushes,** arrives and ends within 20 mm of the target (023's claim 5);
- **cycles** at the end with the ellipse (027);
- **after a change of context,** as reports 025 and 028 count it.

The claims are listed in Section 3.

### What differs from the plan

- **Uncommitted changes in four runs.** Four scenario runs record uncommitted changes at
  59a7625: t_switch_early_to_a, _b, _c, and e_undisturbed. While they started, the
  experiment README's "searches' outcome" section was being committed as 4844da8. That
  commit changes the README alone, and the runs that started after it record 4844da8.
- **The ESN and replay rows repeat their reports' runs exactly.** In all 21 scenarios,
  every shared numeric column differs by 0.

### Reproducing the results

The commands are in
[the experiment's README](../../experiments/manual_demonstration_v2_baselines/README.md):
seven searches, 21 scenarios, and twelve fewer-takes runs. Its configurations are under
`experiments/manual_demonstration_v2_baselines/`. The runs are in the storage root under
`results/manual_demonstration_v2_baselines/`.

`uv run python reports/030-dmp-and-seds-baselines/make_figures.py` does three things:

- it copies the runs' records into `results/<run>/`;
- it prints every table below;
- it draws the figures into `results/summary/`.

The runs' console output, the only record of the fitted parameters and the fit times,
is copied in `results/logs/`.

## 3. Results

![The runs that pass, by claim, split, and arm](results/summary/passes.png)

### 3.1 R, undisturbed (claim B1 holds)

*B1: of R's 45 undisturbed runs (the nine takes' starts and the 36 unseen, 24 s), the
ESN passes in at least as many as each baseline.*

| Arm | Runs that hold | Median detour ratio | Median arrival (s) | Fastest reference joint speed (deg/s) | Largest torque (N m) |
| --- | --- | --- | --- | --- | --- |
| ESN | 45 of 45 | 1.050 | 7.77 | 165 | 8.6 |
| replay | 45 of 45 | 1.457 | 7.82 | 1904 | 57.6 |
| DMP (a) | 38 of 45 | 1.056 | 10.63 | 20 | 0.1 |
| DMP (b) | 0 of 45 | 1.039 (2 arrive) | 16.89 (2 arrive) | 17 | 0.0 |
| SEDS | 45 of 45 | 1.058 | 11.79 | 28 | 0.2 |

- **DMP (a)'s seven failures** start at unseen 4, 6, 12, 19, 25, 27, and 33. In the
  search, from the untaught starts, it failed six of 45. Six of the seven arrive, leave
  the 20 mm within the 2 s hold, and end 1.6 to 11.6 mm from the target. The seventh,
  from unseen 33, arrives at 23.0 s, too late to hold for 2 s within the 24 s.
- **DMP (b) creeps.** From take 00's start its joint 1 takes the whole 24 s to come
  near 114° (figure below).
- **The ESN's and the replay's largest torques come in the first moments,** when their
  reference jumps. A DMP and SEDS start at the arm, so theirs stay below 0.2 N m.

![R: joint angles and torques over time](results/summary/series_r.png)

*R's runs over time. Columns: undisturbed from take 00's start; undisturbed from unseen 4,
the first start where DMP (a) fails; and the pushes at 1, 2, and 4 times from take 00's
start. Each joint axis spans every arm but DMP (b), whose lines leave the axes where
noted.*

### 3.2 R, under the pushes (claim B2 holds)

*B2: of R's nine pushed runs at each size (report 007's three pushes at 1, 2, and 4
times their forces, 60 s), the ESN passes in at least as many as each baseline.*

| Arm | ×1 | ×2 | ×4 |
| --- | --- | --- | --- |
| ESN | 9 of 9 | 9 of 9 | 9 of 9 |
| replay | 9 of 9 | 9 of 9 | 9 of 9 |
| progress replay | 9 of 9 | 9 of 9 | 9 of 9 |
| DMP (a) | 9 of 9 | 9 of 9 | 9 of 9 |
| DMP (b) | 0 of 9 | 0 of 9 | 0 of 9 |
| SEDS | 9 of 9 | 9 of 9 | 9 of 9 |

How far each push sends the hand differs widely. The table gives the medians of the
largest distance from the taught path after each push, in mm, and the time from which
the hand stays in the goal for good:

| Arm | ×1: push 1, 2, 3 | ×2 | ×4 | In the goal for good from (s), ×1 / ×2 / ×4 |
| --- | --- | --- | --- | --- |
| ESN | 200, 348, 626 | 397, 400, 906 | 404, 372, 954 | 28.9 / 28.4 / 28.3 |
| replay | 28, 52, 99 | 58, 91, 203 | 115, 160, 364 | 15.8 / 15.8 / 16.0 |
| DMP (a) | 28, 61, 98 | 58, 103, 205 | 110, 153, 363 | 15.7 / 15.8 / 16.0 |
| SEDS | 683, 831, 698 | 523, 1170, 731 | 937, 1095, 775 | 34.4 / 32.5 / 27.3 |

- **DMP (a) and the replays hold the hand near the taught path.** Their reference waits
  and does not move with the pushed arm.
- **The ESN and SEDS are fed the arm's posture.** A push moves their reference with the
  arm, so the hand is sent far: in the figure above, the ESN's joint 1 goes round to
  −246°, the target's other winding.
- **DMP (b)** ends 650 to 930 mm from the target, its arm spinning.

### 3.3 T, undisturbed (claim B3 holds)

*B3: of T's undisturbed runs to each target (its nine takes' starts with its context and
the 36 unseen starts, 24 s; 45 runs a target), the ESN passes in at least as many as each
baseline.*

| Arm | To A | To B | To C |
| --- | --- | --- | --- |
| ESN | 45 of 45 | 45 of 45 | 45 of 45 |
| replay | 45 of 45 | 45 of 45 | 44 of 45 |
| DMP (a) | 42 of 45 | 41 of 45 | 43 of 45 |
| DMP (b) | 1 of 45 | 1 of 45 | 0 of 45 |
| SEDS | 38 of 45 | 43 of 45 | 45 of 45 |

- **SEDS's seven failures to A** are the unseen starts 6 to 12, along the row of joint 2
  at 60° with joint 1 from 132° round to −108°. From 6, 7, and 8 the arm arrives and
  leaves the 20 mm. From 10, 11, and 12 it arrives after 22 s, too late to hold for 2 s.
  From 9 it does not arrive and ends 60 mm away.
- **DMP (a)'s nine failures** are all from unseen starts, six of them from unseen 5, 7,
  or 9. Seven arrive and leave the 20 mm. Two, B from unseen 9 and 24, arrive after
  22 s.
- **The median detour ratios of the runs that arrive,** to A, B, and C:

  | Arm | To A | To B | To C |
  | --- | --- | --- | --- |
  | ESN | 1.034 | 1.029 | 1.076 |
  | DMP (a) | 1.082 | 1.085 | 1.066 |
  | SEDS | 1.016 | 1.048 | 1.067 |

![T: joint angles and torques over time](results/summary/series_t.png)

*T's undisturbed runs: to A, B, and C from each target's take 00's start, and to A from
unseen 6, where SEDS fails.*

### 3.4 T, the changes of context (claim B4 holds)

*B4: of the 54 runs with the context changed at rest (16 s), and of the 54 changed on the
way (4 s), the ESN passes in at least as many as each baseline.*

| Arm | At rest | On the way | Median arrival after the change, at rest / on the way (s) |
| --- | --- | --- | --- |
| ESN | 54 of 54 | 54 of 54 | 8.36 / 6.23 |
| DMP (a) | 54 of 54 | 52 of 54 | 7.20 / 13.03 |
| DMP (b) | 0 of 54 | 0 of 54 | 12.44 / 14.18 (1 and 4 arrive) |
| SEDS | 54 of 54 | 54 of 54 | 6.70 / 5.13 |

The replay does not follow the context and is not measured after a change.

- **DMP (a)'s two failures are both B → C, from takes 04 and 05.** In each, the new
  target's DMP starts from the old reference's posture and velocity, as written by hand.
- **The ESN's reference after a change is faster than the baselines'.** Its median
  fastest joint speed after the change is 82 deg/s, against 11 to 18 deg/s for DMP (a)
  and SEDS.

![T: the context changed at rest](results/summary/series_t_rest.png)

![T: the context changed on the way](results/summary/series_t_way.png)

### 3.5 E, undisturbed and disturbed (claims B5 and B6 hold)

*B5: of the eight runs from the starts on the curve (120 s), and of the 36 from the
untaught starts (60 s), the ESN passes in at least as many as the rhythmic DMP. B6: of
the eight runs under the pushes at each size (80 s), and of the eight with the block
(60 s), the same.*

| Arm | On the curve | Untaught | Pushes ×1 | ×2 | ×4 | Block |
| --- | --- | --- | --- | --- | --- | --- |
| ESN | 8 of 8 | 36 of 36 | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 |
| replay | 8 of 8 | 36 of 36 | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 |
| DMP (a) | 8 of 8 | 36 of 36 | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 |

Every arm passes every run, so how they cycle is compared by their medians:

| Arm | Curve RMS (mm) | Period (s) | Joining from untaught (s) | Push 2 ×4: off the curve (mm), back (s) | Block: off (mm), back (s) |
| --- | --- | --- | --- | --- | --- |
| ESN | 5.11 | 5.038 | 1.50 | 413, 3.67 | 24, 1.09 |
| replay | 11.03 | 5.052 | 0.21 | 275, 1.02 | 107, 39.44 |
| DMP (a) | 10.22 | 5.147 | 0.48 | 237, 0.26 | 18, 0.00 |

- **The ESN draws the curve closer.** The rhythmic DMP keeps its fitted loop, the mean of
  the taught loops resampled to one period, 10.2 mm RMS from the ellipse whatever the
  disturbance.
- **The rhythmic DMP returns sooner.** Phase stopping holds its reference while the arm
  is pushed, so the hand comes back within 0.3 s; the ESN's takes 2 to 4 s.
- **The ESN pays at untaught starts.** Its median largest torque is 107 N m, against 5 N m
  for the DMP, which starts at the arm.

![E: joint angles and torques over time](results/summary/series_e.png)

*E's runs: from the take's start undisturbed, under the pushes, and with the block; and
from untaught 14, the start whose replay torque is the median (report 027's rule).*

### 3.6 S (claim B7 fails against SEDS on the reach alone)

*B7: of the 44 runs with the ellipse alone, the eight to the reach, the nine to the
ellipse, and the eight back and forth, the ESN passes in at least as many as each
baseline. With the context reach alone, S's 45 runs of report 028 (the nine takes'
starts and the 36 unseen, 24 s) are set against R's baselines' runs of B1.*

| Arm | Ellipse alone | To the reach | To the ellipse | Back and forth | Reach alone |
| --- | --- | --- | --- | --- | --- |
| ESN (S) | 44 of 44 | 8 of 8 | 9 of 9 | 8 of 8 | **43 of 45** |
| replay | 44 of 44 | - | - | - | 45 of 45 |
| DMP (a) | 44 of 44 | 7 of 8 | 9 of 9 | 8 of 8 | 38 of 45 |
| DMP (b) | 44 of 44 | 0 of 8 | 9 of 9 | 0 of 8 | 0 of 45 |
| SEDS | - | - | - | - | **45 of 45** |

- **The claim fails against SEDS on the reach alone, 43 against 45.** It holds against
  DMP (a) and DMP (b) in all five comparisons.
- **S's two failing runs, from take 02 and unseen 7, are report 028's.** S failed its
  own claim 6 on them; the comparison here does not run S again.
- **DMP (a) fails one change to the reach,** from the start on the curve 6. Its switch
  starts the discrete DMP from the rhythmic one's posture and velocity.
- **DMP (b) passes wherever the ellipse is last** and fails wherever a reach is last.
  Under the ellipse it is E's rhythmic DMP (a).

| Arm | Ellipse alone: curve RMS (mm), joining (s) | To the reach: arrival after (s) | To the ellipse: joining after (s) | Largest torque, to the reach (N m) |
| --- | --- | --- | --- | --- |
| ESN (S) | 4.05, 2.45 | 14.18 | 7.92 | 26.1 |
| DMP (a) | 10.22, 0.44 | 10.04 | 0.30 | 0.4 |

The hand-written switch makes the DMP join the ellipse in 0.3 s after the change. The ESN
takes 7.9 s and passes through the change with a torque of up to 26 N m.

![S: joint angles and torques over time](results/summary/series_s.png)

*S's runs: the ellipse alone, to the reach, to the ellipse, and back and forth, from the
takes' starts.*

### 3.7 Fewer takes (reported, without a claim)

R's task from the 36 unseen starts, 24 s, with one take (00), three (00, 02, 04), six
(00 to 05), and nine. The baselines use the settings chosen at nine takes. The ESNs are
report 023's runs of R's setting with as many takes, seeds 1 to 5, each its own
reservoir, so 180 runs at each number of takes.

| Takes | ESN holds (of 180) | ESN by seed | DMP (a) holds | DMP (b) holds | SEDS holds | Median detour: ESN | DMP (a) | SEDS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 176 | 34, 36, 35, 36, 35 | 26 of 36 | 0 of 36 | 7 of 36 | 1.522 | 1.708 | 1.587 |
| 3 | 172 | 33, 34, 35, 35, 35 | 24 of 36 | 0 of 36 | 32 of 36 | 1.173 | 1.154 | 1.173 |
| 6 | 173 | 34, 35, 34, 36, 34 | 28 of 36 | 0 of 36 | 31 of 36 | 1.084 | 1.070 | 1.024 |
| 9 | 179 | 36, 36, 35, 36, 36 | 29 of 36 | 0 of 36 | 36 of 36 | 1.072 | 1.092 | 1.053 |

- **From one take,** each of the five ESNs holds from 34 to 36 of the 36 unseen starts.
  DMP (a) holds from 26, and SEDS, a single model of one take, from 7.
- **With three takes or more,** SEDS holds from 31 to 36 and DMP (a) from 24 to 29.
- **The baselines are one fit each,** not five, and their settings were chosen at nine
  takes, not at each number.

![Fewer takes](results/summary/takes.png)

### 3.8 What each method is told (reported, without a claim)

| Task | Method | Kind chosen by hand | Switch written by hand | Fitted parameters | Fit time (s) |
| --- | --- | --- | --- | --- | --- |
| R | ESN | none: one ESN | none | 1602 (readout 801 × 2) | not recorded |
| R | DMP (a) | discrete DMP, one for each take | none; the nearest take is chosen by rule | 540 | 0.0 |
| R | DMP (b) | the same, fed the arm's state | the same | 1800 | 1.2 |
| R | SEDS | a point attractor; takes 03 and 04 shifted a turn by hand | none | 59 | 72 |
| T | ESN | none: one ESN, the context as input | none | 1602 | not recorded |
| T | DMP (a) | discrete DMP, one for each take | on a change of target, the new target's nearest take's DMP | 540 | 0.1 |
| T | DMP (b) | the same, fed the arm's state | the same | 1620 | 0.2 |
| T | SEDS | one model for each target | the context chooses the model | 177 | 396 |
| E | ESN | none: one ESN | none | 1602 | not recorded |
| E | DMP (a) | rhythmic DMP | none | 200 | 0.9 |
| E | SEDS | cannot learn a cycle | - | - | - |
| S | ESN | none: one ESN, the context as input | none | 1602 | not recorded |
| S | DMP (a) | discrete DMP for the reach, rhythmic for the ellipse | between the two kinds | 740 | 2.0 |
| S | DMP (b) | discrete DMP (b) for the reach, rhythmic (a) for the ellipse | between the two kinds | 2000 | 10.8 |
| S | SEDS | cannot learn the ellipse | - | - | - |

- **The ESN's reservoir is drawn at random and not fitted.** Only its readout is fitted,
  by ridge regression, at the same size for every task.
- **The fit times** are medians over each task's scenarios, each fitted at its run's
  start. The ESNs' training times were not recorded in reports 023 to 028.

## 4. Observations

1. **What the comparison does and does not show.** On each task, the ESN passes about as
   many runs as the best standard method built for that task, and on the reaches more
   than the standard DMP. It does so with one kind of model for all four tasks, where the
   baselines need a kind for each task and a switch written by hand on S. This is not an
   advantage on any single task: SEDS ties it on R, beats S on the reach alone, and joins
   faster after a change; the rhythmic DMP returns faster after a push.
2. **Data efficiency is supported for R's task only, and as a trend.** From one take, the
   five ESNs hold from 34 to 36 of the 36 unseen starts, where one DMP holds from 26 and
   one SEDS from 7. This is one task and five reservoirs against one fit of each
   baseline, at settings chosen with nine takes, so it is not a general claim.
3. **The ESN and SEDS are fed the arm, and a push moves their reference with it.** DMP (a)
   and the replays keep their reference and pull the arm back to the path. That keeps the
   pushed hand close, but it is also why DMP (a) fails the reaches it overshoots: its
   phase has run out, and nothing in it reads where the arm is but the stopping term.
4. **DMP (b) is a negative result of the combination, not of the DMP.** With a reference
   one 10 ms step ahead of the arm's own state, this tracker gives almost no
   acceleration. A tracker with larger gains or a longer look-ahead might do otherwise;
   that was not searched.
5. **Smoother references from the baselines.** A DMP and SEDS start at the arm, so their
   largest torques are 0.1 to 5 N m, against the ESN's 8.6 to 107 N m. Most of the
   ESN's torque comes in the first moments from far starts, as report 029 found.

## 5. Next steps

These are proposals. None is started without the maintainer's approval.

1. **The manuscript:** the paper's baselines section, from Sections 3.1 to 3.8, stating
   B7's failure as it is.
2. **Variant (b) with another tracker** (larger gains, or a reference several periods
   ahead), if the paper should show that a state-fed DMP can do the reaches.
3. **The baselines' settings chosen at each number of takes,** if the fewer-takes trend
   is to be stated beyond what Section 3.7 shows.
