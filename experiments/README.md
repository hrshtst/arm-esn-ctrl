# Experiments

An experiment is a set of configurations that answer one question. Each has its
own directory here, holding a README that describes it and its configuration
files. The scripts that run the configurations, the runners, are shared by the
experiments and live directly in this directory.

```text
experiments/
├── README.md                                  # this file
├── make_demonstrations.py                     # the runners
├── autonomous_esn.py
├── sweep_esn.py
├── robot_esn.py
├── sweep_robot_esn.py
├── score_sweeps.py
├── reservoir_states.py
├── robot_states.py
├── compare_arms.py
├── warmup_esn.py
├── global_starts.py
├── push_pulses.py
├── fixed_points.py
├── screen_esns.py
├── screen_against_robot.py
├── release_robot.py
├── attractor_starts.py
├── attractor_fixed_points.py
├── attractor_exponents.py
├── attractor_continuation.py
├── sweep_baselines.py
├── run_queue.sh                               # one runner on many configurations, as one job to pause
├── demonstrations/                            # one directory per experiment: README.md and configurations
├── single_demonstration_autonomous_reaching/
├── single_demonstration_robot_tracking/
├── multi_demonstration_autonomous_reaching/
├── multi_demonstration_robot_tracking/
├── manual_demonstration_autonomous_reaching/
├── manual_demonstration_robot_tracking/
├── manual_demonstration_v2_autonomous_reaching/
├── manual_demonstration_v2_robot_tracking/
└── manual_demonstration_v2_robot_search/
```

| Experiment | What it studies | Runners | Report |
| --- | --- | --- | --- |
| [demonstrations](demonstrations/README.md) | scripted reaching demonstrations of a two-link arm | `make_demonstrations.py` | |
| [single_demonstration_autonomous_reaching](single_demonstration_autonomous_reaching/README.md) | an ESN trained on one demonstration, run on its own (Stage 1) | `autonomous_esn.py`, `reservoir_states.py`, `sweep_esn.py`, `warmup_esn.py` | [003](../reports/003-single-demonstration/README.md) |
| [single_demonstration_robot_tracking](single_demonstration_robot_tracking/README.md) | that ESN as the reference generator of the simulated robot (Stage 2) | `robot_esn.py` | [003](../reports/003-single-demonstration/README.md) |
| [multi_demonstration_autonomous_reaching](multi_demonstration_autonomous_reaching/README.md) | an ESN trained on eight demonstrations, run on its own (Stage 1) | `autonomous_esn.py`, `sweep_esn.py` | [001](../reports/001-autonomous-reaching/README.md) |
| [multi_demonstration_robot_tracking](multi_demonstration_robot_tracking/README.md) | that ESN as the reference generator of the simulated robot (Stage 2) | `robot_esn.py` | [002](../reports/002-esn-reference-on-the-robot/README.md) |
| [manual_demonstration_autonomous_reaching](manual_demonstration_autonomous_reaching/README.md) | an ESN trained on one take taught by hand, run on its own (Stage 1) | `import_demonstrations.py`, `autonomous_esn.py`, `reservoir_states.py`, `sweep_esn.py`, `warmup_esn.py`, `route_convergence.py` | [004](../reports/004-manual-demonstration/README.md) |
| [manual_demonstration_robot_tracking](manual_demonstration_robot_tracking/README.md) | that ESN as the reference generator of the simulated robot (Stage 2) | `robot_esn.py` | [004](../reports/004-manual-demonstration/README.md) |
| [manual_demonstration_v2_autonomous_reaching](manual_demonstration_v2_autonomous_reaching/README.md) | as manual-demonstration autonomous reaching, on a remade arm with its own start posture and target (base configurations) | the same | [005](../reports/005-tuned-on-the-robot/README.md) |
| [manual_demonstration_v2_robot_tracking](manual_demonstration_v2_robot_tracking/README.md) | as manual-demonstration robot tracking, on that arm, and ESN sweeps on the robot | `robot_esn.py`, `sweep_robot_esn.py`, `robot_states.py` | [005](../reports/005-tuned-on-the-robot/README.md) |
| [manual_demonstration_v2_robot_search](manual_demonstration_v2_robot_search/README.md) | a wider ESN search on that robot: spectral radius over 1, input scaling, larger leak rates, ten reservoirs each; then one setting's neighbors, and a small grid combining them, under pushes and a block | `sweep_robot_esn.py`, `autonomous_esn.py`, `robot_esn.py`, `robot_states.py` | [006](../reports/006-wider-search-on-the-robot/README.md) |
| [manual_demonstration_v2_robot_ringing](manual_demonstration_v2_robot_ringing/README.md) | the ringing after a block or a push, with joint PD: lengthened pushes, then an ESN search scored by it | `robot_esn.py`, `sweep_robot_esn.py`, `autonomous_esn.py`, `robot_states.py` | [007](../reports/007-ringing-with-joint-pd/README.md) |
| [manual_demonstration_v2_robot_damping](manual_demonstration_v2_robot_damping/README.md) | report 007's chosen ESN against the replay with joint PD at damping ratios 0.1 to 0.8, with and without the reference velocity | `robot_esn.py` | [008](../reports/008-damping-and-reference-velocity/README.md) |
| [manual_demonstration_v2_robot_damped_search](manual_demonstration_v2_robot_damped_search/README.md) | an ESN search with joint PD at a damping ratio of 0.4, given the reference velocity, its torque computed every 10 ms, then white, pink, and brown teacher noise, scored by the ringing and the return after a block or a push | `sweep_robot_esn.py`, `autonomous_esn.py`, `robot_esn.py`, `robot_states.py` | [009](../reports/009-noisy-training-for-a-faster-return/README.md) |
| [manual_demonstration_v2_robot_noisy_search](manual_demonstration_v2_robot_noisy_search/README.md) | the noise faster than white (blue and violet) against white, then the grid trained with the best noise, white noise of 1 deg, and beyond its corner; no ESN trained with noise did better than report 007's in the app | `sweep_robot_esn.py`, `autonomous_esn.py` | [010](../reports/010-noisy-search-a-negative-result/README.md) |
| [manual_demonstration_v2_robot_following_search](manual_demonstration_v2_robot_following_search/README.md) | report 009's grid without noise, scored by how much the reference follows the arm under the block and the pushes (the following gain), then the two chosen ESNs against the replay with joint PD at damping ratios 0.2, 0.4, and 0.8 | `sweep_robot_esn.py`, `autonomous_esn.py`, `robot_esn.py`, `robot_states.py` | [011](../reports/011-following-the-arm/README.md) |
| [manual_demonstration_v2_robot_recorded_pushes](manual_demonstration_v2_robot_recorded_pushes/README.md) | report 011's two ESNs and the replay under pushes given by hand in the robot app, recorded once and replayed by time, with joint PD at damping ratios 0.2, 0.4, and 0.8 | `robot_esn.py`, `compare_arms.py` | [012](../reports/012-pushes-by-hand/README.md) |
| [manual_demonstration_v2_robot_equal_gains](manual_demonstration_v2_robot_equal_gains/README.md) | every scenario of reports 011 and 012, report 011's two ESNs and the replay, with joint PD at the same gains for both joints, kp = 80 N m/rad and kd = 3 N m s/rad | `robot_esn.py` | [013](../reports/013-equal-gains/README.md) |
| [manual_demonstration_v2_robot_stable_equal_gains](manual_demonstration_v2_robot_stable_equal_gains/README.md) | every scenario of reports 011 and 012, report 011's two ESNs and the replay, with joint PD at equal gains estimated to keep the torque held for 10 ms stable, kp = 80 and kd = 1.2, and kp = 16 and kd = 1.4; and undisturbed at kp = 80 and kd = 1.7, just past the bound | `robot_esn.py` | [013](../reports/013-equal-gains/README.md) |
| [manual_demonstration_v2_robot_progress_replay](manual_demonstration_v2_robot_progress_replay/README.md) | every scenario of reports 011 and 012, report 011's two ESNs, the replay, and a replay that never runs more than 2.5° along the taught path past the arm's progress, with joint PD at ζ = 0.4 and at kp = 80 and kd = 1.2 for both joints | `robot_esn.py` | [014](../reports/014-progress-replay/README.md) |
| [manual_demonstration_v2_esn_dynamics](manual_demonstration_v2_esn_dynamics/README.md) | what report 011's two ESNs learned as dynamical systems: run on their own from rest at start postures all over the joint space, and pushed at the tip by short pulses all along the reach on the robot, against the replay and the progress replay, and read as the map of their reservoir state for its fixed points | `global_starts.py`, `warmup_esn.py`, `push_pulses.py`, `fixed_points.py` | [015](../reports/015-what-the-esns-learned/README.md) |
| [manual_demonstration_v2_esn_screening](manual_demonstration_v2_esn_screening/README.md) | report 011's 1,050 ESNs screened on their own, by where they can rest (the zeros of R(q) over the joint space), how far their output leads a held posture, and the rates along their run, set against report 011's robot outcomes; the passing ESNs held still on the robot at their unstable fixed points and under blocks along the reach; and 1,050 held-out ESNs screened and run on the robot alike | `screen_esns.py`, `screen_against_robot.py`, `release_robot.py`, `sweep_robot_esn.py`, `robot_esn.py` | [016](../reports/016-screening-esns/README.md) |
| [manual_demonstration_v2_consistent_search](manual_demonstration_v2_consistent_search/README.md) | the main results run again under one protocol fixed before any run, which its README holds for reports 017 to 019: an ESN search over a wider grid with one tracker, every ESN undisturbed, under the block and the pushes, and from 49 offset starts, chosen by a rule in code, and checked on held-out seeds and, afterwards, on the bias's scale | `sweep_robot_esn.py`, `robot_esn.py`, `select_esns.py`, `autonomous_esn.py` | [017](../reports/017-search-under-one-protocol/README.md) |
| [manual_demonstration_v2_consistent_trackers](manual_demonstration_v2_consistent_trackers/README.md) | part 2 of the study under one protocol: the consistent search's ESN #1 and ESN #2, the replay, and the progress replay, with joint PD at damping ratios 0.2, 0.4, and 0.8, given a zero reference velocity or the reference's, and computed torque at the same ratios, in every scenario of the search and under report 012's recorded pushes, with the motors' effort over the task | `robot_esn.py` | [018](../reports/018-trackers-under-one-protocol/README.md) |
| [manual_demonstration_v2_consistent_dynamics](manual_demonstration_v2_consistent_dynamics/README.md) | part 3 of the study under one protocol: the consistent search's ESN #1 and ESN #2 from rest anywhere for 60 s, with other warm-ups, pushed by short pulses along the reach with the search's tracker, and read as maps of their reservoir state; the search's 5,040 and 5,040 held-out ESNs screened on their own and set against their outcomes with the offset starts counted; and the passing ESNs released at their unstable fixed points and blocked along the reach on the robot | `global_starts.py`, `warmup_esn.py`, `push_pulses.py`, `fixed_points.py`, `screen_esns.py`, `screen_against_robot.py`, `release_robot.py` | [019](../reports/019-dynamics-under-one-protocol/README.md) |
| [manual_demonstration_v2_consistent_robot_loop](manual_demonstration_v2_consistent_robot_loop/README.md) | the ESN and the robot read as one dynamical system, the reservoir's state and the arm's every 10 ms: the consistent search's ESN #1 and ESN #2 on the robot from rest anywhere for 60 s, their fixed points and rates with the arm, and report 019's pulses linearized; every fixed point of report 019's screens with the arm, against its releases and outcomes | `robot_starts.py`, `robot_fixed_points.py`, `screen_robot_loop.py`, `nudge_releases.py`, `robot_rates_weighed.py` | [020](../reports/020-the-esn-and-the-robot-as-one-system/README.md) |
| [manual_demonstration_four_dof_consistent_search](manual_demonstration_four_dof_consistent_search/README.md) | reports 017 to 020's procedure on skelarm's four-link arm, its protocol fixed before the take is taught: the search with joint PD whose gains are the whole mass matrix, 36 offset starts within the joint limits, and the disturbances placed along the take as v2's | `import_demonstrations.py`, then as reports 017 to 020 | [021](../reports/021-search-on-a-four-link-arm/README.md), [022](../reports/022-smaller-disturbances-on-a-four-link-arm/README.md) |
| [manual_demonstration_v2_many_starts](manual_demonstration_v2_many_starts/README.md) | one target reached from many start postures, taught by one take from each on v2's arm with no joint limits, with ESNs of 800 neurons: the first stage of extending reports 017 to 020 to more tasks; its ESN is tuned by hand first, then searched by how many of the takes' starts the hand arrives and holds from, and how directly | `import_demonstrations.py`, `autonomous_esn.py`, `robot_esn.py`, `sweep_robot_esn.py` | [023](../reports/023-one-target-from-many-starts/README.md) |
| [manual_demonstration_v2_many_starts_push_search](manual_demonstration_v2_many_starts_push_search/README.md) | the many-starts search again with the pushed runs in the score: each setting scored by how many of its runs pass, undisturbed and under report 007's pushes, then by how directly the hand goes; and report 023's seven claims tested again with the ESNs it chooses | `sweep_robot_esn.py`, `score_sweeps.py`, `autonomous_esn.py`, `robot_esn.py` | [024](../reports/024-many-starts-with-pushes-in-the-score/README.md) |
| [manual_demonstration_v2_targets](manual_demonstration_v2_targets/README.md) | several targets by context, the second stage of the multi-task study: one ESN of 800 neurons reaches three targets on v2's arm with no joint limits, the target named by a context in its input; searched as the first stage, by how many runs hold at the target their context names, then by how directly the hand goes; then tested from unseen starts with each context and with the context changed during a run, at rest and on the way | `import_demonstrations.py`, `sweep_robot_esn.py`, `autonomous_esn.py`, `robot_esn.py` | [025](../reports/025-three-targets-by-context/README.md) |
| [manual_demonstration_v2_periodic](manual_demonstration_v2_periodic/README.md) | a periodic motion, the hand going around an ellipse without end, taught by one take made by a script and by one recorded by hand on v2's arm with no joint limits, with ESNs of 800 neurons: searched by how many runs still cycle and how closely the hand draws the ellipse, then tested from starts on and off the curve, under pushes, and with the tip held | `make_periodic_take.py`, `import_demonstrations.py`, `sweep_robot_esn.py`, `autonomous_esn.py`, `robot_esn.py` | [026](../reports/026-a-periodic-motion-from-a-script/README.md), [027](../reports/027-a-periodic-motion-by-hand/README.md) |
| [manual_demonstration_v2_reach_and_ellipse](manual_demonstration_v2_reach_and_ellipse/README.md) | the reach and the periodic motion in one ESN, the second part of the third stage of the multi-task study: one ESN of 800 neurons on v2's arm with no joint limits does the reach of the first stage and the ellipse of the third, the task named by a context in its input; searched by how many runs pass with each context, then by the worse of two ranks, by how directly the hand reaches and how closely it draws the ellipse; then tested with each context from untaught starts and with the context changed during a run | `sweep_robot_esn.py`, `autonomous_esn.py`, `robot_esn.py` | [028](../reports/028-a-reach-and-a-periodic-motion-in-one-esn/README.md) |
| [manual_demonstration_v2_closed_loop_attractors](manual_demonstration_v2_closed_loop_attractors/README.md) | the four ESNs of the multi-task study, one for each task, read as dynamical systems with the arm in the loop, each context held: their fixed points and whether they attract with the arm and on their own, the Lyapunov exponents along the ellipse's cycle, the outcomes from rest at 1,620 postures over both windings of joint 1 for 60 s, and the context moved in steps between two contexts | `attractor_starts.py`, `attractor_fixed_points.py`, `attractor_exponents.py`, `attractor_continuation.py` | 029, when it is written |
| [manual_demonstration_v2_baselines](manual_demonstration_v2_baselines/README.md) | the four ESNs of the multi-task study against two standard ways of learning a motion from demonstrations, each in the ESN's place as the reference generator with the same takes, tracker, starts, and disturbances: the dynamic movement primitive, discrete for the reaches and rhythmic for the ellipse, with phase stopping, and SEDS for the reaches; each baseline searched by its task's score, then run in every scenario of reports 023, 025, 027, and 028 | `sweep_baselines.py`, `robot_esn.py` | 030, when it is written |

Run a configuration with its runner:

```bash
uv run python experiments/<runner>.py experiments/<experiment>/<configuration>.toml
```

Run many, such as a search's grid, one after another with `run_queue.sh`, as a
systemd user service that can be paused and resumed (see the script):

```bash
systemd-run --user --unit=arm-grid --same-dir --collect --setenv=PATH="$PATH" \
    experiments/run_queue.sh experiments/<runner>.py [<options>...] -- experiments/<experiment>/<configuration>.toml ...
systemctl --user freeze arm-grid   # pause
systemctl --user thaw arm-grid     # resume
```

The interactive apps that run a trained ESN or the robot live are described in
[`tools/README.md`](../tools/README.md).

## Configuration and reproducibility

Every run is described by a human-readable TOML configuration file. It holds
every parameter that affects the result: the robot, the demonstrations, the ESN
hyperparameters, the tracker gains, the scenario, and the random seeds.

Every runner starts with `start_run` from `arm_esn_ctrl.storage`. It loads the
configuration file and creates a run directory, where the runner then writes its
outputs:

```python
config, run_dir = start_run("experiments/multi_demonstration_robot_tracking/nominal.toml")
```

The run directory records how the result was produced:

- `config.toml`: an exact copy of the configuration file, including the random
  seeds;
- `run.toml`: the configuration's path, the command, start time, host name, commit
  hash of this repository, and whether the working tree had uncommitted changes.

```toml
# run.toml
config = "experiments/multi_demonstration_robot_tracking/nominal.toml"
command = "experiments/robot_esn.py experiments/multi_demonstration_robot_tracking/nominal.toml"
started = 2026-10-05 12:04:54+09:00
host = "workstation"
commit = "2d5b5670dba4c5855b2fa31830d923ed00ce5b65"
uncommitted_changes = false
```

The goal is modest: running the same configuration again on the same machine
reproduces the same result. Small numerical differences on other machines or CPUs
are acceptable and are not chased. For this, `arm_esn_ctrl` limits rclib to one
OpenMP thread (`OMP_NUM_THREADS=1`, unless you set the variable yourself): a
parallel sum is rounded differently depending on how the work is split among
threads. Reproducing a result does not require checking out its recorded commit.
The commit hash is there to investigate why a reproduced result differs, by
showing what the implementation looked like when the result was produced.

## Data and results storage

Demonstrations and run outputs can grow large, so they live in a storage root,
usually outside the Git repository. The storage root is chosen in this order:

1. the `ARM_ESN_CTRL_STORAGE_ROOT` environment variable, if it is set;
2. otherwise, `storage_root` in `storage.toml` at the repository root, if that
   file exists;
3. otherwise, `storage/` in the repository.

```toml
# storage.toml
storage_root = "/path/to/storage"
```

A relative path is resolved against the repository root. Both `storage.toml`
and `storage/` are specific to one machine, so Git ignores them.

Runs are filed by experiment: a run goes into the directory named after the one
that holds its configuration.

```text
<storage root>/
├── data/                                       # demonstrations taught by hand (*.sklog.npz)
│   └── recorded_forces/                        # runs pushed by hand in tools/robot_app.py, to replay their forces
└── results/
    ├── demonstrations/
    │   └── 20261002-194644-reach_tvs/          # one directory per run: <date>-<time>-<configuration name>
    │       ├── config.toml
    │       ├── run.toml
    │       └── ...                             # outputs written by the runner
    ├── multi_demonstration_autonomous_reaching/
    └── ...
```

`data/` holds what cannot be regenerated, such as demonstrations taught with the
mouse and the forces of runs pushed by hand. Everything a runner produces,
including scripted demonstrations, goes into a run directory under `results/`.

A configuration names the runs it builds on by their paths under the storage
root, such as `run = "results/demonstrations/20261002-194644-reach_tvs"` for its
demonstrations. Run names begin with the time the run started, so they are
unique, and a run is also found by its name alone, such as `results/<run>`,
wherever it is filed. The run records made before the runs were filed by
experiment (2026-10-05) were updated to the paths of this layout then; the
configuration's old path can be traced with `git log --follow`.

Git tracks only the data and results behind a specific report. They are copied
into that report's directory (see [Reports](../README.md#reports)).

## Recorded forces

To compare arms under the same pushes given by hand, push the arm in
`tools/robot_app.py` with one ESN and tracker, and save the run's log (Save log,
`Ctrl+S`), by default under `data/recorded_forces/` in the storage root. Then replay
its force with `experiments/robot_esn.py`, for each ESN and with every tracker:

```toml
[disturbance]
type = "recorded"
log = "data/recorded_forces/<log>.sklog.npz"
# time_offset = 0.0   # s: shifts the recorded force on the task clock
# threshold = 0.5     # N: the force counts as a push above this, for the measures after each push
# min_gap = 0.2       # s: pushes closer than this count as one
```

- **Every arm meets the same force at the same times,** on the task clock, whatever
  it does: the recorded force is replayed, not the drag. With the log's simulation
  step, each step gets the recorded sample itself; with another, the mean recorded
  force over it, which keeps every push's impulse.
- **The runs start from the log's start posture,** so `[evaluation]` lists no start
  postures, and they must last until the recorded pushes end. A log recorded with
  another arm, or a second recorded log, is refused; scripted disturbances may be
  added, with a warning.
- **The run directory keeps a copy of the log,** with its SHA-256 in
  `recorded_forces.toml`.
- **The tracker may differ from the one recorded with:** every run, the recording's
  tracker included, meets the same force, so the runs compare with each other. The
  experiments' run with the recording's ESN and tracker retraces the recording run
  exactly, since the app sets joint PD's gains as the experiments do, where the
  ESN's training takes end.

`experiments/compare_arms.py` then overlays the arms of such runs, such as two ESNs
and the replay: its `[[arm]]` tables name each arm's run, the arm in it (`esn` or
`replay`), a label, and a color. It draws the tip force and each joint's angle
(`joints.png`) and torque (`torques.png`) over time, one column per tracker setting
the runs share, the ESNs' lines over the replay's, and refuses arms that met
different forces.

## Several takes and several tasks

- **Several takes of one task.** A demonstration configuration lists them as
  `[recording]` `takes`, one per start posture of `[demonstrations]` `start_q`, and
  `import_demonstrations.py` imports them into one run (`demo_00`, `demo_01`, ...). An
  ESN's `[demonstrations]` `train` names the ones to train on. On the robot, each
  run is set against the replay of the take that starts nearest.
- **Several tasks in one ESN.** The ESN's configuration has one `[[demonstrations]]`
  table per task, each with its demonstration run, its `train` files, and the task's
  name as its `context`. The ESN's input then holds one value per task after the
  joint angles, 1 for the task being done (times `[esn]` `context_scaling`, and
  divided by `input_scaling` if `context_times_input_scaling` is false), and
  nothing else tells it the task. `autonomous_esn.py` and `robot_esn.py` run each
  task from its own start postures; in `robot_esn.py`, `[[switch]]` tables (`time`,
  `task`) change the task during every run. The other runners take one task.
- **Joint PD's gains.** With `[tracker]` `gains_from`, a demonstration file under the
  storage root, they are set where that take ends, whatever the ESN was trained on.
- **Pushes along the take.** A push's `way` (0 to 1) places it where the hand of the
  take the run starts from is that fraction of the way to the target, instead of at
  an `onset`.

## Adding an experiment

1. Make a directory here named after the experiment, with a `README.md` that says
   what it studies, which configurations it has and how to run them, and which
   runs are current.
2. Put its configurations in that directory. Reuse a runner if one fits; add a
   new runner here only for a new kind of run.
3. Add the experiment to the table above.
