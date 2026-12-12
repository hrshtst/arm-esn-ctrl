# Copyright (C) 2026 Hiroshi Atsuta <atsuta@ieee.org>
# SPDX-License-Identifier: GPL-3.0-only

"""The baselines' configurations run the reports' scenarios and the tasks' last search steps, the baselines added."""

import tomllib
from typing import Any

import pytest

from arm_esn_ctrl.storage import REPO_ROOT

EXPERIMENT = REPO_ROOT / "experiments/manual_demonstration_v2_baselines"
R = REPO_ROOT / "experiments/manual_demonstration_v2_many_starts"  # report 023's
T = REPO_ROOT / "experiments/manual_demonstration_v2_targets"  # report 025's
E = REPO_ROOT / "experiments/manual_demonstration_v2_periodic"  # report 027's
S = REPO_ROOT / "experiments/manual_demonstration_v2_reach_and_ellipse"  # report 028's
# Each scenario's configuration, and the report's ESN #1 configuration it copies.
SCENARIOS = {
    "r_undisturbed.toml": R / "robot_esn1.toml",
    "r_pushes1x.toml": R / "pushes1x_60s_robot_esn1.toml",
    "r_pushes2x.toml": R / "pushes2x_60s_robot_esn1.toml",
    "r_pushes4x.toml": R / "pushes4x_60s_robot_esn1.toml",
    "t_undisturbed.toml": T / "robot_esn1.toml",
    **{f"t_switch_to_{x}.toml": T / f"switch_to_{x}_robot_esn1.toml" for x in "abc"},
    **{f"t_switch_early_to_{x}.toml": T / f"switch_early_to_{x}_robot_esn1.toml" for x in "abc"},
    "e_undisturbed.toml": E / "robot_esn1.toml",
    "e_untaught.toml": E / "untaught_robot_esn1.toml",
    "e_pushes1x.toml": E / "pushes1x_robot_esn1.toml",
    "e_pushes2x.toml": E / "pushes2x_robot_esn1.toml",
    "e_pushes4x.toml": E / "pushes4x_robot_esn1.toml",
    "e_block.toml": E / "block_robot_esn1.toml",
    "s_ellipse.toml": S / "robot_esn1.toml",
    "s_to_reach.toml": S / "to_reach_robot_esn1.toml",
    "s_to_ellipse.toml": S / "to_ellipse_robot_esn1.toml",
    "s_back_and_forth.toml": S / "back_and_forth_robot_esn1.toml",
}
# Each search's configuration, and the last search step of its task it runs as.
SEARCHES = {
    "r_dmp_search.toml": R / "untaught_search.toml",
    "t_dmp_search.toml": T / "untaught_search.toml",
    "e_dmp_search.toml": E / "untaught_search.toml",
    "r_seds_search.toml": R / "untaught_search.toml",
    "t_seds_search.toml": T / "untaught_search.toml",
}
DISCRETE_GRID = {"n_basis": [10, 30, 100], "stiffness": [50.0, 150.0, 450.0], "alpha_e": [10.0, 100.0, 1000.0]}
RHYTHMIC_GRID = {"n_basis": [10, 30, 100], "alpha_z": [10.0, 25.0, 50.0], "alpha_e": [10.0, 100.0, 1000.0]}
SEDS_GRID = {"components": [1, 2, 4, 6, 8]}
# Takes 03 and 04 of the reach end with joint 1 at -246 deg, a whole turn below the others.
TURNED = {"demo_03_filtered": [360.0, 0.0], "demo_04_filtered": [360.0, 0.0]}
FEWER_TAKES = (1, 3, 6, 9)
# The values every configuration of a baseline states besides its grid's, the same in all.
DISCRETE_FIXED = {"phase_end": 0.01, "step": 0.001}
RHYTHMIC_FIXED = {"width_factor": 2.5, "step": 0.001}
SEDS_FIXED = {
    "epsilon": 1e-6,
    "seed": 0,
    "kmeans_steps": 300,
    "em_regularization": 1e-6,
    "em_tolerance": 1e-8,
    "em_steps": 500,
    "lbfgs_steps": 10000,
}


def load(path):
    with path.open("rb") as f:
        return tomllib.load(f)


@pytest.mark.parametrize("name", SCENARIOS)
def test_each_scenario_is_its_reports_esn_1_configuration_with_the_baselines_added(name):
    config, report = load(EXPERIMENT / name), load(SCENARIOS[name])

    added = {key: config.pop(key) for key in ("dmp", "seds") if key in config}
    if name == "s_ellipse.toml":  # S's runs with the context reach alone are R's
        assert config["evaluation"].pop("start_tasks") == ["ellipse"]
        assert config.pop("evaluation") == {"tasks": report["evaluation"]["tasks"]}
        report.pop("evaluation")
    assert config == report
    assert "dmp" in added


@pytest.mark.parametrize("name", SCENARIOS)
def test_each_task_has_its_baselines_and_s_its_dmps_switched_by_hand_and_no_seds(name):
    config = load(EXPERIMENT / name)
    task = name[0]

    forms = {"r": {"discrete"}, "t": {"discrete"}, "e": {"rhythmic"}, "s": {"discrete", "rhythmic"}}
    assert set(config["dmp"]) == forms[task]
    assert ("seds" in config) == (task in "rt")
    if task == "r":
        assert config["seds"]["shift_deg"] == TURNED
    if task == "t":
        assert "shift_deg" not in config["seds"]


def test_every_scenario_of_a_task_runs_the_same_baselines_and_s_runs_rs_and_es_dmps():
    configs = {name: load(EXPERIMENT / name) for name in SCENARIOS}
    discrete = {task: configs[f"{task}_undisturbed.toml"]["dmp"]["discrete"] for task in "rt"}
    rhythmic = configs["e_undisturbed.toml"]["dmp"]["rhythmic"]

    for name, config in configs.items():
        task = name[0]
        if task in "rt":
            assert config["dmp"]["discrete"] == discrete[task]
            assert config["seds"] == configs[f"{task}_undisturbed.toml"]["seds"]
        if task in "es":
            assert config["dmp"]["rhythmic"] == rhythmic
        if task == "s":
            assert config["dmp"]["discrete"] == discrete["r"]


@pytest.mark.parametrize("name", SEARCHES)
def test_each_search_runs_its_tasks_last_search_steps_runs_and_score(name):
    search, step = load(EXPERIMENT / name), load(SEARCHES[name])

    for key in ("demonstrations", "tracker", "evaluation", "ranking"):
        assert search[key] == step[key]
    assert search["reference"] == {"dt": step["esn"]["dt"], "warmup": step["esn"]["warmup"]}
    assert "disturbance" not in search


@pytest.mark.parametrize("name", SEARCHES)
def test_each_search_sweeps_the_readmes_grid_the_fewest_basis_functions_or_components_first(name):
    search = load(EXPERIMENT / name)

    if "seds" in name:
        assert search["baseline"]["arm"] == "seds"
        assert search["sweep"] == SEDS_GRID
        assert search["baseline"].get("shift_deg") == (TURNED if name.startswith("r_") else None)
    else:
        form = "rhythmic" if name.startswith("e_") else "discrete"
        assert {key: search["baseline"][key] for key in ("arm", "form")} == {"arm": "dmp", "form": form}
        assert search["sweep"] == (RHYTHMIC_GRID if form == "rhythmic" else DISCRETE_GRID)
    assert next(iter(search["sweep"])) in ("n_basis", "components")  # the first key varies slowest


@pytest.mark.parametrize("takes", FEWER_TAKES)
def test_the_fewer_takes_runs_fit_report_023s_takes_with_the_setting_chosen_at_nine_from_the_36_unseen_starts(takes):
    report, undisturbed = load(R / f"takes{takes}.toml"), load(EXPERIMENT / "r_undisturbed.toml")
    unseen = load(R / "robot_esn1.toml")["evaluation"]["extra_starts"]["unseen"]

    for arm in ("dmp", "seds"):
        config = load(EXPERIMENT / f"takes{takes}_{arm}.toml")
        assert config["demonstrations"] == report["demonstrations"]
        assert config["tracker"] == report["tracker"]
        assert config["reference"] == {"dt": report["esn"]["dt"], "warmup": report["esn"]["warmup"]}
        assert config["evaluation"] == {"duration": 24.0, "hold": 2.0, "extra_starts": {"unseen": unseen}}
        assert config["ranking"] == {"by": "detour_ratio"}
        trained = {name.removesuffix(".sklog.npz") for name in report["demonstrations"]["train"]}
        if arm == "dmp":
            chosen = undisturbed["dmp"]["discrete"]
            assert config["baseline"] == {"arm": "dmp", "form": "discrete"} | DISCRETE_FIXED
            assert config["sweep"] == {key: [chosen[key]] for key in DISCRETE_GRID}
        else:
            turned = {name: shift for name, shift in TURNED.items() if name in trained}
            assert config["baseline"] == {"arm": "seds"} | ({"shift_deg": turned} if turned else {}) | SEDS_FIXED
            assert config["sweep"] == {"components": [undisturbed["seds"]["components"]]}


def every_baseline_table():
    """Every configuration's tables of each baseline, by the baseline's name: a DMP's form, or seds."""
    tables: dict[str, list[tuple[str, dict[str, Any]]]] = {"discrete": [], "rhythmic": [], "seds": []}
    for path in sorted(EXPERIMENT.glob("*.toml")):
        config = load(path)
        for form, table in config.get("dmp", {}).items():
            tables[form].append((path.name, table))
        if "seds" in config:
            tables["seds"].append((path.name, config["seds"]))
        if "baseline" in config:
            baseline = config["baseline"]
            name = baseline.get("form", baseline["arm"])
            tables[name].append((path.name, baseline | {key: values[0] for key, values in config["sweep"].items()}))
    return tables


def test_every_configuration_of_a_baseline_states_its_fixed_values_and_they_agree():
    tables = every_baseline_table()
    fixed: dict[str, dict[str, Any]] = {"discrete": DISCRETE_FIXED, "rhythmic": RHYTHMIC_FIXED, "seds": SEDS_FIXED}
    grids: dict[str, dict[str, Any]] = {"discrete": DISCRETE_GRID, "rhythmic": RHYTHMIC_GRID, "seds": SEDS_GRID}

    for name, found in tables.items():
        assert found
        for path, table in found:
            extra = set(table) - set(grids[name]) - set(fixed[name]) - {"arm", "form", "shift_deg"}
            assert not extra, (path, extra)
            assert {key: table[key] for key in fixed[name]} == fixed[name], path


def test_the_readme_lists_every_configuration():
    readme = (EXPERIMENT / "README.md").read_text()

    for path in EXPERIMENT.glob("*.toml"):
        assert f"`{path.name}`" in readme
