"""Review scoped RCE uses with the inspection package alone."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "mceg/studies/wasp18b"
REVIEW = ROOT / "tools/review_rce_study.py"


@pytest.fixture
def study():
    """Load a fresh module so each test can set its own study root."""
    spec = spec_from_file_location("study_review", REVIEW)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(key):
    return json.loads((STUDY / f"{key}.json").read_bytes())


@pytest.fixture(scope="module")
def report():
    """Run the complete inspection once, including the CLI exit status."""
    result = subprocess.run([sys.executable, "-B", str(REVIEW), "--require", "wasp18b.full_prior",
                             "--require", "synthetic.nuts"],
                            capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 1, result.stderr
    return json.loads(result.stdout)


def test_unresolved_use_links_the_pending_assessment_to_its_work(report):
    use = "wasp18b.full_prior"
    assert not report["issues"] and report["uses"][use] == "not_ready"
    assert report["uses"]["synthetic.nuts"] == "requirements_met"
    item = report["requirements"][use]
    assert item["mode"] == "scientific" and item["blocked"] == ["corrected_support"]
    assert set(item["follow_ups"]) == {"validate_physics", "validate_inference"}
    assert all(row["completion"] for row in report["investigations"])
    for key in ("local_energy", "conditional_start", "replay_extensions", "candidate_replay",
                "candidate_scores", "grid_probes", "grid", "grid_prior", "grid_recovery",
                "grid_continuation", "correlated", "offsets", "fixed_eight", "fixed_ten", "boundary_scores",
                "half_step", "step_pair", "fit_geometry", "turning_path", "turn_replay", "fresh_steps",
                "third_step", "local_fit", "carbon_response", "recovery_loss", "fit_replay",
                "cold_response", "grid_contrast", "tenth_step", "continued_turn", "resume_candidate",
                "carbon_contrast", "profile"):
        assert report["uses"]["wasp18b." + key] == "exploration_permitted"
    assert report["uses"]["wasp18b.local_recovery"] == "not_ready"
    local = report["requirements"]["wasp18b.local_recovery"]
    assert local["blocked"] == ["corrected_injection"] and local["follow_ups"] == ["test_nonlocal_recovery"]
    assert report["uses"]["wasp18b.preparation"] == "not_ready"
    assert report["uses"]["wasp18b.observations"] == "not_ready"
    assert report["requirements"]["wasp18b.local_energy"]["blocked"] == []


def test_summary_distinguishes_pending_and_measured_uses(study, report):
    keys = ["wasp18b.preparation", "wasp18b.candidate_path"]
    compact = study.summary(report, keys)
    assert compact["uses"] == {keys[0]: "not_ready", keys[1]: "exploration_permitted"}
    assert compact["archived_references"] is None and compact["issues"] == []
    pending, measured = (compact["checks"][key] for key in keys)
    assert pending["blocked"] == report["requirements"][keys[0]]["blocked"]
    assert "recover_p8" in pending["waiting_on"] and pending["next_investigations"]
    assert measured["blocked"] == [] and measured["next_investigations"] == []
    assert measured["models"] and all(len(m["sha256"]) == 64 for m in measured["models"])
    stopped = study.summary(dict(report, issues=["invalid"], archive={"record": {"count": 3}}), [])
    assert stopped["issues"] and stopped["archived_references"] == 3
    assert stopped["uses"] == report["uses"] and not stopped["checks"][keys[0]]["next_investigations"]


def test_thermal_stability_trace_includes_the_original_instability(study, report):
    trace, = [row for row in report["traces"] if row["model"] == "wasp18b.thermal"]
    assert trace["adoption"].endswith("/thermal.yaml")
    assert len(trace["sha256"]) == 64
    stable, = [r for r in trace["records"] if r["assessment"] == "local_stability"]
    assert stable["status"] == "supported" and stable["context"] == "entropy_dynamics"
    assert trace["contexts"][stable["context"]]["settings"]["first_step_K"] == 0.01
    sources = trace["selected_files"][stable["subject"]]
    assert sources["tools/rce/thermal.py"] == sha256((ROOT / "tools/rce/thermal.py").read_bytes()).hexdigest()
    assert len(stable["sha256"]) == 64 and stable["method"] and stable["reasons"]
    assert stable["evidence"]["local_energy"] == ["mceg/studies/wasp18b/thermal.json"]
    anchor, = [r for r in trace["records"] if r["assessment"] == "anchor_instability"]
    assert anchor["status"] == "contradicted" and anchor["context"] == "p7_anchor_four"
    assert anchor["evidence"]["growing_perturbation"] == ["mceg/studies/wasp18b/growing_mode.json"]
    growth = load("growing_mode")
    assert growth["growth_confirmed"] and not growth["global_stability_established"]
    assert growth["mode"]["peak_layer"] == 9 and growth["mode"]["next_rate_per_s"] < 0
    assert all(min(q["forward_per_s"], q["backward_per_s"]) > 0 for q in growth["checks"])
    review, = stable["reviews"]["local_energy"]
    assert review["actor"] == "ai" and review["human_verification"] == "none"
    detail = study.model_review(report, "wasp18b.thermal")
    assert detail["uses"]["wasp18b.local_energy"] == "exploration_permitted"
    assert any(r["follow_up"] == "mixed_slope" for r in detail["resolutions"])
    resolved, = [r for r in detail["resolutions"] if r["follow_up"] == "test_anchor_neighborhood"]
    assert {"growing_perturbation", "checked_neighbors"} == set(resolved["evidence"])
    action, = [r for r in detail["decisions"] if r["id"] == "separate_equilibrium_from_stability"]
    assert action["selected"] == "retain_and_label"
    assert action["basis"]["anchor_instability"]["status"] == "contradicted"
    assert action["basis"]["profile_multiplicity"]["status"] == "supported"
    alternatives = load("neighbors")
    assert len(alternatives["points"]) == 3 and alternatives["failures"] == 0
    assert not alternatives["branch_prior_assigned"] and not alternatives["continuous_support_verified"]
    for point in alternatives["points"]:
        upper, lower, center = point["checks"]
        assert lower["peak_K"] < center["peak_K"] < upper["peak_K"]
        assert [r["energy"]["unstable"] for r in point["checks"]] == [0, 0, 1]
        assert all(r["point"] == point["parameters"] and not r["active"] for r in point["checks"])
    assert "sensitivity_scope" in {d["id"] for d in detail["decisions"]}
    assert all(d["contract"] == trace["contract"] for d in detail["decisions"])
    assert study.model_review(report, "missing") is None


def test_preparation_precedes_posterior_checks(study, report):
    before = report["requirements"]["wasp18b.preparation"]
    after = report["requirements"]["wasp18b.observations"]
    assert before["required"] == after["required"][:-1]
    assert after["required"][-1] == "p8_posterior"
    assert "error_replay" in before["required"] and "error_replay" not in before["blocked"]
    use = "wasp18b.observations"
    assert study.worklist(report, use)["waiting_on"]["sample_p8"] == sorted(before["blocked"])
    assert not study.worklist(dict(report, issues=[{"check": "archive"}]), use)["next_investigations"]
    assert "p8_recovery" in before["blocked"]
    assert not set(before["required"]).intersection(report["requirements"]["wasp18b.conditional"]["required"])


def test_guarded_score_preserves_the_initial_device_failure(study, report):
    device = study.model_review(report, "wasp18b.guarded")
    results = {r["assessment"]: r["status"] for t in device["traces"] for r in t["records"]}
    assert results["device_capacity"] == "contradicted" and results["guarded_score"] == "supported"
    assert any(r["follow_up"] == "stream_derivatives" for r in device["resolutions"])
    assert not any(r["follow_up"] == "stream_derivatives" for r in device["investigations"])
    assert report["uses"]["wasp18b.guarded"] == "exploration_permitted"
    assert report["uses"]["wasp18b.recovery"] == "requirements_met"
    assert report["uses"]["wasp18b.paired"] == "exploration_permitted"


def test_conditional_choices_retain_the_original_basis(study, report):
    conditional = study.model_review(report, "wasp18b.conditional")
    assert conditional["uses"]["wasp18b.conditional"] == "exploration_permitted"
    conservative, = [d for d in conditional["decisions"] if d["id"] == "conservative_steps"]
    assert conservative["selected"] == "test_half_step"
    assert conservative["basis"]["tenth_comparison"]["status"] == "supported"
    assert conservative["basis"]["equal_cost_repeat"]["status"] == "contradicted"
    assert not conditional["pending"] and conditional["traces"][0]["adoption"].endswith("/conditional.yaml")
    paths, = [r for t in conditional["traces"] for r in t["records"] if r["assessment"] == "conditional_paths"]
    assert paths["status"] == "supported" and paths["context"] == "current_p7"
    assert paths["evidence"]["conditional_trees"] == ["mceg/studies/wasp18b/conditional.json"]
    assert conditional["uses"]["wasp18b.fixed"] == "exploration_permitted"
    assert conditional["uses"]["wasp18b.replay"] == "exploration_permitted"
    replay_use = report["requirements"]["wasp18b.replay"]
    assert replay_use["required"] == ["requests_matched"]
    assert replay_use["entry_point"].endswith(":replay")
    fixed, = [d for d in conditional["decisions"] if d["id"] == "extend_fixed_paths"]
    assert fixed["basis"]["fixed_turns"]["status"] == "supported"
    assert fixed["basis"]["fixed_turns"]["context"] == "fixed_physical"
    measured, = [d for d in conditional["decisions"] if d["id"] == "keep_full_response"]
    assert measured["selected"] == "recompute"
    assert measured["basis"]["tangent_range"]["status"] == "contradicted"
    assert {p["id"] for p in measured["basis"]["tangent_range"]["models"]} == {
        "wasp18b.conditional", "wasp18b.linear"
    }
    assert "wasp18b.preparation" not in conditional["uses"]


def test_transition_replay_preserves_the_stops_and_recovery_status(study, report):
    transition = study.model_review(report, "wasp18b.transition")
    checked, = [d for d in transition["decisions"] if d["id"] == "retain_request"]
    assert checked["selected"] == "paired"
    assert checked["basis"]["clip_stop"]["status"] == "contradicted"
    assert checked["basis"]["threshold_effect"]["status"] == "supported"
    assert any(r["follow_up"] == "locate_clip" for r in transition["resolutions"])
    assert transition["uses"]["wasp18b.threshold"] == "exploration_permitted"
    assert transition["uses"]["wasp18b.transition"] == "exploration_permitted"
    assert transition["tracking"] == "current"
    replay, = [d for d in transition["decisions"] if d["id"] == "repeat_physical_tree"]
    assert replay["selected"] == "closed"
    assert replay["basis"]["third_memory"]["status"] == "contradicted"
    assert replay["basis"]["third_flags"]["status"] == "contradicted"
    assert replay["basis"]["third_effect"]["status"] == "supported"
    assert replay["basis"]["transition_replay"]["status"] == "supported"
    assert replay["basis"]["p8_recovery"]["status"] == "unknown"


def test_local_recovery_and_full_retrieval_remain_open(study, report):
    injected = study.model_review(report, "wasp18b.local_recovery")
    assert injected["tracking"] == "incomplete"
    decision, = [d for d in injected["decisions"] if d["id"] == "separate_recovery_tests"]
    assert decision["selected"] == "keep_failure"
    assert decision["basis"]["corrected_injection"]["status"] == "contradicted"
    assert decision["basis"]["verified_local_fits"]["status"] == "supported"
    assert {d["follow_up"] for d in injected["resolutions"]} >= {"retry_local_injection", "check_recovery_grid"}
    physical = study.model_review(report, "wasp18b.retrieval")
    assert physical["uses"]["wasp18b.continued_turn"] == "exploration_permitted"
    keep, = [d for d in physical["decisions"] if d["id"] == "keep_nonlinear_continuation"]
    assert keep["selected"] == "recompute"
    assert keep["basis"]["both_replays"]["status"] == "supported"
    assert keep["basis"]["refreshed_accuracy"]["status"] == "contradicted"
    assert physical["uses"]["wasp18b.preparation"] == "not_ready"
    assert physical["uses"]["wasp18b.observations"] == "not_ready"
    assert physical["tracking"] == "incomplete"
    assert physical["traces"][0]["adoption"] is None


def test_linear_and_corrected_models_retain_their_resolutions(study, report):
    linear = study.model_review(report, "wasp18b.linear")
    assert linear["uses"]["wasp18b.metric"] == "exploration_permitted"
    tests = {r["assessment"]: r["status"] for r in linear["traces"][0]["records"]}
    assert tests["fixed_depth_two"] == "contradicted" and tests["fixed_depth_eight"] == "supported"
    assert tests["joint_injections"] == "supported"
    corrected = study.model_review(report, "wasp18b.corrected")
    results = {r["assessment"]: r for r in corrected["traces"][0]["records"]}
    assert results["candidate_checked"]["status"] == "supported"
    for failure, follow in (("cycle_122", "transfer_candidate"), ("original_weights", "pair_native_weights")):
        assert results[failure]["status"] == "contradicted"
        resolution, = [r for r in corrected["resolutions"] if r["follow_up"] == follow]
        assert resolution["assessment"] == failure and "candidate_columns" in resolution["evidence"]
        assert not any(r["follow_up"] == follow for r in corrected["investigations"])
    tangent = study.model_review(report, "wasp18b.linear_p8")
    assert tangent["uses"]["wasp18b.p8_linear"] == "exploration_permitted"
    assert "wasp18b.preparation" not in tangent["uses"]
    decision, = [d for d in tangent["decisions"] if d["id"] == "separate_proposal_checks"]
    assert decision["basis"]["tangent_metric"]["models"][0]["sha256"] == tangent["traces"][0]["sha256"]


def test_preparation_worklist_only_offers_actions_for_the_selected_scope(study, report, monkeypatch, capsys):
    monkeypatch.setattr(study, "review", lambda *, archive: report)
    study.main(["--plan", "wasp18b.preparation"])
    plan = json.loads(capsys.readouterr().out)
    assert not plan["issues"] and plan["outcome"] == "not_ready"
    model, = plan["models"]
    assert model["model"] == "wasp18b.retrieval" and len(model["sha256"]) == 64
    assert set(model["claims"]) == set(plan["requirements"]["required"])
    assert model["claims"]["branch_support"]["id"] == "identified_target"
    assert all(v["scope"] and v["statement"] for v in model["claims"].values())
    assert set(plan["requirements"]["blocked"]) == {r["assessment"] for r in plan["investigations"]}
    assert {r["follow_up"] for r in plan["investigations"]} == {
        "validate_errors", "resolve_physics", "map_support", "recover_p8",
    }
    assert all(r["action"] and r["completion"] for r in plan["investigations"])
    tasks = {r["follow_up"]: r for r in plan["investigations"]}
    assert tasks["recover_p8"]["requires"] == {
        "error_model": "unknown", "resolution": "unknown", "branch_support": "unknown",
    }
    assert set(plan["next_investigations"]) == {"validate_errors", "resolve_physics", "map_support"}
    assert plan["waiting_on"] == {"recover_p8": ["branch_support", "error_model", "resolution"]}
    sources = tasks["map_support"]["sources"]
    growth, = sources["mceg/studies/wasp18b/growing_mode.json"]
    assert growth["models"][0]["id"] == "wasp18b.thermal"
    assert growth["status"] == "contradicted" and growth["assessment"] not in plan["requirements"]["required"]
    anchors = {r["assessment"]: r["status"] for r in sources["mceg/studies/wasp18b/bank.json"]}
    assert anchors["discrete_response"] == "supported" and anchors["anchor_instability"] == "contradicted"
    previous, = sources["mceg/studies/wasp18b/a482.json"]
    assert previous["assessment"] == "front_stagnation" and previous["models"] == []
    displaced, = sources["mceg/studies/wasp18b/front.json"]
    assert displaced["assessment"] == "shifted_root"
    assert displaced["models"][0]["id"] == "wasp18b.corrected"
    assert displaced["sha256"] == sha256((STUDY / "front.json").read_bytes()).hexdigest()
    assert "shifted_root" not in plan["requirements"]["required"]
    grid, = tasks["resolve_physics"]["sources"]["mceg/studies/wasp18b/candidate_grids.json"]
    assert grid["assessment"] == "candidate_checked" and grid["status"] == "supported"
    assert grid["models"][0]["id"] == "wasp18b.corrected"
    assert grid["sha256"] == sha256((STUDY / "candidate_grids.json").read_bytes()).hexdigest()
    assert tasks["resolve_physics"]["support"] == "unknown"
    ratio, = tasks["validate_errors"]["sources"]["mceg/studies/wasp18b/carbon_contrast.json"]
    assert ratio["assessment"] == "finite_carbon_test" and ratio["status"] == "supported"
    evaluation, = [d for d in plan["decisions"] if d["id"] == "interpret_carbon_error"]
    assert evaluation["selected"] == "compare_spectra"
    assert evaluation["basis"]["corrected_injection"]["status"] == "contradicted"
    assert evaluation["basis"]["error_model"]["status"] == "unknown"
    decision, = [d for d in plan["decisions"] if d["id"] == "conditional_errors"]
    assert decision["selected"] == "supplied"
    assert decision["basis"]["error_model"]["status"] == "unknown"
    test = decision["basis"]["error_sensitivity"]
    assert test["status"] == "supported" and len(test["sha256"]) == 64
    assert test["evidence"]["split_errors"] == ["mceg/studies/wasp18b/correlation.json"]
    branch, = [d for d in plan["decisions"] if d["id"] == "compare_starts"]
    assert branch["selected"] == "prescribed"
    assert branch["basis"]["paired_paths"]["status"] == "supported"
    assert branch["basis"]["branch_support"]["status"] == "unknown"
    assert branch["basis"]["fit_agreement"]["status"] == "supported"
    assert branch["basis"]["p8_recovery"]["status"] == "unknown"
    # One decision compares three models. Follow the exact one used by each measurement.
    for key, name in (("paired_paths", "paired"), ("fit_agreement", "recovery"), ("p8_recovery", "retrieval")):
        basis = branch["basis"][key]
        pin, = basis["models"]
        assert pin["id"] == "wasp18b." + name and pin["revision"] == "1"
        assert len(pin["sha256"]) == 64 and basis["subject"] and basis["context"]
    assert branch["basis"]["p8_recovery"]["models"][0]["sha256"] == model["sha256"]
    assert all(set(d["basis"]).intersection(plan["requirements"]["required"]) for d in plan["decisions"])


def test_compact_replays_retain_the_full_request_order_and_results():
    for case, count in (("conditional", 30), ("fixed", 20), ("extended", 66),
                        ("fixed_6", 105), ("candidate_path", 4), ("turning_path", 8)):
        path = STUDY / (case + ".json")
        recorded = json.loads(path.read_text())
        replay = load("requests_" + case)
        assert replay["archive"][str(path.relative_to(ROOT))] == sha256(path.read_bytes()).hexdigest()
        assert replay["kernel_sha256"] == recorded["kernel_sha256"]
        assert replay["settings"] == dict(recorded["settings"], observed=[0.] * 121)
        if case in ("candidate_path", "turning_path"):
            assert recorded["layers"] == 122 and not recorded["posterior_validated"]
            assert replay["runs"] == [recorded["run"]]
            states, trajectories = recorded["measurements"], [[recorded["tree"]]]
        else:
            assert recorded["independent_states"] == count
            states, trajectories = recorded["states"], recorded["trajectories"]
        assert len(replay["responses"]) == count == len(states)
        assert [r["point"] for r in replay["responses"]] == [r["parameters"] for r in states]
        assert replay["replay"] == dict(positions=count, streams=len(trajectories), exact_events=True,
                                        transitions=sum(map(len, trajectories)))
        for run, trees in zip(replay["runs"], trajectories, strict=True):
            assert run["status"] == "complete" and len(run["visited"]) == 1 + sum(t["steps"] for t in trees)
            assert [r["steps"] for r in run["events"][1:-1]] == [t["steps"] for t in trees]


def test_same_grid_spectra_keep_the_temperature_and_branch_checks_separate():
    source = STUDY / "response.json"
    result = json.loads(source.read_text())
    assert result["all_local_checks"] and not result["whole_prior_verified"] and not result["hmc_ready"]
    assert result["shared_grids"] == [354, 418] and len(result["measured"]) == 4
    stop, = result["interruptions"]
    assert stop["prefix_reproduced"] and stop["unfinished_iterations"] == 3 and stop["measured_points"] == 0
    assert stop["peak_percent"]["parent"] >= 10.
    for r in result["measured"].values():
        assert r["checked"] and r["root"]["passed"] and r["root"]["same_local_mask"]
        assert all(t["normalized_error"] < 1 for m in r["measurements"] for t in m["checks"])
    a, fine_a, b, fine_b, pair354, pair418 = result["comparisons"]
    for first, finer in ((a, fine_a), (b, fine_b)):
        assert first["second"] == finer["first"]
        assert finer["normalized_spectrum_difference"] < first["normalized_spectrum_difference"] < .001
        for row in (first, finer):
            assert max(row["relative_response_difference"]) < .0025
            for i, change in enumerate(row["candidate_score_difference"]):
                assert abs(change - row["due_to_spectrum"][i] - row["due_to_derivative"][i]) < 1.e-8
    assert a["relative_response_difference"][0] < fine_a["relative_response_difference"][0]
    assert b["relative_response_difference"][0] > fine_b["relative_response_difference"][0]
    assert b["maximum_temperature_response_difference"][2] > 4700.
    for n, pair in ((354, pair354), (418, pair418)):
        record = load(f"distinguish_{n}")
        assert record["archive"][str(source.relative_to(ROOT))] == sha256(source.read_bytes()).hexdigest()
        assert record["solution_order"] == ["a", "b"] and not record["branch_prior_assigned"]
        assert record["cases"]["diagonal"]["distance"] == pair["normalized_spectrum_difference"]
        assert set(record["cases"]) == {"fixed", "diagonal"}
        for case in record["cases"].values():
            assert .498 < case["gaussian_error"] < .5 and max(case["maximum_errors"]) < 1.e-8
            assert len(case["trials"]) == 3 and record["draws_per_duration"] == 1024


def test_physical_turn_retains_failed_linear_predictions_at_discarded_points():
    pilot, full, comparison = map(load, ("candidate_path", "turning_path", "turn_response"))
    assert dict(pilot["settings"], step_size=.48, max_depth=8) == full["settings"]
    assert pilot["tree"]["depth_limited"] and not pilot["tree"]["turned"]
    tree = full["tree"]
    assert tree["turned"] and tree["moved"] and not tree["depth_limited"]
    assert not full["hmc_ready"] and not full["posterior_validated"] and not full["run"]["events"][1]["diverging"]
    for position in full["measurements"]:
        assert not position["active"] and position["derivative_verified"] and position["root"]["passed"]
        assert position["score"]["passed"] and len(position["score"]["checks"]) == 2
    shallow, deep = comparison["shallow"], comparison["deep"]
    assert shallow["within_budget"] and not deep["within_budget"]
    assert shallow["errors"][0] == deep["errors"][0] and shallow["seconds"][0] == deep["seconds"][0]
    assert max(row["max_sigma"] for row in deep["errors"]) < .1
    assert sum(row["weighted_norm"] >= .3 for row in deep["errors"]) == 2
    assert deep["errors"][tree["retained"]]["passed"]
    assert abs(max(abs(e["cumulative"]) for e in deep["edges"]) - tree["maximum_energy_error"]) < 1.e-8


def test_second_turn_keeps_the_first_selection_and_includes_discarded_leaves():
    first, proof = load("turning_path"), load("continued_turn")
    compact, errors = load("requests_continued_turn"), load("second_response")
    assert proof["layers"] == 122 and proof["settings"] == dict(first["settings"], draws=2)
    assert proof["prefix_identical"] and proof["trees"][0] == first["tree"]
    assert proof["selection"]["checks"][0] == first["selection"]["checks"][0]
    assert proof["measurements"][:8] == first["measurements"]
    assert proof["run"]["events"][:2] == first["run"]["events"][:-1]
    assert not proof["posterior_validated"] and not proof["hmc_ready"]
    stop, = proof["stops"]
    assert stop["stage"] == "before_launch" and stop["measured_points"] == 0
    assert stop["peak_percent"]["parent"] >= 10. and proof["measurements"][11]["tag"] == stop["tag"] + "_retry"
    assert compact["responses"][:8] == load("requests_turning_path")["responses"]
    assert compact["runs"] == [proof["run"]]
    assert compact["replay"] == dict(positions=23, streams=1, exact_events=True, transitions=2)
    assert compact["settings"] == dict(proof["settings"], observed=[0.] * 121)
    assert len(compact["responses"]) == len(proof["measurements"]) == 23
    pending = load("next_request")
    assert pending["completed_draws"] == len(proof["trees"]) == 2 and pending["exact_prefix"]
    assert pending["status"] == "pending" and pending["nearby_ignored"]
    assert pending["measured_positions"] == 23 and pending["new_measurements"] == 0
    assert pending["requested"] not in proof["run"]["visited"]
    replay = load("refactor")
    current = replay["cases"]["continued_turn"]
    assert current["pending"] == pending["requested"] and current["exact_events"]
    assert current["positions"] == pending["measured_positions"] and replay["continuation"]["nearby_ignored"]
    for lower, value, upper in zip(proof["settings"]["lower"], pending["requested"],
                                   proof["settings"]["upper"], strict=True):
        assert lower < value < upper
    for measurement, response in zip(proof["measurements"], compact["responses"], strict=True):
        assert measurement["parameters"] == response["point"] and not measurement["active"]
        assert measurement["derivative_verified"] and measurement["root"]["passed"] and measurement["score"]["passed"]
        assert len(measurement["score"]["checks"]) == 2
    assert [tree["steps"] for tree in proof["trees"]] == [7, 15]
    for i, tree in enumerate(proof["trees"]):
        event = proof["run"]["events"][i+1]
        assert not event["diverging"] and tree["turned"] and tree["moved"] and not tree["depth_limited"]
        assert event["theta"] == compact["responses"][tree["retained"]]["point"]
        assert tree["retained"] == proof["selection"]["checks"][i]["retained"]
    assert errors["indices"] == [proof["trees"][0]["retained"], *range(8, 23)]
    selected = errors["selected"]
    assert errors["indices"][selected] == proof["trees"][1]["retained"]
    assert abs(max(abs(e["cumulative"]) for e in errors["edges"]) - proof["trees"][1]["maximum_energy_error"]) < 1.e-8
    for center, expected in (("original", 7), ("refreshed", 6)):
        rows = errors[center]
        assert [r["parameters"] for r in rows] == [proof["run"]["visited"][i] for i in errors["indices"]]
        assert all(r["passed"] == (r["max_sigma"] < .1 and r["weighted_norm"] < .3) for r in rows)
        assert sum(not r["passed"] for r in rows) == expected
    assert errors["refreshed"][selected]["passed"] and not errors["original"][selected]["passed"]
    assert sum(t["max_sigma"] >= .1 for t in errors["refreshed"]) == 2


def test_common_initializer_keeps_the_prior_exception_and_the_matched_tree_choices():
    prior, fits, pilot, grid, fixed = map(
        load, ("common_prior", "grid_recovery", "bounded_paths", "grid_draws", "fixed_6"))
    assert not prior["continuous_support_verified"] and not fits["continuous_support_verified"]
    assert prior["all_matched"] and prior["linear_energy"]["unstable"] == 1
    assert len(prior["states"]) == 45 and len(prior["paired_retries"]) == 1
    assert fits["passed"] and len(fits["parameter_changes"]) == 6
    assert all(row["passed"] for row in fits["paired_roots"])
    assert grid["prefix_identical"] and grid["numerical_replay_passed"]
    assert grid["observation_sha256"] == fixed["observation_sha256"]
    assert grid["states"][:pilot["calls"]] == pilot["states"]
    assert grid["calls"] == 37 and grid["linear_energy"]["unstable"] == 0
    for new, old in zip(grid["trajectories"], fixed["trajectories"], strict=True):
        assert len(new) == 2
        for a, b in zip(new, old[:2], strict=True):
            assert a["turned"] and all(a[k] == b[k] for k in ("directions", "steps", "retained", "moved"))
            assert abs(a["acceptance"] - b["acceptance"]) < 1.e-10


def test_step_control_recovers_the_previous_transition_before_changing_the_step():
    fixed = load("fixed_6")
    screen = load("step_control")
    assert [row["point"] for row in screen["curvature"]] == [s["parameters"] for s in fixed["states"]]
    assert all(row["hessian_error"] < 1.e-9 for row in screen["curvature"])
    assert 4. < max(row["affine"] for row in screen["curvature"]) < 16.
    for trees, control in zip(fixed["trajectories"], screen["controls"], strict=True):
        previous = trees[-2]["retained"]
        first = 1 + sum(t["steps"] for t in trees[:-1])
        retained = trees[-1]["retained"]
        assert retained == previous or retained >= first
        local = 0 if retained == previous else 1 + retained - first
        assert control == dict(trees[-1], retained=local)


def test_rounding_control_and_physical_replay_have_separate_inputs():
    control = load("rounded_proposal")
    assert control["run"]["visited"][1][1] == 0.2
    assert control["logits"][1][1] < -40 and control["previous_error"] == "Nonfinite proposal weight"
    assert control["summary"]["rounded_to_lower"] == 1
    assert 0 < control["summary"]["minimum_offset"] < 1.e-17
    assert control["selection"]["checks"][0]["retained"] == control["trees"][0]["retained"] == 0
    actual = load("logits_6")
    assert actual["exact_events"] and actual["positions"] == 105 and actual["transitions"] == 18
    assert sum(x["evaluations"] for x in actual["streams"]) == 105
    assert all(s["maximum_logit_error"] <= 2.e-10 and not s["rounded_to_lower"] for s in actual["streams"])


def test_eight_draws_replay_rounded_proposals_and_preserve_the_failed_inverse():
    proof = STUDY / "fixed_8.json"
    data = json.loads(proof.read_text())
    compact = load("requests_fixed_8")
    assert compact["archive"][str(proof.relative_to(ROOT))] == sha256(proof.read_bytes()).hexdigest()
    assert data["prefix_identical"] and data["numerical_replay_passed"]
    assert compact["replay"]["exact_events"] and compact["replay"]["transitions"] == 24
    assert [r["point"] for r in compact["responses"]] == [s["parameters"] for s in data["states"]]
    assert sum(len(r["visited"]) for r in compact["runs"]) == data["calls"] == 167
    assert data["logits"][1]["previous_error"] == "Nonfinite proposal weight"
    for run, check in zip(compact["runs"], compact["replay"]["streams"], strict=True):
        assert check["rounded_to_lower"] == sum(p[1] == .2 for p in run["visited"])
        assert check["maximum_logit_error"] <= 2.e-10 and check["minimum_offset"] > 0.
    assert compact["replay"]["streams"][1]["rounded_to_lower"] == 10
    face = load("boundary_scores")
    visits = compact["runs"][1]["visited"]
    assert face["index"] == next(i for i, p in enumerate(visits) if p[1] == .2)
    assert face["passed"] and face["point"] == visits[face["index"]] and len(face["states"]) == 12
    inward = [row for row in face["checks"] if row["axis"] == 1]
    assert len(inward) == 2 and all(row["mask_equal"] and row["physical_relative"] <= 1.e-4
                                      and abs(row["finite_score"] - 1.) < 1.e-8 for row in inward)
    assert max(d["rank_rhat"] for d in data["parameters"].values()) > 1.1
    assert not data["posterior_established"]


def test_restarting_the_ten_draw_trial_keeps_the_eight_draw_parent():
    earlier, current = (load(f"requests_fixed_{n}") for n in (8, 10))
    proof = load("fixed_10")
    assert current["responses"][:len(earlier["responses"])] == earlier["responses"]
    assert current["replay"]["exact_events"] and current["replay"]["positions"] == proof["calls"] == 219
    assert current["replay"]["transitions"] == 30 and proof["moving_draws"] == 29
    assert proof["linear_energy"]["modes"] == 219*32 and not proof["linear_energy"]["unstable"]
    assert not proof["posterior_established"] and not proof["depth_limited_draws"]
    for a, b in zip(earlier["runs"], current["runs"], strict=True):
        assert a["visited"] == b["visited"][:len(a["visited"])]
        assert a["events"][:-1] == b["events"][:len(a["events"])-1]
        assert all(point[1] > .2 for point in b["visited"][len(a["visited"]):])
    assert proof["trajectories"][1][-1]["maximum_energy_error"] > 20.
    assert all(c["divergences"] == 0 for c in proof["chains"])


def test_tenth_transition_preserves_settings_and_all_repeated_work():
    r = load("tenth_step")
    parent = load("fixed_10")
    assert r["settings"]["preceding_draws"] == 9 and r["settings"]["step_size"] == .24
    assert "observed" not in r["settings"] and r["observation_sha256"] == parent["observation_sha256"]
    assert r["numerical_replay_passed"] and r["full_turns"] and r["moving_draws"] == 3
    assert r["calls"] == r["linear_energy"]["states"] == 56 and not r["linear_energy"]["unstable"]
    assert not r["posterior_validated"] and not r["inference_ready"]
    assert [s["repeated"] for s in r["segments"]] == [["batch"], ["batch", "root"], []]
    assert all(s["source"] in r["archive"] for s in r["segments"])
    matched = []
    for i, p in enumerate(r["pairs"]):
        a, b = p["full"], p["half"]
        assert a["starting_state"] == dict(b["starting_state"], step_size=.48)
        assert abs(a["tree"]["maximum_energy_error"] - parent["trajectories"][i][9]["maximum_energy_error"]) < 1.e-8
        assert b["tree"]["maximum_energy_error"] < a["tree"]["maximum_energy_error"]
        assert a["offsets"]["rounded_to_lower"] == b["offsets"]["rounded_to_lower"] == 0
        assert b["tree"]["retained"] == r["selection"][i]["checks"][0]["retained"]
        times = []
        for sign in (-1, 1):
            x, y = [[e for e in path["edges"] if e["direction"] == sign] for path in (a, b)]
            for k, (left, right) in enumerate(zip(x, y[1::2]), 1):
                times.append(dict(full=left["target"], half=right["target"], time=sign*.48*k))
                matched.append(abs(right["cumulative"]) < abs(left["cumulative"]))
        assert times == p["matched"]
    assert (sum(matched), len(matched)) == (23, 25)
    assert [sum(p[k]["tree"]["steps"] for p in r["pairs"]) for k in ("full", "half")] == [31, 53]
    assert r["pairs"][1]["half"]["tree"]["maximum_energy_error"] < .096


def test_peak_gradient_and_hessian_have_separate_precision_tests():
    result = load("step_curvature")
    peak = result["tests"]["maximum"]
    assert result["all_first_derivatives_passed"] and len(result["control"]["states"]) == 12
    assert len(result["control"]["checks"]) == 6 and all(t["passed"] for t in result["control"]["checks"])
    assert not result["all_second_derivatives_passed"] and not peak["passed"]
    assert peak["relative_error"] > result["full_matrix_tolerance"]
    assert all(4. < e["half_step_maximum"] and e["scaled_eigenvalues"][-1]/9. < 4.
               for e in peak["estimates"])


def test_step_pairs_check_both_branches_and_keep_all_shared_times():
    pairs = load("step_pair")["pairs"]
    assert len(pairs) == 3
    matches = []
    for pair in pairs:
        for size, key in ((.48, "full"), (.24, "half")):
            run = pair[key]
            assert run["tree"]["step_size"] == size and run["tree"]["turned"]
            assert len(run["edges"]) == run["tree"]["steps"]
            changes = [0.]
            for edge in run["edges"]:
                assert edge["source"] < edge["target"] == len(changes)
                changes.append(changes[edge["source"]] + edge["work_error"] + edge["kick_change"])
                assert abs(changes[-1] - edge["cumulative"]) < 1.e-10
            assert abs(max(map(abs, changes)) - run["tree"]["maximum_energy_error"]) < 1.e-8
        for match in pair["matched"]:
            a, b = (pair[key]["edges"][match[key] - 1] for key in ("full", "half"))
            assert a["direction"] == b["direction"] and a["direction"] * match["time"] > 0.
            matches.append(abs(a["cumulative"]) > abs(b["cumulative"]))
    assert len(matches) == 14 and sum(matches) == 13
    second = pairs[1]["full"]["edges"]
    jump = max(second, key=lambda edge: abs(edge["change"]))
    assert jump["target"] < next(edge["target"] for edge in second if edge["carbon"] == .2)


def test_third_step_restarts_at_the_same_position_and_reduces_error_at_shared_times():
    pair, half, third = map(load, ("step_pair", "half_step", "third_step"))
    assert third["settings"] == dict(half["settings"], step_size=.16)
    assert third["calls"] == 96 and third["moving_draws"] == 3
    assert third["observation_sha256"] == half["observation_sha256"]
    count = 0
    for row, small in zip(pair["pairs"], third["transitions"], strict=True):
        assert small["starting_state"]["theta"] == row["start"]
        assert small["tree"]["steps"] == 31 and small["tree"]["turned"]
        for sign in (-1, 1):
            paths = [[abs(e["cumulative"]) for e in tree["edges"] if e["direction"] == sign]
                     for tree in (row["full"], row["half"], small)]
            for x, y, z in zip(paths[0], paths[1][1::2], paths[2][2::3]):
                assert z < y < x
                count += 1
    assert count == 11


def test_fresh_momenta_distinguish_common_times_from_whole_path_errors():
    full, half = (load(f"fresh_{step}") for step in (48, 24))
    assert full["settings"] == dict(half["settings"], step_size=.48)
    assert full["settings"]["seeds"] == [20270501, 20270502, 20270503]
    assert full["observation_sha256"] == half["observation_sha256"]
    assert full["calls"] == 32 and half["calls"] == 56
    improved, count = [], 0
    for a, b in zip(full["transitions"], half["transitions"], strict=True):
        assert a["starting_state"] == dict(b["starting_state"], step_size=.48)
        assert all(t["tree"]["turned"] and t["tree"]["moved"] and not t["tree"]["depth_limited"]
                   for t in (a, b))
        improved.append(b["tree"]["maximum_energy_error"] < a["tree"]["maximum_energy_error"])
        for sign in (-1, 1):
            x, y = [[e for e in p["edges"] if e["direction"] == sign] for p in (a, b)]
            for left, right in zip(x, y[1::2]):
                count += 1
                assert abs(right["cumulative"]) < abs(left["cumulative"])
    assert count == 15 and improved == [False, True, True]


def test_conditional_start_keeps_sampling_diagnostics_and_physical_limits_separate():
    comparison = load("conditional_start")
    assert comparison["comparison"]["passed"] and comparison["comparison"]["common"] >= 3
    assert not comparison["posterior_established"] and not comparison["continuous_support_verified"]
    assert len(comparison["prior_chi_square"]) == 27
    for trial, name in (("adaptive", "extended"), ("fixed", "fixed_6")):
        path = STUDY / (name + ".json")
        source = json.loads(path.read_text())
        assert comparison["archive"][str(path.relative_to(ROOT))] == sha256(path.read_bytes()).hexdigest()
        assert source["numerical_replay_passed"] and source["prefix_identical"]
        assert source["settings"]["draws"] == 6 and len(source["chains"]) == 3
        assert source["linear_energy"]["unstable"] == 0
        assert comparison[trial]["limited"] == source["depth_limited_draws"]
        assert comparison[trial]["parameters"] == source["parameters"]


def test_noisy_fit_prefix_keeps_measured_and_linear_contrasts_separate():
    fit = load("fit_geometry")
    steps = fit["steps"]
    assert fit["status"] == "pending" and fit["seed"] == 20261014 and len(steps) == 5
    for step in steps:
        assert abs(step["chi_change"] - step["signal_cost"] + step["noise_gain"]) < 1.e-10
        assert step["weak_direction"][1] > 0. and abs(sum(x*x for x in step["weak_direction"]) - 1.) < 1.e-12
    assert all(0.997 < step["weak_fraction"] <= 1. for step in steps[1:])
    assert steps[-1]["chi_change"] < 0. < steps[-1]["tangent_chi_change"]


def test_recovery_convergence_and_local_precision_have_distinct_outcomes():
    fit, losses, carbon, replay = map(load, ("local_recovery", "recovery_loss", "carbon_response", "fit_replay"))
    exact, noisy = fit["tests"]
    assert exact["passed"] and not noisy["passed"] and not fit["passed"]
    assert fit["status"] == "complete" and not fit["full_recovery_verified"]
    assert replay["summary"]["recovery"] == [True, False]
    assert replay["summary"]["points"] == len(fit["measurements"]) == len(replay["rows"]) - 1
    assert all(len(r["signal"]) == len(r["jac"]) == 121 for r in replay["rows"])
    for case in (exact, noisy):
        assert max(case["spread"]) < .001 and len(case["runs"]) == 2
        for start, run in zip(fit["starts"], case["runs"], strict=True):
            assert run["history"][0]["point"] == start
            last = run["history"][-1]
            assert last["accepted"] and last["predicted_norm"] <= .001 and last["fraction"] <= .0001
    assert carbon["point"] == noisy["runs"][0]["parameters"]
    assert all(t["relative_error"] < 1.e-4 and t["score_error"] <= 1. for t in carbon["tests"])
    assert abs(carbon["local_std"]-losses["tests"][0]["c_o_std"]) < 1.e-9
    for run, loss in zip(noisy["runs"], losses["tests"], strict=True):
        assert run["parameters"] == loss["point"] and not run["uncertainty"]["truth_within_3sigma"]
        assert loss["c_o_shift"] > 3 and loss["linear_minimum"] > loss["feasible_nonlinear"]
        assert abs(loss["linear_minimum"]-loss["independent_minimum"]) < 1.e-8
        assert abs(replay["summary"]["truth_chi_square"]-run["chi_square"]-loss["feasible_nonlinear"]) < 1.e-8


def test_fixed_carbon_pairs_use_new_noise_and_the_full_spectral_difference():
    from math import dist
    from statistics import NormalDist

    normal = NormalDist()
    fixed, measured, loss = map(load, ("carbon_contrast", "fit_replay", "recovery_loss"))
    assert fixed["truth"] == loss["truth"] and fixed["new_fits"] == 0
    assert fixed["visits"] == 1 and not fixed["calibration_adopted"]
    f = {tuple(r["point"]): [x/s for x, s in zip(r["signal"], measured["sigma"], strict=True)]
         for r in measured["rows"]}
    for row, fit in zip(fixed["cases"], loss["tests"], strict=True):
        assert row["endpoint"] == fit["point"] and row["separation"] > .27
        value = dist(f[tuple(row["endpoint"])], f[tuple(fixed["truth"])])
        assert abs(value-row["diagonal"]["distance"]) < 1.e-12
        for model in ("diagonal", "common"):
            trial = row[model]
            d = trial["distance"]
            assert abs(normal.cdf(-d/2)-trial["error"]) < 1.e-12
            both = .95-normal.cdf(d-normal.inv_cdf(.95))
            assert abs(both-trial["minimum_both"]) < 1.e-12
            assert len(trial["gaussian"]) == 2 and set(trial["totality"]) == {"6", "26", "78"}
            for experiment in trial["gaussian"]:
                assert experiment["n"] == 32768
                assert abs(experiment["mistakes"]/32768-trial["error"]) < .01
                assert abs(experiment["both"]/32768-both) < .01
        assert all(r["n"] == 1024 and r["mistakes"]/1024 > row["diagonal"]["error"]
                   for r in row["diagonal"]["totality"].values())


def test_measured_inputs_are_distinct_from_the_synthetic_depth():
    from mceg import load_contract

    contract = load_contract(STUDY / "inference.yaml")
    models = {m.id: m for m in contract.mathematical_models}
    equations = {e.id: e for e in contract.equations}
    for name in ("wasp18b.conditional", "wasp18b.linear", "wasp18b.retrieval"):
        assert models[name].quantities["y"].quantity.id == "datum"
        observation, = [r for r in models[name].relations if r.id == "measurement"]
        assert observation.equation.id == "data_residual"
    assert models["wasp18b.transition"].quantities["y"].quantity.id == "y"
    assert equations["data_residual"].sympy == equations["residual"].sympy


def test_loaded_contract_audits_match_individual_mceg_checks(study, tmp_path):
    from mceg import load_contract
    from mceg.check import check_contract

    path = STUDY / "contract.yaml"
    contract = load_contract(path)
    assessment = next(a for a in contract.assessments if a.id == "anchor_instability")
    decision = next(d for d in contract.decisions if d.id == "separate_equilibrium_from_stability")

    def checked(**kwargs):
        # Loading checks structure. The study reports support and handling separately.
        checks = check_contract(path, {}, root=study.ROOT, **kwargs)["checks"]
        return {c["name"]: c for c in checks
                if c["name"] not in ("structure", "recorded_support", "handling_coverage")}

    for root in (ROOT, tmp_path):
        study.ROOT = root
        evidence = study.evidence_checks(contract, assessment.evidence, {assessment.subject})
        evidence.extend(study.equation_checks(contract, assessment, root))
        choice = study.decision_checks(contract, decision)
        assert {c["name"]: c for c in evidence} == checked(assessment_id=assessment.id)
        assert {c["name"]: c for c in choice} == checked(decision_id=decision.id,
                                                        decision_revision=decision.revision)
        for checks in (evidence, choice):
            failed = {c["name"] for c in checks if c["status"] != "PASS"}
            assert failed == (set() if root == ROOT else {"selected_files", "artifact_hashes"})


def test_investigation_references_do_not_match_an_unrelated_contract(study):
    row = dict(contract="inference", follow_up="repeat", requires=["solved"], sources=["missing.json"])
    issues = study.link_follow_ups([row], {}, {("physics", "solved"): "supported"})
    assert {issue["reference"] for issue in issues} == {"solved", "missing.json"}
    assert row["requires"]["solved"] is None and row["sources"]["missing.json"] == []


def test_study_archive_includes_nested_and_missing_measurements(study, tmp_path):
    from types import SimpleNamespace

    study.ROOT, study.STUDY = tmp_path, tmp_path / "study"
    names = ["study/clip_stop.json", "study/third/clip_stop.json",
             "study/third/table.npz", "study/../other/scan.json"]
    data = SimpleNamespace(artifacts=[SimpleNamespace(source=s) for s in names])
    assert study.measurement_maps(SimpleNamespace(evidence=[data, data])) == set(names[:2])


def test_unreadable_or_changed_archive_keeps_other_checks_visible(study, tmp_path):
    study.ROOT = tmp_path
    content = b"paired response"
    source = tmp_path / "state"
    source.write_bytes(content)
    digest = sha256(content).hexdigest()
    for name, pin in (("checked", digest), ("changed", "0"*64)):
        (tmp_path / (name + ".json")).write_text(json.dumps({"archive": {"state": pin}}))
    files, issues = study.audit_archives(["absent.json", "changed.json", "checked.json"])
    assert files["checked.json"] == {"count": 1, "status": "PASS"}
    assert {item["record"] for item in issues} == {"absent.json", "changed.json"}
    assert files["changed.json"]["status"] == files["absent.json"]["status"] == "FAIL"


def test_external_archive_uses_the_public_record_and_private_locations(study, tmp_path):
    public, private = tmp_path / "public", tmp_path / "private"
    study.ROOT, study.STUDY = public, public / "study"
    public.mkdir()
    folder = private / "study"
    folder.mkdir(parents=True)
    digest = sha256(b"original").hexdigest()
    record = {"archive": {"state": digest}}
    (public / "record.json").write_text(json.dumps(record))
    (folder / "artifact-locations.yaml").write_text(json.dumps({
        "format": "mceg-artifact-locations-v1",
        "locations": [{"source": "state", "sha256": digest, "stored_path": "snapshot"}],
    }))
    (private / "snapshot").write_bytes(b"original")
    assert not study.audit_archives(["record.json"], private)[1]
    (private / "snapshot").write_bytes(b"changed")
    (private / "record.json").write_text(json.dumps({"archive": {"state": sha256(b"changed").hexdigest()}}))
    _, issues = study.audit_archives(["record.json"], private)
    assert [issue["source"] for issue in issues] == ["state"]


def test_recorded_sources_are_checked_separately_from_live_code(study, tmp_path):
    from mceg.integrity import load_artifact_locations

    source = "tools/rce/physical_nuts.py"
    digest = load("requests_continued_turn")["archive"][source]
    locations = load_artifact_locations(study.STUDY / "artifact-locations.yaml")
    stored = locations.paths[source, digest]
    path = tmp_path / stored
    path.parent.mkdir(parents=True)
    path.write_bytes((ROOT / stored).read_bytes())
    study.ROOT = tmp_path
    (tmp_path / "record.json").write_text(json.dumps({"archive": {source: digest}}))
    assert not study.audit_archives(["record.json"])[1]
    path.write_bytes((ROOT / source).read_bytes())
    _, issues = study.audit_archives(["record.json"])
    assert [item["source"] for item in issues] == [source]
