"""Audit the C482 turn repeat without reusing a partial preparation."""

import json
from pathlib import Path
from unittest.mock import patch

import measure_rce_p8_local_2026_12_15 as local
from measure_rce_p8_local_2026_12_15 import ROOT, pin, read, require, review, verify


def compare(previous, tag):
    old, new = [ROOT/"results"/("rce_p8_"+k) for k in (previous, tag)]
    first, second = [read(str(f)+"_plan.json") for f in (old, new)]
    require(set(first) == set(second) and all(first[k] == second[k] for k in first
          if k not in ("prefix", "service_unit")), "Changed physical plan")
    require(second["options"] == ["--experiment", "turn"] and second["branches"] == ["a"]
            and second["seconds"] == 8400 and second["prefix"] == str(new), "Different C482 test")
    controls = read(verify(second["control"]))
    require(all(controls[k] == v for k, v in json.loads(json.dumps(local.controls("turn"))).items()),
            "Different turn controls")
    return old, new


def failed(old):
    paths = [Path(str(old)+suffix) for suffix in ("_plan.json", "_status.json", "_a.json", "_a_task.json",
              "_a_task.json.status.json", "_a_task.json.memory.jsonl", "_a_task.json.log")]
    plan, state, stage, task, status = map(read, paths[:5])
    memory = [json.loads(row) for row in paths[5].read_text().splitlines()]
    require(state["plan"] == task["plan"] == pin(paths[0]) and status["task"] == pin(paths[3])
            and state["status"] == status["status"] == "failed" and not state["completed_stages"]
            and not Path(str(paths[3])+".done.json").exists()
            and status["error"] == "ValueError: Memory PSI reached 10 percent"
            and stage["stage"] == "prepare_views" and not stage["hmc_ready"], "Unexpected interruption")
    data = {}
    for domain in ("service", "parent"):
        fields = [row[domain] for row in memory]
        data[domain] = dict(peak=max(r["pressure"]["some_avg10"] for r in fields),
            oom_kills=fields[-1]["events"]["oom_kill"]-fields[0]["events"]["oom_kill"])
    require(data["service"]["peak"] >= 10., "Missing pressure event")
    return paths, dict(stage=stage["stage"], cause=status["error"], metrics=data, samples=len(memory),
                       seconds=status["elapsed_seconds"], reused_states=0, identical_inputs=len(plan["inputs"]))


def inspect(previous="turn_2026_12_15_shared", tag="turn_2026_12_15_repeat", *, partial=False):
    old, new = compare(previous, tag)
    paths, stop = failed(old)
    if partial:
        return stop
    with patch.dict(review.PROTOCOLS, {"turn": (tag, local)}):
        result = review.review("turn")
    saved = read(str(new)+"_a.json")
    require(saved["experiment"] == "turn" and pin(str(new)+"_plan.json") == read(str(new)+"_status.json")["plan"],
            "Wrong C482 plan")
    for path in [*paths, Path(__file__).resolve()]:
        result["archive"][str(path.relative_to(ROOT))] = pin(path)["sha256"]
    return dict(result, interruption=stop, shared_flux_checks=local.bands.validate(saved))


if __name__ == "__main__":
    target = ROOT/"mceg/studies/wasp18b/turn.json"
    result = inspect()
    with target.open("x") as out:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=out)
    print(result["interruption"])
