"""Audit a resource stop before the physical child started.

Use the original continuation driver for all requests and comparisons.
An interruption after a report exists still needs its own original audit.
"""

import json
from pathlib import Path
import runpy
from unittest.mock import patch

import retry_rce_p8_local_recovery_2026_12_16 as retry
from retry_rce_p8_local_recovery_2026_12_16 import BASE, ROOT, interrupted, pin, read, require, verify


def checked_stop(tag, archive):
    prefix = BASE + tag
    if (ROOT/(prefix+"_p7_root.json")).exists():
        return interrupted(tag, archive)
    task = ROOT/(prefix+"_p7_root_task.json")
    files = [ROOT/(prefix+"_status.json"), task, Path(str(task)+".status.json"), Path(str(task)+".memory.jsonl")]
    status, job, stop = map(read, files[:3])
    plan = read(verify(status["plan"]))
    sample, = map(json.loads, files[3].read_text().splitlines())
    peaks = {k: sample[k]["pressure"]["some_avg10"] for k in ("service", "parent")}
    require(status["status"] == stop["status"] == "failed" and not status["completed_stages"]
            and status["active_stage"] == job["name"] == "p7_root" and plan["prefix"] == str(ROOT/prefix)
            and job["plan"] == status["plan"] and stop["task"] == pin(task)
            and status["active_unit"] == stop["service_unit"] == job["service_unit"]
            and sample["service"]["path"].endswith("/"+job["service_unit"])
            and stop["error"] == "ValueError: Memory PSI reached 10 percent"
            and max(peaks.values()) >= plan["pressure_stop_percent"] == 10.
            and stop["child_pid"] is None and not sample["python_processes"]
            and "updated_utc" not in stop and plan["requests"]["p7"] in job["dependencies"]
            and job["output"] == str(ROOT/(prefix+"_p7_root.json"))
            and not any(Path(str(task)+s).exists() for s in (".done.json", ".log", ".resources.txt")),
            "Unverified prelaunch stop")
    for item in [status["plan"], *plan["inputs"], *map(pin, files), pin(__file__)]:
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Changed source")
    return dict(tag=tag, stage="before_launch", peak_percent=peaks, elapsed_s=stop["elapsed_seconds"],
                measured_points=0, request=plan["requests"]["p7"]["sha256"])


if __name__ == "__main__":
    with patch.object(retry, "interrupted", checked_stop):
        runpy.run_module("continue_rce_p8_turning_path_2026_12_18", run_name="__main__")
