"""Check transferred MCEG records locally. Never follow external input URIs."""
from collections import Counter
import sys

from mceg.trial import verify
from status import here, history, roots, trials


def check(gpu=False):
    if gpu:
        jobs = [(f.parent.name, f.read_text().split(".")[0], here)
                for f in (here/"work/gpu").glob("*/ticket")]
    else:
        jobs = [(job, key, roots[key]) for _,job,key,*_ in history]
    if not jobs:
        raise ValueError("No transferred tickets")
    counts = Counter()
    external = set()
    for i,(job,key,root) in enumerate(sorted(jobs),1):
        report = verify(key,store=trials.parent,work=root)
        end = report["finish"]
        if not end or report["parent_issues"] or end["input_check"]!="matched":
            raise ValueError(f"Check {job} input, parent and finish records")
        for row in report["files"]:
            if gpu and row["group"]=="external_inputs":
                external.add((row["source"],row["expected_sha256"]))
            elif row["status"]!="PASS":
                raise ValueError((job, row))
        if end["execution"]=="completed" and end["capture"]!="complete":
            raise ValueError(f"Incomplete output capture for {job}")
        counts[end["execution"]]+=1
        if i%100==0:
            print(i,len(jobs),flush=True)
    print("Verified local files and parent records.",dict(counts))
    if external:
        print(len(external),"external input pins require the separate sources.sha256 check.")


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--prior-gpu"]):
        raise SystemExit("Usage: verify_transfer.py [--prior-gpu]")
    check(bool(sys.argv[1:]))
