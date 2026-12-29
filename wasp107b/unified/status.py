"""MCEG progress."""
from collections import Counter
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parents[1]
trials = here/"results/trial-store/trials"
counts = Counter()
history = []
roots = {}
for file in (here/"work/unified").glob("u*/ticket"):
    group = file.parent.name
    key = file.read_text().strip().split(".")[0]
    if len(key)!=32 or not key.isalnum():
        continue
    folder = trials/key
    plan = json.loads((folder/"start.json").read_text())
    s = plan["settings"]
    assert plan["study"]=="wasp107b.gpu" and s["job"]==group and s["attempt"]=="unified"
    assert plan["max_object_bytes"]<=8192
    refs = plan["referenced_inputs"]
    roots[key] = here
    if "unified/dense.py" in refs:
        roots[key] = here/"work/unified/sources"/plan["inputs"]["unified/dense.py"]
    elif any((here/k).is_symlink() for k in refs if k.endswith("/mdb.npz")):
        roots[key] = here/"work/handoff-stage/wasp107b"
    end = folder/"finish.json"
    tag = "open"
    note = plan["scope"]
    if end.exists():
        report = json.loads(end.read_text())
        tag = report["execution"]
        if tag=="completed" and (report["capture"],report["input_check"])!=("complete","matched"):
            tag = "check"
        note = report["summary"]
    counts[tag] += 1
    history.append((plan["started_at"],group,key,s["stage"],tag,note))

if __name__=="__main__":
    print("WASP-107 b   unified   UTC by start time")
    print("  ".join(f"{t} {n}" for t,n in sorted(counts.items())))
    ordered = sorted(history)
    args = [x for x in sys.argv[1:] if x!="--progress"]
    take = int(args[0]) if args else 5
    for k,(start,job,key,stage,tag,note) in enumerate(ordered):
        if tag=="open" or k>=len(ordered)-take:
            print(start[:19],job,stage,tag,key)
            print("  ",note)
            if tag=="open" and "--progress" in sys.argv:
                cmd = json.loads((trials/key/"start.json").read_text())["command"]
                log = here/"work/unified"/(job+".log")
                if "unified/evidence_runs.py " in cmd and log.is_file():
                    goal = cmd.split("unified/evidence_runs.py ")[1].split()[3]
                    for row in reversed(log.read_text().splitlines()):
                        fields = row.split()
                        if len(fields)==5 and fields[0].isdigit() and fields[1].isdigit():
                            calls,_,live,ess,seconds = fields
                            print(f"   Provisional sampler log at {seconds}s, {calls} calls, "
                                  f"live fraction {live}, proposal ESS {ess} / {goal}")
                            break
                elif log.is_file():
                    rows = [s.split() for s in log.read_text().splitlines()]
                    fits = [x for x in rows if len(x)==6 and x[4]=="seconds" and x[2].isdigit()]
                    if fits:
                        print(f"   {len(fits)} optimizer returns including starts and retries. "
                              f"Last case {fits[-1][0]}")
                        parts = cmd.split("unified/")[-1].split()
                        script,args = parts[0],parts[1:]
                        if script=="linked_carbon.py" and args[0]=="fit":
                            args = args[1:]
                            if len(args)>3 and not args[3].lstrip("'").startswith("profiles="):
                                args[3] = "-"
                        drivers = {"sulfur_levels.py":4,"conserve.py":4,
                                   "low_ch4.py":3,"family.py":3,"linked_carbon.py":3}
                        if script=="co_shape_controls.py" and args[:1]==["refit"]:
                            print(f"   First return for {len({x[0].rsplit('.',1)[0] for x in fits})}/72 fits")
                        if script in drivers:
                            total = 1
                            for part in args[:drivers[script]]:
                                total *= part.count(",")+1
                            if script=="linked_carbon.py" and len(args)>3:
                                for part in args[3:6:2]:
                                    total *= part.count(",")+1
                            keys = {x[0].rsplit(".",1)[0] for x in fits}
                            print(f"   First return for {len(keys)}/{total} fits")
                    elif "unified/co_shape_controls.py" in cmd and stage=="checks":
                        n = sum(len(x)==3 and x[0].startswith("uWidths") for x in rows)
                        print(f"   {n}/9 opacity combinations")
                    elif "unified/fixed_windows.py " in cmd:
                        kind = cmd.split("unified/fixed_windows.py ")[1].split()[0]
                        total = {"carbon":5,"major":8,"pairs":8}.get(kind,6)
                        done = sum(len(x)==4 and all(v.replace(".","",1).isdigit() for v in x)
                                   for x in rows)
                        print(f"   {done}/{total} conditional windows in both orders")
                    elif "unified/dense.py fit " in cmd:
                        total = 3*(1+cmd.split("unified/dense.py fit ")[1].split()[1].count(","))
                        done = sum(len(x)==3 and x[1] in ("mid","short","long") and
                                   x[0].isdigit() and x[2].isdigit() for x in rows)
                        print(f"   {done}/{total} bands over the requested temperatures")
                    elif "unified/response_power.py predict " in cmd:
                        variants = "base quarter outside plus minus wide narrow red blue".split()
                        done = sum(len(x)==1 and x[0] in variants for x in rows)
                        print(f"   {done}/{len(variants)} detector responses")
                    elif "unified/co_resolved.py " in cmd:
                        task = cmd.split("unified/co_resolved.py ")[1].split()[0]
                        if task=="bank":
                            done = sum(len(x)==4 and x[1:]==["(3020,","30,","8)"] for x in rows)
                            print(f"   {done}/10 detector calculations for 29 CO cases")
                        else:
                            done = sum(len(x)==4 and x[0]==task for x in rows)
                            print(f"   {done}/{3 if task.endswith('/admit') else 1} CO contrasts")
                    elif "unified/omnibus.py " in cmd:
                        n,modes,*items = cmd.split("unified/omnibus.py ")[1].split()
                        modes = modes.split(",")
                        total = len(modes)*sum(s.count(",")+1 for s in items)
                        done = sum(len(x)>3 and x[1].startswith("noise") and x[2] in modes for x in rows)
                        print(f"   {done}/{total} joint rank checks at {n} simulations each")
                    elif "unified/diagnose.py " in cmd:
                        total = cmd.split("unified/diagnose.py ")[1].split()[1].count(",")+1
                        done = sum(len(x)>3 and x[1]=="global" for x in rows)
                        print(f"   {done}/{total} residual checks")
                    elif stage=="opacity":
                        grids = [x for x in rows if len(x)==4 and x[2]=="grid"]
                        if grids:
                            band,gas = grids[-1][:2]
                            print(f"   Computed grid {len(grids)} for {band} {gas}")
                    elif "unified/return_projection.py " in cmd:
                        for x in reversed(rows):
                            if len(x)==4 and all(i.isdigit() for i in x[:3]):
                                print(f"   {x[0]} K batch starting at {x[1]} of {x[2]}, {x[3]}s")
                                break
                    elif "unified/cs_average.py " in cmd:
                        done = [x for x in rows if len(x)==4 and x[0].startswith("uInst")
                                and x[1].isdigit() and x[2].isdigit()]
                        if done:
                            n = sum(int(x[2]) for x in done)
                            print(f"   Both abundance shifts at {n} states. Last {done[-1][1]} K")
