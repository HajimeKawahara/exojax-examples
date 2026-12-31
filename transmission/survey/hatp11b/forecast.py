"""Register the predictive mixture and all prerequisites without opening G2."""
from importlib.metadata import version
import sys
import numpy as np
from scipy.special import logsumexp

from gate import REQUIRED, LEDGER, ROLES, require, environment
from likelihood import ARMS
from posterior import pooled, spectra
from trial import WORK, STORE, OUT, read, save, digest


def compare_rules(first, other):
    """Keep the original simulation and quantify sensitivity to GL6 integration."""
    base, quad = [read(WORK/job/"power.json") for job in (first,other)]
    require(base["method"]=="mc" and quad["method"]=="gl6" and base["seeds"]==quad["seeds"],
            "Unpaired calibration methods")
    rows = read(WORK/"pairs1/pairs.json")["ledger"]
    with np.load(WORK/first/"scores.npz") as f, np.load(WORK/other/"scores.npz") as g:
        delta = abs(f["delta"][:,1]-g["delta"][:,1])
    require(len(delta)==base["trials"]==quad["trials"],"Different simulation counts")
    rows = [slice(row["start"],row["end"]) for row in rows if row["phase"]=="verification"]
    change = np.concatenate([delta[idx] for idx in rows])
    base["gl6"] = dict(threshold=quad["threshold"], tests=quad["tests"], passed=quad["passed"],
                       abs_score_change=np.quantile(change,[.5,.95,1.]).tolist(),
                       minimum=quad["rows"]["verification-minimum"], spread95=quad["spread95"],
                       sha256=digest(WORK/other/"power.json"))
    return base


def mixture(job):
    root = WORK / job
    p, logw, runs, idx, info = pooled(root)
    require(np.array_equal(idx, np.arange(len(p))), "Use the full-model trial only")
    require(tuple(read(root/"replay.json")["arms"]) == ARMS, "Changed forecast ordering")
    np.testing.assert_allclose(logsumexp(logw, axis=0), 0., atol=1.e-9)
    planned = WORK / "planned1"
    meta = read(planned/"nominal.json")
    require(meta["role"] == "G2" and meta["response_equal"] and
            meta["source"] == digest(WORK/"design1/nominal.npz") and
            meta["sha256"] == digest(planned/"response.npz"), "Unverified nominal response")
    with np.load(planned/"response.npz") as f:
        colors = f["ratios"]
    return dict(temp=p[:,9], planet=spectra(root,"G"), colors=colors, runs=runs, logw=logw), info


def checks(design, info, power):
    test = read(WORK/"gateTest4/gate.json")
    score = read(WORK/"releaseTest1/test.json")
    cases = ("success", "failed_read", "pending", "unregistered", "wrong_visit", "tampered",
             "code", "catalog", "environment", "hold", "underpowered")
    visits = read("mceg/evidence/visits11.json")
    training = [read(WORK/"design1"/(k+".json")) for k in ("G1","S","M")]
    tests = read(WORK/"scoreTest1/validation.json")
    settings = design["settings"]
    require(design["design"] == digest("hatp11b/design.md") and
            design["protocol"] == digest("hatp11b/protocol.md") and
            design["prior"] == digest(WORK/"pre2022.json"), "Changed experimental design")
    require(design["versions"] == {k:version(k) for k in design["versions"]}, "Changed environment")
    require(all(digest(WORK/"design1"/(k+".json")) == design["visits"][k] and
                visits["visits"][k]["visit"] == ROLES[k] for k in ROLES), "Changed visits")
    require(read(WORK/"pairs1/pairs.json")["settings"] == settings, "Changed calibration scheme")
    check = dict(independence=(visits["reserved"] == "G2" and
                  "reported no prior access" in visits["knowledge"] and not LEDGER.exists()),
        extraction=(all(x["pass_internal_check"] for x in training) and
                    all(a["pass_check"] for a in read(WORK/"injectLight1/check.json"))),
        gas_grid=(read(WORK/"gridTest1/grid.json")["passed"] and
                  read(WORK/"phys1/physics.json")["fast_ppm"] <= .02),
        integration=(min(info["ess"][:4]) >= settings["min_ess"] and
                     max(info["peak"][:4]) <= settings["peak"] and len(set(info["seeds"])) >= 2),
        access_tests=all(test[k]["calls"] == int(k in cases[:2]) and
                         len(test[k]["denied"]) == (1 if k in cases[:2] else 2) for k in cases),
        calibration=(len(set(power["seeds"])) >= 2 and tests["identical"] == 0. and
                     score["missing_and_displaced_denied"] and score["maximum_score_error_nat"] < 1.e-7 and
                     score["gl6_vs_gl12_nat"] <= settings["max_error"] and
                     tests["dense_log_score_error"] < 1.e-7 and
                     read(WORK/"refitTest2/refits.json")["error_nat"] < 1.e-7 and
                     read(WORK/"refitTest2/refits.json")["gl6_nat"] < 1.e-7 and
                     power["gl6"]["abs_score_change"][1] <= settings["max_error"] and
                     (not power["passed"] or power["gl6"]["passed"]) and
                     power["threshold"] == max(0., *power["cutoffs"].values()) and
                     all(row["n"] == settings["count"] for k,row in power["rows"].items()
                         if k.startswith(("verification-", "calibration-")))), **power["tests"])
    require(set(check) == set(REQUIRED) and power["passed"] == all(power["tests"].values()),
            "Incomplete checks")
    return check


def lock(job, validation, confirm):
    require(not LEDGER.exists(), "A previous access exists")
    design = read(WORK / "design1/design.json")
    prediction, info = mixture(job)
    power = compare_rules(validation,confirm)
    status = checks(design, info, power)
    action = "score_once" if all(status.values()) else "defer"
    tid = (OUT/"ticket").read_text().split(".")[0]
    start = read(STORE/"trials"/tid/"start.json")
    pins = start["inputs"]
    require(all(digest(path) == pin for path,pin in pins.items()), "Changed trial inputs")
    np.savez(OUT / "forecast.npz", **prediction)
    save(OUT / "checks.json", status)
    save(OUT / "power.json", power)
    save(OUT / "freeze.json", dict(design=digest(WORK/"design1/design.json"), visits=design["visits"],
         action=action, forecast=digest(OUT/"forecast.npz"), power=digest(OUT/"power.json"),
         checks=digest(OUT/"checks.json"), files=pins, arms=ARMS, training=job, calibration=validation,
         confirmation=confirm,
         role="G2", visit=ROLES["G2"], support=info, environment=environment(),
         estimand="Joint log predictive density of H y in nats. NS minus BS. No conditioning on means.",
         nuisance="Independent uniform coverage on [0,0.2], GL6 and GL12. Analytic Gaussian calibration.",
         controls="Matched +/-8, no wrap. Two independent integrations. See design.md."))
    print(status, action, digest(OUT/"freeze.json"))


if __name__ == "__main__":
    lock(*sys.argv[1:])
