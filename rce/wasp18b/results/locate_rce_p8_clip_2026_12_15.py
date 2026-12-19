"""Locate every active near-clip in a resolved P8 spectrum, one table at a time.

Read all original chunk archives with their strict metadata, schema and
hash checks. For the diagnostic, commute pressure remapping with the
temperature row gather. Also retain a wider search window for roundoff.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from measure_rce_p8_line_tables_2026_12_15 import ROOT, model, pin, read, require, setup, stream, tables, verify


@jax.jit
def examine(logt, dt, table, mapping):
    inv, values, slopes, floor = table
    left, right, w = mapping
    t = jnp.exp(logt)
    k = jnp.clip(jnp.searchsorted(inv, 1./t, side="right")-1, 0, len(inv)-2)
    i = k[:, None]+jnp.arange(2)

    def gather(data):
        a = data[left[:, None], i]
        b = data[right[:, None], i]
        return a+w[:, None, None]*(b-a)

    def raw(u):
        def row(ti, coords, f, g):
            return tables.core.interpolate_log_cross_section(ti[None], coords, f[None], g[None])[0]
        return jax.vmap(row)(jnp.exp(u), inv[i], gather(values), gather(slopes))

    value, slope = jax.jvp(raw, (logt,), (jnp.ones_like(logt),))
    eps = 64*jnp.finfo(value.dtype).eps*jnp.maximum(1., abs(value))
    ceiling = jnp.log(jnp.finfo(value.dtype).max) - jnp.log(jnp.array(2., value.dtype))
    dist = jnp.minimum(abs(value-floor), abs(value-ceiling))
    near = dist <= eps
    split = jax.lax.map(lambda u: jnp.sum(near & (abs(slope*u[:, None]) > eps)), dt.T)
    broad = (dist <= 8.*eps) & (abs(slope)*jnp.max(abs(dt), axis=1)[:, None] > eps/8.)
    valid = jnp.all(jnp.isfinite(value) & jnp.isfinite(slope))
    return jnp.sum(near), split, broad, valid, k


def detail(table, nu, mapping, r, w, k, t, dt):
    inv, f, g, floor = table
    l, h, a = (v[r] for v in mapping)
    def samples(data):
        # The two pressure nodes and two temperature nodes in the original table.
        return np.asarray(data)[[l, h], k:k+2, w].tolist()
    return dict(row=int(r), column=int(w), nu=float(nu[w]), pressure_indices=[int(l), int(h)],
        weight=float(a), log_temperature=float(t[r]), direction=dt[r].tolist(),
        inverse_index=int(k), inverse=np.asarray(inv[k:k+2]).tolist(), floor=float(floor),
        f=samples(f), g=samples(g))


def load():
    accepted, _ = setup.load_saved()
    manifest = setup.load_manifest(verify(accepted["manifest"]))
    _, plan = stream.load_streaming_opacities(manifest)
    require(len(plan.species) == 8 and len(plan.chunks) == len(plan.grids) == 84
            and len(plan.nu) == 681951, "Changed line grid")
    return accepted["manifest"], plan


def checked(plan, index, name):
    entry = plan.chunks[index][name]
    stream._verify(entry.path, entry.sha256)
    stream._verify(entry.metadata_path, entry.metadata_sha256)
    opa = stream.OpaDiffgrid.from_saved_opa(str(entry.path))
    require(np.array_equal(opa.nu_grid, plan.grids[index]), "Changed coefficient grid")
    opa.check_pressure_grid(plan.source_pressure)
    z = opa.diffgrid_info
    return z.inverse_temperature_grid, *(getattr(z, key) for key in stream.COEFFICIENTS), z.log_cross_section_floor


def locate(source, out):
    start = monotonic()
    saved = read(source)
    receipt = source.with_name(source.stem+"_audit.json")
    audit = read(receipt)
    root = verify(saved["root"])
    p = np.asarray(read(root)["pressure_nodes_bar"])[:-1]
    require(pin(source) in audit["inputs"] and audit["evidence_audit_passed"]
            and jax.default_backend() == "cpu" and jax.config.x64_enabled, "Unpaired source")
    with np.load(verify(saved["measurements"])) as z:
        t = z["temperature_K"][0, :-1]
        dt = z["temperature_response"][:-1]/t[:, None]
        x = np.log(t)
    require(p.shape == x.shape and dt.shape == (len(p), 3), "Different grid")
    report = dict(schema="exojax.p8-clip-locator/1", source=pin(source), root=pin(root),
        inputs=list(map(pin, [source, receipt, root, verify(saved["measurements"]), __file__, stream.__file__,
                    tables.core.__file__, model.__file__, setup.__file__])), diagnostics=saved["diagnostics"],
        near=0, split=[0]*3, events=[], chunks=0, verified=False, verified_tables_sha256=None)

    def save():
        report["seconds"] = monotonic()-start
        out.write_text(json.dumps(report, allow_nan=False, indent=2))
        print(round(report["seconds"], 2), report["chunks"], report["near"], report["split"],
              len(report["events"]), flush=True)
        require(report["seconds"] < 20000., "Clip measurement budget")

    with out.open("x"):
        pass
    save()
    report["manifest"], plan = load()
    mapping = stream.pressure_interpolation(plan.source_pressure, p)
    report["verified_tables_sha256"] = sha256(json.dumps(plan.provenance["file_sha256"],
        sort_keys=True).encode()).hexdigest()
    save()
    with model.accepted_coefficient_reader(SimpleNamespace(resolved_stream=plan), report):
        for index, grid in enumerate(plan.grids):
            for name in plan.species:
                table = checked(plan, index, name)
                near, split, broad, valid, k = examine(x, dt, table, mapping)
                require(bool(valid), "Nonfinite derivative")
                report["near"] += int(near)
                report["split"] = (np.array(report["split"])+np.asarray(split)).tolist()
                ids = np.argwhere(np.asarray(broad))
                require(len(ids) < 1024, "Unexpected density of near-boundary slopes")
                for r, w in ids:
                    event = detail(table, grid, mapping, r, w, int(k[r]), x, dt)
                    report["events"].append(dict(event, chunk=index, species=name))
                del table
            report["chunks"] = index+1
            save()
    require(report["coefficient_compatibility"]["reads"] == 672 and
            report["coefficient_compatibility"]["restored"], "Missing line data")
    for f in report["inputs"]:
        verify(f)
    report["verified"] = True
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    locate(args.source.resolve(), args.output)
