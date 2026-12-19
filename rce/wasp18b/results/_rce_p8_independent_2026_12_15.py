"""Reuse the independent flux executable within one disjoint spectral group.

The original verifier still slices each table, iterates over every state and
integrates each of the four fields on the host. Only wavelength-dependent
operands are dynamic. The second complete block is checked against a separate
compilation with fixed wavelengths. Each shorter final block uses the original
binding. No result, state or executable carries over to another group.
"""

from copy import copy
from types import SimpleNamespace

import jax
import numpy as np

from preflight_rce_wasp18b_p8_opacity_completion import pin, require

FIELDS = ("band_nodes", "star_bands", "band_edges", "band_widths")


def bind_group(context, part):
    """Use the same ExplicitCKDContext for traced and fixed operands."""
    def traced(bands, *args):
        selected = copy(part)
        for key, value in zip(FIELDS, bands, strict=True):
            setattr(selected, key, value)
        return selected.fluxes(*args)

    owner = context.bind(traced, part)
    compiled = None

    def evaluate(bound, *args):
        nonlocal compiled
        owner.check_identity()
        bound.check_identity()
        require(bound.names == owner.names and bound.description()["tables"] == owner.description()["tables"],
                "Changed spectral group")
        operands = (bound.tables, tuple(getattr(bound.column, k) for k in FIELDS), *args)
        if compiled is None:
            compiled = owner.compiled.lower(*operands).compile()
        return compiled(*operands)

    return evaluate


def compare(reference, candidate):
    errors = []
    for old, new in zip(reference, candidate, strict=True):
        left, right = np.asarray(old), np.asarray(new)
        require(left.shape == right.shape and left.dtype == right.dtype == np.float64,
                "Changed spectral shape or precision")
        errors.append(float(np.max(abs(left-right)/(1.e-6 + 1.e-10*abs(left)))))
    require(len(errors) == 4 and max(errors) <= 1. and np.isfinite(errors).all(),
            "Changed spectral operands")
    return errors


def reuse(original):
    def evaluate(column, context, views, physics, points, checkpoint, report):
        groups = [("native", len(column.band_widths), 256)]
        groups += [(meta["name"], len(target.band_widths), 2048)
                   for _, target, meta in physics.engine.split._groups(views)]
        order = iter((name, start, min(count-start, size), size)
                      for name, count, size in groups for start in range(0, count, size))
        provenance = dict(driver=pin(__file__), controls={}, blocks=[])
        report["independent_execution"] = provenance
        compiled = None

        def bind(fn, part):
            nonlocal compiled
            name, start, count, size = next(order)
            require(fn == part.fluxes and len(part.band_widths) == count and "fluxes" not in vars(part),
                    "Unexpected spectral slice")
            bound = context.bind(fn, part)
            record = dict(group=name, start=start, count=count, dynamic=count == size, calls=0)
            provenance["blocks"].append(record)
            if start == 0 or count != size:
                compiled = None
            if count == size and compiled is None:
                compiled = bind_group(context, part)

            def block(*args):
                result = bound(*args) if compiled is None else compiled(bound, *args)
                if start == size and record["calls"] == 0:
                    provenance["controls"][name] = compare(bound(*args), result)
                record["calls"] += 1
                return result

            return block

        result = original(column, SimpleNamespace(bind=bind), views, physics, points, checkpoint, report)
        require(next(order, None) is None, "Dropped spectral interval")
        validate(report)
        return result

    return evaluate


def validate(saved):
    proof = saved["independent_execution"]
    expected = []
    for item in saved["independent_spectral_blocks"]:
        group, start = item["group"], item["start"]
        width = item["stop"] - start
        expected.append(dict(group=group, start=start, count=width, calls=len(saved["points"]),
                             dynamic=width == (256 if group == "native" else 2048)))
    groups = {r["group"] for r in expected}
    require(proof["driver"] == pin(__file__) and proof["blocks"] == expected
            and set(proof["controls"]) == groups and len(groups) == 4
            and all(len(row) == 4 and all(0 <= value <= 1. for value in row)
                    for row in proof["controls"].values()), "Unverified shared flux execution")
    return proof["controls"]
