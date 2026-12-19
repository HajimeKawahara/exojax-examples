"""Dyadic continuation from a fixed atmospheric branch anchor."""

import numpy as np

from branch import predict


def propose(anchor, target, limit):
    """Construct an affine seed only. A successful prediction is not a root."""
    log_t, mask = predict(anchor, target)
    lo, hi = anchor.saved["temperature_range_K"]
    if not np.all(np.isfinite(log_t) & (log_t >= np.log(lo)) & (log_t <= np.log(hi))):
        raise ValueError("temperature_domain")
    shift = float(np.max(abs(np.exp(log_t) - anchor.t)))
    if shift >= limit:
        raise ValueError("temperature_step")
    return log_t, mask, shift


def trace(anchor, target, limit, certify, report, *, halvings=16, budget=256):
    """Follow a straight path, retaining only explicitly certified intermediate roots.

    A callback returns a verified anchor at the requested point, or None on a
    recoverable correction failure. A failure never assigns a prior density.
    """
    target = np.asarray(target, float)
    if (target.shape != anchor.p.shape or not np.all(np.isfinite(target))
            or not np.isfinite(limit) or limit <= 0 or halvings < 0 or budget <= 0):
        raise ValueError("Invalid path settings")
    goal = 2**halvings
    width, cursor, current = goal, 0, anchor
    for _ in range(budget):
        end = min(goal, cursor + width)
        point = target if end == goal else anchor.p + (target - anchor.p)*(end/goal)
        event = dict(start=cursor/goal, stop=end/goal, parameters=point.tolist(), certified=False)
        try:
            x, mask, change = propose(current, point, limit)
        except (ValueError, np.linalg.LinAlgError) as error:
            event.update(reason=str(error))
        else:
            event.update(shift_K=change, interfaces=(np.flatnonzero(current.mask != mask)+1).tolist())
            result = certify(current, point.copy(), x, mask)
            if result is not None:
                if not np.array_equal(result.p, point) or result.branch != anchor.branch:
                    raise ValueError("Mismatched continuation endpoint")
                current = result
                event.update(certified=True)
                report(event)
                if end == goal:
                    return current
                cursor, width = end, 2*width
                continue
            event.update(reason="correction_failed")
        report(event)
        if end - cursor == 1:
            raise ValueError("No certified continuation within the refinement limit")
        width = (end - cursor) // 2
    raise ValueError("Continuation budget exhausted")
