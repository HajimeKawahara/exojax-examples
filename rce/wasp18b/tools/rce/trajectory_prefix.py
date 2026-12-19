"""Preserve every measured leaf when extending unequal-length NUTS paths."""


def replay_both(replay, previous, batches):
    """Keep streams at the original draw limit until every pilot has finished.

    The first replay verifies all earlier batches, including those with
    finished streams. Only the terminal event is replaced by further draws.
    The second replay checks requests made after the extension.
    """
    if not batches or not previous or any(r["status"] != "complete" for r in previous):
        raise ValueError("A complete pilot is required")

    def check(history, runs):
        if history[:len(batches)] != batches:
            raise ValueError("Changed original requests")
        replay(batches, previous)
        for old, new in zip(previous, runs, strict=True):
            events = old["events"][:-1]
            if (old["events"][-1]["event"] != "complete" or new["events"][:len(events)] != events
                    or old["visited"] != new["visited"][:len(old["visited"])]):
                raise ValueError("Extended chain differs from its original trajectory")
        replay(history[len(batches):], runs)
    return check
