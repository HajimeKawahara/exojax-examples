"""Replay the recorded NUTS requests using the pinned ExoJAX checkout."""

from pathlib import Path
import runpy
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
PROVIDER = ROOT / "vendor/exojax"


def source_name(path):
    """Use the original src/ names when resolving links into the submodule."""
    path = Path(path).resolve()
    if path.is_relative_to(PROVIDER / "src"):
        return str(path.relative_to(PROVIDER))
    return str(path.relative_to(ROOT))


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / p) for p in ("src", "tools/rce", "results")]
    import replay_rce_p8_requests_2026_12_15 as records

    # The archived driver checks the digest of every source under its original name.
    with patch.object(records, "name", source_name):
        runpy.run_path(str(ROOT / "results/replay_rce_requests_2026_12_19.py"), run_name="__main__")
