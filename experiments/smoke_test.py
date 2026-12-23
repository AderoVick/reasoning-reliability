"""Fast end-to-end check: one small replicate per scenario.

Used in CI to make sure the study pipeline runs; the numbers it prints are
not results.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

import run_study as S  # noqa: E402  (same folder)


def main():
    for s, regime in enumerate(S.REGIMES):
        for profile in S.PROFILE_NAMES:
            rows = S.one_replicate((s, regime, profile, 0, 400, 60, 200))
            assert {r["method"] for r in rows} == set(S.METHODS)
            assert all(np.isfinite(r["est"]) and r["lo"] <= r["est"] + 1e-9 <= r["hi"] + 2e-9 for r in rows)
            print(f"{regime:12s} {profile:8s} ok  invalid share among correct = {rows[0]['truth']:.3f}")
    brows = S.one_budget_replicate((0, "recall", 0, 800))
    assert len(brows) == 3 * len(S.BUDGETS)
    row, by_len, ver = S.describe_profile((0, "careful", 3000))
    assert 0 < row["theta"] < 1 and len(by_len) == 6 and len(ver) == 3
    print("smoke test passed")


if __name__ == "__main__":
    main()
