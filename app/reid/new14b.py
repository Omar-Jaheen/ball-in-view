"""Phase 3, Stage 14b: the new matches for the C1 confirmation test (picked once, before any 14b result).

Simple picture
--------------
The 12 new matches are the spent Phase 2 locked set (3824-3827) plus 8 picked from the unused pool. The
pool is the 48 unused matches minus the Phase 3 locked set and its 4 replacements (40 matches). The pick
uses the same rule as ``locked3.py`` with its own seed: shuffle the sorted pool with
``numpy.random.default_rng(SEED)`` and take the first 8; the next 4 are replacements, in order, in case a
picked match cannot be exported. The manifest (with a hash) is committed before any Stage 14b result.
After Stage 14b, whatever the result, these 12 join the development set for Stages 15-18.

    python -m app.reid new14b      # writes the manifest (refuses to change an existing one)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from app.reid import locked3, splits

SEED = 20261209
N_PICK = 8
N_REPLACEMENTS = 4
TEAMS = {3821: ("Germany", "Japan"), 3845: ("Netherlands", "Qatar"), 3844: ("Ecuador", "Senegal"),
         3832: ("Tunisia", "Australia"), 10508: ("Morocco", "Spain"), 10516: ("Croatia", "Morocco"),
         10514: ("Argentina", "Croatia"), 10510: ("Croatia", "Brazil"), 10505: ("England", "Senegal"),
         3842: ("Brazil", "Switzerland"), 10503: ("Argentina", "Australia"), 3834: ("France", "Denmark")}
MANIFEST = Path(__file__).resolve().parents[2] / "reports" / "phase3" / "stage14b_manifest.json"


def pool() -> list[int]:
    lm = json.loads(locked3.MANIFEST.read_text())
    excluded = set(lm["picked"]) | set(lm["replacements"])
    return sorted(m for m in locked3.unused() if m not in excluded)


def order(seed: int = SEED) -> list[int]:
    return [int(m) for m in np.random.default_rng(seed).permutation(pool())]


def manifest() -> dict:
    o = order()
    body = {
        "purpose": "Phase 3 Stage 14b: new matches for the C1 vs re-anchoring confirmation test; afterwards "
                   "development matches for Stages 15-18",
        "seed": SEED,
        "rule": "numpy.random.default_rng(seed).permutation(sorted(pool)); first 8 picked, next 4 = replacements",
        "pool": pool(),
        "old_locked": list(splits.FINAL_TEST_MATCHES),
        "picked": o[:N_PICK],
        "replacements": o[N_PICK:N_PICK + N_REPLACEMENTS],
        "teams": {str(m): list(TEAMS[m]) for m in o[:N_PICK + N_REPLACEMENTS]},
        "excluded": {"phase3_locked": list(splits.PHASE3_LOCKED_MATCHES),
                     "phase3_replacements": json.loads(locked3.MANIFEST.read_text())["replacements"]},
        "periods": "regulation time only (periods 1 and 2); extra time dropped before the replay",
        "written": "2026-12-09, before any Stage 14b result",
    }
    body["sha256"] = hashlib.sha256(json.dumps({k: body[k] for k in ("seed", "pool", "old_locked", "picked",
                                                                     "replacements")},
                                               sort_keys=True).encode()).hexdigest()
    return body


def write(path: Path = MANIFEST) -> dict:
    m = manifest()
    if path.is_file():
        if json.loads(path.read_text())["sha256"] != m["sha256"]:
            raise SystemExit(f"{path} exists with a different pick; it is never rewritten")
        return m
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(m, indent=1) + "\n")
    return m


def main(argv=None) -> int:
    m = write()
    print(json.dumps({k: m[k] for k in ("seed", "old_locked", "picked", "replacements", "sha256")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
