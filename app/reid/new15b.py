"""Phase 3, Stage 15b: the new matches for the (b) confirmation test (picked once, before any 15b result).

Simple picture
--------------
The pool is what is left of the Stage 14b pool after its 8 picks and 4 replacements (28 matches; the
Phase 3 locked set and its replacements were already excluded there). Same rule as ``new14b.py`` with a
new seed: shuffle the sorted pool with ``numpy.random.default_rng(SEED)`` and take the first 12; the next
4 are replacements, in order, in case a picked match cannot be exported. The manifest (with a hash) is
committed before any Stage 15b result. After Stage 15b, whatever the result, these 12 join the
development set for Stage 16 on (36 matches).

    python -m app.reid new15b      # writes the manifest (refuses to change an existing one)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from app.reid import new14b, splits

SEED = 20261210
N_PICK = 12
N_REPLACEMENTS = 4
TEAMS = {10504: ("France", "Poland"), 3823: ("Belgium", "Canada"), 3854: ("Japan", "Spain"),
         3851: ("Saudi Arabia", "Mexico"), 3843: ("Portugal", "Uruguay"), 10515: ("France", "Morocco"),
         3858: ("Serbia", "Switzerland"), 3847: ("Iran", "United States"), 3859: ("Cameroon", "Brazil"),
         3857: ("South Korea", "Portugal"), 10513: ("England", "France"), 3830: ("Netherlands", "Ecuador"),
         3819: ("France", "Australia"), 10502: ("Netherlands", "United States"), 3822: ("Spain", "Costa Rica"),
         3820: ("Morocco", "Croatia")}
MANIFEST = Path(__file__).resolve().parents[2] / "reports" / "phase3" / "stage15b_manifest.json"


def pool() -> list[int]:
    m14 = json.loads(new14b.MANIFEST.read_text())
    used = set(m14["picked"]) | set(m14["replacements"])
    return sorted(int(m) for m in m14["pool"] if m not in used)


def order(seed: int = SEED) -> list[int]:
    return [int(m) for m in np.random.default_rng(seed).permutation(pool())]


def manifest() -> dict:
    o = order()
    m14 = json.loads(new14b.MANIFEST.read_text())
    body = {
        "purpose": "Phase 3 Stage 15b: new matches for the (b) zone re-anchoring vs re-anchoring confirmation "
                   "test; afterwards development matches for Stage 16 on",
        "seed": SEED,
        "rule": "numpy.random.default_rng(seed).permutation(sorted(pool)); first 12 picked, next 4 = replacements",
        "pool": pool(),
        "picked": o[:N_PICK],
        "replacements": o[N_PICK:N_PICK + N_REPLACEMENTS],
        "teams": {str(m): list(TEAMS[m]) for m in o[:N_PICK + N_REPLACEMENTS]},
        "excluded": {"phase3_locked": list(splits.PHASE3_LOCKED_MATCHES),
                     "phase3_replacements": m14["excluded"]["phase3_replacements"],
                     "stage14b_picked": m14["picked"], "stage14b_replacements": m14["replacements"]},
        "periods": "regulation time only (periods 1 and 2); extra time dropped before the replay",
        "written": "2026-12-10, before any Stage 15b result",
    }
    body["sha256"] = hashlib.sha256(json.dumps({k: body[k] for k in ("seed", "pool", "picked", "replacements")},
                                               sort_keys=True).encode()).hexdigest()
    return body


def picked() -> tuple[int, ...]:
    return tuple(int(m) for m in json.loads(MANIFEST.read_text())["picked"])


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
    print(json.dumps({k: m[k] for k in ("seed", "picked", "replacements", "sha256")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
