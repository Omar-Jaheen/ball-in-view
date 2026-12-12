"""Phase 3: the new locked set (picked once, before any Phase 3 result).

Simple picture
--------------
The data has 64 World Cup matches. 16 were used in Phase 2 (12 development,
4 locked final-test matches that are now spent). From the other 48 we pick 4
with a fixed seed: shuffle the sorted list with ``numpy.random.default_rng(SEED)``
and take the first 4. The next 4 are the replacements, in order, in case a
picked match cannot be exported. The pick and a hash are written to
``reports/phase3/locked_manifest.json`` and committed before any Stage 13
result. Nothing reads these matches before the final locked test, Stage 19 (``splits.check_phase3_locked``).

    python -m app.reid locked3            # writes the manifest (refuses to change an existing one)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from app.reid import splits

SEED = 20261207
ALL_MATCHES: tuple[int, ...] = tuple(range(3812, 3860)) + tuple(range(10502, 10518))   # 48 group + 16 knockout
TEAMS = {3818: ("Mexico", "Poland"), 3837: ("Belgium", "Morocco"), 3841: ("South Korea", "Ghana"),
         10507: ("Brazil", "South Korea"), 3846: ("Wales", "England"), 3840: ("Cameroon", "Serbia"),
         10511: ("Netherlands", "Argentina"), 3838: ("Croatia", "Canada")}
MANIFEST = Path(__file__).resolve().parents[2] / "reports" / "phase3" / "locked_manifest.json"


def unused() -> list[int]:
    used = set(splits.DEV_MATCHES) | set(splits.FINAL_TEST_MATCHES)
    return sorted(m for m in ALL_MATCHES if m not in used)


def order(seed: int = SEED) -> list[int]:
    return [int(m) for m in np.random.default_rng(seed).permutation(unused())]


def manifest() -> dict:
    o = order()
    body = {
        "purpose": "Phase 3 locked set: loaded only in Stage 18, once",
        "seed": SEED,
        "rule": "numpy.random.default_rng(seed).permutation(sorted(unused)); first 4 picked, next 4 = replacements",
        "pool": unused(),
        "picked": o[:4],
        "replacements": o[4:8],
        "teams": {str(m): list(TEAMS[m]) for m in o[:8]},
        "spent_phase2_locked": list(splits.FINAL_TEST_MATCHES),
        "written": "2026-12-08, before any Stage 13 result",
    }
    body["sha256"] = hashlib.sha256(json.dumps({k: body[k] for k in ("seed", "pool", "picked", "replacements")},
                                               sort_keys=True).encode()).hexdigest()
    return body


def write(path: Path = MANIFEST) -> dict:
    m = manifest()
    if tuple(m["picked"]) != splits.PHASE3_LOCKED_MATCHES:
        raise SystemExit(f"pick {m['picked']} differs from splits.PHASE3_LOCKED_MATCHES")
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
