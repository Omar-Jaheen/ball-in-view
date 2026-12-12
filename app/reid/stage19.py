"""Phase 3, Stage 19: the final locked test, run ONCE. See CLAUDE.md (Stage 19 decisions).

``REID_PHASE3_FINAL=1 python -m app.reid final19 --export | --fit | --match M | --combine``

Simple picture
--------------
* Matches: the Phase 3 locked set from the committed manifest (3818, 3837, 3841, 10507); a replacement (in
  manifest order) only if a pick cannot be exported. Regulation time only.
* Models trained on all 36 development matches only: the final AI only ranker (seeds 42/43/44) and the roster
  zones. Nothing is tuned; margin 100 m^2 and w = 1 are the committed decisions.
* Three arms, same ranker and seed: (b) re-anchoring to roster zones (the final system), plain team
  re-anchoring (Stage 13), plain chained (no re-anchoring). Empty candidate list -> unknown in every arm.
* Reported only: (b) vs plain re-anchoring first, then (b) vs plain chained and plain re-anchoring vs plain.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import subprocess
import sys
import time
from pathlib import Path

from app.reid import chained_final as F
from app.reid import lineup as L
from app.reid import locked3, splits, stage14b
from app.reid import stage15 as S
from app.reid import stage16 as G
from app.reid.stage13 import log, opts_for

PHASE3_DIR = F.PHASE3_DIR
EXPORT_ROOT = Path(__file__).resolve().parents[2] / "exports"
MARGIN = 100.0              # fixed 2026-12-10 (Stage 15: 5 of 5 folds; confirmed in 15b); CLAUDE.md Stage 19
W = 1.0                     # fixed 2026-12-10 (Stage 15: 5 of 5 folds; confirmed in 15b); CLAUDE.md Stage 19
PLAIN = math.inf
ARMS = ("b", "anchored", "plain")
DEV36 = G.DEV36


def path(name):
    return PHASE3_DIR / f"stage19_{name}.pkl"


def dump(obj, name):
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    with open(path(name), "wb") as handle:
        pickle.dump(obj, handle)


def load(name):
    with open(path(name), "rb") as handle:
        return pickle.load(handle)


# --------------------------------------------------------------------------- #
# Rules.
# --------------------------------------------------------------------------- #


def manifest() -> dict:
    stored = json.loads(locked3.MANIFEST.read_text())
    if stored["sha256"] != locked3.manifest()["sha256"]:
        raise SystemExit("the locked manifest does not match its seeded pick")
    if tuple(stored["picked"]) != splits.PHASE3_LOCKED_MATCHES:
        raise SystemExit("the locked manifest differs from splits.PHASE3_LOCKED_MATCHES")
    return stored


def exported(m: int) -> bool:
    return (EXPORT_ROOT / str(m) / "export.json").exists() and (EXPORT_ROOT / str(m) / "players.parquet").exists()


def locked_matches() -> tuple[int, ...]:
    """The 4 picks; a pick that cannot be exported is replaced by the next replacement in manifest order."""
    man = manifest()
    reps = list(man["replacements"])
    out = []
    for m in man["picked"]:
        while not exported(m):
            if not reps:
                raise SystemExit("no replacement left")
            log(f"  19: {m} is not exported; replaced by {reps[0]}")
            m = reps.pop(0)
        out.append(int(m))
    return tuple(out)


def check_not_locked(ids) -> None:
    man = manifest()
    bad = sorted(set(int(m) for m in ids) & (set(man["picked"]) | set(man["replacements"])))
    if bad:
        raise ValueError(f"locked matches {bad} must never be used for training or zones")


class FinalData(G.Data):
    """Stage 16 data access (training and zones: the 36 development matches only) that may also rebuild a locked
    match for its replay, only with REID_PHASE3_FINAL=1 (checked again by ``load_match``)."""

    def rebuild(self, m):
        man = manifest()
        if int(m) in set(man["picked"]) | set(man["replacements"]):
            splits.check_phase3_locked([m])
            return stage14b.build(int(m))[1]
        return super().rebuild(m)


# --------------------------------------------------------------------------- #
# One replay.
# --------------------------------------------------------------------------- #


def replay(obs, lineup, trained, seed, blocks, arm: str, record=None):
    """(b): zone re-anchoring (margin 100, w = 1); anchored: Stage 13 team re-anchoring (margin 100); plain: none."""
    if arm == "b":
        chain = L.ZoneAnchorChain(obs, lineup, trained["anchor_zones"], W)
        margin = MARGIN
    elif arm == "anchored":
        chain, margin = F.LabelChain(obs), MARGIN
    elif arm == "plain":
        chain, margin = F.LabelChain(obs), PLAIN
    else:
        raise ValueError(arm)
    cost = F.label_cost_fn(trained["models"][seed], trained["setting"], chain, blocks, record)
    return chain, chain.run_plus(cost, opts_for(margin))


# --------------------------------------------------------------------------- #
# Steps.
# --------------------------------------------------------------------------- #


def export() -> None:
    """Export the picks (and, only if one fails, the next replacement) with the existing export tool."""
    splits.check_phase3_locked(splits.PHASE3_LOCKED_MATCHES)      # needs REID_PHASE3_FINAL=1
    man = manifest()
    reps = list(man["replacements"])
    for m in man["picked"]:
        while True:
            if exported(m):
                log(f"  19 export {m}: already exported")
                break
            t0 = time.perf_counter()
            r = subprocess.run([sys.executable, "-m", "app.export_camera", "--match", str(m)],
                               capture_output=True, text=True)
            if r.returncode == 0 and exported(m):
                log(f"  19 export {m}: done ({time.perf_counter() - t0:.0f} s)")
                break
            log(f"  19 export {m} FAILED:\n{r.stderr[-2000:]}")
            if not reps:
                raise SystemExit("no replacement left")
            m = reps.pop(0)
            log(f"  19: trying replacement {m}")


def fit() -> None:
    check_not_locked(DEV36)
    t0 = time.perf_counter()
    D = FinalData()
    tr = G.fit_fold(D, list(DEV36), F.SEEDS)
    dump({"trained": tr, "train": list(DEV36), "margin": MARGIN, "w": W}, "models")
    log(f"  19 fit: ranker (3 seeds) and zones on {len(DEV36)} development matches ({time.perf_counter() - t0:.0f} s)")


def models() -> dict:
    md = load("models")
    if md["margin"] != MARGIN or md["w"] != W:
        raise SystemExit("stored models were fitted with other settings")
    check_not_locked(md["train"])
    if tuple(md["train"]) != tuple(DEV36) or tuple(md["trained"]["anchor_zones"].matches) != tuple(DEV36):
        raise SystemExit("models or zones were not fitted on the 36 development matches")
    return md


def run_match(m: int) -> None:
    if m not in locked_matches():
        raise SystemExit(f"{m} is not a Stage 19 match")
    if path(f"match{m}").exists():
        raise SystemExit(f"Stage 19 match {m} already ran (run once; no re-run)")
    started = time.perf_counter()
    tr = models()["trained"]
    blocks = F.final_blocks()
    D = FinalData()
    built = D.rebuild(m)
    obs = F.observe(built)
    lu = D.lineup(m, built)
    runs = []
    for seed in F.SEEDS:
        for arm in ARMS:
            chain, result = replay(obs, lu, tr, seed, blocks, arm)
            runs.append(S.summarise(obs, chain, result, arm, seed, m, {"margin": MARGIN, "w": W if arm == "b" else None}))
            del chain, result
    log(f"  19 match {m}: replays done ({(time.perf_counter() - started) / 60:.0f} min)")   # no scores in the log
    th = S.true_history(D, dict(tr, zones=None), [m])
    periods = sorted(int(p) for p in stage14b.load_match_periods(m))
    dump({"match": m, "runs": runs, "true_history": th, "attack_how": lu.attack_how, "groups": lu.groups,
          "attack": lu.attack, "periods_in_export": periods, "runtime_s": time.perf_counter() - started},
         f"match{m}")


def combine() -> int:
    from app.reid import stage13_report

    return stage13_report.main()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.reid final19")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--export", action="store_true")
    g.add_argument("--fit", action="store_true")
    g.add_argument("--match", type=int)
    g.add_argument("--combine", action="store_true")
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    if a.export:
        export()
    elif a.fit:
        fit()
    elif a.match is not None:
        run_match(a.match)
    else:
        return combine()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
