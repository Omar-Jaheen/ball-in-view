"""Phase 3, Stage 15b: confirmation of (b) zone re-anchoring vs re-anchoring on 12 NEW matches. See CLAUDE.md.

``python -m app.reid confirm15b --fit | --match M | --combine | --settings``

Simple picture
--------------
* Models are trained on the 24 development matches only (Stage 15): the final AI only ranker (seeds
  42/43/44), the zones, and the (a) ranker with the line-up inputs (for (c), reported only).
* Fixed settings, read from the committed Stage 15 results (value chosen most often over the 5 folds):
  re-anchoring margin 100 m^2, w = 1 for (b) and (c). Nothing is tuned on the new matches.
* Each new match (regulation time only) is replayed with re-anchoring, (b) and (c), seeds 42/43/44.
  One comparison: (b) vs re-anchoring, chained top-1 on re-entries, whole-match bootstrap.
* Guard (new from 15b on): frame accuracy not worse and identity switches per match not more, in all 3
  seeds (IDF1 rewards labels that follow the wrong person consistently; see CLAUDE.md).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter

from app.reid import chained_final as F
from app.reid import new15b, splits
from app.reid import stage15 as S
from app.reid.stage13 import log

PHASE3_DIR = F.PHASE3_DIR
MARGIN = 100.0      # fixed 2026-12-10 in CLAUDE.md (Stage 15: 100 in 5 of 5 folds)
W = 1.0             # fixed 2026-12-10 in CLAUDE.md (Stage 15: w = 1 for (b) and (c) in 5 of 5 folds)
ARMS = ("anchored", "b", "c")


def new_matches() -> tuple[int, ...]:
    return new15b.picked()


def path(name):
    return PHASE3_DIR / f"stage15b_{name}.pkl"


def dump(obj, name):
    import pickle

    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    with open(path(name), "wb") as handle:
        pickle.dump(obj, handle)


def load(name):
    import pickle

    with open(path(name), "rb") as handle:
        return pickle.load(handle)


# --------------------------------------------------------------------------- #
# Rules.
# --------------------------------------------------------------------------- #


def fixed_settings() -> dict:
    """Recompute margin and w from the committed Stage 15 outer-fold results (no new-match data)."""
    margins, wb, wc = [], [], []
    for k in range(S.N):
        f = S.load(f"outer{k}")
        margins.append(float(f["margin"]))
        wb.append(float(f["w"]["b"]))
        wc.append(float(f["w"]["c"]))
    mode = lambda xs: Counter(xs).most_common(1)[0][0]   # noqa: E731  (all 5 folds agree; no tie to break)
    return {"margin": mode(margins), "w_b": mode(wb), "w_c": mode(wc), "margins": margins, "w_bs": wb, "w_cs": wc}


def check_fixed() -> dict:
    s = fixed_settings()
    if (s["margin"], s["w_b"], s["w_c"]) != (MARGIN, W, W):
        raise SystemExit(f"fixed settings {s} differ from the committed decisions ({MARGIN}, {W}, {W})")
    return s


def check_not_new(matches) -> None:
    bad = sorted(set(int(m) for m in matches) & set(new_matches()))
    if bad:
        raise ValueError(f"new matches {bad} must never be used for training or zones")


class NewData(S.Data):
    """Stage 15 data access that may also rebuild a Stage 15b match (for replays only).

    Training and zones still go through ``S.train`` / ``Data.zones``, which accept development matches only."""

    def rebuild(self, m):
        if int(m) in new_matches():
            splits.check_phase3_locked([m])
            return S.stage14b.build(int(m))[1]
        return super().rebuild(m)


# --------------------------------------------------------------------------- #
# Steps.
# --------------------------------------------------------------------------- #


def fit() -> None:
    check_fixed()
    check_not_new(S.DEV24)
    t0 = time.perf_counter()
    D = S.Data()
    zones = D.zones(list(S.DEV24))
    base = S.train(D, list(S.DEV24), F.SEEDS, None)
    a = S.train(D, list(S.DEV24), F.SEEDS, zones)
    base["anchor_zones"] = zones
    dump({"base": base, "a": a, "zones": zones, "margin": MARGIN, "w": W, "fixed": fixed_settings(),
          "train": list(S.DEV24)}, "models")
    log(f"  15b fit: rankers and zones on {len(S.DEV24)} development matches ({time.perf_counter() - t0:.0f} s)")


def models():
    md = load("models")
    if md["margin"] != MARGIN or md["w"] != W:
        raise SystemExit("stored models were fitted with other settings")
    check_not_new(md["train"])
    if tuple(md["zones"].matches) != tuple(S.DEV24):
        raise SystemExit("zones were not fitted on the 24 development matches")
    return md


def run_match(m: int) -> None:
    if m not in new_matches():
        raise SystemExit(f"{m} is not a Stage 15b match")
    started = time.perf_counter()
    md = models()
    base, a = md["base"], md["a"]
    blocks = F.final_blocks()
    D = NewData()
    built = D.rebuild(m)
    obs = F.observe(built)
    lu = D.lineup(m, built)
    runs = []
    for seed in F.SEEDS:
        for arm, tr, w in (("anchored", base, None), ("b", base, W), ("c", a, W)):
            t0 = time.perf_counter()
            chain, result = S.replay(obs, lu, tr, seed, blocks, MARGIN, w)
            runs.append(S.summarise(obs, chain, result, arm, seed, m, {"margin": MARGIN, "w": w}))
            r = runs[-1]["metrics"]["by_kind"]["re_entry"]
            log(f"  15b match {m} seed {seed} {arm}: {100 * r['correct'] / r['n']:.1f}% "
                f"({time.perf_counter() - t0:.0f} s)")
    th = {"anchored": S.true_history(D, base, [m]), "a": S.true_history(D, a, [m])}
    periods = sorted(int(p) for p in S.stage14b.load_match_periods(m))
    dump({"match": m, "runs": runs, "true_history": th, "attack_how": lu.attack_how, "groups": lu.groups,
          "attack": lu.attack, "periods_in_export": periods, "runtime_s": time.perf_counter() - started},
         f"match{m}")
    log(f"15b match {m} done ({(time.perf_counter() - started) / 60:.0f} min)")


def combine() -> int:
    from app.reid import stage13_report

    return stage13_report.main()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.reid confirm15b")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--fit", action="store_true")
    g.add_argument("--match", type=int)
    g.add_argument("--combine", action="store_true")
    g.add_argument("--settings", action="store_true")
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    if a.fit:
        fit()
    elif a.match is not None:
        run_match(a.match)
    elif a.settings:
        print(check_fixed())
    else:
        return combine()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
