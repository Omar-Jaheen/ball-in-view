"""Stage 7 driver: tune and measure the chained-mode options, leave one match out.

For every test match T (trained on the other two, A and B) and every main
method (Kalman + Hungarian, AI only, Hybrid):

* **Nested tuning.** An option's setting (abstain margin, swap penalty,
  anchor margin) is chosen on the training matches only: replay A in chained
  mode with a method tuned / trained on B alone, and B with one tuned / trained
  on A alone, for every value in the grid. The value with the most correct
  re-entries over A + B wins (ties: the earlier value, and the grid starts
  with "off"). T is never used for any choice.
* **Test.** Replay T with the method tuned / trained on A + B (exactly as in
  the main chained result) and the chosen setting.
* **Combined** = all three options at their separately chosen settings (not
  tuned jointly, to keep the cost down).

Random and nearest last-seen are replayed plainly, for reference.
Results are stored per step in ``reports/stage7/<step>.pkl`` (git-ignored),
so steps can be run one at a time and the report reads them.

    python -m app.reid improve --step abstain|swap|anchor|combined|offline [--workers 5]
    python -m app.reid improve --table          # print the table of everything computed so far
"""

from __future__ import annotations

import argparse
import math
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from app.reid.baselines import nearest_last_seen, random_baseline
from app.reid.chain_plus import OFF, ChainOptions, ChainPlus, cost_function
from app.reid.chained import Chain, make_scorer
from app.reid.data import load_match
from app.reid.entries import build_entries
from app.reid.evaluate import score
from app.reid.id_metrics import id_metrics, row_labels, timelines_from_labels
from app.reid.kalman import KalmanMethod
from app.reid.model import ModelMethod

STAGE7_DIR = Path(__file__).resolve().parents[2] / "reports" / "stage7"
MAIN_METHODS = ("Kalman + Hungarian", "AI only (XGBoost)", "Hybrid (XGBoost + Kalman)")
REFERENCE_METHODS = ("Random", "Nearest last-seen")
GRIDS = {
    "abstain": ("abstain_margin", (0.0, 0.1, 0.2, 0.3, 0.5, 0.7)),
    "swap": ("swap_penalty", (math.inf, 8.0, 5.0, 3.0, 2.0, 1.0)),
    "anchor": ("anchor_margin", (math.inf, 400.0, 200.0, 100.0, 50.0, 25.0)),
}
OPTION_STEPS = tuple(GRIDS)

_BUILTS: dict[int, object] = {}


def _load(match_ids, export_dir=None, data_dir=None) -> None:
    for match_id in match_ids:
        if int(match_id) not in _BUILTS:
            _BUILTS[int(match_id)] = build_entries(load_match(match_id, export_dir, data_dir))


def make_method(name: str, pitches: dict):
    """A fresh, untrained method (each fold / inner fold gets its own, so nothing is shared by accident)."""
    if name == "Kalman + Hungarian":
        return KalmanMethod(pitches)
    if name == "AI only (XGBoost)":
        return ModelMethod(None, "ai_only")
    if name == "Hybrid (XGBoost + Kalman)":
        return ModelMethod(KalmanMethod(pitches), "hybrid")
    raise ValueError(name)


# --------------------------------------------------------------------------- #
# One replay and its numbers.
# --------------------------------------------------------------------------- #


def measure_plus(built, cost_fn, options: ChainOptions) -> dict:
    chain = ChainPlus(built, strict=True)
    result = chain.run_plus(cost_fn, options)
    scores = score(result.entries, result.predictions)
    pred = result.predictions.set_index("entry_index").loc[scores.index]
    rows = result.entries.loc[scores.index]
    scores["truth_in_candidates"] = rows.true_in_candidates.to_numpy()
    scores["abstained"] = pred.abstained.to_numpy()
    scores["delay_s"] = pred.delay_s.to_numpy()
    scores["swapped"] = pred.swapped.to_numpy()
    scores["minute"] = rows.play_time_s.to_numpy() / 60.0
    ids = id_metrics(row_labels(chain.stays, chain.history.base.by_slot, result.timelines))
    return {"scores": scores, "id": ids, "counters": result.counters}


def measure_plain(built, scorer) -> dict:
    chain = Chain(built, strict=True)
    predictions, entries = chain.run(scorer)
    scores = score(entries, predictions)
    scores["truth_in_candidates"] = entries.loc[scores.index].true_in_candidates.to_numpy()
    scores["abstained"] = False
    scores["delay_s"] = 0.0
    scores["swapped"] = False
    scores["minute"] = entries.loc[scores.index].play_time_s.to_numpy() / 60.0
    ids = id_metrics(row_labels(chain.stays, chain.history.base.by_slot,
                                timelines_from_labels(chain.stays, chain.history.labels)))
    return {"scores": scores, "id": ids, "counters": {}}


def _correct_re_entries(measured: dict) -> int:
    s = measured["scores"]
    return int(s.top1[s.kind == "re_entry"].sum())


# --------------------------------------------------------------------------- #
# Jobs (run in worker processes).
# --------------------------------------------------------------------------- #


def _option_job(args) -> list[dict]:
    """Nested tuning + test of one or more option steps for one (test match, method)."""
    match_ids, test_id, method_name, steps, tuned, export_dir, data_dir = args
    _load(match_ids, export_dir, data_dir)
    builts = {m: _BUILTS[int(m)] for m in map(int, match_ids)}
    pitches = {m: b.pitch for m, b in builts.items()}
    test = builts[test_id]
    train_ids = [m for m in builts if m != test_id]
    outer = make_method(method_name, pitches)
    outer_cost = cost_function(outer, test, [builts[m] for m in train_ids])
    out = []

    inner_cost = {}
    if any(step in GRIDS for step in steps):
        inner = make_method(method_name, pitches)          # one instance; keyed by inner test match
        for inner_test in train_ids:
            inner_train = [builts[m] for m in train_ids if m != inner_test]
            inner_cost[inner_test] = cost_function(inner, builts[inner_test], inner_train)
    inner_plain = {}

    for step in steps:
        started = time.perf_counter()
        if step == "plain":
            options, value, inner_scores = OFF, None, {}
        elif step in GRIDS:
            field_name, grid = GRIDS[step]
            inner_scores = {}
            for value in grid:
                options = replace(OFF, **{field_name: value})
                total = 0
                for inner_test in train_ids:
                    if options == OFF:
                        if inner_test not in inner_plain:
                            inner_plain[inner_test] = measure_plus(builts[inner_test], inner_cost[inner_test], OFF)
                        measured = inner_plain[inner_test]
                    else:
                        measured = measure_plus(builts[inner_test], inner_cost[inner_test], options)
                    total += _correct_re_entries(measured)
                inner_scores[value] = total
            value = max(grid, key=lambda v: (inner_scores[v], -grid.index(v)))   # ties -> earlier (off first)
            options = replace(OFF, **{field_name: value})
        elif step == "combined":
            options = replace(OFF, **{GRIDS[s][0]: tuned[(test_id, method_name, s)] for s in GRIDS})
            value, inner_scores = options.label(), {}
        else:
            raise ValueError(step)
        measured = measure_plus(test, outer_cost, options)
        out.append({"step": step, "method": method_name, "match_id": test_id, "train_matches": train_ids,
                    "value": value, "options": asdict(options), "inner_correct": inner_scores,
                    "runtime_s": time.perf_counter() - started, **measured})
    return out


def _reference_job(args) -> list[dict]:
    match_ids, test_id, export_dir, data_dir = args
    _load(match_ids, export_dir, data_dir)
    builts = {m: _BUILTS[int(m)] for m in map(int, match_ids)}
    test = builts[test_id]
    train = [b for m, b in builts.items() if m != test_id]
    out = []
    for name, method in (("Random", random_baseline), ("Nearest last-seen", nearest_last_seen)):
        measured = measure_plain(test, make_scorer(method, test, train))
        out.append({"step": "plain", "method": name, "match_id": test_id, "train_matches": [b.match_id for b in train],
                    "value": None, "options": asdict(OFF), "inner_correct": {}, "runtime_s": 0.0, **measured})
    return out


# --------------------------------------------------------------------------- #
# Running steps and storing results.
# --------------------------------------------------------------------------- #


def load_results(directory: Path = STAGE7_DIR) -> list[dict]:
    results = []
    for path in sorted(directory.glob("*.pkl")):
        with open(path, "rb") as handle:
            results += pickle.load(handle)
    return results


def tuned_values(results: list[dict]) -> dict:
    return {(r["match_id"], r["method"], r["step"]): r["value"] for r in results if r["step"] in GRIDS}


def run_step(step: str, match_ids, workers: int = 5, export_dir=None, data_dir=None,
             directory: Path = STAGE7_DIR, log=print) -> list[dict]:
    """Compute one step for every (test match, method) and save it to ``<directory>/<step>.pkl``."""
    directory.mkdir(parents=True, exist_ok=True)
    match_ids = [int(m) for m in match_ids]
    tuned = tuned_values(load_results(directory))
    if step == "combined":
        missing = [(m, n, s) for m in match_ids for n in MAIN_METHODS for s in GRIDS if (m, n, s) not in tuned]
        if missing:
            raise SystemExit(f"run the option steps first; missing {missing[:3]} ...")
    if step == "offline":
        from app.reid.offline import OFFLINE_METHODS, offline_job

        jobs = [(match_ids, m, n, export_dir, data_dir) for m in match_ids for n in OFFLINE_METHODS]
        function = offline_job
    else:
        steps = ["plain", step] if step == "abstain" else [step]   # "plain" is stored once, with step 1
        jobs = [(match_ids, m, n, steps, tuned, export_dir, data_dir) for m in match_ids for n in MAIN_METHODS]
        function = _option_job
    started = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(function, job) for job in jobs]
        if step == "abstain":
            futures += [pool.submit(_reference_job, (match_ids, m, export_dir, data_dir)) for m in match_ids]
        for future in futures:
            results += future.result()
    log(f"step {step}: {len(results)} results in {time.perf_counter() - started:.0f} s")
    with open(directory / f"{step}.pkl", "wb") as handle:
        pickle.dump(results, handle)
    return results


# --------------------------------------------------------------------------- #
# Tables.
# --------------------------------------------------------------------------- #

STEP_LABELS = {"plain": "Plain chained", "abstain": "1. Abstain", "swap": "2. Swap repair",
               "anchor": "3. Team re-anchoring", "combined": "1+2+3 combined", "offline": "4. Offline (whole match)"}


def results_table(results: list[dict]) -> pd.DataFrame:
    """Pooled over the test matches: one row per (method, step)."""
    rows = []
    keys = sorted({(r["method"], r["step"]) for r in results},
                  key=lambda k: ((REFERENCE_METHODS + MAIN_METHODS).index(k[0]), list(STEP_LABELS).index(k[1])))
    for method, step in keys:
        part = [r for r in results if r["method"] == method and r["step"] == step]
        scores = pd.concat([r["scores"] for r in part])
        re = scores[scores.kind == "re_entry"]
        n_rows = sum(r["id"]["rows"] for r in part)
        labelled = sum(r["id"]["rows"] * (1 - r["id"]["unknown_rows_pct"] / 100) for r in part)
        idtp = sum(r["id"]["idr_pct"] / 100 * r["id"]["rows"] for r in part)
        counters = pd.DataFrame([r["counters"] for r in part]).sum() if part[0]["counters"] else pd.Series(dtype=float)
        rows.append({
            "method": method, "option": STEP_LABELS[step],
            setting_header(results): " / ".join(_fmt_value(r["value"]) for r in sorted(part, key=lambda r: r["match_id"])),
            "top-1 %": round(100 * re.top1.mean(), 1),
            "top-3 %": round(100 * re.top3.mean(), 1) if step != "offline" else float("nan"),
            "abstain %": round(100 * re.abstained.mean(), 1),
            "mean wait s (abstained)": round(float(re.delay_s[re.abstained.astype(bool)].mean()), 2) if re.abstained.any() else 0.0,
            "truth missing %": round(100 * (1 - re.truth_in_candidates.astype(float).mean()), 1),
            "IDF1 %": round(100 * 2 * idtp / (n_rows + labelled), 1),
            "ID switches": int(sum(r["id"]["id_switches"] for r in part)),
            "frame acc %": round(sum(r["id"]["frame_accuracy_pct"] * r["id"]["rows"] for r in part) / n_rows, 1),
            "swaps": int(counters.get("swaps", 0)),
            "anchor relabels": int(counters.get("anchor_relabels", 0)),
            "n": len(re),
        })
    return pd.DataFrame(rows).set_index(["method", "option"])


def setting_header(results: list[dict]) -> str:
    """Column name for the per-match settings, e.g. ``setting (3812/3813/3814)`` (the test matches, in order)."""
    return "setting (" + "/".join(str(m) for m in sorted({int(r["match_id"]) for r in results})) + ")"


def _fmt_value(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return "off" if (math.isinf(value) or value == 0.0) else f"{value:g}"
    return str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.reid improve", description="Stage 7: chained-mode options.")
    parser.add_argument("--matches", nargs="+", default=["3812", "3813", "3814"])
    parser.add_argument("--step", choices=[*OPTION_STEPS, "combined", "offline"])
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--workers", type=int, default=min(5, os.cpu_count() or 1))
    parser.add_argument("--export-dir")
    parser.add_argument("--data-dir")
    args = parser.parse_args(argv)
    if args.step:
        run_step(args.step, args.matches, args.workers, args.export_dir, args.data_dir)
    results = load_results()
    if results:
        with pd.option_context("display.width", 260, "display.max_columns", 30):
            print(results_table(results).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
