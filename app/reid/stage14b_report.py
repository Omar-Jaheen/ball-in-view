"""Phase 3, Stage 14b: the report section (C1 gate vs re-anchoring on 12 new matches)."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from app.reid import new14b, splits, stage14b
from app.reid.chain_metrics import pooled
from app.reid.stage13_report import f1, paired_compare, pfmt

SEEDS = (42, 43, 44)
NAMES = {"anchored": "Team re-anchoring (baseline)", "C1": "C1 gate"}


def available() -> bool:
    return all(stage14b.path(f"match{m}").exists() for m in stage14b.new_matches()) and stage14b.path(
        "models").exists()


def teams(m: int) -> str:
    t = splits.TEAMS.get(m) or new14b.TEAMS.get(m)
    return " vs ".join(t)


def collect() -> dict:
    per = {m: stage14b.load(f"match{m}") for m in stage14b.new_matches()}
    runs = [dict(r, entries=r["entries"].assign(match=r["match"])) for p in per.values() for r in p["runs"]]
    return {"per": per, "runs": runs, "models": stage14b.load("models")}


def sel(runs, v, s=None):
    return [r for r in runs if r["variant"] == v and (s is None or r["seed"] == s)]


def re_entries(rs):
    e = pd.concat([r["entries"] for r in rs], ignore_index=True)
    return e[e.kind == "re_entry"]


def tables(c: dict) -> dict:
    from app.reid.stage14_report import auc

    runs, t = c["runs"], {}
    per = {v: {s: pooled([r["metrics"] for r in sel(runs, v, s)]) for s in SEEDS} for v in NAMES}
    t["per"] = per
    rel = {}
    for v in NAMES:
        ms = [r["metrics"] for r in sel(runs, v, 42)]
        minutes = sum(m["play_minutes"] for m in ms)
        w = sum(r["wrong_rows"] for r in sel(runs, v, 42))
        rel[v] = {"fixes": sum(m["fixing_relabels"] for m in ms) / minutes,
                  "breaks": sum(m["wrong_relabels"] for m in ms) / minutes, "minutes": minutes,
                  "not_kickoff": 100.0 * sum(r["wrong_rows_not_on_screen_at_kickoff"] for r in sel(runs, v, 42)) / w
                  if w else np.nan}
    t["rel"] = rel
    cmp_ = paired_compare(re_entries(sel(runs, "C1", 42)), re_entries(sel(runs, "anchored", 42)))
    cmp_["seeds"] = {s: per["C1"][s]["top1"] - per["anchored"][s]["top1"] for s in SEEDS}
    cmp_["idf1_seeds"] = {s: per["C1"][s]["idf1"] - per["anchored"][s]["idf1"] for s in SEEDS}
    cmp_["ci_ok"] = bool(cmp_["match_ci"][0] > 0)
    cmp_["idf1_ok"] = bool(cmp_["idf1_seeds"][42] >= -1.0)
    cmp_["sign_ok"] = all(x > 0 for x in cmp_["seeds"].values())
    cmp_["passed"] = cmp_["ci_ok"] and cmp_["idf1_ok"] and cmp_["sign_ok"]
    t["cmp"] = cmp_
    pm = []
    for m in stage14b.new_matches():
        row = {"match": m, "teams": teams(m), "periods": c["per"][m]["periods_in_export"]}
        for v in NAMES:
            r = [x for x in sel(runs, v, 42) if x["match"] == m][0]["metrics"]
            k = r["by_kind"]["re_entry"]
            row[v] = (100.0 * k["correct"] / k["n"], 100.0 * 2 * r["idtp"] / (r["rows"] + r["labelled"]),
                      r["fixing_relabels"], r["wrong_relabels"], k["n"])
        pm.append(row)
    t["per_match"] = pm
    th = {s: [0, 0] for s in SEEDS}
    for p in c["per"].values():
        for s, v in p["true_history"].items():
            th[s][0] += v["hits"]
            th[s][1] += v["n"]
    t["true_history"] = {s: 100.0 * h / n for s, (h, n) in th.items()}
    held = [p["held_real"] for p in c["per"].values() if p["held_real"] is not None]
    y = np.concatenate([h["y"] for h in held])
    t["checker_auc"] = (len(y), 100.0 * y.mean(), auc(y, np.concatenate([h["p"] for h in held])))
    t["new_folds"] = splits.folds_by_rule(tuple(splits.DEV_MATCHES) + stage14b.new_matches())
    t["runtime_h"] = sum(p["runtime_s"] for p in c["per"].values()) / 3600
    return t


def markdown(c: dict, t: dict) -> str:
    x, a, b = t["cmp"], t["per"]["anchored"], t["per"]["C1"]
    md = c["models"]
    L = ["", "## Phase 3, Stage 14b: confirmation of the C1 gate on 12 new matches (AI only)", "",
         "**In short.**", "",
         f"* On 12 matches never used before in Phase 3, the C1 gate gives chained top-1 **{f1(b[42]['top1'])}%** vs "
         f"**{f1(a[42]['top1'])}%** for re-anchoring ({x['diff']:+.2f} points, whole-match 95% CI "
         f"{x['match_ci'][0]:+.2f} to {x['match_ci'][1]:+.2f}; seeds 42 / 43 / 44: "
         + " / ".join(f"{x['seeds'][s]:+.2f}" for s in SEEDS) + ").",
         f"* IDF1 {f1(b[42]['idf1'])}% vs {f1(a[42]['idf1'])}% ({x['idf1_seeds'][42]:+.2f} points).",
         f"* Decision rule (fixed before the run): CI lower bound > 0: **{'yes' if x['ci_ok'] else 'no'}**; IDF1 "
         f"not down by more than 1 point: **{'yes' if x['idf1_ok'] else 'no'}**; a gain in all 3 seeds (same sign): "
         f"**{'yes' if x['sign_ok'] else 'no'}**"
         + ("" if x['sign_ok'] else f" ({sum(x['seeds'][s] < 0 for s in SEEDS)} of 3 seeds lower)") + f". Result: **{'confirmed' if x['passed'] else 'not confirmed'}**.",
         "* Whatever the result, these 12 matches now join the development set for Stages 15-18 (24 matches).", ""]
    L += ["### Set-up", "",
          "* **Matches**: the spent Phase 2 locked set (3824-3827) and 8 matches picked from the unused pool "
          "(without the Phase 3 locked set and its replacements) with seed 20261209 "
          "(reports/phase3/stage14b_manifest.json, committed before any result). All 8 exported; no replacement "
          "was needed. **Regulation time only** (periods 1 and 2): 10508 had extra time in its tracking, dropped "
          "before the replay; 10510's tracking stops at the end of regulation time. Unlike 3824-3827, the 8 new "
          "matches share teams with the development set (team identity is not an input).",
          f"* **Models**: trained on the 12 development matches only. Ranker: the final AI only model, seeds 42 / 43 / "
          f"44. Checker: the Stage 14 checker on {md['train_rows']['real']:,} real rows "
          f"({100 * md['train_rows']['real_wrong'] / md['train_rows']['real']:.0f}% wrong; each development match "
          f"replayed by its Stage 13 outer-fold ranker) and {md['train_rows']['injected']:,} injected rows "
          f"({100 * md['train_rows']['injected_wrong'] / md['train_rows']['injected']:.0f}% wrong).",
          f"* **Fixed settings, no tuning on the new matches**: re-anchoring margin {md['margin']:g} m^2 (Stage 13 "
          f"chose {', '.join(f'{v:g}' for v in md['fixed']['margins'])}), C1 tau {md['tau']:g} (Stage 14 chose "
          f"{', '.join(f'{v:g}' for v in md['fixed']['taus'])}); value chosen most often across the 5 folds (tie "
          "rule, not needed: higher pooled inner chained top-1, then the more cautious value). Both arms use the "
          "same margin; the only difference is the gate.",
          "* **One comparison**: C1 vs re-anchoring, chained top-1 on re-entries, seed 42 for the whole-match "
          "bootstrap; IDF1 rule on the seed-42 point estimate; sign checked in seeds 42 / 43 / 44. Everything else "
          "below is reported only. No harness.", ""]
    L += ["### Results (12 new matches)", "",
          "| Variant | Chained top-1 % | Seeds 42 / 43 / 44 | Top-3 % | IDF1 % (seeds 42 / 43 / 44) | Frame accuracy % | "
          "ID switches / match | First swap, median minute | Recovered % | Time to recover, median s | Fixes / min | "
          "Breaks / min | Wrong-name rows from players not on screen at kick-off |",
          "| :--- | ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for v in NAMES:
        p, r = t["per"][v], t["rel"][v]
        q = p[42]
        L.append(f"| {NAMES[v]} | **{f1(q['top1'])}** | " + " / ".join(f1(p[s]["top1"]) for s in SEEDS)
                 + f" | {f1(q['top3'])} | " + " / ".join(f1(p[s]["idf1"]) for s in SEEDS)
                 + f" | {f1(q['frame_accuracy'])} | {f1(q['switches_per_match'], 0)} | "
                 f"{f1(q['first_swap_median_min'], 2)} | {f1(q['recovered_pct'])} | {f1(q['recover_median_s'], 0)} | "
                 f"{r['fixes']:.2f} | {r['breaks']:.2f} | {f1(r['not_kickoff'])}% |")
    L += ["", "**The comparison** (whole-match bootstrap over the 12 new matches, seed 42; 5-minute blocks and "
          "McNemar reported only):", "",
          "| Re-entries | Re-anchoring % | C1 % | Difference | Whole-match 95% CI | p (match) | 5-minute-block 95% CI | "
          "Fixed / broken | McNemar p | Seeds 42 / 43 / 44 | IDF1 difference (42 / 43 / 44) | Passed? |",
          "| ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- | ---: | :--- | :--- | :--- |",
          f"| {x['n']:,} | {f1(x['base'])} | {f1(x['new'])} | {x['diff']:+.2f} | {x['match_ci'][0]:+.2f} to "
          f"{x['match_ci'][1]:+.2f} | {pfmt(x['match_p'], x['p_floor'])} | {x['block_ci'][0]:+.2f} to "
          f"{x['block_ci'][1]:+.2f} | {x['fixed']:,} / {x['broken']:,} | {pfmt(x['mcnemar_p'])} | "
          + " / ".join(f"{x['seeds'][s]:+.2f}" for s in SEEDS) + " | "
          + " / ".join(f"{x['idf1_seeds'][s]:+.2f}" for s in SEEDS) + f" | {'yes' if x['passed'] else 'no'} |", ""]
    L += ["**Per match (seed 42): re-entries, chained top-1 % / IDF1 % / fixes / breaks:**", "",
          "| Match | Re-entries | Team re-anchoring | C1 gate | Difference (top-1) |", "| :--- | ---: | :--- | :--- | ---: |"]
    for r in t["per_match"]:
        an, c1 = r["anchored"], r["C1"]
        L.append(f"| {r['match']} {r['teams']}{' (extra time dropped)' if max(r['periods']) > 2 else ''} | {an[4]:,} | "
                 f"{f1(an[0])} / {f1(an[1])} / {an[2]:,} / {an[3]:,} | {f1(c1[0])} / {f1(c1[1])} / {c1[2]:,} / "
                 f"{c1[3]:,} | {c1[0] - an[0]:+.1f} |")
    th = t["true_history"]
    n, w, au = t["checker_auc"]
    L += ["", f"True-history top-1 on the new matches (the ranker on its own, unchanged by the gate): "
          + " / ".join(f"{th[s]:.2f}%" for s in SEEDS) + " (seeds 42 / 43 / 44).",
          f"The checker on the new matches (re-anchoring replay, seed 42): {n:,} rows, {w:.0f}% wrong, area under "
          f"the curve {au:.3f} (development matches, Stage 14: 0.612).", ""]
    L += ["### Development set for Stages 15-18", "",
          "The 12 new matches join the 12 development matches (24 in all). Folds redrawn by the existing rule "
          "(sorted match IDs, position mod 5); every old fold is split, so Stage 13-14 numbers are not directly "
          "comparable with later stages, and Stage 15 starts by re-running the baseline on these folds:", "",
          "| Fold | Matches |", "| ---: | :--- |"]
    for k, f in enumerate(t["new_folds"]):
        L.append(f"| {k} | {', '.join(str(m) for m in f)} |")
    L += ["", f"Run time: {t['runtime_h']:.1f} h summed over the 12 match jobs.", ""]
    return "\n".join(L)


def section() -> str:
    c = collect()
    t = tables(c)
    with open(stage14b.PHASE3_DIR / "stage14b.pkl", "wb") as handle:
        pickle.dump({"tables": {k: v for k, v in t.items()}}, handle)
    return markdown(c, t)
