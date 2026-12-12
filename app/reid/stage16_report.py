"""Phase 3, Stage 16: the report section (deferred decisions on top of (b), 36 development matches)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.reid import defer as DF
from app.reid import new14b, new15b, splits
from app.reid import stage16 as G
from app.reid.chain_metrics import pooled
from app.reid.stage13_report import f1, paired_compare, pfmt

SEEDS = (42, 43, 44)
NAMES = {"off": "(b) re-anchoring to zones (baseline)", "defer": "Stage 16: deferred decisions"}
KINDS = {"re_entry": "Re-entries", "first_entry": "Starters' later first entries",
         "sub_first": "Substitutes' first entries", "period_start": "Second-half start"}


def available() -> bool:
    return all(G.path(f"outer{k}").exists() for k in range(G.N))


def teams(m: int) -> str:
    t = splits.TEAMS.get(m) or new14b.TEAMS.get(m) or new15b.TEAMS.get(m)
    return " vs ".join(t) if t else str(m)


def collect() -> dict:
    folds = [G.load(f"outer{k}") for k in range(G.N)]
    runs = [dict(r, entries=r["entries"].assign(match=r["match"]), fold=f["fold"]) for f in folds for r in f["runs"]]
    return {"folds": folds, "runs": runs, "timing": G.load("timing")}


def sel(runs, v, s=None, matches=None):
    return [r for r in runs if r["variant"] == v and (s is None or r["seed"] == s)
            and (matches is None or r["match"] in matches)]


def entries(rs, kind="re_entry"):
    e = pd.concat([r["entries"] for r in rs], ignore_index=True)
    return e[e.kind == kind]


def net_credit(rs) -> float:
    ms = [r["metrics"] for r in rs]
    return 100.0 * sum(m["idtp"] - m["right_rows"] for m in ms) / sum(m["labelled"] for m in ms)


def decisions(rs) -> pd.DataFrame:
    """Committed decisions with kind and correctness (entries scored by the replay)."""
    out = []
    for r in rs:
        d = r["decisions"].merge(r["entries"][["entry_index", "kind", "correct"]], on="entry_index", how="left")
        out.append(d.assign(match=r["match"]))
    return pd.concat(out, ignore_index=True)


def tables(c: dict) -> dict:
    runs, folds, t = c["runs"], c["folds"], {}
    per = {v: {s: pooled([r["metrics"] for r in sel(runs, v, s)]) for s in SEEDS} for v in NAMES}
    t["per"] = per
    t["credit"] = {v: {s: net_credit(sel(runs, v, s)) for s in SEEDS} for v in NAMES}
    rel = {}
    for v in NAMES:
        rs = sel(runs, v, 42)
        ms = [r["metrics"] for r in rs]
        minutes = sum(m["play_minutes"] for m in ms)
        fm = {h: [sum(r["first_minute"].get(h, {}).get(k, 0) for r in rs) for k in ("right", "rows")] for h in (1, 2)}
        rel[v] = {"fixes": sum(m["fixing_relabels"] for m in ms) / minutes,
                  "breaks": sum(m["wrong_relabels"] for m in ms) / minutes,
                  "first_minute": {h: 100.0 * a / b if b else np.nan for h, (a, b) in fm.items()}}
    t["rel"] = rel
    cmp_ = paired_compare(entries(sel(runs, "defer", 42)), entries(sel(runs, "off", 42)))
    cmp_["seeds"] = {s: per["defer"][s]["top1"] - per["off"][s]["top1"] for s in SEEDS}
    cmp_["frame_seeds"] = {s: per["defer"][s]["frame_accuracy"] - per["off"][s]["frame_accuracy"] for s in SEEDS}
    cmp_["switch_seeds"] = {s: per["defer"][s]["switches_per_match"] - per["off"][s]["switches_per_match"]
                            for s in SEEDS}
    cmp_["idf1_seeds"] = {s: per["defer"][s]["idf1"] - per["off"][s]["idf1"] for s in SEEDS}
    cmp_["ci_ok"] = bool(cmp_["match_ci"][0] > 0)
    cmp_["same_sign"] = all(x > 0 for x in cmp_["seeds"].values())
    cmp_["guard_frame"] = all(x >= 0 for x in cmp_["frame_seeds"].values())
    cmp_["guard_switches"] = all(x <= 0 for x in cmp_["switch_seeds"].values())
    cmp_["passed"] = cmp_["ci_ok"] and cmp_["same_sign"] and cmp_["guard_frame"] and cmp_["guard_switches"]
    t["cmp"] = cmp_
    # latency and how decisions ended (seed 42, Stage 16 arm)
    d = decisions(sel(runs, "defer", 42))
    lat = []
    for kind in KINDS:
        x = d[d.kind == kind]
        if not len(x):
            continue
        w = x[x.abstained]
        lat.append({"kind": kind, "n": len(x), "deferred": 100.0 * x.abstained.mean(),
                    "mean": x.delay_s.mean(), "median_waited": w.delay_s.median() if len(w) else np.nan,
                    "p90_waited": w.delay_s.quantile(0.9) if len(w) else np.nan,
                    "ended": {e: int((x.ended == e).sum()) for e in DF.ENDED},
                    "waited_right": 100.0 * w.correct.mean() if len(w) else np.nan})
    t["latency"] = lat
    # by kind (top-1)
    bk = []
    for kind in KINDS:
        row = {"kind": kind}
        for v in NAMES:
            e = entries(sel(runs, v, 42), kind)
            row[v] = (100.0 * e.correct.mean() if len(e) else np.nan, len(e))
        try:
            row["ci"] = paired_compare(entries(sel(runs, "defer", 42), kind), entries(sel(runs, "off", 42), kind))["match_ci"]
        except Exception:                                      # noqa: BLE001  (too few entries)
            row["ci"] = (np.nan, np.nan)
        bk.append(row)
    t["by_kind"] = bk
    # report-only: entry-frame inputs (folds that chose a deferral setting)
    folds_defer = [f for f in folds if f["chosen"] != G.OFF]
    ms = [m for f in folds_defer for m in f["test"]]
    if ms:
        t["entry_inputs"] = {v: pooled([r["metrics"] for r in sel(runs, v, 42, ms)])
                             for v in ("off", "defer", "entry_inputs")}
        t["entry_inputs_matches"] = len(ms)
    # per match, per fold
    pm = []
    for f in folds:
        for m in f["test"]:
            row = {"match": m, "fold": f["fold"]}
            for v in NAMES:
                r = [x for x in sel(runs, v, 42) if x["match"] == m][0]
                k = r["metrics"]["by_kind"]["re_entry"]
                row[v], row["n"] = 100.0 * k["correct"] / k["n"], k["n"]
            pm.append(row)
    t["per_match"] = sorted(pm, key=lambda r: r["match"])
    t["folds"] = [{"fold": f["fold"], "train": len(f["train"]), "chosen": f["chosen"],
                   "excluded": f["choice"]["excluded"], "table": f["choice"]["table"]} for f in folds]
    th = {}
    for s in SEEDS:
        h = sum(f["true_history"][s]["re_entry"]["hits"] for f in folds)
        n = sum(f["true_history"][s]["re_entry"]["n"] for f in folds)
        th[s] = 100.0 * h / n
    t["true_history"] = th
    return t


def why_not(f) -> list[str]:
    out = []
    if not f["ci_ok"]:
        out.append("CI includes 0")
    if not f["same_sign"]:
        out.append("not a gain in all 3 seeds")
    if not f["guard_frame"]:
        out.append("frame accuracy lower in " + str(sum(x < 0 for x in f["frame_seeds"].values())) + " of 3 seeds")
    if not f["guard_switches"]:
        out.append("more identity switches in " + str(sum(x > 0 for x in f["switch_seeds"].values())) + " of 3 seeds")
    return out


def seeds_text(d: dict, fmt="{:+.2f}") -> str:
    return " / ".join(fmt.format(d[s]) for s in SEEDS)


def markdown(c: dict, t: dict) -> str:
    per, rel, P, cr = t["per"], t["rel"], t["cmp"], t["credit"]
    n_m = len(G.DEV36)
    L = [f"## Phase 3, Stage 16: deferred decisions (AI only, {n_m} development matches)", "", "**In short.**", ""]
    L.append(f"* Baseline (b) re-anchoring to roster zones (margin {G.MARGIN:g}, w = {G.W:g}, fixed) on the {n_m} "
             f"matches: chained top-1 **{f1(per['off'][42]['top1'])}%**, frame accuracy "
             f"{f1(per['off'][42]['frame_accuracy'])}%.")
    L.append(f"* Deferred decisions: **{f1(per['defer'][42]['top1'])}%** ({P['diff']:+.2f} points, whole-match 95% CI "
             f"{P['match_ci'][0]:+.2f} to {P['match_ci'][1]:+.2f}, p {pfmt(P['match_p'], P.get('p_floor'))}; seeds "
             f"{seeds_text(P['seeds'])}). Frame accuracy {seeds_text(P['frame_seeds'])} points, identity switches "
             f"per match {seeds_text(P['switch_seeds'], '{:+.0f}')} (seeds 42 / 43 / 44).")
    verdict = ("**kept**: CI above 0, a gain in all 3 seeds, frame accuracy not worse and identity switches not more "
               "in all 3 seeds" if P["passed"] else "**not kept** (" + "; ".join(why_not(P)) + ")")
    L.append(f"* Decision (fixed rule, one test): deferred decisions are {verdict}.")
    lat_re = next((x for x in t["latency"] if x["kind"] == "re_entry"), None)
    if lat_re:
        L.append(f"* Waiting (seed 42, re-entries): {lat_re['deferred']:.1f}% of decisions waited; median wait of those "
                 f"{lat_re['median_waited']:.1f} s (90th percentile {lat_re['p90_waited']:.1f} s); mean latency over "
                 f"all re-entries {lat_re['mean']:.2f} s.")
    L.append("* Settings chosen per fold: " + "; ".join(f"fold {f['fold']}: {G.name_of(f['chosen'])}" for f in t["folds"])
             + ".")
    L.append("")
    L += ["### How it works", "",
          "* When a player enters, the ranker scores the possible names; its costs become probabilities over the "
          "names (as Stage 7). The *lead* is the best name's probability minus the second's.",
          "* If the lead is at least tau, the name is given at once (exactly as before). Otherwise the system keeps "
          "the top K names and shows the player as unknown. Every 0.5 s it looks again: a kept name seen on another "
          "player in view since the entry is crossed off and is never given (two players would hold it at once); if "
          "all K are crossed off, the names become the team's names not seen on anyone else since the entry (a fresh "
          "look), and if none is left the player stays unknown (empty-list rule). Players entering together must each "
          "get their own name (else they all take the fresh look). The remaining names "
          "are scored again with the new frames: as if the player had entered at t - 4 frames, so the "
          "5-frame window ends at the check time t, and every input (position, speed, time out of view, team-mates "
          "in view, the names' histories with the system's own labels) is taken at that moment.",
          "* The name is given as soon as the lead reaches tau, one name is left, D seconds have passed, or the "
          "player leaves the view. Nothing after the check time is used. While waiting the player is unknown: those "
          "rows count as not right in frame accuracy (the guard charges deferral for its waiting time).",
          "* Grid (fixed in advance): off + K {2, 3} x tau {0.2, 0.4} x D {3, 10} s, tuned nested on chained top-1 "
          "(seed 42). Tuning guard: a setting may be chosen only if its pooled frame accuracy on the inner validation "
          "matches is not lower than off's; ties go to less waiting. Margin and w fixed at 100 / 1 (chosen in 5 of 5 "
          f"folds in Stage 15 and confirmed in Stage 15b). Timing run decision: {c['timing']['decision']}.", ""]
    L += [f"### Results ({n_m} development matches, regulation time)", "",
          "| Variant | Chained top-1 % (42 / 43 / 44) | Top-3 % | Frame accuracy % (42 / 43 / 44) | ID switches / match "
          "(42 / 43 / 44) | IDF1 % (42 / 43 / 44) | IDF1 credit for wrong names % | Fixes / min | Breaks / min | "
          "Right names, first minute of 1st / 2nd half % |",
          "| :--- | :--- | ---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- |"]
    for v in NAMES:
        r, q = per[v][42], rel[v]
        L.append(f"| {NAMES[v]} | **{f1(r['top1'])}** / {f1(per[v][43]['top1'])} / {f1(per[v][44]['top1'])} | "
                 f"{f1(r['top3'])} | " + " / ".join(f1(per[v][s]["frame_accuracy"]) for s in SEEDS) + " | "
                 + " / ".join(f"{per[v][s]['switches_per_match']:.0f}" for s in SEEDS) + " | "
                 + " / ".join(f1(per[v][s]["idf1"]) for s in SEEDS) + f" | {f1(cr[v][42])} | {q['fixes']:.2f} | "
                 f"{q['breaks']:.2f} | {f1(q['first_minute'][1])} / {f1(q['first_minute'][2])} |")
    L += ["", "**Comparison** (whole-match bootstrap over the matches; 5-minute blocks secondary, McNemar reported only):",
          "", "| Re-entries | (b) % | Stage 16 % | Difference | Whole-match 95% CI | p (match) | 5-minute-block 95% CI | "
          "Fixed / broken | McNemar p | Top-1 diff (42 / 43 / 44) | Frame accuracy diff | Switches / match diff | "
          "IDF1 diff | Kept? |",
          "| ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |",
          f"| {P['n']:,} | {f1(P['base'])} | {f1(P['new'])} | {P['diff']:+.2f} | {P['match_ci'][0]:+.2f} to "
          f"{P['match_ci'][1]:+.2f} | {pfmt(P['match_p'], P.get('p_floor'))} | {P['block_ci'][0]:+.2f} to "
          f"{P['block_ci'][1]:+.2f} | {P['fixed']:,} / {P['broken']:,} | {pfmt(P['mcnemar_p'])} | "
          f"{seeds_text(P['seeds'])} | {seeds_text(P['frame_seeds'])} | {seeds_text(P['switch_seeds'], '{:+.0f}')} | "
          f"{seeds_text(P['idf1_seeds'])} | {'yes' if P['passed'] else 'no'} |"]
    L += ["", "**Latency and how decisions ended** (seed 42, Stage 16 arm; latency = seconds from entering the view to "
          "the name; 'waited' = decisions that did not commit at once):", "",
          "| Kind | Decisions | Waited % | Mean latency, all (s) | Median / 90th pct. wait of those waited (s) | "
          "At once | Clear lead | One name left | Deadline | Left the view | No name left | Right among waited % |",
          "| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for x in t["latency"]:
        e = x["ended"]
        L.append(f"| {KINDS[x['kind']]} | {x['n']:,} | {x['deferred']:.1f} | {x['mean']:.2f} | "
                 f"{f1(x['median_waited'])} / {f1(x['p90_waited'])} | " + " | ".join(f"{e[k]:,}" for k in DF.ENDED)
                 + f" | {f1(x['waited_right'])} |")
    L += ["", "**By kind of entry** (seed 42, top-1 %; whole-match 95% CI of the difference; reported only):", "",
          "| Kind | n | (b) | Stage 16 | 95% CI |", "| :--- | ---: | ---: | ---: | :--- |"]
    for r in t["by_kind"]:
        if not r["off"][1]:
            continue
        L.append(f"| {KINDS[r['kind']]} | {r['off'][1]:,} | {f1(r['off'][0])} | {f1(r['defer'][0])} | "
                 f"{r['ci'][0]:+.1f} to {r['ci'][1]:+.1f} |")
    if "entry_inputs" in t:
        ei = t["entry_inputs"]
        L += ["", f"**Report-only check: the new frames** (seed 42, the {t['entry_inputs_matches']} matches of folds that "
              "chose a deferral setting): same setting, but re-checks score the entry with its first 5 frames (only "
              "crossing off changes): chained top-1 "
              f"{f1(ei['entry_inputs']['top1'])}% vs {f1(ei['defer']['top1'])}% with the new frames (off "
              f"{f1(ei['off']['top1'])}%); frame accuracy {f1(ei['entry_inputs']['frame_accuracy'])}% vs "
              f"{f1(ei['defer']['frame_accuracy'])}% (off {f1(ei['off']['frame_accuracy'])}%)."]
    L += ["", "**Settings per fold** (nested, seed 42; pooled over the inner validation matches; guard = frame accuracy "
          "not lower than off):", "",
          "| Fold | Training matches | Chosen | Excluded by the guard | Inner top-1 % (off / chosen) | Inner frame accuracy % (off / chosen) |",
          "| ---: | ---: | :--- | :--- | :--- | :--- |"]
    for f in t["folds"]:
        tb = f["table"]
        ch = G.name_of(f["chosen"])
        L.append(f"| {f['fold']} | {f['train']} | {ch} | "
                 + ("; ".join(G.name_of(x) for x in f["excluded"]) or "none")
                 + f" | {f1(tb.top1['off'])} / {f1(tb.top1[ch])} | {f1(tb.frame_accuracy['off'])} / "
                 f"{f1(tb.frame_accuracy[ch])} |")
    L += ["", "**Per match (seed 42, chained top-1 % on re-entries):**", "",
          "| Match | Fold | Re-entries | (b) | Stage 16 |", "| :--- | ---: | ---: | ---: | ---: |"]
    for r in t["per_match"]:
        L.append(f"| {r['match']} {teams(r['match'])} | {r['fold']} | {r['n']:,} | {f1(r['off'])} | {f1(r['defer'])} |")
    L += ["", "### Notes", "",
          f"* True-history top-1 (the ranker on its own; unchanged by Stage 16): {seeds_text(t['true_history'], '{:.2f}')}% "
          "(seeds 42 / 43 / 44).",
          "* The folds are new (36 matches), so earlier numbers are not directly comparable with these.",
          f"* Compute: {sum(f['runtime_s'] for f in c['folds']) / 3600:.1f} h for the 5 outer jobs, plus the nested "
          "tuning jobs.", ""]
    return "\n".join(L)


def section() -> str:
    import pickle

    c = collect()
    t = tables(c)
    with open(G.PHASE3_DIR / "stage16.pkl", "wb") as handle:
        pickle.dump({"tables": t}, handle)
    return markdown(c, t)
