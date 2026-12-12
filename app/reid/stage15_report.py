"""Phase 3, Stage 15: the report section (line-up roles vs re-anchoring on the 24-match development set)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.reid import new14b, splits
from app.reid import stage15 as S
from app.reid.chain_metrics import pooled
from app.reid.report import holm
from app.reid.stage13_report import f1, paired_compare, pfmt

SEEDS = (42, 43, 44)
NAMES = {"anchored": "Team re-anchoring (baseline)", "a": "(a) Ranker + line-up inputs",
         "b": "(b) Re-anchoring to roster zones", "c": "(c) Both"}
KINDS = {"re_entry": "Re-entries", "first_entry": "Starters' later first entries",
         "sub_first": "Substitutes' first entries", "period_start": "Second-half start"}


def available() -> bool:
    return all(S.path(f"outer{k}").exists() for k in range(S.N))


def teams(m: int) -> str:
    t = splits.TEAMS.get(m) or new14b.TEAMS.get(m)
    return " vs ".join(t) if t else str(m)


def collect() -> dict:
    folds = [S.load(f"outer{k}") for k in range(S.N)]
    runs = [dict(r, entries=r["entries"].assign(match=r["match"])) for f in folds for r in f["runs"]]
    return {"folds": folds, "runs": runs, "timing": S.load("timing")}


def sel(runs, v, s=None):
    return [r for r in runs if r["variant"] == v and (s is None or r["seed"] == s)]


def entries(rs, kind="re_entry"):
    e = pd.concat([r["entries"] for r in rs], ignore_index=True)
    return e[e.kind == kind]


def kind_top1(rs, kind):
    e = entries(rs, kind)
    return (100.0 * e.correct.mean() if len(e) else np.nan), len(e)


def tables(c: dict) -> dict:
    runs, folds, t = c["runs"], c["folds"], {}
    per = {v: {s: pooled([r["metrics"] for r in sel(runs, v, s)]) for s in SEEDS} for v in NAMES}
    t["per"] = per
    rel = {}
    for v in NAMES:
        rs = sel(runs, v, 42)
        ms = [r["metrics"] for r in rs]
        minutes = sum(m["play_minutes"] for m in ms)
        w = sum(r["wrong_rows"] for r in rs)
        fm = {h: [sum(r["first_minute"].get(h, {}).get(k, 0) for r in rs) for k in ("right", "rows")] for h in (1, 2)}
        rel[v] = {"fixes": sum(m["fixing_relabels"] for m in ms) / minutes,
                  "breaks": sum(m["wrong_relabels"] for m in ms) / minutes,
                  "not_kickoff": 100.0 * sum(r["wrong_rows_not_on_screen_at_kickoff"] for r in rs) / w if w else np.nan,
                  "first_minute": {h: 100.0 * a / b if b else np.nan for h, (a, b) in fm.items()},
                  "zone_used": sum(r.get("zone_used", 0) for r in rs)}
    t["rel"] = rel
    # true-history (re-entries), pooled over folds
    th = {}
    for arm in ("anchored", "a"):
        th[arm] = {}
        for s in SEEDS:
            h = sum(f["true_history"][arm][s]["re_entry"]["hits"] for f in folds)
            n = sum(f["true_history"][arm][s]["re_entry"]["n"] for f in folds)
            th[arm][s] = 100.0 * h / n
    t["true_history"] = th
    base = entries(sel(runs, "anchored", 42))
    fam = []
    for v in ("a", "b", "c"):
        cmp_ = paired_compare(entries(sel(runs, v, 42)), base)
        cmp_["variant"] = v
        cmp_["seeds"] = {s: per[v][s]["top1"] - per["anchored"][s]["top1"] for s in SEEDS}
        cmp_["idf1_seeds"] = {s: per[v][s]["idf1"] - per["anchored"][s]["idf1"] for s in SEEDS}
        cmp_["idf1_not_worse"] = all(x >= 0 for x in cmp_["idf1_seeds"].values())
        cmp_["th_drop"] = max(th["anchored"][s] - th["a"][s] for s in SEEDS) if v in ("a", "c") else 0.0
        cmp_["th_ok"] = cmp_["th_drop"] <= 0.3
        cmp_["same_sign"] = all(x > 0 for x in cmp_["seeds"].values())
        fam.append(cmp_)
    for f, adj in zip(fam, holm([f["match_p"] for f in fam])):
        f["holm"] = adj
        f["kept"] = bool(f["match_ci"][0] > 0 and adj < 0.05 and f["idf1_not_worse"] and f["th_ok"] and f["same_sign"])
    t["family"] = fam
    kept = [f for f in fam if f["kept"]]
    t["choice"] = max(kept, key=lambda f: (np.mean([per[f["variant"]][s]["top1"] for s in SEEDS]),
                                           -rel[f["variant"]]["breaks"]))["variant"] if kept else None
    # by kind (reported only), seed 42 pooled; paired vs baseline where n allows
    bk = []
    for kind in KINDS:
        row = {"kind": kind}
        for v in NAMES:
            row[v] = kind_top1(sel(runs, v, 42), kind)
        if row["anchored"][1]:
            for v in ("a", "b", "c"):
                try:
                    row[f"ci_{v}"] = paired_compare(entries(sel(runs, v, 42), kind), entries(sel(runs, "anchored", 42),
                                                                                            kind))["match_ci"]
                except Exception:                     # noqa: BLE001  (too few entries)
                    row[f"ci_{v}"] = (np.nan, np.nan)
        bk.append(row)
    t["by_kind"] = bk
    # per match (seed 42)
    pm = []
    for f in folds:
        for m in f["test"]:
            row = {"match": m, "fold": f["fold"]}
            for v in NAMES:
                r = [x for x in sel(runs, v, 42) if x["match"] == m][0]
                k = r["metrics"]["by_kind"]["re_entry"]
                row[v] = 100.0 * k["correct"] / k["n"]
                row["n"] = k["n"]
            pm.append(row)
    t["per_match"] = sorted(pm, key=lambda r: r["match"])
    t["settings"] = [{"fold": f["fold"], "margin": f["margin"], "w_b": f["w"]["b"], "w_c": f["w"]["c"],
                      "inputs": f["inputs"], "train": len(f["train"])} for f in folds]
    how = pd.Series([h for f in folds for lu in f["lineups"].values() for h in lu["attack_how"].values()])
    t["attack_how"] = how.value_counts().to_dict()
    t["zones"] = folds[0]["zones"]
    t["zone_counts"] = {f["fold"]: f["zones"].counts for f in folds}
    t["parents"] = {f["fold"]: {g: u for g, u in f["zones"].use.items() if g != u} for f in folds}
    return t


def margin_text(m: float) -> str:
    return "plain" if not np.isfinite(m) else f"{m:g}"


def why_not(f):
    """The decision-rule parts a variant failed, in words."""
    out = []
    if f["match_ci"][0] <= 0:
        out.append("CI includes 0")
    if f["holm"] >= 0.05:
        out.append("Holm p not below 0.05")
    if not f["idf1_not_worse"]:
        out.append("IDF1 lower in " + str(sum(x < 0 for x in f["idf1_seeds"].values())) + " of 3 seeds")
    if not f["th_ok"]:
        out.append("true-history down more than 0.3")
    if not f["same_sign"]:
        out.append("not a gain in all 3 seeds")
    return out


def markdown(c: dict, t: dict) -> str:
    per, rel, fam = t["per"], t["rel"], t["family"]
    a42 = per["anchored"][42]
    best = max(fam, key=lambda f: f["diff"])
    L = ["## Phase 3, Stage 15: line-up roles from the roster (AI only, 24 development matches)", "",
         "**In short.**", ""]
    L.append(f"* Baseline (team re-anchoring, margin tuned nested) on the 24 matches: chained top-1 **{f1(a42['top1'])}%**,"
             f" IDF1 {f1(a42['idf1'])}%.")
    for f in fam:
        v = f["variant"]
        L.append(f"* {NAMES[v]}: **{f1(per[v][42]['top1'])}%** ({f['diff']:+.2f} points, whole-match 95% CI "
                 f"{f['match_ci'][0]:+.2f} to {f['match_ci'][1]:+.2f}, Holm p {pfmt(f['holm'])}; seeds "
                 + " / ".join(f"{f['seeds'][s]:+.2f}" for s in SEEDS) + f"): **{'kept' if f['kept'] else 'not kept'}**"
                 + ("" if f["kept"] else " (" + "; ".join(why_not(f)) + ")") + ".")
    L.append(f"* Decision: {'**' + NAMES[t['choice']] + '** is kept' if t['choice'] else 'nothing kept; re-anchoring stays the baseline'}.")
    th = t["true_history"]
    L += [f"* True-history top-1 (the ranker on its own): baseline " + " / ".join(f"{th['anchored'][s]:.2f}" for s in SEEDS)
          + "%, (a) " + " / ".join(f"{th['a'][s]:.2f}" for s in SEEDS) + "% (seeds 42 / 43 / 44).", ""]
    L += ["### The roster and how it is used", "",
          "* The roster file (Rosters/<id>.json) is a separate file of the data download, next to the tracking "
          "data and its metadata; it is not part of the Event Data. From it only three things are used: whether "
          "a player started, his position group (GK, LB, LCB, ... CF) and so whether he is the goalkeeper.",
          "* The position tag agrees 100% with the Event Data (Stage 14 check: 367 players, 575,360 player-events, "
          "0 position changes), but the file does not say when it was set. It is one fixed tag per player per "
          "match, never a position at a given moment.",
          "* **Label to group**: labels 1-22 are the kick-off numbering of the tracking export; each label gets the "
          "group of the roster starter with that team and shirt number, and keeps it all match (a substitute who "
          "later takes the label is never looked up: no substitution information reaches the system). Bench tags "
          "and the entering player's own tag are never used.",
          "* **Zones** (learned on the training matches of each fold only): each group's usual place relative to "
          "its team, turned so the team attacks to the right and mirrored for the half. 'Relative to the team' "
          "uses the median shift of Stage 9b-3: for each visible labelled team-mate, his position minus his "
          "label's zone; the team shift is the median (at least 2 team-mates). So the camera (who is visible) "
          "and a few wrong names on screen barely move it. Rare groups (fewer than 10 player-matches in training) "
          "use a parent zone (DM and AM -> CM, LM -> LW, RM -> RW, wing-backs -> full-backs, MCB -> all centre-backs).",
          f"* **Attack direction** (tracking only): at the first-half kick-off frame each team is in its own half "
          f"(at least {S.L.KICKOFF_MIN_PLAYERS} of its players in view); fallbacks: the other team reversed, then "
          f"the first {S.L.FALLBACK_WINDOW_S:g} s. Rule used (team-matches): "
          + ", ".join(f"{k} {v}" for k, v in t["attack_how"].items())
          + ". Check only: all 24 matches agree with the metadata's 'home team starts left'.",
          "* **(a)** adds four ranker inputs: distance from the entering player to each candidate's expected point "
          "(zone + shift, in units of the zone's spread), its rank and gap within the entry, and 'candidate is the "
          "goalkeeper'. The ranker is retrained on the training folds with the final AI only settings (not re-tuned).",
          "* **(b)** re-anchoring matches visible players to targets (1 - w) x own learned role + w x zone (a label "
          "without own history uses its zone), with the median team shift instead of the visible centre; w tuned "
          "nested in {0.25, 0.5, 1}. **(c)** = (a) + (b), w tuned again. All arms use the fold's baseline margin.", ""]
    L += ["### Results (24 development matches, regulation time)", "",
          "| Variant | Chained top-1 % | Seeds 42 / 43 / 44 | Top-3 % | IDF1 % (42 / 43 / 44) | Frame accuracy % | "
          "ID switches / match | First swap, median minute | Fixes / min | Breaks / min | Right names, first minute of 1st / 2nd half % |",
          "| :--- | ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |"]
    for v in NAMES:
        r, q = per[v][42], rel[v]
        L.append(f"| {NAMES[v]} | **{f1(r['top1'])}** | " + " / ".join(f1(per[v][s]["top1"]) for s in SEEDS)
                 + f" | {f1(r['top3'])} | " + " / ".join(f1(per[v][s]["idf1"]) for s in SEEDS)
                 + f" | {f1(r['frame_accuracy'])} | {r['switches_per_match']:.0f} | {f1(r['first_swap_median_min'], 2)} | "
                 f"{q['fixes']:.2f} | {q['breaks']:.2f} | {f1(q['first_minute'][1])} / {f1(q['first_minute'][2])} |")
    L += ["", "**Comparisons vs re-anchoring** (family of 3; whole-match bootstrap over the 24 matches, Holm on its "
          "p-values; 5-minute blocks secondary, McNemar reported only):", "",
          "| Variant | Re-entries | Re-anchoring % | Variant % | Difference | Whole-match 95% CI | p (match) | Holm | "
          "5-minute-block 95% CI | Fixed / broken | McNemar p | Seeds 42 / 43 / 44 | IDF1 diff (42 / 43 / 44) | "
          "True-history drop | Kept? |",
          "| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- | :--- | ---: | :--- | :--- | ---: | :--- |"]
    for f in fam:
        L.append(f"| {NAMES[f['variant']]} | {f['n']:,} | {f1(f['base'])} | {f1(f['new'])} | {f['diff']:+.2f} | "
                 f"{f['match_ci'][0]:+.2f} to {f['match_ci'][1]:+.2f} | {pfmt(f['match_p'], f.get('p_floor'))} | "
                 f"{pfmt(f['holm'])} | {f['block_ci'][0]:+.2f} to {f['block_ci'][1]:+.2f} | {f['fixed']:,} / "
                 f"{f['broken']:,} | {pfmt(f['mcnemar_p'])} | " + " / ".join(f"{f['seeds'][s]:+.2f}" for s in SEEDS)
                 + " | " + " / ".join(f"{f['idf1_seeds'][s]:+.2f}" for s in SEEDS)
                 + f" | {f['th_drop']:+.2f} | {'yes' if f['kept'] else 'no'} |")
    L += ["", "**By kind of entry** (seed 42, top-1 %, n; whole-match 95% CI of the difference vs re-anchoring; "
          "reported only):", "",
          "| Kind | n | Re-anchoring | (a) | (b) | (c) |", "| :--- | ---: | ---: | :--- | :--- | :--- |"]
    for r in t["by_kind"]:
        n = r["anchored"][1]
        if not n:
            continue

        def cell(v):
            ci = r.get(f"ci_{v}", (np.nan, np.nan))
            return f"{f1(r[v][0])} ({ci[0]:+.1f} to {ci[1]:+.1f})"
        L.append(f"| {KINDS[r['kind']]} | {n:,} | {f1(r['anchored'][0])} | {cell('a')} | {cell('b')} | {cell('c')} |")
    L += ["", "**Per match (seed 42, chained top-1 % on re-entries):**", "",
          "| Match | Fold | Re-entries | Re-anchoring | (a) | (b) | (c) |", "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in t["per_match"]:
        L.append(f"| {r['match']} {teams(r['match'])} | {r['fold']} | {r['n']:,} | {f1(r['anchored'])} | {f1(r['a'])} | "
                 f"{f1(r['b'])} | {f1(r['c'])} |")
    L += ["", "**Settings chosen per fold** (nested, seed 42):", "",
          "| Fold | Training matches | Margin m^2 | w (b) | w (c) | Ranker inputs (baseline / a) |",
          "| ---: | ---: | ---: | ---: | ---: | :--- |"]
    for s in t["settings"]:
        L.append(f"| {s['fold']} | {s['train']} | {margin_text(s['margin'])} | "
                 f"{s['w_b']:g} | {s['w_c']:g} | {s['inputs']['anchored']} / {s['inputs']['a']} |")
    z = t["zones"]
    L += ["", "**Zones of fold 0** (oriented: x toward the opponent's goal, y to the team's left; relative to the "
          "team shift; metres):", "", "| Group | x | y | Spread x / y | Player-matches | Zone used |",
          "| :--- | ---: | ---: | :--- | ---: | :--- |"]
    for g in sorted(z.mean, key=lambda g: z.mean[g][0]):
        L.append(f"| {g} | {z.mean[g][0]:+.1f} | {z.mean[g][1]:+.1f} | {z.spread[g][0]:.1f} / {z.spread[g][1]:.1f} | "
                 f"{z.counts.get(g, 0)} | {z.use.get(g, '-')} |")
    L += ["", "### Notes", "",
          f"* Labels without own role history that re-anchoring moved using the zone alone (seed 42, all arms with "
          f"zones): (b) {rel['b']['zone_used']:,}, (c) {rel['c']['zone_used']:,} player-checks.",
          "* Wrong-name rows from players not on screen at kick-off (seed 42): "
          + ", ".join(f"{NAMES[v]} {f1(rel[v]['not_kickoff'])}%" for v in NAMES) + ".",
          "* The folds are new (24 matches), so Stage 13-14b numbers are not directly comparable with these.",
          f"* Compute: {sum(f['runtime_s'] for f in c['folds']) / 3600:.1f} h for the 5 outer jobs, plus the "
          f"nested tuning jobs; timing run decision: {c['timing']['decision']}.", ""]
    return "\n".join(L)


def section() -> str:
    import pickle

    c = collect()
    t = tables(c)
    with open(S.PHASE3_DIR / "stage15.pkl", "wb") as handle:
        pickle.dump({"tables": t}, handle)
    return markdown(c, t)
