"""Phase 3, Stage 15b: the report section ((b) zone re-anchoring vs re-anchoring on 12 NEW matches)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.reid import new15b
from app.reid import stage15b as B
from app.reid.chain_metrics import pooled
from app.reid.stage13_report import f1, paired_compare, pfmt

SEEDS = (42, 43, 44)
NAMES = {"anchored": "Team re-anchoring (baseline)", "b": "(b) Re-anchoring to roster zones", "c": "(c) Both"}
KINDS = {"re_entry": "Re-entries", "first_entry": "Starters' later first entries",
         "sub_first": "Substitutes' first entries", "period_start": "Second-half start"}


def available() -> bool:
    return B.path("models").exists() and all(B.path(f"match{m}").exists() for m in B.new_matches())


def teams(m: int) -> str:
    t = new15b.TEAMS.get(m)
    return " vs ".join(t) if t else str(m)


def collect() -> dict:
    ms = [B.load(f"match{m}") for m in B.new_matches()]
    runs = [dict(r, entries=r["entries"].assign(match=r["match"])) for d in ms for r in d["runs"]]
    return {"matches": ms, "runs": runs, "models": B.load("models")}


def sel(runs, v, s=None):
    return [r for r in runs if r["variant"] == v and (s is None or r["seed"] == s)]


def entries(rs, kind="re_entry"):
    e = pd.concat([r["entries"] for r in rs], ignore_index=True)
    return e[e.kind == kind]


def net_credit(rs) -> float:
    """IDF1's matched rows minus right-name rows, % of labelled rows (lower bound on wrong-but-credited rows)."""
    ms = [r["metrics"] for r in rs]
    return 100.0 * sum(m["idtp"] - m["right_rows"] for m in ms) / sum(m["labelled"] for m in ms)


def start_left_agrees(m: int, attack: dict) -> bool:
    """Check only (never an input): the tracking-only direction vs Metadata homeTeamStartLeft."""
    from app.data_source import Dataset

    ds = Dataset(None)
    meta = ds._metadata_object(ds._read_json(f"Metadata/{int(m)}.json"), "Metadata")
    return bool(meta.get("homeTeamStartLeft")) == (attack["home"] == 1)


def tables(c: dict) -> dict:
    runs, t = c["runs"], {}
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
                  "first_minute": {h: 100.0 * a / b if b else np.nan for h, (a, b) in fm.items()},
                  "zone_used": sum(r.get("zone_used", 0) for r in rs)}
    t["rel"] = rel

    def compare(v, ref):
        cmp_ = paired_compare(entries(sel(runs, v, 42)), entries(sel(runs, ref, 42)))
        cmp_["variant"], cmp_["ref"] = v, ref
        cmp_["seeds"] = {s: per[v][s]["top1"] - per[ref][s]["top1"] for s in SEEDS}
        cmp_["frame_seeds"] = {s: per[v][s]["frame_accuracy"] - per[ref][s]["frame_accuracy"] for s in SEEDS}
        cmp_["switch_seeds"] = {s: per[v][s]["switches_per_match"] - per[ref][s]["switches_per_match"] for s in SEEDS}
        cmp_["idf1_seeds"] = {s: per[v][s]["idf1"] - per[ref][s]["idf1"] for s in SEEDS}
        cmp_["ci_ok"] = bool(cmp_["match_ci"][0] > 0)
        cmp_["same_sign"] = all(x > 0 for x in cmp_["seeds"].values())
        cmp_["guard_frame"] = all(x >= 0 for x in cmp_["frame_seeds"].values())
        cmp_["guard_switches"] = all(x <= 0 for x in cmp_["switch_seeds"].values())
        cmp_["passed"] = cmp_["ci_ok"] and cmp_["same_sign"] and cmp_["guard_frame"] and cmp_["guard_switches"]
        return cmp_

    t["primary"] = compare("b", "anchored")
    t["reported"] = [compare("c", "b"), compare("c", "anchored")]
    bk = []
    for kind in KINDS:
        row = {"kind": kind}
        for v in NAMES:
            e = entries(sel(runs, v, 42), kind)
            row[v] = (100.0 * e.correct.mean() if len(e) else np.nan, len(e))
        if row["anchored"][1]:
            for v in ("b", "c"):
                try:
                    row[f"ci_{v}"] = paired_compare(entries(sel(runs, v, 42), kind),
                                                    entries(sel(runs, "anchored", 42), kind))["match_ci"]
                except Exception:                     # noqa: BLE001  (too few entries)
                    row[f"ci_{v}"] = (np.nan, np.nan)
        bk.append(row)
    t["by_kind"] = bk
    pm = []
    for d in c["matches"]:
        m = d["match"]
        row = {"match": m, "periods": d["periods_in_export"]}
        for v in NAMES:
            r = [x for x in sel(runs, v, 42) if x["match"] == m][0]
            k = r["metrics"]["by_kind"]["re_entry"]
            row[v] = 100.0 * k["correct"] / k["n"]
            row["n"] = k["n"]
        pm.append(row)
    t["per_match"] = pm
    t["attack_how"] = pd.Series([h for d in c["matches"] for h in d["attack_how"].values()]).value_counts().to_dict()
    t["start_left_agree"] = sum(start_left_agrees(d["match"], d["attack"]) for d in c["matches"])
    th = {}
    for arm in ("anchored", "a"):
        th[arm] = {}
        for s in SEEDS:
            h = sum(d["true_history"][arm][s]["re_entry"]["hits"] for d in c["matches"])
            n = sum(d["true_history"][arm][s]["re_entry"]["n"] for d in c["matches"])
            th[arm][s] = 100.0 * h / n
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
    per, rel, P, cr = t["per"], t["rel"], t["primary"], t["credit"]
    md = c["models"]
    n_m = len(c["matches"])
    L = [f"## Phase 3, Stage 15b: confirmation of (b) zone re-anchoring on {n_m} new matches (AI only)", "",
         "**In short.**", ""]
    L.append(f"* Re-anchoring (baseline): chained top-1 **{f1(per['anchored'][42]['top1'])}%**, frame accuracy "
             f"{f1(per['anchored'][42]['frame_accuracy'])}%, IDF1 {f1(per['anchored'][42]['idf1'])}%.")
    L.append(f"* (b) Re-anchoring to roster zones: **{f1(per['b'][42]['top1'])}%** ({P['diff']:+.2f} points, "
             f"whole-match 95% CI {P['match_ci'][0]:+.2f} to {P['match_ci'][1]:+.2f}, p {pfmt(P['match_p'], P.get('p_floor'))}; "
             f"seeds {seeds_text(P['seeds'])}). Frame accuracy {seeds_text(P['frame_seeds'])} points, identity "
             f"switches per match {seeds_text(P['switch_seeds'], '{:+.0f}')} (seeds 42 / 43 / 44).")
    verdict = ("**confirmed**: CI above 0, a gain in all 3 seeds, frame accuracy not worse and identity switches "
               "not more in all 3 seeds" if P["passed"] else "**not confirmed** (" + "; ".join(why_not(P)) + ")")
    L.append(f"* Decision (fixed rule, one test): (b) is {verdict}.")
    C = t["reported"]
    L.append(f"* Reported only: (c) Both {f1(per['c'][42]['top1'])}% ({C[0]['diff']:+.2f} vs (b), CI "
             f"{C[0]['match_ci'][0]:+.2f} to {C[0]['match_ci'][1]:+.2f}; {C[1]['diff']:+.2f} vs re-anchoring, CI "
             f"{C[1]['match_ci'][0]:+.2f} to {C[1]['match_ci'][1]:+.2f}).")
    L.append("")
    L += ["### Why the guard rule changed (decided before any Stage 15b result)", "",
          "* Until Stage 15 a variant also had to keep IDF1 not worse. IDF1 first pairs every label with the person "
          "it is with most of the time (one label, one person), and then counts the rows where the pair holds. So a "
          "label that follows the WRONG person all along still counts as right.",
          "* Stage 15 (seed 42, 24 matches): the baseline had the right name on 30.4% of labelled rows, but at least "
          "29.5% more were credited by IDF1 while carrying a wrong name (IDF1's matched rows minus right-name rows; a "
          "lower bound). (b) had the right name on 55.0%, with only 2.0% of such credit (lower in 24 of 24 matches). "
          "So IDF1 fell (60.0% to 57.0%) because (b) corrects names that were consistently wrong, not because it "
          "loses people.",
          "* From Stage 15b on, the guard is: frame accuracy (right name on screen) not worse AND identity switches "
          "per match not more, point estimates, in all 3 seeds. IDF1 is still reported, next to the same wrong-name "
          "credit.", ""]
    L += ["### Set-up", "",
          f"* New matches (picked with seed {new15b.SEED} from the 28 unused matches left after Stage 14b, manifest "
          "reports/phase3/stage15b_manifest.json, committed before any result): "
          + ", ".join(f"{m} {teams(m)}" for m in B.new_matches()) + ". Regulation time only (periods 1 and 2).",
          f"* Models trained on the {len(md['train'])} development matches only: the final AI only ranker (seeds "
          "42 / 43 / 44), the roster zones, and the (a) ranker with line-up inputs (final AI only settings, not "
          "re-tuned; used in (c)).",
          f"* Fixed from Stage 15, no tuning on the new matches: margin {md['fixed']['margin']:g} m^2 (folds: "
          + ", ".join(f"{x:g}" for x in md["fixed"]["margins"]) + f"), w = {md['fixed']['w_b']:g} for (b) and "
          f"{md['fixed']['w_c']:g} for (c) (5 of 5 folds). Same margin in every arm.",
          "* Attack direction (tracking only), rule used (team-matches): "
          + ", ".join(f"{k} {v}" for k, v in t["attack_how"].items())
          + f". Check only: {t['start_left_agree']} of {n_m} matches agree with the metadata's 'home team starts left'.",
          ""]
    L += ["### Results (12 new matches, regulation time)", "",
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
    L += ["", "**Comparisons** (whole-match bootstrap over the 12 new matches; 5-minute blocks secondary, McNemar "
          "reported only). Only the first row decides:", "",
          "| Comparison | Re-entries | Reference % | Variant % | Difference | Whole-match 95% CI | p (match) | "
          "5-minute-block 95% CI | Fixed / broken | McNemar p | Top-1 diff (42 / 43 / 44) | Frame accuracy diff | "
          "Switches / match diff | IDF1 diff | Passed? |",
          "| :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |"]
    for f, role in [(P, "yes" if P["passed"] else "no")] + [(x, "reported only") for x in C]:
        L.append(f"| {NAMES[f['variant']]} vs {NAMES[f['ref']].split(' (')[0] if f['ref'] == 'anchored' else NAMES[f['ref']]}"
                 f" | {f['n']:,} | {f1(f['base'])} | {f1(f['new'])} | {f['diff']:+.2f} | "
                 f"{f['match_ci'][0]:+.2f} to {f['match_ci'][1]:+.2f} | {pfmt(f['match_p'], f.get('p_floor'))} | "
                 f"{f['block_ci'][0]:+.2f} to {f['block_ci'][1]:+.2f} | {f['fixed']:,} / {f['broken']:,} | "
                 f"{pfmt(f['mcnemar_p'])} | {seeds_text(f['seeds'])} | {seeds_text(f['frame_seeds'])} | "
                 f"{seeds_text(f['switch_seeds'], '{:+.0f}')} | {seeds_text(f['idf1_seeds'])} | {role} |")
    L += ["", "**By kind of entry** (seed 42, top-1 %; whole-match 95% CI of the difference vs re-anchoring; reported "
          "only):", "", "| Kind | n | Re-anchoring | (b) | (c) |", "| :--- | ---: | ---: | :--- | :--- |"]
    for r in t["by_kind"]:
        n = r["anchored"][1]
        if not n:
            continue

        def cell(v):
            ci = r.get(f"ci_{v}", (np.nan, np.nan))
            return f"{f1(r[v][0])} ({ci[0]:+.1f} to {ci[1]:+.1f})"
        L.append(f"| {KINDS[r['kind']]} | {n:,} | {f1(r['anchored'][0])} | {cell('b')} | {cell('c')} |")
    L += ["", "**Per match (seed 42, chained top-1 % on re-entries):**", "",
          "| Match | Re-entries | Re-anchoring | (b) | (c) |", "| :--- | ---: | ---: | ---: | ---: |"]
    for r in t["per_match"]:
        L.append(f"| {r['match']} {teams(r['match'])} | {r['n']:,} | {f1(r['anchored'])} | {f1(r['b'])} | {f1(r['c'])} |")
    th = t["true_history"]
    L += ["", "### Notes", "",
          "* True-history top-1 on the new matches (the ranker on its own; (b) uses the baseline ranker unchanged): "
          f"baseline {seeds_text(th['anchored'], '{:.2f}')}%, (a) ranker used in (c) {seeds_text(th['a'], '{:.2f}')}% "
          "(seeds 42 / 43 / 44).",
          f"* Labels without own role history moved by the zone alone (seed 42): (b) {rel['b']['zone_used']:,}, "
          f"(c) {rel['c']['zone_used']:,} player-checks (w = 1 uses the zone for every label).",
          f"* Compute: {sum(d['runtime_s'] for d in c['matches']) / 3600:.1f} h summed over the {n_m} match jobs.",
          "* Afterwards, whatever the result, these 12 matches join the development set (36 matches) for Stage 16 "
          "on, folds redrawn by the existing rule.", ""]
    return "\n".join(L)


def section() -> str:
    import pickle

    c = collect()
    t = tables(c)
    with open(B.PHASE3_DIR / "stage15b.pkl", "wb") as handle:
        pickle.dump({"tables": t}, handle)
    return markdown(c, t)
