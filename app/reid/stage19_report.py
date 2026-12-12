"""Phase 3, Stage 19: the report section (final locked test, run once) and the Phase 3 summary."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.reid import stage19 as B
from app.reid.chain_metrics import pooled
from app.reid.stage13_report import f1, paired_compare, pfmt
from app.reid.stage15b_report import entries, net_credit, seeds_text, start_left_agrees

SEEDS = (42, 43, 44)
NAMES = {"b": "(b) Re-anchoring to roster zones (final system)", "anchored": "Plain team re-anchoring (Stage 13)",
         "plain": "Plain chained (no re-anchoring)"}
SHORT = {"b": "(b)", "anchored": "Plain re-anchoring", "plain": "Plain chained"}
KINDS = {"re_entry": "Re-entries", "first_entry": "Starters' later first entries",
         "sub_first": "Substitutes' first entries", "period_start": "Second-half start"}
PAIRS = (("b", "anchored"), ("b", "plain"), ("anchored", "plain"))


def available() -> bool:
    if not B.path("models").exists():
        return False
    try:
        ms = B.locked_matches()
    except SystemExit:
        return False
    return all(B.path(f"match{m}").exists() for m in ms)


def teams(m: int) -> str:
    t = B.manifest()["teams"].get(str(m))
    return " vs ".join(t) if t else str(m)


def sel(runs, v, s=None):
    return [r for r in runs if r["variant"] == v and (s is None or r["seed"] == s)]


def collect() -> dict:
    ms = [B.load(f"match{m}") for m in B.locked_matches()]
    runs = [dict(r, entries=r["entries"].assign(match=r["match"])) for d in ms for r in d["runs"]]
    return {"matches": ms, "runs": runs, "models": B.load("models")}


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
                  "first_minute": {h: 100.0 * a / b if b else np.nan for h, (a, b) in fm.items()}}
    t["rel"] = rel

    def compare(v, ref):
        out = {}
        for s in SEEDS:
            out[s] = paired_compare(entries(sel(runs, v, s)), entries(sel(runs, ref, s)))
        cmp_ = dict(out[42])
        cmp_["variant"], cmp_["ref"] = v, ref
        cmp_["seed_ci"] = {s: out[s]["match_ci"] for s in SEEDS}
        cmp_["seeds"] = {s: per[v][s]["top1"] - per[ref][s]["top1"] for s in SEEDS}
        cmp_["frame_seeds"] = {s: per[v][s]["frame_accuracy"] - per[ref][s]["frame_accuracy"] for s in SEEDS}
        cmp_["switch_seeds"] = {s: per[v][s]["switches_per_match"] - per[ref][s]["switches_per_match"] for s in SEEDS}
        cmp_["idf1_seeds"] = {s: per[v][s]["idf1"] - per[ref][s]["idf1"] for s in SEEDS}
        return cmp_

    t["compare"] = [compare(v, ref) for v, ref in PAIRS]
    bk = []
    for kind in KINDS:
        row = {"kind": kind}
        for v in NAMES:
            e = entries(sel(runs, v, 42), kind)
            row[v] = (100.0 * e.correct.mean() if len(e) else np.nan, len(e))
        for v, ref in (("b", "anchored"), ("b", "plain")):
            try:
                row[f"ci_{v}_{ref}"] = paired_compare(entries(sel(runs, v, 42), kind),
                                                      entries(sel(runs, ref, 42), kind))["match_ci"]
            except Exception:                     # noqa: BLE001  (too few entries)
                row[f"ci_{v}_{ref}"] = (np.nan, np.nan)
        bk.append(row)
    t["by_kind"] = bk
    pm = []
    for d in c["matches"]:
        m = d["match"]
        for s in SEEDS:
            row = {"match": m, "seed": s, "periods": d["periods_in_export"]}
            for v in NAMES:
                r = [x for x in sel(runs, v, s) if x["match"] == m][0]
                k = r["metrics"]["by_kind"]["re_entry"]
                row[v] = 100.0 * k["correct"] / k["n"]
                row["n"] = k["n"]
                row[f"fa_{v}"] = 100.0 * r["metrics"]["right_rows"] / r["metrics"]["rows"] if r["metrics"].get("rows") \
                    else np.nan
            pm.append(row)
    t["per_match"] = pm
    t["attack_how"] = pd.Series([h for d in c["matches"] for h in d["attack_how"].values()]).value_counts().to_dict()
    t["start_left_agree"] = sum(start_left_agrees(d["match"], d["attack"]) for d in c["matches"])
    th = {}
    for s in SEEDS:
        h = sum(d["true_history"][s]["re_entry"]["hits"] for d in c["matches"])
        n = sum(d["true_history"][s]["re_entry"]["n"] for d in c["matches"])
        th[s] = 100.0 * h / n
    t["true_history"] = th
    return t


def ci_text(ci) -> str:
    return f"{ci[0]:+.2f} to {ci[1]:+.2f}"


def markdown(c: dict, t: dict) -> str:
    per, rel, cr, C = t["per"], t["rel"], t["credit"], t["compare"]
    md = c["models"]
    ms = B.locked_matches()
    n_m = len(ms)
    P = C[0]
    L = [f"## Phase 3, Stage 19: final locked test ({n_m} matches, run once, AI only)", "", "**In short.**", ""]
    L.append(f"* Final system, (b) re-anchoring to roster zones: chained top-1 on re-entries **{f1(per['b'][42]['top1'])}%** "
             f"(seeds 42 / 43 / 44: {seeds_text({s: per['b'][s]['top1'] for s in SEEDS}, '{:.1f}')}), frame accuracy "
             f"{f1(per['b'][42]['frame_accuracy'])}%, {per['b'][42]['switches_per_match']:.0f} identity switches per match.")
    L.append(f"* Plain team re-anchoring: {f1(per['anchored'][42]['top1'])}%; plain chained: {f1(per['plain'][42]['top1'])}% "
             "(seed 42).")
    L.append(f"* (b) vs plain re-anchoring: {P['diff']:+.2f} points (whole-match 95% CI {ci_text(P['match_ci'])}; seeds "
             f"{seeds_text(P['seeds'])}). (b) vs plain chained: {C[1]['diff']:+.2f} (CI {ci_text(C[1]['match_ci'])}).")
    L.append(f"* Only {n_m} matches: the intervals are wide. The 36-match development results (Stages 16-17: (b) "
             "53.9%) are the more precise estimate; this test checks that the result holds on matches never used "
             "before.")
    L.append("* No keep/drop rule (fixed in advance): the numbers are reported as they came, from one run.")
    L.append("")
    L += ["### Set-up", "",
          "* Matches: the Phase 3 locked set, picked with seed 20261207 before any Phase 3 result (manifest "
          "reports/phase3/locked_manifest.json): " + ", ".join(f"{m} {teams(m)}" for m in ms)
          + ". Never loaded before this stage. Regulation time only (periods 1 and 2).",
          f"* Models trained on the {len(md['train'])} development matches only: the final AI only ranker (seeds 42 / 43 "
          "/ 44, final settings, not re-tuned) and the roster zones.",
          f"* Fixed settings (committed decisions, nothing tuned): margin {B.MARGIN:g} m^2 for both re-anchoring arms, "
          f"w = {B.W:g} for (b). An empty candidate list leaves the player unknown in every arm (Stage 13 rule).",
          "* Attack direction (tracking only), rule used (team-matches): "
          + ", ".join(f"{k} {v}" for k, v in t["attack_how"].items())
          + f". Check only: {t['start_left_agree']} of {n_m} matches agree with the metadata's 'home team starts left'.",
          ""]
    L += [f"### Results ({n_m} locked matches, regulation time)", "",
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
    L += ["", f"**Comparisons** (paired whole-match bootstrap over the {n_m} matches, seed 42 unless stated; 5-minute "
          "blocks secondary, McNemar reported only; the first row is the main comparison):", "",
          "| Comparison | Re-entries | Reference % | Variant % | Difference | Whole-match 95% CI | p (match) | "
          "5-minute-block 95% CI | Fixed / broken | McNemar p | Top-1 diff (42 / 43 / 44) | Whole-match CI seed 43 / 44 | "
          "Frame accuracy diff | Switches / match diff | IDF1 diff |",
          "| :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |"]
    for f in C:
        L.append(f"| {SHORT[f['variant']]} vs {SHORT[f['ref']].lower() if f['ref'] != 'b' else '(b)'} | {f['n']:,} | "
                 f"{f1(f['base'])} | {f1(f['new'])} | {f['diff']:+.2f} | {ci_text(f['match_ci'])} | "
                 f"{pfmt(f['match_p'], f.get('p_floor'))} | {ci_text(f['block_ci'])} | {f['fixed']:,} / {f['broken']:,} | "
                 f"{pfmt(f['mcnemar_p'])} | {seeds_text(f['seeds'])} | {ci_text(f['seed_ci'][43])}; "
                 f"{ci_text(f['seed_ci'][44])} | {seeds_text(f['frame_seeds'])} | "
                 f"{seeds_text(f['switch_seeds'], '{:+.0f}')} | {seeds_text(f['idf1_seeds'])} |")
    L += ["", "**By kind of entry** (seed 42, top-1 %; whole-match 95% CI of (b)'s difference; few entries, very wide):",
          "", "| Kind | n | (b) | Plain re-anchoring | Plain chained | (b) vs plain re-anchoring | (b) vs plain chained |",
          "| :--- | ---: | ---: | ---: | ---: | :--- | :--- |"]
    for r in t["by_kind"]:
        n = r["b"][1]
        if not n:
            continue
        a, p = r["ci_b_anchored"], r["ci_b_plain"]
        L.append(f"| {KINDS[r['kind']]} | {n:,} | {f1(r['b'][0])} | {f1(r['anchored'][0])} | {f1(r['plain'][0])} | "
                 f"{a[0]:+.1f} to {a[1]:+.1f} | {p[0]:+.1f} to {p[1]:+.1f} |")
    L += ["", "**Per match and seed** (chained top-1 % on re-entries; frame accuracy % in brackets):", "",
          "| Match | Seed | Re-entries | (b) | Plain re-anchoring | Plain chained |", "| :--- | ---: | ---: | :--- | :--- | :--- |"]
    for r in t["per_match"]:
        L.append(f"| {r['match']} {teams(r['match'])} | {r['seed']} | {r['n']:,} | {f1(r['b'])} ({f1(r['fa_b'])}) | "
                 f"{f1(r['anchored'])} ({f1(r['fa_anchored'])}) | {f1(r['plain'])} ({f1(r['fa_plain'])}) |")
    L += ["", "### Notes", "",
          f"* True-history top-1 on the locked matches (the ranker on its own, with true earlier identities; the same "
          f"ranker in every arm): {seeds_text(t['true_history'], '{:.2f}')}% (seeds 42 / 43 / 44).",
          "* IDF1 pairs each label with the person it is with most, so a label that follows the wrong person all along "
          "counts as right; the credit column shows how much of IDF1 comes from such wrong names (see Stage 15b).",
          "* Plain chained has the fewest identity switches because it never changes a name once given (no "
          "re-anchoring): a wrong name stays wrong for the whole time on screen. Fewer switches there do not mean "
          "more right names (compare frame accuracy).",
          f"* Compute: {sum(d['runtime_s'] for d in c['matches']) / 3600:.1f} h summed over the {n_m} match jobs.", ""]
    return "\n".join(L)


def summary(t: dict) -> str:
    per, P = t["per"], t["compare"][0]
    b, a, p = (per[v][42] for v in ("b", "anchored", "plain"))
    L = ["## Phase 3 summary (chained mode, AI only)", "",
         "**The task.** The system names every player who comes back into the camera view, for a whole match, using "
         "only its own earlier answers (nobody corrects it). Each answer is judged against the truth (chained top-1 on "
         "re-entries). Tracking data only, positions only while a player is on screen, nothing after the decision.", "",
         "**Starting point (Stage 13, 12 development matches).** The final Phase 2 AI only model gets 93.9% per "
         "decision when its earlier answers are true, but run chained on its own answers it got only 11.8% (plain) "
         "and 21.3% with team re-anchoring (re-matching each team's visible players to their learned roles once a "
         "second). One wrong name spreads: later decisions build on it.", "",
         "**What each stage did** (chained top-1 on re-entries; fixed decision rule: 95% whole-match CI above 0, a "
         "gain in all 3 seeds, and guards):", "",
         "| Stage | Idea | Result | Kept? |", "| :--- | :--- | :--- | :--- |",
         "| 13 | Chained baseline; team re-anchoring | plain 11.8%, re-anchoring 21.3% (12 matches) | re-anchoring "
         "becomes the baseline |",
         "| 14 | Learned wrong-name checker (C1 gate, C2 re-match, C3 patience) | best C1 25.1% (+3.78, CI +0.01 to "
         "+7.93, Holm p 0.149) | no |",
         "| 14b | C1 gate on 12 new matches | 27.7% vs 30.0% (-2.29) | no (not confirmed) |",
         "| 15 | Line-up roles from the roster: (a) ranker inputs, (b) re-anchoring to zones, (c) both | (b) 53.8% "
         "(+24.4, CI +20.3 to +28.4), but IDF1 lower | no by the rule then (IDF1 guard) |",
         "| 15b | (b) on 12 new matches; guard changed to frame accuracy and identity switches (IDF1 rewards "
         "consistently wrong names) | 26.2% -> 53.8% (+27.6, CI +22.8 to +32.3, all seeds) | **yes: (b) is the "
         "system** |",
         "| 16 | Deferred decisions (wait when unsure) | +0.04 (CI -0.61 to +0.67), 36 matches | no |",
         "| 17 | Steadier re-anchoring (position window, patience, protect confident names) | +0.06 (CI -0.33 to "
         "+0.45), 36 matches | no |",
         "| 18 | Training in chained conditions | skipped (see future work) | - |",
         f"| 19 | Final locked test, 4 never-used matches, run once | (b) {f1(b['top1'])}%, plain re-anchoring "
         f"{f1(a['top1'])}%, plain {f1(p['top1'])}% | reported |", "",
         f"**Final locked numbers (seed 42).** (b) re-anchoring to roster zones: chained top-1 {f1(b['top1'])}%, frame "
         f"accuracy {f1(b['frame_accuracy'])}%, {b['switches_per_match']:.0f} identity switches per match, IDF1 "
         f"{f1(b['idf1'])}%. Against plain team re-anchoring: {P['diff']:+.2f} points (whole-match 95% CI "
         f"{ci_text(P['match_ci'])}, seeds {seeds_text(P['seeds'])}). With only 4 matches the intervals are wide; the "
         "36-match development result (53.9%) is the more precise estimate.", "",
         "**The limit of position-only data** (Stage 16 error breakdown, (b), 36 matches): 44.9% of on-screen rows "
         "still carry a wrong name. 83% of those wrong rows are names swapped among players who are all on screen "
         "(two-player swaps 24.8%, longer cycles 58.5%); only 16.7% are names whose owner is off screen. The roster "
         "zones cannot tell these players apart: a wrong name is on average 0.97 zone spreads from its zone, a right "
         "name 0.81, and the true owner's zone is closer in only 20-32% of wrong rows. Half of the wrong time starts "
         "with re-anchoring breaking a right name, half with a wrong entry decision; two out of three re-anchoring "
         "fixes are wrong again within 2 minutes. Stages 16 and 17 (waiting, steadier moves) did not change this. "
         "Players of the same team who share an area look the same in positions alone.", "",
         "**Future work.**", "",
         "* Training in chained conditions (the skipped Stage 18): train the ranker on histories built from its own "
         "answers, with inputs that say how reliable a history is.",
         "* Information beyond positions: shirt numbers or appearance from the broadcast video would separate team-mates "
         "who stand in the same area, which positions cannot.", ""]
    return "\n".join(L)


def section() -> str:
    import pickle

    c = collect()
    t = tables(c)
    with open(B.PHASE3_DIR / "stage19.pkl", "wb") as handle:
        pickle.dump({"tables": t}, handle)
    return markdown(c, t) + "\n" + summary(t)
