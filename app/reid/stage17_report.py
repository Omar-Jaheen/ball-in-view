"""Phase 3, Stage 17: the report section (steadier re-anchoring on top of (b), 36 development matches)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.reid import errors16 as E
from app.reid import stage17 as G
from app.reid.chain_metrics import pooled
from app.reid.stage13_report import f1, paired_compare, pfmt
from app.reid.stage16_report import KINDS, entries, net_credit, seeds_text, teams, why_not

SEEDS = (42, 43, 44)
NAMES = {"b": "(b) re-anchoring to zones (baseline)", "steady": "Stage 17: steadier re-anchoring"}


def available() -> bool:
    return all(G.path(f"outer{k}").exists() for k in range(G.N))


def collect() -> dict:
    folds = [G.load(f"outer{k}") for k in range(G.N)]
    runs = [dict(r, entries=r["entries"].assign(match=r["match"]), fold=f["fold"]) for f in folds for r in f["runs"]]
    return {"folds": folds, "runs": runs, "timing": G.load("timing")}


def sel(runs, v, s=None):
    return [r for r in runs if r["variant"] == v and (s is None or r["seed"] == s)]


def breakdown(rs) -> dict:
    cnt = sum(r["breakdown"]["cnt"] for r in rs)
    busy = sum(r["breakdown"]["busy"] for r in rs)
    eps = pd.concat([r["breakdown"]["eps"] for r in rs], ignore_index=True)
    rel = {k: sum(r["breakdown"]["relabels"][k] for r in rs) for k in rs[0]["breakdown"]["relabels"]}
    wrong = cnt[2:].sum()
    tot = eps.length_s.sum()
    return {"rows": int(cnt.sum()), "right": 100.0 * cnt[0] / cnt.sum(), "unknown": 100.0 * cnt[1] / cnt.sum(),
            "wrong": 100.0 * wrong / cnt.sum(), "cats": [100.0 * c / wrong for c in cnt[2:]],
            "own_free": 100.0 * busy[1] / busy.sum() if busy.sum() else np.nan,
            "episodes": len(eps) / len(rs), "median_s": eps.length_s.median(), "mean_s": eps.length_s.mean(),
            "ended": {h: (100.0 * (eps.how == h).mean(), 100.0 * eps.length_s[eps.how == h].sum() / tot)
                      for h in ("re-anchoring", "re-entry", "never (end of match)")},
            "long": 100.0 * eps.length_s[eps.length_s > 120].sum() / tot,
            "relabels": rel, "minutes": sum(r["metrics"]["play_minutes"] for r in rs)}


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
                  "first_minute": {h: 100.0 * a / b if b else np.nan for h, (a, b) in fm.items()},
                  "applied": sum(r["steady"]["applied"] for r in rs) / len(rs),
                  "proposals": sum(r["steady"]["proposals"] for r in rs) / len(rs),
                  "protected": sum(r["steady"]["protected"] for r in rs) / len(rs)}
    t["rel"] = rel
    cmp_ = paired_compare(entries(sel(runs, "steady", 42)), entries(sel(runs, "b", 42)))
    cmp_["seeds"] = {s: per["steady"][s]["top1"] - per["b"][s]["top1"] for s in SEEDS}
    cmp_["frame_seeds"] = {s: per["steady"][s]["frame_accuracy"] - per["b"][s]["frame_accuracy"] for s in SEEDS}
    cmp_["switch_seeds"] = {s: per["steady"][s]["switches_per_match"] - per["b"][s]["switches_per_match"]
                            for s in SEEDS}
    cmp_["idf1_seeds"] = {s: per["steady"][s]["idf1"] - per["b"][s]["idf1"] for s in SEEDS}
    cmp_["ci_ok"] = bool(cmp_["match_ci"][0] > 0)
    cmp_["same_sign"] = all(x > 0 for x in cmp_["seeds"].values())
    cmp_["guard_frame"] = all(x >= 0 for x in cmp_["frame_seeds"].values())
    cmp_["guard_switches"] = all(x <= 0 for x in cmp_["switch_seeds"].values())
    cmp_["passed"] = cmp_["ci_ok"] and cmp_["same_sign"] and cmp_["guard_frame"] and cmp_["guard_switches"]
    t["cmp"] = cmp_
    t["breakdown"] = {v: breakdown(sel(runs, v, 42)) for v in NAMES}
    bk = []
    for kind in KINDS:
        row = {"kind": kind}
        for v in NAMES:
            e = entries(sel(runs, v, 42), kind)
            row[v] = (100.0 * e.correct.mean() if len(e) else np.nan, len(e))
        try:
            row["ci"] = paired_compare(entries(sel(runs, "steady", 42), kind), entries(sel(runs, "b", 42), kind))["match_ci"]
        except Exception:                                      # noqa: BLE001  (too few entries)
            row["ci"] = (np.nan, np.nan)
        bk.append(row)
    t["by_kind"] = bk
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


def markdown(c: dict, t: dict) -> str:
    per, rel, P, cr, bd = t["per"], t["rel"], t["cmp"], t["credit"], t["breakdown"]
    n_m = len(G.G.DEV36)
    L = [f"## Phase 3, Stage 17: steadier re-anchoring (AI only, {n_m} development matches)", "", "**In short.**", ""]
    L.append(f"* Baseline (b) re-anchoring to roster zones (margin {G.MARGIN:g}, w = {G.W:g}, fixed) on the {n_m} "
             f"matches: chained top-1 **{f1(per['b'][42]['top1'])}%**, frame accuracy "
             f"{f1(per['b'][42]['frame_accuracy'])}%.")
    L.append(f"* Steadier re-anchoring: **{f1(per['steady'][42]['top1'])}%** ({P['diff']:+.2f} points, whole-match 95% "
             f"CI {P['match_ci'][0]:+.2f} to {P['match_ci'][1]:+.2f}, p {pfmt(P['match_p'], P.get('p_floor'))}; seeds "
             f"{seeds_text(P['seeds'])}). Frame accuracy {seeds_text(P['frame_seeds'])} points, identity switches "
             f"per match {seeds_text(P['switch_seeds'], '{:+.0f}')} (seeds 42 / 43 / 44).")
    verdict = ("**kept**: CI above 0, a gain in all 3 seeds, frame accuracy not worse and identity switches not more "
               "in all 3 seeds" if P["passed"] else "**not kept** (" + "; ".join(why_not(P)) + ")")
    L.append(f"* Decision (fixed rule, one test): steadier re-anchoring is {verdict}.")
    rb, rs = bd["b"]["relabels"], bd["steady"]["relabels"]
    L.append(f"* Re-anchoring moves per match (seed 42): (b) {sum(rb[k] for k in ('fix', 'break', 'swap')) / 36:.0f}, "
             f"Stage 17 {sum(rs[k] for k in ('fix', 'break', 'swap')) / 36:.0f}; right names broken per match "
             f"{rb['break'] / 36:.0f} -> {rs['break'] / 36:.0f}; fixes still right after 2 min "
             f"{100 * rb['fix_held'] / max(rb['fix_checked'], 1):.0f}% -> {100 * rs['fix_held'] / max(rs['fix_checked'], 1):.0f}%.")
    L.append("* Settings chosen per fold: " + "; ".join(f"fold {f['fold']}: {G.name_of(f['chosen'])}" for f in t["folds"])
             + ".")
    L.append("")
    L += ["### How it works", "",
          "* (b) re-anchoring looks once a second at each team's labelled players on screen and, if another order of "
          "their names fits the roster zones clearly better (margin 100 m^2 per moved player), moves the names. The "
          "Stage 16 error breakdown showed that half of the wrong-name time starts with such a move breaking a right "
          "name, and that 67% of its fixes are wrong again within 2 minutes.",
          "* Three knobs make it steadier. **W**: a player's position for the zone fit is his mean position over the "
          "last W seconds of his current time on screen (3 s in (b); 15 s ignores short runs out of position). **P**: "
          "a move is made only if the same move was proposed at P checks in a row (1 in (b)). **L**: a player whose "
          "name came from his entry decision with a clear lead (Stage 7 lead >= L, the ranker's first choice) cannot "
          "be moved by re-anchoring, for that time on screen only; when he comes back, his new entry decision decides "
          "again. Nothing after the check time is used.",
          "* Grid (fixed in advance): W {3, 15} s x P {1, 3} x L {off, 0.5} (8 settings; (3 s, 1, off) = (b)), tuned "
          "nested on chained top-1 (seed 42). Tuning guard as Stage 16: a setting may be chosen only if its pooled "
          "frame accuracy on the inner validation matches is not lower than (b)'s; ties go to the setting closest to "
          f"(b). Margin and w fixed at 100 / 1. Timing run decision: {c['timing']['decision']}.", ""]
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
          "", "| Re-entries | (b) % | Stage 17 % | Difference | Whole-match 95% CI | p (match) | 5-minute-block 95% CI | "
          "Fixed / broken | McNemar p | Top-1 diff (42 / 43 / 44) | Frame accuracy diff | Switches / match diff | "
          "IDF1 diff | Kept? |",
          "| ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |",
          f"| {P['n']:,} | {f1(P['base'])} | {f1(P['new'])} | {P['diff']:+.2f} | {P['match_ci'][0]:+.2f} to "
          f"{P['match_ci'][1]:+.2f} | {pfmt(P['match_p'], P.get('p_floor'))} | {P['block_ci'][0]:+.2f} to "
          f"{P['block_ci'][1]:+.2f} | {P['fixed']:,} / {P['broken']:,} | {pfmt(P['mcnemar_p'])} | "
          f"{seeds_text(P['seeds'])} | {seeds_text(P['frame_seeds'])} | {seeds_text(P['switch_seeds'], '{:+.0f}')} | "
          f"{seeds_text(P['idf1_seeds'])} | {'yes' if P['passed'] else 'no'} |"]
    L += ["", "**Error breakdown** (seed 42, every in-view row; reported only; as in the Stage 16 error breakdown):", "",
          "| Variant | Right % | Wrong % | Of wrong: two-player swap / longer cycle / owner off screen % | Own name "
          "free (owner off screen) % | Episodes / match | Median / mean length s | Ended by re-anchoring / re-entry / "
          "never (% of episodes) | Wrong time in episodes > 2 min % |",
          "| :--- | ---: | ---: | :--- | ---: | ---: | :--- | :--- | ---: |"]
    for v in NAMES:
        b = bd[v]
        e = b["ended"]
        L.append(f"| {NAMES[v]} | {f1(b['right'])} | {f1(b['wrong'])} | "
                 + " / ".join(f"{x:.1f}" for x in b["cats"][:3]) + f" | {f1(b['own_free'])} | {b['episodes']:.0f} | "
                 f"{b['median_s']:.0f} / {b['mean_s']:.0f} | " + " / ".join(f"{e[h][0]:.0f}" for h in e)
                 + f" | {f1(b['long'])} |")
    L += ["", "**Re-anchoring moves** (seed 42, per person; a fix holds if the person shows no wrong name for the next "
          "2 minutes):", "",
          "| Variant | Moves / match | Fix (wrong -> right) % | Break (right -> wrong) % | Wrong -> wrong % | Fixes "
          "still right after 2 min % | Proposals / match | Applied / match | Protected times on screen / match |",
          "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for v in NAMES:
        r, q = bd[v]["relabels"], rel[v]
        n = r["fix"] + r["break"] + r["swap"]
        L.append(f"| {NAMES[v]} | {n / 36:.0f} | {100 * r['fix'] / max(n, 1):.1f} | {100 * r['break'] / max(n, 1):.1f} | "
                 f"{100 * r['swap'] / max(n, 1):.1f} | {100 * r['fix_held'] / max(r['fix_checked'], 1):.1f} | "
                 f"{q['proposals']:.0f} | {q['applied']:.0f} | {q['protected']:.0f} |")
    L += ["", "**By kind of entry** (seed 42, top-1 %; whole-match 95% CI of the difference; reported only):", "",
          "| Kind | n | (b) | Stage 17 | 95% CI |", "| :--- | ---: | ---: | ---: | :--- |"]
    for r in t["by_kind"]:
        if not r["b"][1]:
            continue
        L.append(f"| {KINDS[r['kind']]} | {r['b'][1]:,} | {f1(r['b'][0])} | {f1(r['steady'][0])} | "
                 f"{r['ci'][0]:+.1f} to {r['ci'][1]:+.1f} |")
    L += ["", "**Settings per fold** (nested, seed 42; pooled over the inner validation matches; guard = frame accuracy "
          "not lower than (b)):", "",
          "| Fold | Training matches | Chosen | Excluded by the guard | Inner top-1 % ((b) / chosen) | Inner frame "
          "accuracy % ((b) / chosen) |",
          "| ---: | ---: | :--- | :--- | :--- | :--- |"]
    for f in t["folds"]:
        tb = f["table"]
        ch = G.name_of(f["chosen"])
        L.append(f"| {f['fold']} | {f['train']} | {ch} | "
                 + ("; ".join(G.name_of(x) for x in f["excluded"]) or "none")
                 + f" | {f1(tb.top1['(b)'])} / {f1(tb.top1[ch])} | {f1(tb.frame_accuracy['(b)'])} / "
                 f"{f1(tb.frame_accuracy[ch])} |")
    L += ["", "**Inner tuning, all settings** (pooled over all folds' inner validation matches, seed 42):", "",
          "| Setting | Inner top-1 % | Inner frame accuracy % | Excluded in folds |", "| :--- | ---: | ---: | :--- |"]
    allt = pd.concat([f["table"] for f in t["folds"]])
    agg = allt.groupby(level=0, sort=False)[["hits", "n", "right_rows", "rows"]].sum()
    for name, r in agg.iterrows():
        ex = [str(f["fold"]) for f in t["folds"] if name in [G.name_of(x) for x in f["excluded"]]]
        L.append(f"| {name} | {f1(100 * r.hits / r.n)} | {f1(100 * r.right_rows / r.rows)} | {', '.join(ex) or '-'} |")
    L += ["", "**Per match (seed 42, chained top-1 % on re-entries):**", "",
          "| Match | Fold | Re-entries | (b) | Stage 17 |", "| :--- | ---: | ---: | ---: | ---: |"]
    for r in t["per_match"]:
        L.append(f"| {r['match']} {teams(r['match'])} | {r['fold']} | {r['n']:,} | {f1(r['b'])} | {f1(r['steady'])} |")
    tune_h = sum(G.load(f"tune_{k}_{j}")["runtime_s"] for k in range(G.N) for j in range(G.N) if j != k) / 3600
    L += ["", "### Notes", "",
          f"* True-history top-1 (the ranker on its own; unchanged by Stage 17): {seeds_text(t['true_history'], '{:.2f}')}% "
          "(seeds 42 / 43 / 44).",
          "* Inner pooled numbers count each match once per outer fold it validates in (4 times).",
          f"* Compute: {tune_h:.1f} CPU h for the 20 nested tuning jobs and "
          f"{sum(f['runtime_s'] for f in c['folds']) / 3600:.1f} CPU h for the 5 outer jobs (3 jobs at once).", ""]
    return "\n".join(L)


def section() -> str:
    import pickle

    c = collect()
    t = tables(c)
    with open(G.PHASE3_DIR / "stage17.pkl", "wb") as handle:
        pickle.dump({"tables": t}, handle)
    return markdown(c, t)
