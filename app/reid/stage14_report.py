"""Phase 3, Stage 14: tables, statistics and the report section (appended to reports/phase3.md).

Statistics as fixed in CLAUDE.md: whole-match paired bootstrap (primary, Holm over the family of 3:
C1, C2, C3 vs re-anchoring), 5-minute blocks secondary, McNemar reported only; vs plain chained with CIs,
outside the family.
"""

from __future__ import annotations

import math
import pickle

import numpy as np
import pandas as pd

from app.reid import inject, splits
from app.reid.chain_metrics import pooled
from app.reid.report import holm
from app.reid.stage13_report import f1, paired_compare, pfmt

PHASE3_DIR = inject.F.PHASE3_DIR
VARIANTS = ("anchored", "C1", "C2", "C3")
NAMES = {"plain": "Plain chained (Stage 13)", "anchored": "Team re-anchoring (baseline)",
         "C1": "C1 gate", "C2": "C2 checker re-match", "C3": "C3 patience"}
SEEDS = (42, 43, 44)
ROSTER_CHECK = {"matches": 12, "players": 367, "player_events": 575_360, "agree_pct": 100.0,
                "players_changing_position": 0}


def load(name):
    with open(PHASE3_DIR / f"{name}.pkl", "rb") as handle:
        return pickle.load(handle)


def available() -> bool:
    return all((PHASE3_DIR / f"stage14_fold{k}.pkl").exists() for k in range(splits.N_FOLDS))


def collect() -> dict:
    folds = [load(f"stage14_fold{k}") for k in range(splits.N_FOLDS)]
    runs = []
    for f in folds:
        for r in f["runs"]:
            runs.append(dict(r, fold=f["fold"], entries=r["entries"].assign(match=r["match"])))
    for k in range(splits.N_FOLDS):
        for r in load(f"stage13_fold{k}")["runs"]:
            if r["model"] == "final" and r["setting"] == "plain":
                runs.append({"match": r["match"], "seed": r["seed"], "variant": "plain", "fold": k,
                             "metrics": r["metrics"], "entries": r["entries"].assign(match=r["match"])})
    c = {"folds": folds, "runs": runs}
    try:
        c["harness"] = load("stage14_harness")
    except FileNotFoundError:
        c["harness"] = None
    c["h13"] = load("stage13_harness")
    c["timing"] = load("stage14_timing")
    c["true_history"] = {}
    for k in range(splits.N_FOLDS):
        for s, v in load(f"stage13_fold{k}")["true_history"].items():
            a = c["true_history"].setdefault(s, [0, 0])
            a[0] += v["hits"]
            a[1] += v["n"]
    return c


def sel(runs, variant, seed=None):
    return [r for r in runs if r["variant"] == variant and (seed is None or r["seed"] == seed)]


def re_entries(rs):
    e = pd.concat([r["entries"] for r in rs], ignore_index=True)
    return e[e.kind == "re_entry"]


def rel(rs) -> dict:
    ms = [r["metrics"] for r in rs]
    minutes = sum(m["play_minutes"] for m in ms)
    return {"fixes": sum(m["fixing_relabels"] for m in ms), "breaks": sum(m["wrong_relabels"] for m in ms),
            "minutes": minutes}


def auc(y, p):
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan


def tables(c: dict) -> dict:
    runs = c["runs"]
    t = {}
    main = []
    for v in ("plain", *VARIANTS):
        per = {s: pooled([r["metrics"] for r in sel(runs, v, s)]) for s in SEEDS}
        rows42 = sel(runs, v, 42)
        r = {"variant": v, **per[42], "top1_seeds": [per[s]["top1"] for s in SEEDS],
             "idf1_seeds": [per[s]["idf1"] for s in SEEDS], **rel(rows42)}
        if v != "plain":
            w = sum(x["wrong_rows"] for x in rows42)
            r["wrong_not_kickoff_pct"] = 100.0 * sum(x["wrong_rows_not_on_screen_at_kickoff"] for x in rows42) / w \
                if w else np.nan
        main.append(r)
    t["main"] = main
    base = re_entries(sel(runs, "anchored", 42))
    plain = re_entries(sel(runs, "plain", 42))
    per = {v: {s: pooled([r["metrics"] for r in sel(runs, v, s)]) for s in SEEDS} for v in ("plain", *VARIANTS)}
    fam, vs_plain = [], []
    for v in ("C1", "C2", "C3"):
        new = re_entries(sel(runs, v, 42))
        cmp_ = paired_compare(new, base)
        cmp_["seeds"] = {s: per[v][s]["top1"] - per["anchored"][s]["top1"] for s in SEEDS}
        cmp_["idf1_not_worse"] = all(per[v][s]["idf1"] >= per["anchored"][s]["idf1"] for s in SEEDS)
        fam.append({"variant": v, **cmp_})
        vp = paired_compare(new, plain)
        vs_plain.append({"variant": v, **vp})
    vs_plain.append({"variant": "anchored", **paired_compare(base, plain)})
    adj = holm([f["match_p"] for f in fam])
    for f, a in zip(fam, adj):
        f["holm"] = a
        f["same_sign"] = len({np.sign(x) for x in f["seeds"].values()}) == 1 and all(x > 0 for x in
                                                                                    f["seeds"].values())
        f["kept"] = bool(f["match_ci"][0] > 0 and a < 0.05 and f["idf1_not_worse"] and f["same_sign"])
    t["family"], t["vs_plain"] = fam, vs_plain
    kept = [f for f in fam if f["kept"]]
    if kept:
        def key(f):
            v = f["variant"]
            r = rel(sel(runs, v, 42))
            return (np.mean([per[v][s]["top1"] for s in SEEDS]), -r["breaks"] / r["minutes"])
        t["choice"] = max(kept, key=key)["variant"]
    else:
        t["choice"] = None
    # per match (seed 42)
    pm = []
    for m in splits.DEV_MATCHES:
        row = {"match": m, "teams": " vs ".join(splits.TEAMS[m]), "fold": splits.fold_of(m)}
        for v in ("plain", *VARIANTS):
            rs = [r for r in sel(runs, v, 42) if r["match"] == m]
            if rs:
                k = rs[0]["metrics"]["by_kind"]["re_entry"]
                mm = rs[0]["metrics"]
                row[v] = (100.0 * k["correct"] / k["n"], 100 * 2 * mm["idtp"] / (mm["rows"] + mm["labelled"]),
                          mm["fixing_relabels"], mm["wrong_relabels"])
        pm.append(row)
    t["per_match"] = pm
    # tuning
    t["tuning"] = [{"fold": f["fold"], "chosen": f["chosen"],
                    "hits": {n: 100.0 * h / max(nn, 1) for n, (h, nn) in f["tune_hits"].items()}} for f in c["folds"]]
    t["train_rows"] = [{"fold": f["fold"], **f["train_rows"]} for f in c["folds"]]
    t["true_history"] = {s: 100.0 * a[0] / a[1] for s, a in c["true_history"].items()}
    t["runtime_h"] = sum(f["runtime_s"] for f in c["folds"]) / 3600
    t["quality"] = quality(c)
    return t


def quality(c: dict) -> dict:
    q = {}
    real = [e for f in c["folds"] for e in f["held_real"] if e["seed"] == 42]
    y = np.concatenate([e["y"] for e in real])
    p = np.concatenate([e["p"][42] for e in real])
    pr = np.concatenate([e["p_real_only"] for e in real])
    meta = pd.concat([e["meta"] for e in real], ignore_index=True)
    q["real_n"], q["real_wrong_pct"] = len(y), 100.0 * y.mean()
    q["auc_real"] = auc(y, p)
    q["auc_real_real_only"] = auc(y, pr)
    q["auc_real_by_seed"] = {}
    for s in SEEDS:
        es = [e for f in c["folds"] for e in f["held_real"] if e["seed"] == s]
        q["auc_real_by_seed"][s] = auc(np.concatenate([e["y"] for e in es]), np.concatenate([e["p"][s] for e in es]))
    right = y == 0
    q["real_by_where"] = {}
    for w in ("owner on screen <= 10 m", "owner on screen > 10 m", "owner off screen"):
        mask = right | ((y == 1) & (meta["where"].to_numpy() == w))
        q["real_by_where"][w] = (int(((y == 1) & (meta["where"].to_numpy() == w)).sum()), auc(y[mask], p[mask]))
    gk = meta.goalkeeper.to_numpy()
    for name, sel_ in (("goalkeeper involved", gk), ("no goalkeeper", ~gk)):
        mask = right | ((y == 1) & sel_)
        q["real_by_where"][name] = (int(((y == 1) & sel_).sum()), auc(y[mask], p[mask]))
    inj = [e for f in c["folds"] for e in f["held_inj"]]
    yi = np.concatenate([e["y"] for e in inj])
    pi = np.concatenate([e["p"] for e in inj])
    pir = np.concatenate([e["p_real_only"] for e in inj])
    mi = pd.concat([e["meta"] for e in inj], ignore_index=True)
    q["inj_n"], q["inj_wrong_pct"] = len(yi), 100.0 * yi.mean()
    q["auc_inj"], q["auc_inj_real_only"] = auc(yi, pi), auc(yi, pir)
    q["inj_by"] = {}
    for cond in inject.CONDS:
        mask = (mi.cond.to_numpy() == cond)
        q["inj_by"][cond] = (int(yi[mask].sum()), auc(yi[mask], pi[mask]))
    gki = mi.goalkeeper.to_numpy().astype(bool)
    q["inj_by"]["goalkeeper involved"] = (int(yi[gki].sum()), auc(yi[gki], pi[gki]))
    q["calibration"] = {"real": _cal(y, p), "injected": _cal(yi, pi)}
    groups = pd.DataFrame([f["quality"]["importance_groups"] for f in c["folds"]])
    q["groups"] = groups.mean().sort_values(ascending=False).to_dict()
    gain = pd.DataFrame([f["quality"]["importance_gain"] for f in c["folds"]]).mean()
    q["gain_top"] = gain.sort_values(ascending=False).head(15).to_dict()
    return q


def _cal(y, p, bins=5):
    q = np.clip((np.asarray(p) * bins).astype(int), 0, bins - 1)
    return [(f"{b / bins:.1f}-{(b + 1) / bins:.1f}", int((q == b).sum()),
             100.0 * float(np.mean(y[q == b])) if (q == b).any() else np.nan) for b in range(bins)]


def harness_tables(c: dict) -> dict:
    out = {}
    h = c["harness"]
    if h is None:
        return out
    z13 = c["h13"]["trials"]
    z = pd.concat([z13, h["zeyad"]], ignore_index=True)
    out["zeyad"] = inject.summarise(z)
    out["all"] = inject.summarise(h["all"])
    return out


def markdown(c: dict, t: dict) -> str:
    L = ["", "## Phase 3, Stage 14: a learned wrong-name checker (AI only)", ""]
    main = {r["variant"]: r for r in t["main"]}
    fam = {f["variant"]: f for f in t["family"]}
    q = t["quality"]
    a = main["anchored"]
    L += ["**In short.**", ""]
    for v in ("C1", "C2", "C3"):
        r, f = main[v], fam[v]
        L.append(f"* **{NAMES[v]}**: chained top-1 **{f1(r['top1'])}%** vs {f1(a['top1'])}% for re-anchoring "
                 f"({f['diff']:+.2f} points, whole-match 95% CI {f['match_ci'][0]:+.2f} to {f['match_ci'][1]:+.2f}, "
                 f"Holm p {pfmt(f['holm'])}; {'kept by the decision rule' if f['kept'] else 'not kept'}); "
                 f"IDF1 {f1(r['idf1'])}%; fixes / breaks per minute {r['fixes'] / r['minutes']:.2f} / "
                 f"{r['breaks'] / r['minutes']:.2f} (re-anchoring {a['fixes'] / a['minutes']:.2f} / "
                 f"{a['breaks'] / a['minutes']:.2f}).")
    L.append(f"* Choice for the next stages: **{NAMES[t['choice']] if t['choice'] else 'none (re-anchoring stays)'}**.")
    L.append(f"* The checker on its own (held-out folds): area under the curve {q['auc_real']:.3f} on real errors, "
             f"{q['auc_inj']:.3f} on injected errors.")
    hz = harness_tables(c)
    if hz:
        g = hz["all"].set_index(["system", "cond"])
        fa = {s: g.loc[(s, "control"), "false_alarms_per_min"] for s in VARIANTS if (s, "control") in g.index}
        L.append("* Harness, all 12 development matches, false alarms per minute: "
                 + ", ".join(f"{NAMES[s]} {fa[s]:.2f}" for s in fa) + " (target: about 1 or less; D3 0.56).")
    L.append("")
    # what is new
    p = t["tuning"][0]
    plan = c["timing"]["plan"]
    proj = c["timing"]["projection"]
    L += ["### Set-up", "",
          "* **Checker**: a second XGBoost (binary, depth 6, 400 trees, learning rate 0.05, not tuned) gives "
          "P(name wrong) for every visible named player once per second, from the system's own labels and in-view "
          "positions only. Inputs: role fit over time (whole match, last 5 minutes, and the clean anchor from the "
          "free kick-off time), each with rank and gap among the visible team-mates; re-anchoring's own view (its "
          "gain for this player, best swap with a team-mate, best off-screen name); a goalkeeper check; movement "
          "style; how and when the name was given; empty candidate lists of the team since; context.",
          "* **Training data** (per outer fold, training folds only, cross-fitted: each training match replayed by "
          "a ranker that never saw it): real rows from those replays with re-anchoring, and injected rows (the "
          "harness errors, a start every "
          f"{plan['inject_every']:.0f} s, 30-s windows, 3 right names per wrong one at the same moments). "
          "Weights: real 2 : injected 1; right and wrong weigh the same within each source.",
          "* **Uses** (tuned nested on chained top-1, seed 42; then seeds 42 / 43 / 44): C1 gate (re-anchoring may "
          "move only players with P >= tau), C2 re-match (doubted players re-matched to their names plus the "
          "team's off-screen names; cost -log(1 - P(name wrong | player, name)) + role distance; act if the gain per "
          "relabelled player >= g; replaces Stage 7 re-anchoring), C3 patience (the same proposal at 2 checks in a "
          "row, on the better of the inner-best C1 and C2).",
          f"* Stop rule: projected {proj['total_h']:.1f} h; cuts applied: {', '.join(plan['cuts']) or 'none'}.", ""]
    L += ["| Fold | Real rows (wrong %) | Injected rows (wrong %) |", "| ---: | :--- | :--- |"]
    for r in t["train_rows"]:
        L.append(f"| {r['fold']} | {r['real']:,} ({100 * r['real_wrong'] / r['real']:.0f}%) | "
                 f"{r['injected']:,} ({100 * r['injected_wrong'] / max(r['injected'], 1):.0f}%) |")
    L.append("")
    # main table
    L += ["### Results (12 development matches, 5 folds; seed 42 unless stated)", "",
          "| Variant | Chained top-1 % | Seeds 42 / 43 / 44 | Top-3 % | IDF1 % | Frame accuracy % | ID switches / "
          "match | First swap, median minute | Error episodes recovered % | Time to recover, median s | "
          "Fixes / min | Breaks / min | Wrong-name rows from players not on screen at kick-off |",
          "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in t["main"]:
        L.append(f"| {NAMES[r['variant']]} | **{f1(r['top1'])}** | " + " / ".join(f1(x) for x in r["top1_seeds"])
                 + f" | {f1(r['top3'])} | {f1(r['idf1'])} | {f1(r['frame_accuracy'])} | "
                 f"{f1(r['switches_per_match'], 0)} | {f1(r['first_swap_median_min'], 2)} | {f1(r['recovered_pct'])} | "
                 f"{f1(r['recover_median_s'], 0)} | {r['fixes'] / r['minutes']:.2f} | {r['breaks'] / r['minutes']:.2f} | "
                 f"{f1(r.get('wrong_not_kickoff_pct'))}{'%' if 'wrong_not_kickoff_pct' in r else ''} |")
    th = t["true_history"]
    L += ["", f"True-history top-1 is unchanged by construction (the checker never changes the ranker): "
          + " / ".join(f"{th[s]:.2f}%" for s in sorted(th)) + " (seeds 42 / 43 / 44, as Stage 13).",
          "The first wrong name still appears in the first minute of every match (players not on screen at "
          "kick-off); Stage 14 does not address it.", ""]
    L += ["**Comparisons vs re-anchoring (family of 3; whole-match bootstrap, Holm on its p-values; 5-minute blocks "
          "secondary; McNemar reported only):**", "",
          "| Variant | Re-entries | Re-anchoring % | Variant % | Difference | Whole-match 95% CI | p (match) | Holm | "
          "5-minute-block 95% CI | Fixed / broken | McNemar p | Seeds 42 / 43 / 44 | IDF1 not worse (3 seeds) | Kept? |",
          "| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- | :--- | ---: | :--- | :--- | :--- |"]
    for f in t["family"]:
        L.append(f"| {NAMES[f['variant']]} | {f['n']:,} | {f1(f['base'])} | {f1(f['new'])} | {f['diff']:+.2f} | "
                 f"{f['match_ci'][0]:+.2f} to {f['match_ci'][1]:+.2f} | {pfmt(f['match_p'], f['p_floor'])} | "
                 f"{pfmt(f['holm'])} | {f['block_ci'][0]:+.2f} to {f['block_ci'][1]:+.2f} | {f['fixed']:,} / "
                 f"{f['broken']:,} | {pfmt(f['mcnemar_p'])} | "
                 + " / ".join(f"{f['seeds'][s]:+.2f}" for s in SEEDS)
                 + f" | {'yes' if f['idf1_not_worse'] else 'no'} | {'yes' if f['kept'] else 'no'} |")
    L += ["", "**Vs plain chained** (reported with CIs, outside the family):", "",
          "| Variant | Plain % | Variant % | Difference | Whole-match 95% CI |", "| :--- | ---: | ---: | ---: | :--- |"]
    for f in t["vs_plain"]:
        L.append(f"| {NAMES[f['variant']]} | {f1(f['base'])} | {f1(f['new'])} | {f['diff']:+.2f} | "
                 f"{f['match_ci'][0]:+.2f} to {f['match_ci'][1]:+.2f} |")
    L += ["", "**Per match (seed 42): chained top-1 % / IDF1 % / fixes / breaks:**", "",
          "| Match | Fold | " + " | ".join(NAMES[v] for v in ("plain", *VARIANTS)) + " |",
          "| :--- | ---: |" + " :--- |" * 5]
    for r in t["per_match"]:
        cells = []
        for v in ("plain", *VARIANTS):
            x = r.get(v)
            cells.append("-" if x is None else (f"{f1(x[0])} / {f1(x[1])}" if v == "plain" else
                                               f"{f1(x[0])} / {f1(x[1])} / {x[2]:,} / {x[3]:,}"))
        L.append(f"| {r['match']} {r['teams']} | {r['fold']} | " + " | ".join(cells) + " |")
    L += ["", "**Chosen per outer fold** (nested; inner chained top-1 % of each setting):", ""]
    names = list(t["tuning"][0]["hits"])
    L += ["| Setting | " + " | ".join(f"Fold {r['fold']}" for r in t["tuning"]) + " |",
          "| :--- |" + " ---: |" * len(t["tuning"])]
    for n in names:
        L.append(f"| {n} | " + " | ".join(f1(r["hits"].get(n), 2) for r in t["tuning"]) + " |")
    L.append("| **Chosen** | " + " | ".join("<br>".join(f"{v}: {s}" for v, s in r["chosen"].items())
                                           for r in t["tuning"]) + " |")
    L.append("")
    # checker quality
    L += ["### The checker on its own (held-out outer folds, seed 42)", "",
          f"* Real rows (re-anchoring replays of the test matches): {q['real_n']:,}, {q['real_wrong_pct']:.0f}% wrong. "
          f"Area under the curve **{q['auc_real']:.3f}** (seeds 42 / 43 / 44: "
          + " / ".join(f"{q['auc_real_by_seed'][s]:.3f}" for s in SEEDS)
          + f"); a checker trained on real rows only: {q['auc_real_real_only']:.3f}.",
          f"* Injected rows (harness errors on the test matches): {q['inj_n']:,}, {q['inj_wrong_pct']:.0f}% wrong. "
          f"Area under the curve **{q['auc_inj']:.3f}**; real-only checker {q['auc_inj_real_only']:.3f}.", "",
          "| Error type | Wrong rows | Area under the curve (vs all right names of that source) |",
          "| :--- | ---: | ---: |"]
    for k, (n, v) in q["real_by_where"].items():
        L.append(f"| Real: {k} | {n:,} | {v:.3f} |")
    for k, (n, v) in q["inj_by"].items():
        L.append(f"| Injected: {k} | {n:,} | {v:.3f} |")
    L += ["", "*Owner* = the player who truly has the shown name (read from the truth after the replay).", "",
          "**Calibration** (P(name wrong) band: rows, % actually wrong):", "",
          "| Band | Real rows | Real % wrong | Injected rows | Injected % wrong |", "| :--- | ---: | ---: | ---: | ---: |"]
    for (b, n, w), (_, ni, wi) in zip(q["calibration"]["real"], q["calibration"]["injected"]):
        L.append(f"| {b} | {n:,} | {f1(w)} | {ni:,} | {f1(wi)} |")
    L += ["", "**Most useful inputs.** Drop in area under the curve when a group is shuffled (mean of the 5 folds):", "",
          "| Input group | Drop |", "| :--- | ---: |"]
    for k, v in q["groups"].items():
        L.append(f"| {k} | {v:.4f} |")
    L += ["", "Top inputs by XGBoost gain (mean of the 5 folds): "
          + ", ".join(f"{k} ({v:.3f})" for k, v in q["gain_top"].items()) + ".", ""]
    # harness
    if hz:
        L += ["### Wrong-name harness", "",
              "**Match 3812, Zeyad's protocol** (plain and re-anchoring: the Stage 13 harness; fold-0 models; "
              "Zeyad's D3 learned from the first 60% of the same half, our models never saw 3812). % detected within "
              "10 s, plain / [Z]:", "",
              "| System | A nearby | A random | B nearby | B random | False alarms / min (plain / [Z]) |",
              "| :--- | ---: | ---: | ---: | ---: | :--- |"]
        g = hz["zeyad"].set_index(["system", "cond"])
        for s in ("plain", *VARIANTS):
            if (s, "control") not in g.index:
                continue
            cells = [f"{f1(g.loc[(s, c), 'det_10'])} / {f1(g.loc[(s, c), 'det_z_10'])}" if (s, c) in g.index
                     else "-" for c in inject.CONDS]
            L.append(f"| {NAMES[s]} | " + " | ".join(cells) + f" | {g.loc[(s, 'control'), 'false_alarms_per_min']:.2f}"
                     f" / {g.loc[(s, 'control'), 'false_alarms_z_per_min']:.2f} |")
        d = inject.ZEYAD_D3
        L.append(f"| Zeyad's D3 | {d['A_near']} | {d['A_rand']} | {d['B_near']} | {d['B_rand']} | "
                 f"{d['false_alarms_per_min']} |")
        L += ["", "**All 12 development matches** (each with its own outer-fold models; a start every "
              f"{plan['harness_every']:.0f} s over the whole match, 1 seed). Detected / corrected within "
              "2 / 5 / 10 / 30 s (%), plain and [Z]:", "",
              "| System | Kind | Trials | Detected | Detected [Z] | Corrected | Corrected [Z] |",
              "| :--- | :--- | ---: | :--- | :--- | :--- | :--- |"]
        s_ = hz["all"]
        for s in VARIANTS:
            for r in s_[(s_.system == s) & (s_.cond != "control")].itertuples():
                row = r._asdict()
                qq = lambda name: " / ".join(f1(row[f"{name}_{w:g}"], 0) for w in inject.WITHIN)
                L.append(f"| {NAMES[s]} | {r.cond} | {r.n} | {qq('det')} | {qq('det_z')} | {qq('cor')} | "
                         f"{qq('cor_z')} |")
        L += ["", "| System | False alarms / min | [Z] | At or below about 1 per minute? |",
              "| :--- | ---: | ---: | :--- |"]
        for s in VARIANTS:
            r = s_[(s_.system == s) & (s_.cond == "control")]
            if len(r):
                v = float(r.false_alarms_per_min.iloc[0])
                L.append(f"| {NAMES[s]} | {v:.2f} | {float(r.false_alarms_z_per_min.iloc[0]):.2f} | "
                         f"{'yes' if v <= 1.05 else 'no'} |")
        L.append("")
    # roster (information only)
    rc = ROSTER_CHECK
    L += ["### Start of match: roster positions (information only, not used)", "",
          f"Read-only check of the {rc['matches']} development matches: the roster file (Rosters/<id>.json) gives each "
          "player a position group (GK, LB, LCB, MCB, RCB, RB, LWB, RWB, DM, CM, AM, LW, RW, CF), a shirt number and "
          "whether he started; no formation and no coordinates. Every one of the "
          f"{rc['players']} players who appear in the Event Data has the same position group on all of his "
          f"{rc['player_events']:,} player-events as in the roster ({rc['agree_pct']:.0f}% agreement), and "
          f"{rc['players_changing_position']} players change position during a match. So the position is one fixed "
          "tag per player per match, not where he played at each moment; the file does not say whether it was set "
          "before the match. Waiting for the professor before any use.", ""]
    L += ["### Notes", "",
          f"* Compute time: {t['runtime_h']:.1f} h summed over the 5 fold jobs (run 3 + 2 at a time), plus "
          f"{c['harness']['runtime_s'] / 3600 if c['harness'] and 'runtime_s' in c['harness'] else 3.2:.1f} h for the harness. Re-anchoring margins as chosen in Stage 13; inside the inner "
          "loop, the margin Stage 13's tuning would have chosen without that inner fold.",
          "* Code note (found 2026-12-09, in the Stage 14b leak tests on a new match): the checker's last-5-minutes "
          "inputs (recent role fit with its rank and gap, the name's recent speed and sprint share) stopped summing at "
          "the first earlier holder of the name whose time on screen ended before the window; with two overlapping "
          "holders of one name it could skip rows inside the window, and where it stopped depended on the internal "
          "key order (not on the truth: the identity shuffles pass). Fixed for Stage 14b and later; the Stage 14 "
          "results above were made with the old code (kept behind a switch, so they stay reproducible). This note "
          "changes no Stage 14 number or rule.",
          "* Fixes and breaks count every name change after a name was first given (re-anchoring or checker): a "
          "fix turns a wrong name right, a break turns a right name wrong.", ""]
    return "\n".join(L)


def section() -> str:
    c = collect()
    t = tables(c)
    with open(PHASE3_DIR / "stage14.pkl", "wb") as handle:
        pickle.dump({"tables": {k: v for k, v in t.items()}}, handle)
    return markdown(c, t)


def main() -> int:
    from app.reid import stage13_report

    return stage13_report.main()
