"""Phase 3, Stage 13: statistics and the report section (reports/phase3.md).

Statistics (fixed before any Phase 3 result, CLAUDE.md):
* primary: paired bootstrap over whole matches (10,000 resamples of the 12 development
  matches); its two-sided p-values feed Holm;
* secondary: paired bootstrap over 5-minute blocks within match (Phase 2 code);
* McNemar: reported only, never used in a decision.
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from app.reid import SEED, splits
from app.reid.chain_metrics import pooled
from app.reid.report import BLOCK_SECONDS, _block_ids, bootstrap_mean, holm, mcnemar

PHASE3_DIR = Path(__file__).resolve().parents[2] / "reports" / "phase3"
REPORT = Path(__file__).resolve().parents[2] / "reports" / "phase3.md"
N_BOOT = 10_000
STAGE10_AI_ONLY = 92.81          # Phase 2 Stage 10 XGBoost AI only, true history (12 matches)
PHASE1_CHAINED = {"AI only (XGBoost), plain": 11.2, "AI only (XGBoost), re-anchoring": 31.0,
                  "Hybrid, re-anchoring (best Phase 1)": 32.9}
TIME_BUCKETS = [(0, 1, "<1 s"), (1, 5, "1-5 s"), (5, 30, "5-30 s"), (30, np.inf, "30 s+")]


KIND_WORDS = {"re_entry": "re-entries", "sub_first": "substitutes' first entries", "first_entry": "first entries"}


def load(name):
    with open(PHASE3_DIR / f"stage13_{name}.pkl", "rb") as handle:
        return pickle.load(handle)


# --------------------------------------------------------------------------- #
# Statistics.
# --------------------------------------------------------------------------- #


def match_bootstrap(both: pd.DataFrame, samples: int = N_BOOT, seed: int = SEED) -> dict:
    """Paired bootstrap over whole matches: resample matches, pooled difference of top-1 (points)."""
    g = both.groupby("match").agg(d=("d", "sum"), n=("d", "size"))
    d, n = g.d.to_numpy(float), g.n.to_numpy(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(d), size=(samples, len(d)))
    diffs = 100.0 * d[pick].sum(axis=1) / n[pick].sum(axis=1)
    low, high = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0))))
    return {"ci": (float(low), float(high)), "p": max(p, 1.0 / samples), "p_at_floor": p < 1.0 / samples}


def paired_compare(new: pd.DataFrame, base: pd.DataFrame) -> dict:
    """``new`` / ``base``: re-entries (match, slot, frame, correct, minute)."""
    a = new.set_index(["match", "slot", "frame"]).correct
    b = base.set_index(["match", "slot", "frame"]).correct
    idx = a.index.intersection(b.index)
    both = pd.DataFrame({"new": a.reindex(idx).to_numpy(), "base": b.reindex(idx).to_numpy()}, index=idx)
    both["d"] = both.new - both.base
    both = both.reset_index()
    minute = base.set_index(["match", "slot", "frame"]).minute.reindex(idx).to_numpy()
    mb = match_bootstrap(both)
    blocks = _block_ids(pd.Series(minute), both.match.to_numpy(), BLOCK_SECONDS)
    lo, hi = bootstrap_mean(both.d.to_numpy(float), both.match.to_numpy(), blocks)
    base_only, new_only, p_mc = mcnemar(both.base.to_numpy(), both.new.to_numpy())
    return {"n": len(both), "only_in_new": len(a) - len(idx), "only_in_base": len(b) - len(idx),
            "base": 100 * both.base.mean(), "new": 100 * both.new.mean(), "diff": 100 * both.d.mean(),
            "match_ci": mb["ci"], "match_p": mb["p"], "p_floor": mb["p_at_floor"],
            "block_ci": (100 * lo, 100 * hi), "fixed": new_only, "broken": base_only, "mcnemar_p": p_mc}


# --------------------------------------------------------------------------- #
# Collect.
# --------------------------------------------------------------------------- #


def collect() -> dict:
    folds = [load(f"fold{k}") for k in range(splits.N_FOLDS)]
    runs = [dict(r, fold=f["fold"]) for f in folds for r in f["runs"]]
    for r in runs:
        r["entries"] = r["entries"].assign(match=r["match"])
    c = {"folds": folds, "runs": runs}
    for name in ("check", "harness", "timing", "oracle_misses"):
        try:
            c[name] = load(name)
        except FileNotFoundError:
            c[name] = None
    return c


def select(runs, model, setting, seed=None):
    return [r for r in runs if r["model"] == model and r["setting"] == setting and (seed is None or r["seed"] == seed)]


def re_entries(rs) -> pd.DataFrame:
    e = pd.concat([r["entries"] for r in rs], ignore_index=True)
    return e[e.kind == "re_entry"]


VARIANTS = [  # (label, model, setting, seeds)
    ("Final AI only model, plain chained", "final", "plain"),
    ("Final AI only model, team re-anchoring", "final", "anchored"),
    ("R1: Phase 1 AI only model, plain chained", "phase1", "plain"),
    ("R2 (report only): final model with TRUE-identity inputs, plain", "true_identity", "plain"),
    ("R2 (report only): final model with TRUE-identity inputs, re-anchoring", "true_identity", "anchored"),
]


def tables(c: dict) -> dict:
    runs = c["runs"]
    t = {}
    main = []
    for label, model, setting in VARIANTS:
        seeds = sorted({r["seed"] for r in select(runs, model, setting)})
        per_seed = {s: pooled([r["metrics"] for r in select(runs, model, setting, s)]) for s in seeds}
        row = {"variant": label, "seeds": seeds, **per_seed[42]}
        if len(seeds) > 1:
            row["top1_seeds"] = [per_seed[s]["top1"] for s in seeds]
            row["idf1_seeds"] = [per_seed[s]["idf1"] for s in seeds]
        free = [r["free_labels"] for r in select(runs, model, setting, 42)]
        row["free_labels_per_match"] = float(np.mean(free))
        main.append(row)
    t["main"] = main
    # per match (seed 42)
    per_match = []
    for m in splits.DEV_MATCHES:
        row = {"match": m, "teams": " vs ".join(splits.TEAMS[m]), "fold": splits.fold_of(m)}
        for label, model, setting in VARIANTS:
            rs = [r for r in select(runs, model, setting, 42) if r["match"] == m]
            if rs:
                k = rs[0]["metrics"]["by_kind"]["re_entry"]
                row[(model, setting)] = 100.0 * k["correct"] / k["n"]
                row[(model, setting, "idf1")] = 100 * 2 * rs[0]["metrics"]["idtp"] / (
                    rs[0]["metrics"]["rows"] + rs[0]["metrics"]["labelled"])
                row[(model, setting, "first_swap")] = rs[0]["metrics"]["first_swap_min"]
                row[(model, setting, "free")] = rs[0]["free_labels"]
        per_match.append(row)
    t["per_match"] = per_match
    # comparisons (family 13, Holm over 2, match-bootstrap p)
    fam = []
    plain = re_entries(select(runs, "final", "plain", 42))
    anch = re_entries(select(runs, "final", "anchored", 42))
    p1 = re_entries(select(runs, "phase1", "plain", 42))
    fam.append({"name": "Team re-anchoring vs plain (final model)", **paired_compare(anch, plain),
                "seeds": {s: pooled([r["metrics"] for r in select(runs, "final", "anchored", s)])["top1"]
                          - pooled([r["metrics"] for r in select(runs, "final", "plain", s)])["top1"]
                          for s in (42, 43, 44)}})
    fam.append({"name": "Final model vs Phase 1 model (both plain)", **paired_compare(plain, p1),
                "seeds": {s: pooled([r["metrics"] for r in select(runs, "final", "plain", s)])["top1"]
                          - pooled([r["metrics"] for r in select(runs, "phase1", "plain", 42)])["top1"]
                          for s in (42, 43, 44)}})
    adj = holm([f["match_p"] for f in fam])
    for f, a in zip(fam, adj):
        f["holm"] = a
        f["clear"] = f["match_ci"][0] > 0 and a < 0.05 or f["match_ci"][1] < 0 and a < 0.05
    t["family"] = fam
    # rule check for re-anchoring (Phase 3 decision rule, for information)
    pm = {s: pooled([r["metrics"] for r in select(runs, "final", "plain", s)]) for s in (42, 43, 44)}
    am = {s: pooled([r["metrics"] for r in select(runs, "final", "anchored", s)]) for s in (42, 43, 44)}
    t["anchor_rule"] = {"ci_above_0": fam[0]["match_ci"][0] > 0,
                        "idf1_not_worse": all(am[s]["idf1"] >= pm[s]["idf1"] for s in pm),
                        "same_sign_3_seeds": len({np.sign(am[s]["top1"] - pm[s]["top1"]) for s in pm}) == 1}
    # R2 inflation (report only): true-identity minus own labels, same model (seed 42)
    infl = []
    for setting in ("plain", "anchored"):
        own = re_entries(select(runs, "final", setting, 42))
        tru = re_entries(select(runs, "true_identity", setting, 42))
        infl.append({"setting": setting, **paired_compare(tru, own)})
    t["inflation"] = infl
    # by time out of view and group size (plain / anchored, seed 42)
    def buckets(e):
        out = {}
        for lo, hi, name in TIME_BUCKETS:
            s = e[(e.time_out_s >= lo) & (e.time_out_s < hi)]
            out[name] = (len(s), 100 * s.correct.mean() if len(s) else np.nan)
        for name, mask in (("alone", e.group_size == 1), ("2 together", e.group_size == 2),
                           ("3+ together", e.group_size >= 3)):
            s = e[mask]
            out[name] = (len(s), 100 * s.correct.mean() if len(s) else np.nan)
        return out
    t["buckets"] = {lab: buckets(re_entries(select(runs, m, s, 42))) for lab, m, s in VARIANTS[:3]}
    # by minute of the match (plain / anchored)
    def by_minute(e):
        bins = [0, 15, 30, 45, 60, 75, 90, np.inf]
        names = ["0-15", "15-30", "30-45", "45-60", "60-75", "75-90", "90+"]
        cut = pd.cut(e.minute, bins, labels=names, right=False)
        return {k: 100 * v for k, v in e.groupby(cut, observed=False).correct.mean().items()}
    t["minutes"] = {lab: by_minute(re_entries(select(runs, m, s, 42))) for lab, m, s in VARIANTS[:3]}
    # true-history check
    th = []
    for f in c["folds"]:
        for seed, v in f["true_history"].items():
            th.append({"fold": f["fold"], "seed": seed, "hits": v["hits"], "n": v["n"]})
    th = pd.DataFrame(th)
    t["true_history"] = {s: 100 * g.hits.sum() / g.n.sum() for s, g in th.groupby("seed")}
    # tuning
    t["tuning"] = [{"fold": f["fold"], "chosen": f["tuning"]["chosen"],
                    **{f"{m:g}": 100 * f["tuning"]["hits"][m] / f["tuning"]["total"][m] for m in f["tuning"]["grid"]}}
                   for f in c["folds"]]
    t["runtime_h"] = sum(f["runtime_s"] for f in c["folds"]) / 3600
    # empty candidate lists (entry left "unknown"), per variant: per match, per fold, by cause and by kind
    emp = {}
    for label, model, setting in VARIANTS:
        rs = select(runs, model, setting, 42)
        recs = [dict(e, match=r["match"], fold=r["fold"]) for r in rs for e in r.get("empty", [])]
        df = pd.DataFrame(recs, columns=["match", "fold", "cause", "kind", "entry_index"])
        emp[label] = {"per_match": {m: int((df.match == m).sum()) for m in splits.DEV_MATCHES},
                      "per_fold": {k: int((df.fold == k).sum()) for k in range(splits.N_FOLDS)},
                      "causes": df.cause.value_counts().to_dict(), "kinds": df.kind.value_counts().to_dict(),
                      "total": len(df)}
    t["empty"] = emp
    if c.get("check"):
        rows_ = [dict(e, match=m) for m, eq in c["check"]["equivalence"].items()
                 for e in eq.get("oracle_empty_lists", [])]
        t["oracle_empty"] = pd.DataFrame(rows_, columns=["match", "cause", "kind", "entry_index"])
    # re-anchoring: false alarms in no-error harness windows next to relabels in the full replays
    t["relabels"] = {}
    for setting in ("plain", "anchored"):
        ms = [r["metrics"] for r in select(runs, "final", setting, 42)]
        minutes = sum(m["play_minutes"] for m in ms)
        t["relabels"][setting] = {"wrong": sum(m["wrong_relabels"] for m in ms),
                                  "fixing": sum(m["fixing_relabels"] for m in ms),
                                  "other": sum(m["other_relabels"] for m in ms), "minutes": minutes}
    return t


# --------------------------------------------------------------------------- #
# Writing.
# --------------------------------------------------------------------------- #


def f1(x, nd=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.{nd}f}"


def pfmt(p, floor=False):
    if floor or p < 1e-4:
        return "< 0.0001"
    return f"{p:.4f}"


def harness_section(c: dict) -> list[str]:
    from app.reid import inject

    h = c.get("harness")
    if h is None:
        return ["*(The harness run is missing.)*", ""]
    s = inject.summarise(h["trials"])
    L = []
    w0, w1 = h["window_s"]
    L += [f"**Setting.** Match 3812, Senegal vs Netherlands, first half, from 70% of the half's play time to its "
          f"end ({(w1 - w0) / 60:.1f} minutes of play); {h['n_starts']} trial starts (one every 5 s), 5 seeds "
          f"each. System: the fold-0 final AI only model (seed 42) with the fold-0 re-anchoring margin "
          f"({h['margin']:g} m^2), or plain chained. **Zeyad's D3 learned how each player plays from the first "
          f"60% of the same half of match 3812 (and was tuned on 60-70%); our models never saw match 3812** "
          f"(fold 0 is its test fold). Trials start from correct names (the test's starting condition); "
          f"after the injection everything is the system's own labels.", ""]
    L += ["**% of wrong names detected within 10 seconds** (as Zeyad's table; plain = first change, "
          "[Z] = the change stays at least 3 s):", "",
          "| System | A: nearby swap | A: random swap | B: nearby wrong name | B: random wrong name | "
          "False alarms / min |", "| :--- | ---: | ---: | ---: | ---: | ---: |"]
    for system, label in (("plain", "Plain chained (only re-entries can repair)"),
                          ("anchored", "Stage 7 team re-anchoring")):
        g = s[s.system == system].set_index("cond")
        for z, tag in (("", ""), ("_z", " [Z]")):
            cells = [f1(g.loc[c, f"det{z}_10"]) if c in g.index else "-" for c in inject.CONDS]
            fa = g.loc["control", f"false_alarms{z}_per_min"]
            L.append(f"| {label}{tag} | " + " | ".join(cells) + f" | {f1(fa, 2)} |")
    d = inject.ZEYAD_D3
    L.append(f"| Zeyad's D3 (his PDF; different training, see above) | {d['A_near']} | {d['A_rand']} | "
             f"{d['B_near']} | {d['B_rand']} | {d['false_alarms_per_min']} |")
    L += ["", "**Detection and correction within 2 / 5 / 10 / 30 s (%)**, plain and [Z]; trials per kind; "
          "% where an affected player left the camera before being caught:", "",
          "| System | Kind | Trials | Detected 2/5/10/30 | Detected [Z] | Corrected 2/5/10/30 | Corrected [Z] | "
          "Left before caught | Detected in 10 s if on screen 10 s+ (n) |",
          "| :--- | :--- | ---: | :--- | :--- | :--- | :--- | ---: | :--- |"]
    for system in ("plain", "anchored"):
        g = s[(s.system == system) & (s.cond != "control")]
        for r in g.itertuples():
            row = r._asdict()
            q = lambda name: " / ".join(f1(row[f"{name}_{w:g}"], 0) for w in inject.WITHIN)
            L.append(f"| {system} | {r.cond} | {r.n} | {q('det')} | {q('det_z')} | {q('cor')} | {q('cor_z')} | "
                     f"{f1(r.left_before_caught)} | {f1(r.det_10_if_on_screen_10s)} ({int(r.n_on_screen_10s)}) |")
    tr = h["trials"]
    inj = tr[(tr.system == "anchored") & tr.cond.notna()].copy()
    if len(inj):
        inj["band"] = pd.cut(inj.distance, [0, 5, 10, 20, np.inf], labels=["0-5 m", "5-10 m", "10-20 m", "> 20 m"],
                             right=False)
        L += ["", "**Re-anchoring, detected within 10 s (%) by distance between the two players and with a "
              "goalkeeper involved** (all kinds pooled per type):", "",
              "| Type | 0-5 m | 5-10 m | 10-20 m | > 20 m | Goalkeeper involved |",
              "| :--- | ---: | ---: | ---: | ---: | ---: |"]
        for kind in ("A", "B"):
            k = inj[inj.kind == kind]
            det = lambda x: f"{100 * np.mean(np.nan_to_num(x.detected_s.to_numpy(float), nan=np.inf) <= 10):.1f} " \
                            f"(n={len(x)})" if len(x) else "-"
            cells = [det(k[k.band == b]) for b in ["0-5 m", "5-10 m", "10-20 m", "> 20 m"]]
            L.append(f"| {kind} | " + " | ".join(cells) + f" | {det(k[k.goalkeeper])} |")
    L.append("")
    return L


def markdown(c: dict, t: dict) -> str:
    L = ["", "## Phase 3, Stage 13: the final AI only model in chained mode (own labels only)", ""]
    main = {r["variant"]: r for r in t["main"]}
    v = [r[0] for r in VARIANTS]
    plain, anch, r1, r2p, r2a = (main[x] for x in v)
    fam = t["family"]
    L += ["**In short.**", ""]
    L += [f"* Run on its own answers for a whole match, with **no true identity anywhere in its inputs**, the final "
          f"AI only model names **{f1(plain['top1'])}%** of re-entries correctly (plain chained), against "
          f"{f1(t['true_history'][42], 2)}% when each decision is judged with the true history. With Stage 7 team "
          f"re-anchoring: **{f1(anch['top1'])}%** (IDF1 {f1(anch['idf1'])}% vs {f1(plain['idf1'])}%).",
          f"* The Phase 1 AI only model under the same own-label rules: {f1(r1['top1'])}% (plain). "
          f"Final vs Phase 1, plain: {fam[1]['diff']:+.2f} points (whole-match 95% CI {fam[1]['match_ci'][0]:+.2f} to "
          f"{fam[1]['match_ci'][1]:+.2f}; {'clear' if fam[1]['clear'] else 'not clear'}).",
          f"* Re-anchoring vs plain: {fam[0]['diff']:+.2f} points (whole-match 95% CI {fam[0]['match_ci'][0]:+.2f} to "
          f"{fam[0]['match_ci'][1]:+.2f}; {'clear' if fam[0]['clear'] else 'not clear'}).",
          f"* Report-only check: computing the inputs from TRUE identities (as Phase 1's chained code and the stored "
          f"Phase 2 inputs would) gives {f1(r2p['top1'])}% plain and {f1(r2a['top1'])}% with re-anchoring, i.e. "
          f"{t['inflation'][0]['diff']:+.2f} and {t['inflation'][1]['diff']:+.2f} points of inflation. Not used.",
          "* Team re-anchoring fixes slightly more names than it breaks over whole matches, but in the wrong-name "
          "harness it changes correct names often when nothing is wrong (see the last section).",
          ""]
    # setup
    obs = c["check"]["observed"] if c.get("check") else {}
    L += ["### What the system gets", "",
          "* **Only in-view rows**, with team, position and the app's display number. True identities, tracked-person "
          "links across separate times on screen, and substitution information never reach the system; the truth "
          "sits in a separate scoring table joined after each replay.",
          "* **Free labels only for players on screen at the first-half kick-off frame.** A starter's later first "
          "entry, every player at the second-half start, substitutes and re-entries are all predicted. "
          "*Phase 1 also gave a starter's first entry for free* (shown below next to R1 and R2).",
          "* **Candidates** for an entry: the team's 11 numbers minus the labels on that team's players in view one "
          "frame earlier (same half). No departure rule for substitutes.",
          "* **Every input** (Phase 1 inputs, team shape, recent role, re-anchoring) is computed from the labels the "
          "system has given.", ""]
    if obs:
        L += ["| Match | Free labels (own-label run) | Phase 1 free labels | Continuations | Substitutes' first "
              "entries | Starters' later first entries | Second-half restarts |",
              "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for m in splits.DEV_MATCHES:
            o = obs[m]
            k = o["kinds"]
            L.append(f"| {m} {' vs '.join(splits.TEAMS[m])} | {o['free_labels']} | {o['phase1_free_labels']} | "
                     f"{o['continuations']} | {k.get('sub_first', 0)} | {k.get('first_entry', 0)} | "
                     f"{k.get('period_start', 0)} |")
        L.append("")
        bad = [m for m in splits.DEV_MATCHES if not obs[m]["kickoff_app_equals_truth"]]
        L += [f"The app's kick-off numbers equal the true IDs in {12 - len(bad)} of 12 matches.", ""]
    # checks
    if c.get("check"):
        eq = c["check"]["equivalence"]
        L += ["### Checks (before any result was read)", "",
              "**Equivalence.** With an oracle that always answers the truth, every input of every re-entry was "
              "recomputed from the system's labels and compared with the stored true-history inputs. Every "
              "difference must have a known reason; anything else is a failure.", "",
              "| Match | Pairs | Identical | Group with a starter's first entry | After the first entry the oracle "
              "could not name | Recent role after a substitution / half-time window | Unexplained |",
              "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for m in splits.DEV_MATCHES:
            e = eq[m]
            L.append(f"| {m} | {e['pairs_compared']:,} | {e['pairs_identical']:,} | "
                     f"{e['explained_group_with_first_entry']:,} | {e['explained_after_first_oracle_miss']:,} | "
                     f"{e['explained_recent_role_or_half_time_window']:,} | **{e['unexplained_pairs']}** |")
        misses = {}
        for m in splits.DEV_MATCHES:
            for k, n in eq[m]["oracle_misses"].items():
                misses[k] = misses.get(k, 0) + n
        L += ["", f"Entries where even the oracle could not answer (the true number was not a candidate): "
              + (", ".join(f"{n} {KIND_WORDS.get(k, k)}" for k, n in sorted(misses.items(), key=lambda kv: -kv[1]))
                 if misses else "none") + "."]
        om = c.get("oracle_misses")
        if om:
            df = pd.DataFrame([dict(r, match=m) for m, rs in om.items() for r in rs], columns=["match", "kind", "cause"])
            L += ["", "Why (each one checked; the truth is read after the replay):", "",
                  "| Cause | Substitutes' first entries | Re-entries | Other kinds | Total |",
                  "| :--- | ---: | ---: | ---: | ---: |"]
            for cause, g in df.groupby("cause", sort=False):
                L.append(f"| {cause} | {int((g.kind == 'sub_first').sum())} | {int((g.kind == 're_entry').sum())} | "
                         f"{int((~g.kind.isin(['sub_first', 're_entry'])).sum())} | {len(g)} |")
            L += ["", "With the oracle every label it gives is right, so a wrongly labelled player here is one the "
                  "oracle itself could not name earlier: a substitute who came on while the replaced player still "
                  "held his number. All of these cases go back to substitutions, which the system is not told "
                  "about."]
        L.append("")
        L += ["**Leak tests** (first 15 minutes of 3812, fold-0 model): in a chained replay, the true identity of "
              "every row was shuffled; the tracked-person link was replaced by a fresh random ID for every time on "
              "screen; the internal keys were shuffled. Every input, decision and label timeline must be identical:", "",
              "| Shuffle | Plain: identical | Re-anchoring: identical |", "| :--- | :--- | :--- |"]
        for name in ("identities shuffled", "person links shuffled", "display keys shuffled"):
            a, b = c["check"]["leak_plain"][name], c["check"]["leak_anchored"][name]
            ok = lambda x: "yes" if all(x[k] for k in ("decisions_identical", "input_keys_identical",
                                                        "inputs_identical", "label_timelines_identical")) else "NO"
            L.append(f"| {name} | {ok(a)} ({a['n_decisions']} decisions) | {ok(b)} ({b['n_decisions']} decisions) |")
        L += ["", f"The same shuffle changes the inputs of the true-identity version (R2): "
              f"{'yes' if c['check']['r2_detects_leak']['inputs_changed'] else 'NO'} (the test can catch a leak).", ""]
    # main table
    L += ["### Results (12 development matches, 5 folds; seed 42 unless stated)", "",
          "| Variant | Free labels / match | Chained top-1 % | Top-3 % | Truth among candidates % | IDF1 % | "
          "Frame accuracy % | ID switches / match (right->wrong / wrong->right / wrong->wrong) | First swap, "
          "median minute | Error episodes / match, % recovered | Time to recover, mean / median s | Wrong relabels "
          "/ min | Fixing relabels / min |",
          "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- | ---: | ---: |"]
    for r in t["main"]:
        L.append(f"| {r['variant']} | {f1(r['free_labels_per_match'])} | **{f1(r['top1'])}** | {f1(r['top3'])} | "
                 f"{f1(r['truth_in_candidates'])} | {f1(r['idf1'])} | {f1(r['frame_accuracy'])} | "
                 f"{f1(r['switches_per_match'], 0)} ({f1(r['right_to_wrong_per_match'], 0)} / "
                 f"{f1(r['wrong_to_right_per_match'], 0)} / {f1(r['wrong_to_wrong_per_match'], 0)}) | "
                 f"{f1(r['first_swap_median_min'], 2)} | {f1(r['episodes_per_match'], 0)}, "
                 f"{f1(r['recovered_pct'])}% | {f1(r['recover_mean_s'], 0)} / {f1(r['recover_median_s'], 0)} | "
                 f"{f1(r['wrong_relabels_per_min'], 2)} | {f1(r['fixing_relabels_per_min'], 2)} |")
    L += ["", "Seeds (final model): plain top-1 " + " / ".join(f1(x) for x in plain["top1_seeds"])
          + "; re-anchoring " + " / ".join(f1(x) for x in anch["top1_seeds"]) + " (seeds 42 / 43 / 44).",
          f"True history (each decision judged on its own, same fold models): "
          + " / ".join(f"{f1(t['true_history'][s], 2)}%" for s in sorted(t["true_history"]))
          + f" (seeds 42 / 43 / 44; Stage 10: {STAGE10_AI_ONLY}%).",
          f"Phase 1 for reference (3 matches, leave-one-match-out, Phase 1 rules incl. free first entries and "
          f"substitution departures): AI only plain {PHASE1_CHAINED['AI only (XGBoost), plain']}%, with "
          f"re-anchoring {PHASE1_CHAINED['AI only (XGBoost), re-anchoring']}%.", ""]
    L += ["**Other predicted entries (seed 42), top-1 %:**", "",
          "| Variant | Substitutes' first entries | Starters' later first entries | Second-half restarts |",
          "| :--- | :--- | :--- | :--- |"]
    for r in t["main"]:
        L.append(f"| {r['variant']} | {f1(r['sub_first_top1'])} (n={r['sub_first_n']}) | "
                 f"{f1(r['first_entry_top1'])} (n={r['first_entry_n']}) | "
                 f"{f1(r['period_start_top1'])} (n={r['period_start_n']}) |")
    L += ["", "(R2 runs in Phase 1's replay, where a starter's first entry is free, so it has no first "
          "entries to predict; its second-half restarts follow Phase 1's entry rules, hence the different n.)", ""]
    # empty candidate lists
    L += ["**Empty candidate lists.** Rule fixed before any result: when all of a team's 11 numbers are already on "
          "that team's players in view, the entering player gets no label (\"unknown\") for that time on screen; it "
          "counts as wrong in top-1 and its rows as unlabelled in IDF1. Count per match (seed 42):", "",
          "| Variant | " + " | ".join(str(m) for m in splits.DEV_MATCHES) + " | Total |",
          "| :--- |" + " ---: |" * (len(splits.DEV_MATCHES) + 1)]
    for lab, e in t["empty"].items():
        L.append(f"| {lab} | " + " | ".join(str(e["per_match"][m]) for m in splits.DEV_MATCHES)
                 + f" | {e['total']} |")
    L += ["", "| Variant | " + " | ".join(f"Fold {k}" for k in range(splits.N_FOLDS)) + " | Causes | Entry kinds |",
          "| :--- |" + " ---: |" * splits.N_FOLDS + " :--- | :--- |"]
    for lab, e in t["empty"].items():
        causes = "; ".join(f"{k}: {v}" for k, v in e["causes"].items()) or "-"
        kinds = "; ".join(f"{k}: {v}" for k, v in e["kinds"].items()) or "-"
        L.append(f"| {lab} | " + " | ".join(str(e["per_fold"][k]) for k in range(splits.N_FOLDS))
                 + f" | {causes} | {kinds} |")
    oe = t.get("oracle_empty")
    if oe is not None:
        L += ["", f"**Diagnosis with the own-label oracle** (always answers the truth when it is a candidate; all 12 "
              f"matches): {len(oe)} empty lists."]
        if len(oe):
            L += ["", "| Match | Empty lists | Substitute on, replaced player still on screen | Earlier wrong labels "
                  "| Other |", "| :--- | ---: | ---: | ---: | ---: |"]
            from app.reid.chained_final import EMPTY_CAUSES
            for m in splits.DEV_MATCHES:
                g = oe[oe.match == m]
                L.append(f"| {m} | {len(g)} | " + " | ".join(str(int((g.cause == c_).sum())) for c_ in EMPTY_CAUSES)
                         + " |")
    L += ["", "Causes: *earlier wrong labels* = a player of that team in view one frame earlier carried a wrong "
          "label; *substitute on, replaced player still on screen* = all those labels were right and the entering "
          "player's true number was one of them (a substitute coming on while the man he replaces is still "
          "tracked; with no substitution information nothing can tell the system). The cause is read from the "
          "truth after the replay, for the report only.",
          "", "**An empty list is itself a sign that a name on screen is wrong** (or that a substitute has come on): "
          "the system knows at that moment that its labels cannot all be right. Stage 16 (undoable swaps) is to use "
          "it as a trigger.", ""]
    # comparisons
    L += ["**Comparisons (family 13; primary = paired bootstrap over whole matches, Holm over 2 on its p-values; "
          "5-minute blocks secondary; McNemar reported only):**", "",
          "| Comparison | Re-entries | Base % | New % | Difference | Whole-match 95% CI | p (match) | Holm | "
          "5-minute-block 95% CI | Fixed / broken | McNemar p | Seeds 42 / 43 / 44 | Clear? |",
          "| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- | :--- | ---: | :--- | :--- |"]
    for f in fam:
        L.append(f"| {f['name']} | {f['n']:,} | {f1(f['base'])} | {f1(f['new'])} | {f['diff']:+.2f} | "
                 f"{f['match_ci'][0]:+.2f} to {f['match_ci'][1]:+.2f} | {pfmt(f['match_p'], f['p_floor'])} | "
                 f"{pfmt(f['holm'])} | {f['block_ci'][0]:+.2f} to {f['block_ci'][1]:+.2f} | "
                 f"{f['fixed']:,} / {f['broken']:,} | {pfmt(f['mcnemar_p'])} | "
                 + " / ".join(f"{f['seeds'][s]:+.2f}" for s in (42, 43, 44)) + f" | {'yes' if f['clear'] else 'no'} |")
    ar = t["anchor_rule"]
    L += ["", f"Re-anchoring by the Phase 3 decision rule (information only; Stage 13 keeps nothing): CI above 0: "
          f"{'yes' if ar['ci_above_0'] else 'no'}; IDF1 not worse in all seeds: {'yes' if ar['idf1_not_worse'] else 'no'}; "
          f"same sign in 3 seeds: {'yes' if ar['same_sign_3_seeds'] else 'no'}.", ""]
    L += ["**Report-only: how much true-identity inputs would inflate the number** (same final model, seed 42; "
          "R2 = Phase 1's replay with the Phase 2 inputs computed from true identities, free first entries and the "
          "substitution departure rule):", "",
          "| Setting | Re-entries in both | Own labels % | True-identity inputs % | Inflation | Whole-match 95% CI |",
          "| :--- | ---: | ---: | ---: | ---: | :--- |"]
    for f in t["inflation"]:
        L.append(f"| {f['setting']} | {f['n']:,} | {f1(f['base'])} | {f1(f['new'])} | {f['diff']:+.2f} | "
                 f"{f['match_ci'][0]:+.2f} to {f['match_ci'][1]:+.2f} |")
    L.append("")
    # buckets
    L += ["**Chained top-1 by time out of view and by group (seed 42), % (n):**", "",
          "| Variant | " + " | ".join(n for _, _, n in TIME_BUCKETS) + " | Alone | 2 together | 3+ together |",
          "| :--- |" + " ---: |" * (len(TIME_BUCKETS) + 3)]
    for lab, b in t["buckets"].items():
        cells = [f"{f1(b[k][1])} ({b[k][0]:,})" for k in [n for _, _, n in TIME_BUCKETS] + ["alone", "2 together",
                                                                                            "3+ together"]]
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L += ["", "**Chained top-1 by minute of the match (seed 42), %:**", "",
          "| Variant | " + " | ".join(next(iter(t["minutes"].values())).keys()) + " |",
          "| :--- |" + " ---: |" * len(next(iter(t["minutes"].values())))]
    for lab, b in t["minutes"].items():
        L.append(f"| {lab} | " + " | ".join(f1(x) for x in b.values()) + " |")
    L.append("")
    # per match
    L += ["**Per match (seed 42): chained top-1 % / IDF1 % / first swap (minute):**", "",
          "| Match | Fold | Plain | Re-anchoring | R1 Phase 1 model | R2 true-identity, plain | R2 true-identity, "
          "re-anchoring |", "| :--- | ---: | :--- | :--- | :--- | :--- | :--- |"]
    for r in t["per_match"]:
        cell = lambda key: (f"{f1(r[key])} / {f1(r[key + ('idf1',)])} / {f1(r[key + ('first_swap',)], 2)}"
                            if key in r else "-")
        L.append(f"| {r['match']} {r['teams']} | {r['fold']} | {cell(('final', 'plain'))} | "
                 f"{cell(('final', 'anchored'))} | {cell(('phase1', 'plain'))} | {cell(('true_identity', 'plain'))} | "
                 f"{cell(('true_identity', 'anchored'))} |")
    L.append("")
    # tuning
    L += ["**Re-anchoring margin, chosen per outer fold** (nested: the other 4 folds, each replayed with a model "
          "trained on the remaining 3, seed 42; chained top-1 % of those replays per margin):", "",
          "| Fold | " + " | ".join(("off" if k == "inf" else f"{k} m^2") for k in t["tuning"][0] if k not in
                                    ("fold", "chosen")) + " | Chosen |",
          "| ---: |" + " ---: |" * (len(t["tuning"][0]) - 2) + " :--- |"]
    for r in t["tuning"]:
        cells = [f1(r[k], 2) for k in r if k not in ("fold", "chosen")]
        ch = "off" if not math.isfinite(r["chosen"]) else f"{r['chosen']:g}"
        L.append(f"| {r['fold']} | " + " | ".join(cells) + f" | {ch} |")
    L.append("")
    # harness
    L += ["### Wrong-name harness (Zeyad's protocol)", ""] + harness_section(c)
    # re-anchoring: does it break more correct names than it fixes?
    rl = t["relabels"]
    L += ["### Does team re-anchoring break more correct names than it fixes?", ""]
    fa = {}
    if c.get("harness") is not None:
        from app.reid import inject
        s = inject.summarise(c["harness"]["trials"])
        for system in ("plain", "anchored"):
            g = s[(s.system == system) & (s.cond == "control")]
            fa[system] = (float(g.false_alarms_per_min.iloc[0]), float(g.false_alarms_z_per_min.iloc[0])) \
                if len(g) else (np.nan, np.nan)
    L += ["| System | False alarms / min, harness windows with no injected error (plain / [Z]) | Wrong relabels / "
          "min, full replays | Fixing relabels / min, full replays | Wrong / fixing relabels (count) |",
          "| :--- | :--- | ---: | ---: | :--- |"]
    for system, label in (("plain", "Plain chained"), ("anchored", "Team re-anchoring")):
        r = rl[system]
        f_ = fa.get(system, (np.nan, np.nan))
        L.append(f"| {label} | {f1(f_[0], 2)} / {f1(f_[1], 2)} | {f1(r['wrong'] / r['minutes'], 3)} | "
                 f"{f1(r['fixing'] / r['minutes'], 3)} | {r['wrong']:,} / {r['fixing']:,} |")
    a = rl["anchored"]
    verdict = ("**Yes: team re-anchoring breaks more correct names than it fixes** "
               f"({a['wrong']:,} correct names broken vs {a['fixing']:,} wrong names fixed over the 12 matches, seed 42)."
               if a["wrong"] > a["fixing"] else
               "**No: team re-anchoring fixes more wrong names than it breaks** "
               f"({a['fixing']:,} wrong names fixed vs {a['wrong']:,} correct names broken over the 12 matches, seed 42).")
    L += ["", verdict + " (Plain chained has no relabels: a name changes only when its player leaves and comes "
          "back. A harness false alarm is any name change in a window with no injected error.)", ""]
    fa_a = fa.get("anchored", (np.nan, np.nan))[0]
    if np.isfinite(fa_a):
        L += [f"**But when the names are already right, it breaks them:** in the harness windows with no injected "
              f"error, re-anchoring turns {f1(fa_a, 1)} correct names wrong per minute (Zeyad's D3: "
              f"{inject.ZEYAD_D3['false_alarms_per_min']}). Over whole matches, where most names are wrong "
              f"(frame accuracy about 20%), it fixes slightly more than it breaks ({a['fixing'] / max(a['wrong'], 1):.2f} "
              f"fixes per break), which is why chained top-1 and IDF1 still rise. Its high detection rates in the "
              f"harness come with this false-alarm rate, so they are not comparable with D3's as a detector.", ""]
    L += ["### Notes", "",
          "* The setting of the final model is the Stage 11 one (XGBoost rank:ndcg, depth 8, 4 pairs, 800 trees, "
          "temperature 0.5, 55 inputs), retrained per fold on the 4 other folds with true labels; only the test "
          "match is chained.",
          "* An ID switch is counted at every label change of a player, so every relabel by re-anchoring is a switch "
          "(fixing or breaking); the split by direction shows which.",
          f"* Run time: {t['runtime_h']:.1f} h of job time for the 5 folds.", ""]
    return "\n".join(L)


def main() -> int:
    c = collect()
    t = tables(c)
    text = markdown(c, t)
    head = "# Phase 3: chained mode\n\nResults of Phase 3 (the system runs a whole match on its own earlier " \
           "answers). Phase 2 is in reports/phase2.md.\n"
    from app.reid import stage14_report

    if stage14_report.available():
        text += "\n" + stage14_report.section()
    from app.reid import stage14b_report

    if stage14b_report.available():
        text += "\n" + stage14b_report.section()
    from app.reid import stage15_report

    if stage15_report.available():
        text += "\n" + stage15_report.section()
    from app.reid import stage15b_report

    if stage15b_report.available():
        text += "\n" + stage15b_report.section()
    from app.reid import stage16_report

    if stage16_report.available():
        text += "\n" + stage16_report.section()
    from app.reid import stage17_report

    if stage17_report.available():
        text += "\n" + stage17_report.section()
    from app.reid import stage19_report

    if stage19_report.available():
        text += "\n" + stage19_report.section()
    REPORT.write_text(head + text)
    with open(PHASE3_DIR / "stage13.pkl", "wb") as handle:
        pickle.dump({"tables": t}, handle)
    print(f"wrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
