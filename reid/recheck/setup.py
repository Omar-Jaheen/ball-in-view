"""Build the context for one part (validation or test): every learned piece from that part's training frames only."""

from __future__ import annotations

import time
from pathlib import Path

from ..data import build_view, load_export, split_frame
from ..v2.tune import validation_frames
from ..v41.evaluate import build_part, saved_params
from ..v43.evaluate import v42_settings
from ..v43.structure import learn_structure
from ..v44.model import train_slots
from ..v45.evaluate import v44_settings
from ..v45.model import train_gk_areas
from ..v5.model import make_clue_fn5
from .engine import Ctx
from .learn import learn

EXPORT = Path("D:/ball-in-view/exports/3812") if not (Path("exports") / "3812").exists() else Path("exports") / "3812"


def load():
    m = load_export(EXPORT)
    view, key = build_view(m)
    return m, view, key


def make_ctx(m, view, key, part: str, log=print):
    """part: 'validation' (train 0-60 %, run 60-70 %) or 'test' (train 0-70 %, run 70-100 %)."""
    t0 = time.time()
    teams = [s.team for s in m.slots]
    gk = {s.slot for s in m.slots if s.position == "GK"}  # only for V3's team picture, as in V3
    split = split_frame(m.n_frames)
    build_end, valid_end = validation_frames(m.n_frames)
    v2, p3, _ = saved_params()
    c42, _ = v42_settings()
    cfg44, sp44, _, _ = v44_settings()
    if part == "validation":
        train_end, start, end = build_end, build_end, valid_end
    else:
        train_end, start, end = split, split, m.n_frames
    P, _ = build_part(part, view, key, teams, gk, m.n_slots, train_end, start, end, v2, p3)
    st = learn_structure(view, key, teams, gk, train_end)
    cm = P.cms[(c42.grid, c42.radius)]
    gka = train_gk_areas(view, key, teams, gk, train_end, st)
    sm = train_slots(view, key, teams, gk, train_end, st)
    L = learn(view, key, teams, gk, train_end, P.models, p3, cm, cfg44, st, sm, gka)
    ctx = Ctx(view, key, teams, gk, P.models, p3, sp44, make_clue_fn5(st, cm, cfg44, None), L, bool(view.team_known), tuple(sorted(set(teams))))
    ctx.part, ctx.start, ctx.end, ctx.train_end, ctx.st, ctx.cm, ctx.cfg44 = part, start, end, train_end, st, cm, cfg44
    log(f"{part} context built ({time.time() - t0:.0f} s)")
    return ctx
