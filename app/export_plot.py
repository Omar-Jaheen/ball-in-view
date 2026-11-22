"""Draw one frame of a camera export as a PNG (reads only the exported files).

Usage::

    python -m app.export_plot --match 3812 --frame-index 30000
    python -m app.export_plot --match 3812 --time-ms 1500000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.export_camera import ARRAYS_NPZ, DEFAULT_EXPORT_ROOT, META_JSON


def plot_frame(
    match_id: str,
    *,
    frame_index: int | None = None,
    time_ms: float | None = None,
    export_root: str | Path | None = None,
    out_path: str | Path | None = None,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Circle, Polygon, Rectangle

    export_dir = Path(export_root or DEFAULT_EXPORT_ROOT) / str(match_id)
    meta = json.loads((export_dir / META_JSON).read_text(encoding="utf-8"))
    with np.load(export_dir / ARRAYS_NPZ) as data:
        frames = data["frame_index"]
        if frame_index is not None:
            column = int(np.searchsorted(frames, frame_index))
            if column >= len(frames) or frames[column] != frame_index:
                raise SystemExit(f"Frame index {frame_index} is not in this export ({frames[0]}..{frames[-1]}).")
        elif time_ms is not None:
            column = int(np.argmin(np.abs(data["time_ms"] - time_ms)))
        else:
            column = len(frames) // 2
        positions = data["positions"][:, column]
        in_cam = data["in_synthetic_cam"][:, column]
        triangle = data["camera_triangle"][column]
        ball = data["ball"][column]
        held = bool(data["camera_held"][column])
        source_index = int(frames[column])
        frame_time = float(data["time_ms"][column])
        clock = float(data["game_clock_s"][column])
        period = int(data["period"][column])

    length, width = meta["pitch"]["length_m"], meta["pitch"]["width_m"]
    fig, ax = plt.subplots(figsize=(11, 7.6), dpi=110)
    fig.patch.set_facecolor("#0d1b14")
    ax.set_facecolor("#1d5a35")
    line = dict(color="#e8f5e9", lw=1.2, alpha=0.75)
    ax.add_patch(Rectangle((-length / 2, -width / 2), length, width, fill=False, **line))
    ax.plot([0, 0], [-width / 2, width / 2], **line)
    ax.add_patch(Circle((0, 0), 9.15, fill=False, **line))
    for sign in (-1, 1):
        ax.add_patch(Rectangle((sign * length / 2 - (16.5 if sign > 0 else 0), -20.16), 16.5, 40.32, fill=False, **line))
        ax.add_patch(Rectangle((sign * length / 2 - (5.5 if sign > 0 else 0), -9.16), 5.5, 18.32, fill=False, **line))

    if not np.isnan(triangle).any():
        ax.add_patch(Polygon(triangle, closed=True, facecolor="#fff59d", alpha=0.13 if not held else 0.07,
                             edgecolor="#fff59d", lw=1.4, ls="--" if held else "-"))

    colors = {"home": "#f08c56", "away": "#55c8e8"}
    for slot, info in enumerate(meta["slots"]):
        x, y = positions[slot]
        if np.isnan(x) or np.isnan(y):
            continue
        state = int(in_cam[slot])
        inside = state == 1
        color = colors[info["team"]]
        ax.add_patch(Circle((x, y), 1.25, facecolor=color, edgecolor="white" if inside else "none",
                            lw=1.6, alpha=1.0 if inside else 0.28, zorder=3))
        if inside:
            ax.add_patch(Circle((x, y), 2.3, facecolor=color, alpha=0.25, zorder=2))
        ax.text(x, y, str(info["jersey"]), ha="center", va="center", fontsize=7, color="black",
                alpha=1.0 if inside else 0.45, zorder=4, fontweight="bold")
        ax.text(x, y + 2.1, f"s{slot}", ha="center", va="bottom", fontsize=6, color="white",
                alpha=0.9 if inside else 0.35, zorder=4)
    if not np.isnan(ball).any():
        ax.add_patch(Circle((ball[0], ball[1]), 0.7, facecolor="white", edgecolor="black", zorder=5))

    ax.set_xlim(-length / 2 - 4, length / 2 + 4)
    ax.set_ylim(-width / 2 - 4, width / 2 + 4)
    ax.set_aspect("equal")
    ax.tick_params(colors="#9fb5a8", labelsize=7)
    minutes, seconds = divmod(clock, 60) if clock == clock else (0, 0)
    home, away = meta["match"]["home"], meta["match"]["away"]
    ax.set_title(
        f"{home} (orange) vs {away} (blue) · match {match_id} · frame_index {source_index} · "
        f"period {period} {int(minutes):02d}:{seconds:04.1f} · time_ms {frame_time:.3f}"
        + (" · camera HELD (ball gap)" if held else ""),
        color="#e8f5e9", fontsize=9,
    )
    fig.tight_layout()
    target = Path(out_path) if out_path else export_dir / f"frame_{source_index}.png"
    fig.savefig(target, facecolor=fig.get_facecolor())
    plt.close(fig)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot one exported frame as a PNG.")
    parser.add_argument("--match", required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--frame-index", type=int)
    group.add_argument("--time-ms", type=float)
    parser.add_argument("--export-dir")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    print(plot_frame(args.match, frame_index=args.frame_index, time_ms=args.time_ms, export_root=args.export_dir, out_path=args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
