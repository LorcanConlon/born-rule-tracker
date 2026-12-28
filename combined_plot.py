#!/usr/bin/env python3
"""
combined_plot.py - one image with every provider's kappa history: kappa_all.png next to this script.

Top panel: published three-path tests since 2010 (published_kappa.csv) with this tracker's running means.
Next rows: the two-qubit test, one row per provider (IBM, IQM) and one column per outcome. Open markers are runs with
earlier circuits or settings; the running mean leaves them out. Runs on the same day are drawn side by side.
Bottom panel: the Quandela photonic test, if it has data. Run with any of the environments, e.g.
    .venv/bin/python combined_plot.py
"""
from __future__ import annotations

import csv
import datetime as dt
import math
import sys
from pathlib import Path

import numpy as np

import kappa_tracker as kt

HERE = Path(__file__).resolve().parent
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
COLOUR = {"IBM": "#257de0", "IQM": "#f47230", "Quandela": "#00b894"}  # categorical slots 1-3; colour follows the provider
SHAPES = {"laser": ("o", "laser light"), "single_photon": ("^", "single photons"), "spin": ("s", "spins (NMR, NV centre)")}


def running(rows, key):
    sw = swk = 0.0
    out = []
    for r in rows:
        k, s = r[f"kappa{key}"], r[f"sigma{key}"]
        if math.isfinite(k) and math.isfinite(s) and s > 0:
            sw, swk = sw + 1 / s**2, swk + k / s**2
        out.append((swk / sw, 1 / math.sqrt(sw)) if sw else (math.nan, math.nan))
    return out


def qubit_series():
    """[(provider, rows, older)] for the two-qubit test. `rows` are the runs taken with the provider's most recent
    circuits and settings, which the running mean uses; `older` are its runs with other settings."""
    series = []
    import contribute

    for label in contribute.FOLDERS:  # this machine's runs plus any in contributions/
        runs = [r for r in contribute.all_runs(label) if r["design"] in ("binary", "balanced")]
        if not runs:
            continue
        current = kt.series_name(runs[-1])
        series.append((label, kt.history_rows([r for r in runs if kt.series_name(r) == current]),
                       kt.history_rows([r for r in runs if kt.series_name(r) != current])))
    return series


def photonic_rows():
    path = HERE / "data_quandela" / "runs.jsonl"
    if not path.exists():
        return []
    sys.path.insert(0, str(HERE))
    import kappa_quandela as kq

    return kq.history_rows(kt.load_runs(HERE / "data_quandela"))


MARKERS = {"ibm_fez": "o", "ibm_kingston": "^", "ibm_marrakesh": "s"}


def spread_times(rows):
    """Completion times, with runs closer than 0.35 days moved apart so that their markers do not overlap."""
    out = []
    for r in rows:
        x = kt.parse_iso(r["completed_at"])
        out.append(max(x, out[-1] + dt.timedelta(days=0.35)) if out else x)
    return out


def draw(ax, provider, rows, older, key, title):
    """One provider, one outcome. Filled: current series with its running mean. Open: runs with earlier settings."""
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D

    ax.set_facecolor(SURFACE)
    ax.set_axisbelow(True)
    ax.axhline(0, color=INK2, lw=1.1, zorder=1)
    colour = COLOUR[provider]
    everything = sorted(older + rows, key=lambda r: r["completed_at"])
    when = dict(zip([r["run_id"] for r in everything], spread_times(everything)))
    lim = 0.0
    for group, filled in ((older, False), (rows, True)):
        for r in group:
            y, s = r[f"kappa{key}"], r[f"sigma{key}"]
            ax.errorbar(when[r["run_id"]], y, yerr=s, fmt=MARKERS.get(r["backend"], "o"), ms=7 if filled else 6, color=colour,
                        ecolor=colour, elinewidth=1.4, capsize=0, mfc=colour if filled else SURFACE,
                        mec=SURFACE if filled else colour, mew=1.3, zorder=5 if filled else 3)
            lim = max(lim, abs(y - s), abs(y + s))
    run = running(rows, key)
    m, ms = np.array([a for a, _ in run]), np.array([b for _, b in run])
    if len(rows) > 1:
        x = [when[r["run_id"]] for r in rows]
        ax.fill_between(x, m - ms, m + ms, color=colour, alpha=0.16, lw=0, zorder=2)
        ax.plot(x, m, color=colour, lw=2, zorder=4)
    lim = lim * 1.2 or 1e-3
    expo = int(math.floor(math.log10(lim)))
    ax.set_ylim(-lim, lim)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 10.0**expo:g}")
    ax.set_ylabel(f"κ  (units of 10$^{{{expo}}}$)", color=INK2, fontsize=9.5)
    times = list(when.values())
    pad = max(dt.timedelta(days=1), (max(times) - min(times)) * 0.06)
    ax.set_xlim(min(times) - pad, max(times) + pad)
    loc = mdates.AutoDateLocator(minticks=3, maxticks=6)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=24)
    ax.text(0, 1.025, f"running mean {m[-1]:+.4f} ± {ms[-1]:.4f} ({len(rows)} run{'s' if len(rows) != 1 else ''}, statistical error)",
            transform=ax.transAxes, color=INK2, fontsize=9, va="bottom")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(colors=INK2, length=0, labelsize=9.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    names = sorted({r["backend"] for r in everything})
    handles = []
    if len(names) > 1:
        handles += [Line2D([], [], marker=MARKERS.get(n, "o"), ls="", ms=7, color=colour, mec=SURFACE, label=n) for n in names]
    if older:
        handles.append(Line2D([], [], marker="o", ls="", ms=6, mfc=SURFACE, mec=colour, mew=1.3, label="earlier circuits or settings"))
    if handles:
        leg = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=len(handles), frameon=False,
                        fontsize=9, handletextpad=0.2, columnspacing=1.4)
        for h in leg.get_texts():
            h.set_color(INK2)


def published_rows():
    """Rows of published_kappa.csv marked for plotting (delta-normalised null tests with a quoted value)."""
    path = HERE / "published_kappa.csv"
    if not path.exists():
        return []
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["plot"] == "1":
                out.append({**r, "year": float(r["year"]), "kappa": float(r["kappa"]), "sigma": float(r["sigma"]),
                            "dx": float(r["dx"]), "dy": float(r["dy"])})
    return out


def tracker_points(qubit, photon):
    """[(label, decimal year, running mean, running sigma, colour)] for the outcome each provider should quote."""
    pts = []
    for (label, rows), key in [(s[:2], "++") for s in qubit] + ([(("Quandela", photon), "d0")] if photon else []):
        mean, sigma = running(rows, key)[-1]
        when = kt.parse_iso(rows[-1]["completed_at"])
        year = when.year + (when.timetuple().tm_yday - 1) / 365.25
        name = label.split(" ")[0]
        pts.append((f"{name} ({len(rows)} run{'s' if len(rows) != 1 else ''})", year, mean, sigma, COLOUR[name]))
    return pts


def draw_history(ax, published, tracker):
    """Log-scale record of |kappa| and its quoted uncertainty against publication date."""
    from matplotlib.lines import Line2D

    ax.set_facecolor(SURFACE)
    ax.set_axisbelow(True)
    ax.set_yscale("log")

    def mark(x, kappa, sigma, marker, colour, size):
        if abs(kappa) > sigma:                      # an offset: show where the value sits as well as its error
            ax.plot([x, x], [sigma, abs(kappa)], color=colour, lw=1.3, zorder=2, solid_capstyle="round")
            ax.plot(x, abs(kappa), marker, ms=size - 1, mfc=SURFACE, mec=colour, mew=1.6, zorder=3)
        ax.plot(x, sigma, marker, ms=size, color=colour, mec=SURFACE, mew=1.5, zorder=4)

    for r in published:
        mark(r["year"], r["kappa"], r["sigma"], SHAPES[r["group"]][0], INK2, 8.5)
        if r["label"]:                              # dy > 4: above the highest mark; otherwise beside or below the filled one
            y = max(r["sigma"], abs(r["kappa"])) if r["dy"] > 4 else r["sigma"]
            ha = "center" if r["dx"] == 0 else ("left" if r["dx"] > 0 else "right")
            ax.annotate(r["label"], (r["year"], y), xytext=(r["dx"], r["dy"]), textcoords="offset points",
                        ha=ha, va="center", fontsize=8.5, color=INK2)
    step = 0.22                                     # spread same-date tracker points sideways
    xs = [year + step * (i - (len(tracker) - 1) / 2) for i, (_, year, _, _, _) in enumerate(tracker)]
    for x, (label, year, mean, sigma, colour) in zip(xs, tracker):
        mark(x, mean, sigma, "D", colour, 9)
        ax.annotate(label, (max(xs), sigma), xytext=(10, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(2007.8, 2030.6)
    ax.set_xticks(range(2008, 2027, 2))
    ax.set_ylim(1e-5, 7.0)
    ax.set_yticks([10.0**e for e in range(-5, 1)])
    ax.set_ylabel("|κ| and its 1σ uncertainty", color=INK2, fontsize=9.5)
    ax.set_title("Three-path tests of Born's rule: published results and this tracker", loc="left", color=INK, fontsize=12, pad=24)
    ax.text(0, 1.025, "Filled: quoted ±1σ. Ring: |κ| where it is larger than that (an offset, not a bound). "
            "† ± is the spread of single runs", transform=ax.transAxes, color=INK2, fontsize=9, va="bottom")
    ax.grid(axis="y", which="major", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(which="both", colors=INK2, length=0, labelsize=9.5)
    ax.minorticks_off()
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    handles = [Line2D([], [], marker=m, ls="", ms=7.5, color=INK2, mec=SURFACE, label=name) for m, name in SHAPES.values()]
    handles.append(Line2D([], [], marker="D", ls="", ms=7.5, color=INK, mec=SURFACE, label="this tracker (running mean)"))
    leg = ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9, ncol=2, columnspacing=1.6, handletextpad=0.3)
    for t in leg.get_texts():
        t.set_color(INK2)


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    qubit, photon = qubit_series(), photonic_rows()
    if not qubit and not photon:
        print("no completed runs yet")
        return 0
    published = published_rows()
    heights = ([5.6] if published else []) + [4.1] * len(qubit) + ([3.9] if photon else [])
    fig = plt.figure(figsize=(11, sum(heights)), facecolor=SURFACE)
    grid = fig.add_gridspec(len(heights), 2, height_ratios=heights)
    row = 0
    if published:
        draw_history(fig.add_subplot(grid[row, :]), published, tracker_points(qubit, photon))
        row += 1
    for provider, rows, older in qubit:
        for col, e in enumerate(("++", "+-")):
            name = provider if provider == "IBM" else f"{provider} ({rows[-1]['backend']})"
            draw(fig.add_subplot(grid[row, col]), provider, rows, older, e, f"{name}, two-qubit test, outcome |{e}⟩")
        row += 1
    if photon:
        name = ", ".join(sorted({r["backend"] for r in photon}))
        draw(fig.add_subplot(grid[row, :]), "Quandela", photon, [], "d0", f"Quandela ({name}), photonic three-path test, detector d0")
    fig.tight_layout(h_pad=2.0, w_pad=2.0)
    out = HERE / "kappa_all.png"
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
