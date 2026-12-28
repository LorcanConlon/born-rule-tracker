#!/usr/bin/env python3
"""
pair_histogram.py - kappa of every qubit pair in one or more runs, as histograms per outcome: kappa_pairs.png.

    .venv/bin/python pair_histogram.py [run_id ...] [--data-dir data]     (default: the latest run in data/)

The curve is what shot noise alone would give around the mean of the pairs. Pairs spread wider than the curve
differ from each other for real (device errors that vary from pair to pair).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import kappa_tracker as kt
from combined_plot import COLOUR, GRID, HERE, INK, INK2, SURFACE


def pair_values(run):
    """{outcome: (kappa per pair, shot-noise sigma per pair)}"""
    zne = kt.zne_spec(run)
    per = [kt.analyse_run(np.asarray(c)[None], zne) for c in run["counts"]]
    return {e: (np.array([p[e]["kappa"] for p in per]), np.array([p[e]["sigma"] for p in per])) for e in kt.EFFECTS}


def older_arm(run):
    """kappa per pair of the older circuits measured in the same job (kappa_compare.py), or None."""
    for r in kt.load_runs(HERE / "data_compare"):
        if r["run_id"] == run["run_id"]:
            return pair_values({"counts": np.asarray(r["counts"])[:, :7]})
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id", nargs="*")
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()
    runs = kt.load_runs(HERE / args.data_dir)
    chosen = [r for r in runs if r["run_id"] in args.run_id] if args.run_id else runs[-1:]
    if not chosen:
        sys.exit("no such run")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = [(r, pair_values(r), older_arm(r)) for r in chosen]
    width = 0.005
    top = max(np.abs(v[e][0]).max() for _, new, old in data for v in (new, old) if v for e in kt.EFFECTS)
    edges = np.arange(-np.ceil(top / width), np.ceil(top / width) + 1) * width
    grid = np.linspace(edges[0], edges[-1], 800)
    nr = len(data)
    fig, axes = plt.subplots(nr, 4, figsize=(14, 3.1 * nr + 1.3), sharex=True, sharey=True, squeeze=False, facecolor=SURFACE)
    for row, (run, new, old) in zip(axes, data):
        n = len(run["copies"])
        colour = COLOUR["IQM" if run["backend"].startswith("iqm") else "IBM"]
        for ax, e in zip(row, kt.EFFECTS):
            k, s = new[e]
            mean, sd, shot = k.mean(), k.std(ddof=1), np.sqrt((s**2).mean())
            print(f"{run['backend']:14} {e}: mean {mean:+.4f} +/- {sd / np.sqrt(n):.4f}  spread {sd:.4f}  shot noise {shot:.4f}"
                  + (f"   older circuits: mean {old[e][0].mean():+.4f}  spread {old[e][0].std(ddof=1):.4f}"
                     f"  shot noise {np.sqrt((old[e][1]**2).mean()):.4f}" if old else ""))
            ax.set_facecolor(SURFACE)
            ax.set_axisbelow(True)
            ax.hist(k, bins=edges, color=colour, edgecolor=SURFACE, linewidth=1.2, label="qubit pairs", zorder=2)
            if old:
                ax.hist(old[e][0], bins=edges, histtype="step", color=INK2, linewidth=1.3, label="same pairs, older circuits", zorder=3)
            curve = sum(np.exp(-((grid - mean) ** 2) / (2 * x**2)) / (x * np.sqrt(2 * np.pi)) for x in s) * width
            ax.plot(grid, curve, color=INK, lw=1.7, zorder=4, label="shot noise alone")
            ax.axvline(0, color=INK2, lw=1.1, ls=(0, (4, 3)), zorder=3, label="Born's rule (κ = 0)")
            ax.set_title(f"{run['backend']}, |{e}⟩", loc="left", color=INK, fontsize=11, pad=18)
            ax.text(0, 1.02, f"mean {mean:+.4f} ± {sd / np.sqrt(n):.4f}", transform=ax.transAxes, color=INK2, fontsize=9, va="bottom")
            ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
            ax.tick_params(colors=INK2, length=0, labelsize=9, labelbottom=True)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
        row[0].set_ylabel(f"pairs (of {n})", color=INK2, fontsize=9.5)
    for ax in axes[-1]:
        ax.set_xlabel("κ of one qubit pair", color=INK2, fontsize=9.5)
    h = fig.get_size_inches()[1]
    fig.text(0.008, 1 - 0.12 / h, "κ of each qubit pair, " + ", ".join(sorted({r["completed_at"][:10] for r in chosen})),
             color=INK, fontsize=13, va="top")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.002, 1 - 0.4 / h), ncol=4, frameon=False, fontsize=9.5)
    for x in leg.get_texts():
        x.set_color(INK2)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / h))
    out = HERE / "kappa_pairs.png"
    fig.savefig(out, dpi=140, facecolor=SURFACE)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
