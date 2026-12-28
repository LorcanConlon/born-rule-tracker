#!/usr/bin/env python3
"""
contribute.py - share runs between people who run the tracker on their own accounts.

    .venv/bin/python contribute.py export --name alice     writes kappa_runs_alice.jsonl from your data/ folders
    .venv/bin/python contribute.py add kappa_runs_alice.jsonl    checks a file someone sent and adds it to contributions/
    .venv/bin/python contribute.py list

An export holds the raw counts of every finished run with its device, qubit layout and calibration snapshot.
It holds no API key, token or account identifier. `add` recomputes kappa from the raw counts, so a file
cannot bring in a result that its counts do not support. Added runs appear in kappa_all.png and on the site,
labelled with the contributor's name, and join the running mean of runs taken with the same circuits and settings.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

import kappa_tracker as kt

DIR = kt.HERE / "contributions"
FOLDERS = {"IBM": "data", "IQM": "data_iqm"}          # the two-qubit test; the photonic test is not shared yet
NEEDED = ("run_id", "completed_at", "backend", "design", "copies", "counts", "calibration")


def check(run: dict) -> str | None:
    """None if the run is usable, else the reason it is not."""
    for key in NEEDED:
        if key not in run:
            return f"missing '{key}'"
    if run.get("provider") not in FOLDERS:
        return f"provider must be one of {sorted(FOLDERS)}"
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,40}", str(run["backend"])):
        return "bad device name"
    if "contributor" in run and not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", str(run["contributor"])):
        return "bad contributor name"
    if run["design"] not in ("binary", "balanced"):
        return f"design '{run['design']}' is not shared"
    try:
        kt.parse_iso(run["completed_at"])
        counts = np.asarray(run["counts"])
        rows = len(kt.circuit_labels(kt.zne_spec(run)))
        if counts.ndim != 3 or counts.shape != (len(run["copies"]), rows, 4) or (counts < 0).any():
            return f"counts have shape {counts.shape}, expected ({len(run['copies'])}, {rows}, 4)"
        if counts.sum(axis=2).min() < 100:
            return "a circuit has fewer than 100 shots"
        res = kt.analyse_run(counts, kt.zne_spec(run))
        if not all(np.isfinite(res[e]["kappa"]) for e in kt.EFFECTS):
            return "kappa is not finite"
        float(run["calibration"]["median_2q_err"]), float(run["calibration"]["median_readout_err"])
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def contributed(provider: str) -> list:
    """Checked runs from contributions/*.jsonl for one provider, oldest first."""
    runs, seen = [], set()
    for path in sorted(DIR.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                run = json.loads(line) if line.strip() else None
            except ValueError:
                run = None      # a damaged line is skipped, the rest of the file still counts
            if (isinstance(run, dict) and run.get("provider") == provider and run.get("contributor")
                    and check(run) is None and run["run_id"] not in seen):
                seen.add(run["run_id"])
                runs.append(run)
    return sorted(runs, key=lambda r: r["completed_at"])


def all_runs(provider: str) -> list:
    """This machine's runs and contributed ones for a provider, oldest first, without duplicates."""
    own = kt.load_runs(kt.HERE / FOLDERS[provider])
    seen = {r["run_id"] for r in own}
    return sorted(own + [r for r in contributed(provider) if r["run_id"] not in seen], key=lambda r: r["completed_at"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["export", "add", "list"])
    ap.add_argument("file", nargs="?")
    ap.add_argument("--name", help="export: the name your runs are shown under (letters, digits, - and _)")
    args = ap.parse_args()

    if args.command == "export":
        if not args.name or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", args.name):
            ap.error("--name is required: letters, digits, - and _ only")
        out, n = kt.HERE / f"kappa_runs_{args.name}.jsonl", 0
        with out.open("w") as fh:
            for provider, folder in FOLDERS.items():
                for run in kt.load_runs(kt.HERE / folder):
                    run = {**run, "provider": provider, "contributor": args.name}
                    if check(run) is None:
                        fh.write(json.dumps(run) + "\n")
                        n += 1
        print(f"wrote {out} ({n} runs). It contains counts, devices and calibration data, and no key or account details.")
        return 0

    if args.command == "add":
        if not args.file:
            ap.error("give the file to add")
        DIR.mkdir(exist_ok=True)
        known = {r["run_id"] for p in FOLDERS for r in all_runs(p)}
        good, bad = {}, 0
        for i, line in enumerate(Path(args.file).read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                run = json.loads(line)
                name = str(run.get("contributor", ""))
                why = check(run) or (None if re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name) else "bad contributor name")
            except Exception as exc:
                why = f"not JSON ({exc})"
            if why:
                print(f"line {i}: skipped, {why}")
                bad += 1
            elif run["run_id"] not in known:
                # keep what the analysis needs; results are always recomputed from the counts
                good.setdefault(name, []).append(run)
                known.add(run["run_id"])
        for name, runs in good.items():
            with (DIR / f"{name}.jsonl").open("a") as fh:
                for run in runs:
                    fh.write(json.dumps(run) + "\n")
            print(f"added {len(runs)} run(s) from {name}")
        if not good:
            print("nothing new to add" + (f" ({bad} line(s) skipped)" if bad else ""))
        return 0

    for provider in FOLDERS:
        by = {}
        for run in contributed(provider):
            by.setdefault(run["contributor"], []).append(run)
        for name, runs in by.items():
            print(f"{provider}: {name}: {len(runs)} run(s), {runs[0]['completed_at'][:10]} to {runs[-1]['completed_at'][:10]}, "
                  f"devices {', '.join(sorted({r['backend'] for r in runs}))}")
    if not any(contributed(p) for p in FOLDERS):
        print("no contributed runs yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
