#!/usr/bin/env python3
"""
kappa_quandela.py - a photonic three-path Sorkin test on Quandela's single-photon processors.

Run it with the Quandela environment:  .venv-quandela/bin/python kappa_quandela.py <command>

The test (7 optical modes, one photon in mode 0)
------------------------------------------------
    beam splitter 0-6         half of the light goes to a reference detector R (mode 6), in every circuit
    tritter on modes 0-2      the rest is put in an equal superposition of three paths A, B, C
    "slits"                   a closed path k is swapped into its own dump mode 3+k
    inverse tritter on 0-2    the paths are recombined; detectors d0, d1, d2 look at modes 0-2

All 8 open/closed combinations are run (including all closed). With n_S(m) the single-photon clicks in
mode m,

    P_S(d) = n_S(d) / n_S(R)
    eps    = P_ABC - P_AB - P_AC - P_BC + P_A + P_B + P_C - P_0
    delta  = |I_AB| + |I_AC| + |I_BC|,   I_XY = P_XY - P_X - P_Y + P_0
    kappa  = eps / delta

Unlike the qubit version, no theory-supplied weights are needed: closing a path really removes light.
Each detector d0, d1, d2 gives its own kappa (d0 is the bright port, with the largest delta).

Normalisation
-------------
Each P_S(d) is a ratio of clicks in two fixed detectors, d and R. Their efficiencies multiply every
P_S(d) by the same constant, which cancels in eps/delta, so unequal detectors do not bias kappa and one
job per configuration (8 per run) is enough. `shifts` > 1 additionally repeats every circuit with modes
0-5 cyclically shifted; it is not needed for the normalisation and costs 8 more jobs per shift.

Commands: plan, submit, collect, tick, report, selftest
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

import kappa_tracker as kt

HERE = Path(__file__).resolve().parent
PATHS = "ABC"
CONFIGS = ["0", "A", "B", "C", "AB", "AC", "BC", "ABC"]   # "0" = every path closed
SIGN = {0: -1.0, 1: 1.0, 2: -1.0, 3: 1.0}
DETS = ["d0", "d1", "d2"]
M = 6          # interferometer modes (3 paths + 3 dumps)
MT = 7         # plus the reference mode
REF = 6
DESIGN = "threepath"
DEFAULT_CONFIG = {
    "enabled": False,              # the scheduled tick only submits when this is true
    "platform": "qpu:belenos",     # Quandela Cloud platform name ("sim:..." names are cloud simulators)
    "interval_days": 7,
    "samples_per_circuit": 2000,   # single-photon detection events requested per circuit
    "shifts": 1,                   # 1 = one job per configuration; up to 6 cyclic output shifts
    "rounds": 1,
    "max_shots_per_call": None,    # cap on shots per job; null = 1.25 x samples_per_circuit
    "plot_effect": ["d0"],
}
TOKEN_HELP = (
    "Could not connect to Quandela Cloud. Create a token at https://cloud.quandela.com and save it once, in "
    "your own terminal, with:\n  .venv-quandela/bin/python -c \"from getpass import getpass; import perceval as p; "
    "c = p.RemoteConfig(); c.set_token(getpass('Quandela Cloud token: ').strip()); c.save()\""
)


def load_config(data_dir: Path) -> dict:
    path = data_dir / "config.json"
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(kt.read_json(path, {}))
    if not path.exists():
        kt.write_json(path, cfg)
    return cfg


def is_open(config: str, k: int) -> bool:
    return PATHS[k] in config


# ----------------------------------------------------------------------------- optics
def unitary(config: str, shift: int) -> np.ndarray:
    """7x7 unitary: reference tap, tritter, slits, inverse tritter, then mode m -> (m + shift) % 6 for m < 6."""
    w = np.exp(2j * np.pi / 3)
    tri = np.array([[1, 1, 1], [1, w, w * w], [1, w * w, w]]) / math.sqrt(3)
    split, merge, slits = np.eye(M, dtype=complex), np.eye(M, dtype=complex), np.eye(M)
    split[:3, :3], merge[:3, :3] = tri, tri.conj().T
    for k in range(3):
        if not is_open(config, k):
            slits[[k, k + 3]] = slits[[k + 3, k]]
    out = np.roll(np.eye(M), shift, axis=0)
    full, tap = np.eye(MT, dtype=complex), np.eye(MT, dtype=complex)
    full[:M, :M] = out @ merge @ slits @ split
    tap[0, 0] = tap[0, REF] = tap[REF, 0] = 1 / math.sqrt(2)
    tap[REF, REF] = -1 / math.sqrt(2)
    return full @ tap


def ideal_probs() -> np.ndarray:
    """(8, 7) Born-rule click distribution over logical modes for a perfect device."""
    return np.array([np.abs(unitary(c, 0)[:, 0]) ** 2 for c in CONFIGS])


def circuit(config: str, shift: int):
    import perceval as pcvl

    return pcvl.Circuit(MT, name=f"kappa_{config}_s{shift}") // (0, pcvl.Unitary(pcvl.Matrix(unitary(config, shift))))


def tally(results, shift: int):
    """Perceval state counts -> (single-photon clicks per logical mode [6], other events)."""
    n, other = np.zeros(MT, dtype=np.int64), 0
    for state, c in results.items():
        occ = [int(x) for x in state]
        if sum(occ) == 1 and len(occ) == MT:
            k = occ.index(1)
            n[k if k == REF else (k - shift) % M] += int(c)
        else:
            other += int(c)
    return n, other


# ----------------------------------------------------------------------------- analysis
def sorkin3(counts) -> dict:
    """counts (groups, 8, 7): single clicks per logical mode for each (round, shift) group and configuration."""
    counts = np.asarray(counts, dtype=float)
    nan = {d: {"kappa": math.nan, "sigma": math.nan, "eps": math.nan, "delta": math.nan} for d in DETS}
    if counts.size == 0:
        return nan
    if counts.shape[-1] != MT:
        return nan
    ref = counts[:, :, REF:REF + 1]
    if (ref <= 0).any():
        return nan
    nd = counts[:, :, :3]
    g = counts.shape[0]
    big_p = (nd / ref).mean(axis=0)                            # (8, 3): equal-weight average over groups
    var = ((nd + nd**2 / ref) / ref**2).sum(axis=0) / g**2     # ratio of two multinomial counts
    sg = np.array([SIGN[0 if c == "0" else len(c)] for c in CONFIGS])[:, None]
    ix = {c: i for i, c in enumerate(CONFIGS)}
    eps = (sg * big_p).sum(axis=0)
    delta = sum(np.abs(big_p[ix[x + y]] - big_p[ix[x]] - big_p[ix[y]] + big_p[ix["0"]]) for x, y in ("AB", "AC", "BC"))
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa, sigma = eps / delta, np.sqrt(var.sum(axis=0)) / delta
    return {d: {"kappa": float(kappa[i]), "sigma": float(sigma[i]), "eps": float(eps[i]), "delta": float(delta[i])}
            for i, d in enumerate(DETS)}


def expected_sigma(samples_per_config: float) -> dict:
    res = sorkin3(ideal_probs()[None] * samples_per_config)
    return {d: res[d]["sigma"] for d in DETS}


def history_rows(runs: list) -> list:
    rows, acc = [], {}
    for r in runs:
        counts = np.asarray(r["counts"])
        res = sorkin3(counts)
        row = {"run_id": r["run_id"], "completed_at": r["completed_at"], "backend": r["backend"], "design": DESIGN,
               "groups": int(counts.shape[0]), "clicks_per_config": int(counts.sum(axis=(0, 2)).mean()),
               "multi_photon_fraction": r.get("other_events", 0) / max(counts.sum() + r.get("other_events", 0), 1)}
        for d in DETS:
            k, s = res[d]["kappa"], res[d]["sigma"]
            row[f"kappa{d}"], row[f"sigma{d}"] = k, s
            sw, swk = acc.get(d, (0.0, 0.0))
            if math.isfinite(k) and math.isfinite(s) and s > 0:
                sw, swk = sw + 1 / s**2, swk + k / s**2
            acc[d] = (sw, swk)
            row[f"running_mean{d}"] = swk / sw if sw else math.nan
            row[f"running_sigma{d}"] = 1 / math.sqrt(sw) if sw else math.nan
        rows.append(row)
    return rows


def cmd_report(args, cfg, data_dir, state, quiet=False) -> None:
    runs = kt.load_runs(data_dir)
    if not runs:
        if not quiet:
            print("no completed runs yet")
        return
    rows = history_rows(runs)
    kt.write_history_csv(rows, data_dir / "history.csv")
    effects = [e for e in (cfg.get("plot_effect") or ["d0"]) if e in DETS] or ["d0"]
    kt.make_plot(rows, data_dir / "kappa_history.png", effects, outcome_fmt="detector {}")
    if quiet:
        return
    print(f"{'completed (UTC)':20} {'platform':14} {'clicks/cfg':>10}  " + "  ".join(f"{'kappa ' + d:>10} {'sigma':>8}" for d in DETS))
    for r in rows:
        print(f"{r['completed_at']:20} {r['backend']:14} {r['clicks_per_config']:10.2e}  "
              + "  ".join(f"{r['kappa' + d]:+10.2e} {r['sigma' + d]:8.1e}" for d in DETS))
    last = rows[-1]
    print("\nrunning mean:")
    for d in DETS:
        print(f"  kappa({d}) = {last['running_mean' + d]:+.2e} +/- {last['running_sigma' + d]:.1e}")
    multi = [r for r in runs if len(r.get("groups", [])) > 1]
    if multi:
        print("\nper placement (round, shift), most recent run with more than one:")
        r = multi[-1]
        for key, c in zip(r["groups"], r["counts"]):
            res = sorkin3(np.array([c], dtype=np.int64))
            print(f"  round {key[0]} shift {key[1]}:  "
                  + "  ".join(f"kappa({d}) = {res[d]['kappa']:+.2e} +/- {res[d]['sigma']:.1e}" for d in DETS))
    print(f"\nwrote {data_dir / 'history.csv'} and {data_dir / 'kappa_history.png'}")


# ----------------------------------------------------------------------------- remote jobs
def remote_processor(cfg: dict):
    import perceval as pcvl

    try:
        return pcvl.RemoteProcessor(cfg["platform"])
    except Exception as exc:
        sys.exit(f"{TOKEN_HELP}\n(platform '{cfg['platform']}': {type(exc).__name__}: {exc})")


def job_list(cfg: dict, rng_seed=None) -> list:
    rng = random.Random(rng_seed)
    jobs = []
    for rnd in range(max(1, int(cfg["rounds"]))):
        block = [(rnd, s, c) for s in range(max(1, min(M, int(cfg["shifts"])))) for c in CONFIGS]
        rng.shuffle(block)
        jobs += block
    return jobs


def shot_cap(cfg: dict) -> int:
    return int(cfg["max_shots_per_call"] or 1.25 * cfg["samples_per_circuit"] + 10)


def cmd_plan(args, cfg, data_dir, state) -> None:
    rp = remote_processor(cfg)
    jobs = job_list(cfg)
    per_cfg = cfg["samples_per_circuit"] * len(jobs) / len(CONFIGS)
    print(f"platform           {cfg['platform']}")
    for key in ("specs", "constraints", "status"):
        try:
            print(f"{key:18} {json.dumps(getattr(rp, key), default=str)[:300]}")
        except Exception as exc:
            print(f"{key:18} unavailable ({type(exc).__name__})")
    print(f"jobs per run       {len(jobs)}  ({cfg['rounds']} rounds x {cfg['shifts']} shifts x 8 configurations; about 13 s of QPU time each at 2000 samples)")
    print(f"samples            {cfg['samples_per_circuit']} per job, at most {shot_cap(cfg)} shots each "
          f"= at most {shot_cap(cfg) * len(jobs)} shots per run")
    sig = expected_sigma(per_cfg)
    print("expected sigma     " + "   ".join(f"kappa({d}) ~ {sig[d]:.1e}" for d in DETS) + "   (shot noise only)")
    print(f"scheduled runs     {'every %d days' % cfg['interval_days'] if cfg['enabled'] else 'off (set enabled: true)'}")
    print("credits            not read from the API: check your balance at cloud.quandela.com after the first run")


def submit_one(cfg: dict, j: dict):
    """Submit one job; returns its id. Raises whatever the cloud raises."""
    import perceval as pcvl
    from perceval.algorithm import Sampler

    rp = remote_processor(cfg)
    rp.set_circuit(circuit(j["config"], j["shift"]))
    rp.with_input(pcvl.BasicState([1] + [0] * (MT - 1)))
    rp.min_detected_photons_filter(1)
    job = Sampler(rp, max_shots_per_call=shot_cap(cfg)).sample_count
    job.name = f"kappa_{j['config']}_s{j['shift']}_r{j['round']}"
    return job.execute_async(int(cfg["samples_per_circuit"])).id


def fetch(rp, j: dict) -> bool:
    """Update job dict j from the cloud. Returns True once the job is finished (either way)."""
    job = rp.resume_job(j["id"])
    if job.is_success:
        res = job.get_results()
        n, other = tally(res["results"], j["shift"])
        j["n"], j["other"], j["physical_perf"] = n.tolist(), other, res.get("physical_perf")
        return True
    if job.is_failed or (job.is_complete and not job.is_success):
        j["failed"] = str(job.status())
        return True
    return False


def safe_fetch(rp, j: dict) -> bool:
    """fetch() that treats a network error as "not finished yet", so a long wait survives a timeout."""
    try:
        return fetch(rp, j)
    except Exception as exc:
        kt.log(f"could not query job {j['id']}: {type(exc).__name__}: {str(exc)[:200]}")
        return False


def submit_remaining(cfg: dict, meta: dict, wait_s: float, save=None) -> int:
    """Submit the jobs of a run that have no id yet. If the cloud refuses one (for example a limit on
    queued jobs), wait up to wait_s for the jobs already running to finish and try again.
    `save` is called after every accepted job and every finished one, so an interruption loses nothing."""
    import time

    save = save or (lambda: None)
    rp, sent, deadline = None, 0, time.time() + wait_s
    for j in meta["jobs"]:
        while "id" not in j:
            try:
                j["id"] = submit_one(cfg, j)
                sent += 1
                save()
            except Exception as exc:
                running = [x for x in meta["jobs"] if "id" in x and x.get("n") is None and not x.get("failed")]
                kt.log(f"job {j['config']}/shift {j['shift']} not accepted: {type(exc).__name__}: {str(exc)[:300]}")
                if not running or time.time() > deadline:
                    return sent
                kt.log(f"waiting for {len(running)} running job(s) before trying again")
                rp = rp or remote_processor(cfg)
                while time.time() < deadline and not any(safe_fetch(rp, x) for x in running):
                    time.sleep(5)
                save()
    return sent


def cmd_submit(args, cfg, data_dir, state) -> bool:
    stamp = kt.iso(kt.now_utc())
    meta = {"run_id": f"quandela-{stamp}", "submitted_at": stamp, "backend": cfg["platform"], "design": DESIGN,
            "samples_per_circuit": int(cfg["samples_per_circuit"]),
            "jobs": [{"round": r, "shift": s, "config": c} for r, s, c in job_list(cfg)]}
    earlier = kt.read_json(data_dir / "pending.json", [])

    def save():
        kt.write_json(data_dir / "pending.json", earlier + [meta])
        state["last_submit"] = stamp
        kt.write_json(data_dir / "state.json", state)

    sent = submit_remaining(cfg, meta, wait_s=args.wait, save=save)
    if not sent:
        kt.log("nothing was submitted")
        return False
    save()
    left = sum(1 for j in meta["jobs"] if "id" not in j)
    kt.log(f"submitted {sent} of {len(meta['jobs'])} jobs to {cfg['platform']} ({cfg['samples_per_circuit']} samples each)"
           + (f"; the other {left} will be submitted by the next collect or tick" if left else ""))
    return True


def assemble(jobs: list) -> tuple:
    """jobs: dicts with round, shift, config and either n (6 counts) or failed. Keeps complete groups only."""
    groups = {}
    for j in jobs:
        if j.get("n") is not None:
            groups.setdefault((j["round"], j["shift"]), {})[j["config"]] = j
    keep = sorted(k for k, g in groups.items() if len(g) == len(CONFIGS))
    counts = np.array([[groups[k][c]["n"] for c in CONFIGS] for k in keep], dtype=np.int64).reshape(-1, len(CONFIGS), MT)
    other = sum(groups[k][c].get("other", 0) for k in keep for c in CONFIGS)
    return counts, [list(k) for k in keep], int(other)


def finish_run(data_dir: Path, meta: dict, jobs: list) -> dict | None:
    counts, keep, other = assemble(jobs)
    if not keep:
        return None
    record = {k: v for k, v in meta.items() if k != "jobs"}
    record.update({"completed_at": kt.iso(kt.now_utc()), "groups": keep, "counts": counts.tolist(),
                   "other_events": other, "jobs_failed": sum(1 for j in jobs if j.get("n") is None),
                   "results": sorkin3(counts)})
    with (data_dir / "runs.jsonl").open("a") as fh:
        fh.write(json.dumps(record) + "\n")
    return record


def cmd_collect(args, cfg, data_dir, state) -> int:
    pending = kt.read_json(data_dir / "pending.json", [])
    if not pending:
        if args.command == "collect":
            runs = kt.load_runs(data_dir)
            print("nothing to collect: no run is pending"
                  + (f" (last run collected {runs[-1]['completed_at']}; `report` prints the table)" if runs else ""))
        return 0
    rp = remote_processor(cfg)
    still, done = [], 0
    for meta in pending:
        waiting = 0
        for j in meta["jobs"]:
            if "id" not in j or j.get("n") is not None or j.get("failed"):
                continue
            try:
                waiting += 0 if fetch(rp, j) else 1
            except Exception as exc:
                kt.log(f"could not query job {j['id']}: {type(exc).__name__}: {exc}")
                waiting += 1
        if any("id" not in j for j in meta["jobs"]):
            sent = submit_remaining(cfg, meta, wait_s=args.wait,
                                    save=lambda: kt.write_json(data_dir / "pending.json", pending))
            if sent:
                kt.log(f"run {meta['run_id']}: submitted {sent} more job(s)")
            waiting += sum(1 for j in meta["jobs"] if "id" not in j or (j.get("n") is None and not j.get("failed")))
        if waiting:
            kt.log(f"run {meta['run_id']}: {waiting} of {len(meta['jobs'])} jobs not finished yet")
            still.append(meta)
            continue
        rec = finish_run(data_dir, meta, meta["jobs"])
        if rec is None:
            with (data_dir / "failed.jsonl").open("a") as fh:
                fh.write(json.dumps(meta) + "\n")
            kt.log(f"run {meta['run_id']} produced no complete set of 8 configurations")
            continue
        e = rec["results"]["d0"]
        kt.log(f"collected {meta['run_id']}: kappa(d0) = {e['kappa']:+.2e} +/- {e['sigma']:.1e} "
               f"({len(rec['groups'])} complete groups, {rec['jobs_failed']} failed jobs)")
        done += 1
    kt.write_json(data_dir / "pending.json", still)
    if done:
        cmd_report(args, cfg, data_dir, state, quiet=True)
    return done


def cmd_tick(args, cfg, data_dir, state) -> None:
    cmd_collect(args, cfg, data_dir, state)
    if not cfg.get("enabled"):
        kt.log("Quandela scheduled submissions are off (enabled: false in data_quandela/config.json)")
        return
    if kt.read_json(data_dir / "pending.json", []):
        kt.log("a run is still pending; not submitting another")
        return
    last = state.get("last_submit")
    if last and (kt.now_utc() - kt.parse_iso(last)).total_seconds() < cfg["interval_days"] * 86400 - 3600:
        kt.log(f"next submission due {kt.iso(kt.parse_iso(last) + kt.dt.timedelta(days=cfg['interval_days']))}")
        return
    cmd_submit(args, cfg, data_dir, state)


# ----------------------------------------------------------------------------- offline self-test
def simulate(cfg: dict, samples: int, efficiency, seed: int, noise=None) -> list:
    """Local simulation of one run. `efficiency` (7 values <= 1) thins clicks per physical detector."""
    import perceval as pcvl
    from perceval.algorithm import Sampler

    rng = np.random.default_rng(seed)
    out = []
    for rnd, shift, config in job_list(cfg, rng_seed=seed):
        proc = pcvl.Processor("SLOS", circuit(config, shift), noise=noise)
        proc.with_input(pcvl.BasicState([1] + [0] * (MT - 1)))
        proc.min_detected_photons_filter(1)
        n, other = tally(Sampler(proc).sample_count(samples)["results"], 0)   # physical modes
        n = rng.binomial(n, efficiency)
        n = np.concatenate([np.roll(n[:M], -shift), n[REF:]])
        out.append({"round": rnd, "shift": shift, "config": config, "n": n.tolist(), "other": other})
    return out


def cmd_selftest(args, cfg, data_dir, state) -> None:
    import perceval as pcvl

    exact = ideal_probs()
    k0 = sorkin3(exact[None] * 1e12)
    assert all(abs(k0[d]["kappa"]) < 1e-9 for d in DETS), k0
    bumped = exact.copy()
    bumped[CONFIGS.index("ABC"), 0] -= 1e-3
    bumped[CONFIGS.index("ABC"), 3] += 1e-3
    k1 = sorkin3(bumped[None] * 1e12)
    assert abs(k1["d0"]["kappa"] + 2e-3 / k0["d0"]["delta"]) < 1e-9, k1
    print("estimator check passed: kappa = 0 for Born-rule probabilities, eps/delta for an injected term")
    print("ideal delta: " + ", ".join(f"{d} {k0[d]['delta']:.3f}" for d in DETS))

    noise = pcvl.NoiseModel(transmittance=0.06, g2=0.01, indistinguishability=0.92, phase_error=0.01)
    eff = np.array([1.00, 0.90, 0.96, 0.86, 0.93, 0.89, 0.80])
    print(f"\nsimulated chip: g2 = 0.01, phase error 0.01 rad, detector efficiencies {eff.tolist()}")
    for shifts in (1, 6):
        c = dict(cfg, shifts=shifts, rounds=1)
        jobs = simulate(c, args.samples * 6 // shifts, eff, seed=3, noise=noise)
        counts, keep, other = assemble(jobs)
        res = sorkin3(counts)
        print(f"shifts = {shifts}: " + "   ".join(f"kappa({d}) = {res[d]['kappa']:+.1e} +/- {res[d]['sigma']:.0e}" for d in DETS))
        if shifts == 1:
            meta = {"run_id": f"selftest-{kt.iso(kt.now_utc())}", "submitted_at": kt.iso(kt.now_utc()),
                    "backend": "local SLOS", "design": DESIGN, "samples_per_circuit": args.samples}
            finish_run(data_dir, meta, jobs)
    cmd_report(args, cfg, data_dir, state)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "submit", "collect", "tick", "report", "selftest"])
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--wait", type=float, default=900, help="submit/collect: seconds to wait for running jobs when "
                    "the cloud will not accept more at once (default 900)")
    ap.add_argument("--samples", type=int, default=200000, help="selftest: samples per circuit with 6 shifts")
    args = ap.parse_args(argv)
    data_dir = Path(args.data_dir) if args.data_dir else HERE / ("data_quandela_selftest" if args.command == "selftest" else "data_quandela")
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(data_dir)
    state = kt.read_json(data_dir / "state.json", {})
    {"plan": cmd_plan, "submit": cmd_submit, "collect": cmd_collect, "tick": cmd_tick,
     "report": cmd_report, "selftest": cmd_selftest}[args.command](args, cfg, data_dir, state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
