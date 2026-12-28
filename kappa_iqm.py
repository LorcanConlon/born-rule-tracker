#!/usr/bin/env python3
"""
kappa_iqm.py - the same two-qubit Sorkin test as kappa_tracker.py (binary design), on IQM Resonance.

Run it with the IQM environment:  .venv-iqm/bin/python kappa_iqm.py <command>
Data lives in ./data_iqm, in the same format as the IBM tracker, so the analysis, history.csv and
plot code are shared (imported from kappa_tracker.py).

IQM does not report remaining credits through this API, so the run size is set by hand in
data_iqm/config.json (`shots_per_circuit`, `rounds`) and the scheduled `tick` does nothing until
`"enabled": true` is set there.

Commands: plan, submit, collect, tick, report, selftest  (same meaning as in kappa_tracker.py)
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import warnings
from pathlib import Path

import numpy as np

import kappa_tracker as kt

HERE = Path(__file__).resolve().parent
DESIGN = "binary"
DEFAULT_CONFIG = {
    "enabled": False,               # the scheduled tick only submits when this is true
    "server_url": "https://resonance.iqm.tech/",
    "quantum_computer": None,       # e.g. "garnet", "emerald"; null = the server's default
    "token_file": "~/.config/kappa_tracker/iqm_token",
    "interval_days": 7,
    "shots_per_circuit": 2000,
    "rounds": 1,                    # the 7 circuits are repeated this many times in shuffled order
    "spacing": 1,
    "max_copies": None,
    "use_metrics": True,            # use IQM's calibration metrics to pick the best pairs
    "plot_effect": ["++", "+-"],
}
TOKEN_HELP = (
    "No IQM token found. Create an API token in the IQM Resonance dashboard and save it once, in your own "
    "terminal, with:\n  mkdir -p ~/.config/kappa_tracker && .venv-iqm/bin/python -c \"from getpass import getpass; "
    "import os, pathlib; p = pathlib.Path.home() / '.config/kappa_tracker/iqm_token'; "
    "p.write_text(getpass('IQM Resonance API token: ').strip()); os.chmod(p, 0o600)\""
)


def load_config(data_dir: Path) -> dict:
    path = data_dir / "config.json"
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(kt.read_json(path, {}))
    if not path.exists():
        kt.write_json(path, cfg)
    return cfg


# ----------------------------------------------------------------------------- backend
def get_backend(cfg: dict):
    from iqm.qiskit_iqm import IQMProvider

    token_path = Path(os.path.expanduser(cfg["token_file"]))
    token = token_path.read_text().strip() if token_path.exists() else os.environ.get("IQM_TOKEN")
    if not token:
        sys.exit(TOKEN_HELP)
    os.environ.pop("IQM_TOKEN", None)  # the client refuses a token given both ways
    provider = IQMProvider(cfg["server_url"], quantum_computer=cfg.get("quantum_computer"), token=token)
    try:
        if cfg.get("use_metrics"):
            try:
                return provider.get_backend(use_metrics=True)
            except Exception as exc:
                if type(exc).__name__ == "ClientConfigurationError":
                    raise
                kt.log(f"calibration metrics unavailable ({type(exc).__name__}); choosing pairs without them")
        return provider.get_backend()
    except Exception as exc:
        if type(exc).__name__ != "ClientConfigurationError":
            raise
        sys.exit(f"{exc}\nSet \"quantum_computer\" in data_iqm/config.json to one of these, "
                 "or pass --quantum-computer NAME.")


def backend_label(backend, cfg: dict) -> str:
    name = cfg.get("quantum_computer")
    if not name:
        try:
            name = backend.client.quantum_computer_name
        except Exception:
            name = getattr(backend, "name", "default")
    return name if str(name).lower().startswith("iqm") else f"iqm_{name}"


def device_errors(backend):
    """(edge -> cz error or None, qubit -> readout error or None). Errors are None when not published."""
    edges = {tuple(sorted(e)) for e in backend.coupling_map.get_edges()}
    edge_err, ro_err = {e: None for e in edges}, {q: None for q in range(backend.num_qubits)}
    try:
        for qargs, props in backend.target["cz"].items():
            if props is not None and props.error is not None:
                edge_err[tuple(sorted(qargs))] = float(props.error)
        for qargs, props in backend.target["measure"].items():
            if props is not None and props.error is not None:
                ro_err[qargs[0]] = float(props.error)
    except Exception:
        pass
    profile = getattr(backend, "error_profile", None)  # fake backends keep their numbers here
    if profile is not None:
        idx = backend.qubit_name_to_index
        for (a, b), err in profile.two_qubit_gate_depolarizing_error_parameters.get("cz", {}).items():
            edge_err[tuple(sorted((idx(a), idx(b))))] = float(err)
        for q, err in profile.readout_errors.items():
            ro_err[idx(q)] = float(np.mean(list(err.values())))
    return edge_err, ro_err


def choose_pairs(backend, spacing: int = 1, max_copies=None, max_edge_err: float = 0.05, max_ro_err: float = 0.15):
    edge_err, ro_err = device_errors(backend)
    nbrs = {q: set() for q in range(backend.num_qubits)}
    for u, v in edge_err:
        nbrs[u].add(v)
        nbrs[v].add(u)
    cands = []
    for (u, v), err in edge_err.items():
        ro = [ro_err[u], ro_err[v]]
        if (err is not None and err > max_edge_err) or any(r is not None and r > max_ro_err for r in ro):
            continue
        cands.append(((err or 0.0) + 0.1 * sum(r or 0.0 for r in ro), (u, v)))
    cands.sort()
    used, blocked, chosen = set(), set(), []
    for _, qs in cands:
        if any(q in used or q in blocked for q in qs):
            continue
        chosen.append(list(qs))
        used.update(qs)
        if spacing:
            for q in qs:
                blocked.update(nbrs[q])
        if max_copies and len(chosen) >= max_copies:
            break
    return chosen


def calibration(backend, copies: list) -> dict:
    edge_err, ro_err = device_errors(backend)
    e = [edge_err.get(tuple(sorted(c))) for c in copies]
    r = [ro_err[q] for c in copies for q in c]
    e = [math.nan if x is None else x for x in e]
    r = [math.nan if x is None else x for x in r]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {"two_qubit_gate": "cz", "median_2q_err": float(np.nanmedian(e)), "max_2q_err": float(np.nanmax(e)),
                "median_readout_err": float(np.nanmedian(r)), "edge_err": e}


# ----------------------------------------------------------------------------- circuits
def device_circuits(backend, copies: list) -> dict:
    from qiskit import QuantumCircuit, transpile
    from qiskit.transpiler import CouplingMap

    n = backend.num_qubits
    out = {}
    for config in kt.CONFIGS:
        sub = transpile(kt.prep_circuit(config, DESIGN), basis_gates=["r", "cz"],
                        coupling_map=CouplingMap([(0, 1), (1, 0)]), initial_layout=[0, 1],
                        optimization_level=3, seed_transpiler=11)
        qc = QuantumCircuit(n, 2 * len(copies))
        for j, phys in enumerate(copies):
            qc.compose(sub, qubits=list(phys), clbits=[2 * j, 2 * j + 1], inplace=True)
        isa = transpile(qc, backend=backend, initial_layout=list(range(n)), optimization_level=0)
        isa.name = f"kappa_{DESIGN}_{config}"
        out[config] = isa
    return out


def build_job(backend, cfg: dict, rng_seed=None) -> dict:
    if getattr(backend, "has_resonators", lambda: False)():
        sys.exit("This IQM machine has a star (resonator) layout, which cannot run pairs in parallel. "
                 "Choose a square-lattice machine such as garnet or emerald in config.json.")
    copies = choose_pairs(backend, cfg["spacing"], cfg["max_copies"])
    if not copies:
        raise RuntimeError("no usable qubit pairs found on this backend")
    circuits = device_circuits(backend, copies)
    rng = random.Random(rng_seed)
    order = []
    for _ in range(max(1, int(cfg["rounds"]))):
        block = list(kt.CONFIGS)
        rng.shuffle(block)
        order += block
    return {"copies": copies, "circuits": circuits, "order": order, "calibration": calibration(backend, copies),
            "two_qubit_gates_per_copy": {c: circuits[c].count_ops().get("cz", 0) // len(copies) for c in kt.CONFIGS}}


def counts_from_result(result, order: list, n_copies: int) -> np.ndarray:
    counts = np.zeros((n_copies, len(kt.CONFIGS), 4), dtype=np.int64)
    for i, config in enumerate(order):
        ci = kt.CONFIGS.index(config)
        for key, c in result.get_counts(i).items():
            bits = key.replace(" ", "")[::-1]  # bits[k] = classical bit k
            for j in range(n_copies):
                counts[j, ci, int(bits[2 * j]) + 2 * int(bits[2 * j + 1])] += c
    return counts


def make_meta(job_id, backend, cfg, spec) -> dict:
    return {"run_id": str(job_id), "submitted_at": kt.iso(kt.now_utc()), "backend": backend_label(backend, cfg),
            "design": DESIGN, "copies": spec["copies"], "order": spec["order"],
            "shots_per_circuit": int(cfg["shots_per_circuit"]), "rounds": int(cfg["rounds"]),
            "calibration": spec["calibration"], "two_qubit_gates_per_copy": spec["two_qubit_gates_per_copy"]}


# ----------------------------------------------------------------------------- commands
def cmd_plan(args, cfg, data_dir, state) -> None:
    backend = get_backend(cfg)
    spec = build_job(backend, cfg)
    k, cal = len(spec["copies"]), spec["calibration"]
    per_cfg = cfg["shots_per_circuit"] * cfg["rounds"] * k
    print(f"backend            {backend_label(backend, cfg)} ({backend.num_qubits} qubits)")
    print(f"copies             {k}  {spec['copies']}")
    print(f"2q gates per copy  {spec['two_qubit_gates_per_copy']}")
    print(f"median cz error    {cal['median_2q_err']:.2e}   median readout error {cal['median_readout_err']:.2e}")
    print(f"shot plan          {cfg['rounds']} rounds x 7 circuits x {cfg['shots_per_circuit']} shots"
          f" = {7 * cfg['rounds'] * cfg['shots_per_circuit']} device shots")
    print(f"expected sigma     kappa(++) ~ {math.sqrt(7 / 3) / math.sqrt(per_cfg):.1e}"
          f"   kappa(+-) ~ {1 / math.sqrt(per_cfg):.1e}   (shot noise only, ideal device)")
    print(f"scheduled runs     {'every %d days' % cfg['interval_days'] if cfg['enabled'] else 'off (set enabled: true)'}")
    print("credits            not available through the API: check the Resonance dashboard after the first job")


def cmd_submit(args, cfg, data_dir, state) -> bool:
    backend = get_backend(cfg)
    spec = build_job(backend, cfg)
    job = backend.run([spec["circuits"][c] for c in spec["order"]], shots=int(cfg["shots_per_circuit"]))
    meta = make_meta(job.job_id(), backend, cfg, spec)
    pending = kt.read_json(data_dir / "pending.json", [])
    pending.append(meta)
    kt.write_json(data_dir / "pending.json", pending)
    state["last_submit"] = meta["submitted_at"]
    kt.write_json(data_dir / "state.json", state)
    kt.log(f"submitted {meta['run_id']} to {meta['backend']}: {len(spec['copies'])} copies x "
           f"{cfg['shots_per_circuit']} shots x {len(spec['order'])} circuits")
    return True


def cmd_collect(args, cfg, data_dir, state) -> int:
    pending = kt.read_json(data_dir / "pending.json", [])
    if not pending:
        if args.command == "collect":
            runs = kt.load_runs(data_dir)
            print("nothing to collect: no run is pending"
                  + (f" (last run collected {runs[-1]['completed_at']}; `report` prints the table)" if runs else ""))
        return 0
    backend = get_backend(cfg)
    still, done = [], 0
    for meta in pending:
        try:
            job = backend.retrieve_job(meta["run_id"])
            status = getattr(job.status(), "name", str(job.status()))
        except Exception as exc:
            kt.log(f"could not query {meta['run_id']}: {type(exc).__name__}: {exc}")
            still.append(meta)
            continue
        if status == "DONE":
            result = job.result()
            counts = counts_from_result(result, meta["order"], len(meta["copies"]))
            try:
                meta["timeline"] = [str(t) for t in result._metadata.get("timeline", [])]
            except Exception:
                pass
            rec = kt.finish_run(data_dir, meta, counts, np.zeros((len(meta["copies"]), 2), int), None,
                                kt.iso(kt.now_utc()))
            head = kt.plot_effects(cfg)[0]
            e = rec["results"][head]
            kt.log(f"collected {meta['run_id']}: kappa({head}) = {e['kappa']:+.2e} +/- {e['sigma']:.1e}")
            done += 1
        elif status in ("ERROR", "CANCELLED"):
            msg = ""
            try:
                msg = job.error_message() or ""
            except Exception:
                pass
            with (data_dir / "failed.jsonl").open("a") as fh:
                fh.write(kt.json.dumps({**meta, "status": status, "error": msg}) + "\n")
            kt.log(f"job {meta['run_id']} ended as {status}: {msg[:200]}")
        else:
            kt.log(f"job {meta['run_id']} is {status}")
            still.append(meta)
    kt.write_json(data_dir / "pending.json", still)
    if done:
        kt.cmd_report(args, cfg, data_dir, state, quiet=True)
    return done


def cmd_tick(args, cfg, data_dir, state) -> None:
    cmd_collect(args, cfg, data_dir, state)
    if not cfg.get("enabled"):
        kt.log("IQM scheduled submissions are off (enabled: false in data_iqm/config.json)")
        return
    if kt.read_json(data_dir / "pending.json", []):
        kt.log("a job is still pending; not submitting another")
        return
    last = state.get("last_submit")
    if last and (kt.now_utc() - kt.parse_iso(last)).total_seconds() < cfg["interval_days"] * 86400 - 3600:
        kt.log(f"next submission due {kt.iso(kt.parse_iso(last) + kt.dt.timedelta(days=cfg['interval_days']))}")
        return
    cmd_submit(args, cfg, data_dir, state)


def cmd_selftest(args, cfg, data_dir, state) -> None:
    """Whole pipeline on IQM's simulated 20-qubit Garnet with its noise model."""
    import iqm.qiskit_iqm as iqm

    backend = getattr(iqm, args.fake)()
    c = dict(cfg, shots_per_circuit=args.shots, rounds=1, quantum_computer=args.fake)
    spec = build_job(backend, c, rng_seed=1)
    k = len(spec["copies"])
    print(f"{backend.name}: {k} copies {spec['copies']}; cz per copy {spec['two_qubit_gates_per_copy']}")
    result = backend.run([spec["circuits"][cc] for cc in spec["order"]], shots=args.shots).result()
    counts = counts_from_result(result, spec["order"], k)
    pooled = counts.sum(axis=0)
    freq = pooled / pooled.sum(axis=1, keepdims=True)
    worst = max(float(np.abs(freq[i] - kt.ideal_distribution(cc)).max()) for i, cc in enumerate(kt.CONFIGS))
    print(f"largest deviation of any outcome frequency from the ideal value: {worst:.3f}")
    assert worst < 0.15, "outcome frequencies are far from ideal: bit ordering or circuit bug"
    meta = make_meta(f"selftest-{kt.iso(kt.now_utc())}", backend, c, spec)
    rec = kt.finish_run(data_dir, meta, counts, np.zeros((k, 2), int), None, kt.iso(kt.now_utc()))
    for e in kt.EFFECTS:
        r = rec["results"][e]
        print(f"kappa({e}) = {r['kappa']:+.2e} +/- {r['sigma']:.1e}   (copy scatter {r['copy_std']:.1e})")
    kt.cmd_report(args, cfg, data_dir, state)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "submit", "collect", "tick", "report", "selftest"])
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--quantum-computer", default=None, help="override quantum_computer in config.json for this call")
    ap.add_argument("--fake", default="IQMFakeGarnet", help="selftest: fake backend class name")
    ap.add_argument("--shots", type=int, default=20000, help="selftest: shots per circuit")
    args = ap.parse_args(argv)
    data_dir = Path(args.data_dir) if args.data_dir else HERE / ("data_iqm_selftest" if args.command == "selftest" else "data_iqm")
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(data_dir)
    if args.quantum_computer:
        cfg["quantum_computer"] = args.quantum_computer
    state = kt.read_json(data_dir / "state.json", {})
    {"plan": cmd_plan, "submit": cmd_submit, "collect": cmd_collect, "tick": cmd_tick,
     "report": kt.cmd_report, "selftest": cmd_selftest}[args.command](args, cfg, data_dir, state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
