#!/usr/bin/env python3
"""
kappa_compare.py - current circuits against "balanced" ones, interleaved in the same IBM job.

Arms (7 circuits each, no zero-noise extrapolation, twirled like the weekly run):
  current    the circuits of kappa_tracker.py: 1 to 7 pulses per pair depending on the configuration
  balanced   every configuration is the same physical sequence (two sx per qubit, one CZ, two sx per qubit, readout);
             only the virtual rz angles differ, so gate noise is common to all seven and cancels in kappa
  swapped    balanced with the roles of the two qubits exchanged; averaged with `balanced` this cancels the
             leading effect of imperfect qubit reset

    .venv/bin/python kappa_compare.py plan|submit --backend ibm_fez      (submit uses QPU time)
    .venv/bin/python kappa_compare.py collect | report | selftest
Data go to data_compare/, apart from the weekly series.
"""
from __future__ import annotations

import argparse
import json
import random
import sys

import numpy as np

import kappa_tracker as kt

DATA = kt.HERE / "data_compare"
ARMS = ["current", "balanced", "swapped"]
LABELS = [f"{arm}:{c}" for arm in ARMS for c in kt.CONFIGS]


def build(backend, cfg, state, budget, shots=None, seed=None, max_copies=None):
    from qiskit import QuantumCircuit
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    copies = kt.choose_copies(backend, "binary", cfg["spacing"], max_copies)
    pm = generate_preset_pass_manager(optimization_level=0, backend=backend,
                                      initial_layout=list(range(backend.num_qubits)), routing_method="none")
    circuits = {}
    for label in LABELS:
        arm, config = label.split(":")
        sub = kt.local_subcircuit(config, "binary", backend) if arm == "current" else kt.balanced_circuit(config, arm == "swapped")
        qc = QuantumCircuit(backend.num_qubits, 2 * len(copies))
        for j, phys in enumerate(copies):
            qc.compose(sub, qubits=list(phys), clbits=[2 * j, 2 * j + 1], inplace=True)
        circuits[label] = pm.run(qc)
    ops = {tuple(sorted((k, v) for k, v in circuits[l].count_ops().items() if k in ("sx", "x", "cz")))
           for l in LABELS if not l.startswith("current")}
    assert len(ops) == 1, f"balanced circuits differ in physical gates: {ops}"
    assert len(kt.circuit_labels(kt.zne_spec(cfg))) == len(LABELS)
    plan = kt.shot_plan(cfg, state, backend, budget)
    if shots:
        plan["shots_per_circuit"] = shots
    rng, order = random.Random(seed), []
    for _ in range(plan["rounds"]):
        block = list(LABELS)
        rng.shuffle(block)
        order += block
    return copies, circuits, plan, order


def counts_of(result, order, n):
    counts = np.zeros((n, len(LABELS), 4), dtype=np.int64)
    for pub, label in zip(result, order):
        bits = kt.unpack_bits(pub.data.c)[:, : 2 * n].reshape(-1, n, 2)
        out = bits[:, :, 0].astype(np.int64) + 2 * bits[:, :, 1]
        for j in range(n):
            counts[j, LABELS.index(label)] += np.bincount(out[:, j], minlength=4)
    return counts


def report(run):
    c = np.asarray(run["counts"])
    arms = {"current": c[:, :7], "balanced": c[:, 7:14], "swapped": c[:, 14:], "bal+swap": c[:, 7:14] + c[:, 14:]}
    print(f"\n{run['backend']} {run['run_id']} {run['completed_at']}: {len(c)} pairs   (± shot noise | ± from pair scatter)")
    for name, x in arms.items():
        r = kt.analyse_run(x)
        print(f"  {name:9}" + "".join(f"  {e} {r[e]['kappa']:+.4f} ± {r[e]['sigma']:.4f}|{r[e]['copy_sem']:.4f}" for e in kt.EFFECTS))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "submit", "collect", "report", "selftest"])
    ap.add_argument("--backend")
    args = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    # shot plan of the twirled, extrapolated weekly run this was compared with: also 21 circuits per round
    cfg = dict(kt.load_config(kt.HERE / "data"), design="binary", zne_factors=[1, 3, 5], zne_mode="all")
    state = kt.read_json(kt.HERE / "data" / "state.json", {})
    pend_path, runs_path = DATA / "pending.json", DATA / "runs.jsonl"
    pending = kt.read_json(pend_path, [])

    if args.command == "selftest":
        import qiskit_ibm_runtime.fake_provider as fp

        backend = fp.FakeFez()
        copies, circuits, plan, order = build(backend, cfg, {}, 100.0, shots=20000, seed=1, max_copies=4)
        sampler = kt.make_sampler(backend, cfg, plan, local=True)
        counts = counts_of(sampler.run([circuits[l] for l in order], shots=20000).result(), order, len(copies))
        f = counts.sum(0) / counts.sum((0, 2))[:, None]
        ideal = np.array([kt.ideal_distribution(l.split(":")[1]) for l in LABELS])
        print(f"largest deviation from ideal: {np.abs(f - ideal).max():.3f}")
        assert np.abs(f - ideal).max() < 0.08
        report({"backend": "FakeFez", "run_id": "selftest", "completed_at": "", "counts": counts})
        return 0
    if args.command == "report":
        for r in kt.load_runs(DATA):
            report(r)
        return 0

    service = kt.get_service(cfg)
    if args.command == "collect":
        still = []
        for meta in pending:
            job = service.job(meta["run_id"])
            status = job.status()
            status = status if isinstance(status, str) else status.name
            if status == "DONE":
                run = {**meta, "counts": counts_of(job.result(), meta["order"], len(meta["copies"])).tolist(),
                       "completed_at": kt.iso(kt.now_utc()), "usage_seconds": job.usage()}
                with runs_path.open("a") as fh:
                    fh.write(json.dumps(run) + "\n")
                report(run)
                print(f"  used {run['usage_seconds']} s")
            else:
                print(f"{meta['backend']} {meta['run_id']}: {status}")
                if status in ("ERROR", "CANCELLED"):
                    print(job.error_message())
                else:
                    still.append(meta)
        kt.write_json(pend_path, still)
        return 0

    if not args.backend:
        ap.error("--backend is required")
    backend = service.backend(args.backend)
    budget, rem, _ = kt.run_budget(cfg, service)
    copies, circuits, plan, order = build(backend, cfg, state, budget)
    print(f"{backend.name}: {len(copies)} pairs, {len(order)} circuits x {plan['shots_per_circuit']} shots, "
          f"~{plan['expected_seconds']:.0f} s of {rem} s remaining; twirl {cfg['twirl']}")
    print({l: {k: v // len(copies) for k, v in circuits[l].count_ops().items() if k in ("sx", "x", "cz")} for l in LABELS})
    if args.command == "submit":
        if budget < 15:
            sys.exit("not enough allowance left")
        job = kt.make_sampler(backend, cfg, plan, local=False).run([circuits[l] for l in order], shots=plan["shots_per_circuit"])
        pending.append({"run_id": job.job_id(), "submitted_at": kt.iso(kt.now_utc()), "backend": backend.name,
                        "copies": copies, "order": order, "shots_per_circuit": plan["shots_per_circuit"],
                        "rounds": plan["rounds"], "twirl": bool(cfg.get("twirl")),
                        "calibration": kt.calibration_snapshot(backend, "binary", copies)})
        kt.write_json(pend_path, pending)
        print("submitted", job.job_id())
    return 0


if __name__ == "__main__":
    sys.exit(main())
