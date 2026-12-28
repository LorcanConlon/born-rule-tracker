#!/usr/bin/env python3
"""
expected_bias.py - what kappa does standard quantum mechanics plus the device's own noise model predict?

For every copy in the tracker's layout this computes the exact outcome probabilities of the 7 circuits
with a density-matrix simulation of the calibration-based noise model (gate depolarising error and
T1/T2 relaxation; readout error is left out because it is the same for every configuration), and
from them the kappa that a perfect Born-rule device with that noise would show. No sampling.
Slow: the simulator spends several seconds per circuit on a 156-qubit noise model, so the full
layout takes about half an hour. Use --max-copies for a quick look.

    .venv/bin/python expected_bias.py                      # simulated Kingston snapshot
    .venv/bin/python expected_bias.py --backend ibm_kingston   # today's calibration (needs a saved account)
"""
import argparse

import numpy as np

import kappa_tracker as kt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=None, help="real backend name; default is a fake snapshot")
    ap.add_argument("--fake", default="FakeKingston")
    ap.add_argument("--design", default="binary", choices=["binary", "ccz"])
    ap.add_argument("--spacing", type=int, default=1)
    ap.add_argument("--max-copies", type=int, default=None)
    args = ap.parse_args()

    from qiskit_aer import AerSimulator

    if args.backend:
        backend = kt.get_service(dict(kt.DEFAULT_CONFIG)).backend(args.backend)
    else:
        import qiskit_ibm_runtime.fake_provider as fp
        backend = getattr(fp, args.fake)()
    sim = AerSimulator.from_backend(backend, method="density_matrix")
    copies = kt.choose_copies(backend, args.design, args.spacing, args.max_copies)
    edge_err, _, _ = kt.device_graph(backend)
    rows = []
    for copy in copies:
        circs = kt.device_circuits(backend, args.design, [copy])
        probs = []
        for config in kt.CONFIGS:
            qc = circs[config].remove_final_measurements(inplace=False)
            qc.save_probabilities(qubits=list(copy))
            p = np.asarray(sim.run(qc, shots=1).result().data(0)["probabilities"], float)
            if args.design == "ccz":            # index = a + 2b + 4f; herald on f = 0 for ABC, ignore f otherwise
                p = p.reshape(2, 4)
                p = p[0] / p[0].sum() if config == "ABC" else p.sum(axis=0)
            probs.append(p)
        res = kt.sorkin(np.array(probs) * 1e15)   # huge pseudo-counts: the estimator on exact probabilities
        e2q = np.mean([edge_err[tuple(sorted(e))] for e in zip(copy[:-1], copy[1:])])
        rows.append([e2q] + [res[e]["kappa"] for e in kt.EFFECTS])
    rows = np.array(rows)
    print(f"{backend.name}, {args.design} design, {len(copies)} copies (spacing {args.spacing}); "
          f"median two-qubit error {np.median(rows[:, 0]):.2e}")
    print(f"{'outcome':8} {'mean kappa':>11} {'copy std':>10} {'min':>10} {'max':>10} {'kappa / 2q error':>17}")
    for k, e in enumerate(kt.EFFECTS):
        col = rows[:, 1 + k]
        slope = np.polyfit(rows[:, 0], col, 1)[0] if len(col) > 2 else float("nan")
        print(f"{e:8} {col.mean():+11.2e} {col.std(ddof=1):10.1e} {col.min():+10.1e} {col.max():+10.1e} {slope:+17.2f}")


if __name__ == "__main__":
    main()
