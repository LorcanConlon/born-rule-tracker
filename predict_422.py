#!/usr/bin/env python3
"""
predict_422.py - does the [[4,2,2]] error-detecting code shrink the Sorkin offset? Simulation only.

The two logical qubits of the [[4,2,2]] code carry the same test as the tracker's `binary` design:
paths A=|00>, B=|01>, C=|10> (logical), seven preparations, both logical qubits read out in X.
All four physical qubits are measured in X; a shot is kept only if the four results have even
parity (stabiliser XXXX = +1), and the logical results are a = m1^m3, b = m2^m3.

Code words (qubit order q0 q1 q2 q3), stabilisers XXXX and ZZZZ:
    |00> = 0000+1111    |01> = 0011+1100    |10> = 0101+1010    |11> = 0110+1001

For each noise setting this prints the kappa that standard quantum mechanics predicts (exact
density-matrix probabilities, no sampling) for the bare two-qubit test and for the encoded test on
a 4-qubit line (IBM heavy-hex) and a 4-qubit ring (square lattices such as IQM Garnet).

    .venv/bin/python predict_422.py
"""
from __future__ import annotations

import argparse
import math

import numpy as np

import kappa_tracker as kt

BASIS = ["cz", "rz", "sx", "x"]
CODE = {"A": ["0000", "1111"], "B": ["0011", "1100"], "C": ["0101", "1010"]}


def encoded_state(config: str) -> np.ndarray:
    """Statevector of the logical superposition of the paths in `config`; qiskit index = sum q_i 2^i."""
    v = np.zeros(16)
    for path in config:
        for s in CODE[path]:
            v[sum(int(ch) << i for i, ch in enumerate(s))] += 1
    return v / np.linalg.norm(v)


def encoded_prep(config: str):
    """Hand-built preparation where the state is a product of Bell pairs or a GHZ state; ABC is synthesised."""
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(4)
    if config in ("A", "B", "C"):
        qc.h(1)
        qc.cx(1, 0), qc.cx(1, 2), qc.cx(2, 3)
        for q in {"A": [], "B": [2, 3], "C": [1, 3]}[config]:
            qc.x(q)
    elif config in ("AB", "AC", "BC"):
        pairs = {"AB": [(0, 1), (2, 3)], "AC": [(0, 2), (1, 3)], "BC": [(0, 3), (1, 2)]}[config]
        for i, j in pairs:
            qc.h(i), qc.cx(i, j)
            if config == "BC":
                qc.x(j)
    else:
        # not a stabiliser state: build it unencoded on q1 (a) and q2 (b), then run the encoding circuit
        # |a b> -> |0, a, b, a^b> + |1, ~a, ~b, ~(a^b)>. Faults before or during encoding are not detectable.
        a, b = 1, 2
        qc.ry(2 * math.asin(1 / math.sqrt(3)), a)
        qc.x(a), qc.ch(a, b), qc.x(a)
        qc.cx(a, 3), qc.cx(b, 3)
        qc.h(0)
        qc.cx(0, 1), qc.cx(0, 2), qc.cx(0, 3)
    return qc


def bare_circuit(config: str):
    return kt.prep_circuit(config, "binary").remove_final_measurements(inplace=False)


def compile_set(kind: str) -> dict:
    """{config: transpiled circuit without measurements}. kind: bare | line | ring."""
    from qiskit import transpile
    from qiskit.transpiler import CouplingMap
    from qiskit.quantum_info import Statevector

    n = 2 if kind == "bare" else 4
    edges = [(i, i + 1) for i in range(n - 1)] + ([(3, 0)] if kind == "ring" else [])
    cmap = CouplingMap(edges + [(j, i) for i, j in edges])
    out = {}
    for config in kt.CONFIGS:
        if kind == "bare":
            qc = bare_circuit(config)
        else:
            qc = encoded_prep(config)
            qc.h(range(4))
        best = None
        for seed in range(12 if (kind != "bare" and config in ("ABC", "AC", "BC")) else 1):
            # the layout is free: any assignment of code qubits to device qubits is allowed, the
            # final permutation is undone below so probabilities are always in code-qubit order
            t = transpile(qc, basis_gates=BASIS, coupling_map=cmap, optimization_level=3, seed_transpiler=seed)
            if best is None or t.count_ops().get("cz", 0) < best.count_ops().get("cz", 0):
                best = t
        out[config] = best
    return out


def measured_qubits(t, n: int) -> list:
    """Device qubit holding each code qubit at the end of the transpiled circuit."""
    lay = t.layout
    if lay is None:
        return list(range(n))
    return [int(q) for q in lay.final_index_layout()][:n]


def noise_model(n: int, p2: float, p1: float, theta: float, eps1: float, rng):
    """Depolarising error p2 after cz and p1 after sx/x, plus coherent errors: a ZZ over-rotation of
    random sign and size ~theta on each pair's cz, and a fractional over-rotation ~eps1 on each qubit's sx."""
    from qiskit.circuit.library import RZZGate, RXGate
    from qiskit_aer.noise import NoiseModel, coherent_unitary_error, depolarizing_error

    nm = NoiseModel(basis_gates=BASIS)
    for i in range(n):
        e = depolarizing_error(p1, 1)
        if eps1:
            e = coherent_unitary_error(RXGate(math.pi / 2 * eps1 * rng.normal()).to_matrix()).compose(e)
        nm.add_quantum_error(e, ["sx"], [i])
        nm.add_quantum_error(depolarizing_error(p1, 1), ["x"], [i])
        for j in range(i + 1, n):
            e2 = depolarizing_error(p2, 2)
            if theta:
                e2 = coherent_unitary_error(RZZGate(theta * rng.normal()).to_matrix()).compose(e2)
            nm.add_quantum_error(e2, ["cz"], [i, j])
            nm.add_quantum_error(e2, ["cz"], [j, i])
    return nm


def readout(p: np.ndarray, n: int, r01: float, r10: float) -> np.ndarray:
    """Apply an independent assignment error to every qubit of a probability vector."""
    m = np.array([[1 - r01, r10], [r01, 1 - r10]])
    t = p.reshape([2] * n)
    for ax in range(n):
        t = np.moveaxis(np.tensordot(m, t, axes=([1], [ax])), 0, ax)
    return t.reshape(-1)


def kappa(kind: str, circuits: dict, nm, r01: float, r10: float):
    """({effect: kappa}, mean acceptance) from exact probabilities."""
    from qiskit_aer import AerSimulator

    n = 2 if kind == "bare" else 4
    sim = AerSimulator(method="density_matrix", noise_model=nm)
    rows, acc = [], []
    for config in kt.CONFIGS:
        t = circuits[config].copy()
        t.save_probabilities(qubits=measured_qubits(t, n))
        p = np.asarray(sim.run(t, shots=1).result().data(0)["probabilities"], float)
        p = readout(p, n, r01, r10)
        if kind == "bare":
            rows.append(p)
            acc.append(1.0)
            continue
        four = np.zeros(4)
        for idx, pr in enumerate(p):
            m = [(idx >> i) & 1 for i in range(4)]
            if sum(m) % 2 == 0:
                four[(m[1] ^ m[3]) + 2 * (m[2] ^ m[3])] += pr
        acc.append(four.sum())
        rows.append(four / four.sum())
    res = kt.sorkin(np.array(rows) * 1e15)
    return {e: res[e]["kappa"] for e in kt.EFFECTS}, float(np.mean(acc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=24, help="random draws of the coherent-error signs")
    args = ap.parse_args()

    sets = {k: compile_set(k) for k in ("bare", "line", "ring")}
    print("two-qubit gates per circuit (cz):")
    for k, cs in sets.items():
        print(f"  {k:5} " + "  ".join(f"{c}:{cs[c].count_ops().get('cz', 0)}" for c in kt.CONFIGS))

    ideal = {k: kappa(k, cs, None, 0, 0) for k, cs in sets.items()}
    print("\nno noise (must be 0, acceptance 1): "
          + "  ".join(f"{k} max|kappa| {max(abs(v) for v in ideal[k][0].values()):.1e} acc {ideal[k][1]:.4f}" for k in sets))

    settings = [  # label, p2, p1, theta, eps1, readout
        ("stochastic only, p2 = 1e-3", 1e-3, 1e-4, 0, 0, 0.01),
        ("stochastic only, p2 = 3e-3", 3e-3, 3e-4, 0, 0, 0.01),
        ("stochastic only, p2 = 1e-2", 1e-2, 1e-3, 0, 0, 0.01),
        ("coherent only, zz 0.03 rad, sx 1%", 0, 0, 0.03, 0.01, 0.0),
        ("coherent only, zz 0.06 rad, sx 2%", 0, 0, 0.06, 0.02, 0.0),
        ("both: p2 = 3e-3, zz 0.03 rad, sx 1%", 3e-3, 3e-4, 0.03, 0.01, 0.01),
    ]
    for label, p2, p1, theta, eps1, ro in settings:
        draws = args.draws if theta else 1
        print(f"\n{label}   (readout error {ro:g}; {'rms over ' + str(draws) + ' sign draws' if theta else 'exact'})")
        print(f"  {'':5} " + "  ".join(f"{'k(' + e + ')':>10}" for e in kt.EFFECTS) + f"  {'accepted':>9}")
        for k, cs in sets.items():
            n = 2 if k == "bare" else 4
            vals, accs = [], []
            for d in range(draws):
                nm = noise_model(n, p2, p1, theta, eps1, np.random.default_rng(1000 + d))
                kv, a = kappa(k, cs, nm, ro, 2 * ro)
                vals.append([kv[e] for e in kt.EFFECTS])
                accs.append(a)
            vals = np.array(vals)
            stat = np.sqrt((vals**2).mean(axis=0)) if theta else vals[0]
            fmt = "{:10.1e}" if theta else "{:+10.1e}"
            print(f"  {k:5} " + "  ".join(fmt.format(v) for v in stat) + f"  {np.mean(accs):9.3f}")


if __name__ == "__main__":
    main()
