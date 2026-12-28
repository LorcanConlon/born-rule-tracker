#!/usr/bin/env python3
"""
predict_832.py - Sorkin test in the [[8,3,2]] colour code with heralded path masks. Simulation only.

Qubits sit on the corners of a cube, v = x + 2y + 4z. Stabilisers: X on all eight, Z on each face.
Logical X_i = X on the face x_i = 1, so the code words are |a b c> = |a Fx + b Fy + c Fz> + complement.
Logical qubits a, b carry the paths A=|00>, B=|01> (b=1), C=|10> (a=1); c is a flag.

Every configuration runs the SAME preparation, |+++> (logical), then a layer of single-qubit
phase gates T^k that applies the logical phase (-1)^(c g(a,b)), then all eight qubits are measured
in X. Keeping flag = + projects a, b onto g = 0, i.e. it blocks the paths with g = 1:

    ABC: g = ab      AB: g = a      AC: g = b      BC: g = a+b+1
    A: g = a+b+ab    B: g = 1+b+ab  C: g = 1+a+ab  0 (all blocked): g = 1

P_S(E) = Pr(flag +, outcome E | check passed) is used unnormalised, so no weights are taken from
theory, and with the all-blocked configuration

    eps = P_ABC - P_AB - P_AC - P_BC + P_A + P_B + P_C - P_0,   kappa = eps / delta.

On the code space the mask layer is affine in the "path open" indicators, so readout error and any
error that keeps the state inside the code space drop out of eps exactly. What is left (found by
simulation): stochastic gate errors in the preparation enter at first order, kappa ~ 0.6-0.9 x the
two-qubit error, because bit-flip errors leave the code space and the Z-face checks are never
measured; coherent ZZ errors enter at second order in the angle.
For comparison the same heralded test is run on 3 bare qubits (masks need two-qubit gates there),
and the tracker's `binary` design is run under the same noise.

    .venv/bin/python predict_832.py
"""
from __future__ import annotations

import argparse
import itertools
import math

import numpy as np

import kappa_tracker as kt

CONFIGS8 = ["0", "A", "B", "C", "AB", "AC", "BC", "ABC"]
G = {  # g(a, b): 1 = blocked
    "ABC": lambda a, b: a & b, "AB": lambda a, b: a, "AC": lambda a, b: b, "BC": lambda a, b: a ^ b ^ 1,
    "A": lambda a, b: a | b, "B": lambda a, b: 1 ^ (b & (1 ^ a)), "C": lambda a, b: 1 ^ (a & (1 ^ b)),
    "0": lambda a, b: 1,
}
FACE = [np.array([(v >> i) & 1 for v in range(8)]) for i in range(3)]   # Fx, Fy, Fz as 0/1 vectors
ONES = np.ones(8, dtype=int)
BASIS = ["cz", "rz", "sx", "x"]


def codeword(a, b, c, t):
    return (a * FACE[0] + b * FACE[1] + c * FACE[2] + t * ONES) % 2


def mask_powers() -> dict:
    """{config: k[8]} with T^k[v] on qubit v giving phase pi*c*g(a,b) on every code word. Brute force over Z_8^8."""
    words = [(a, b, c, t) for a in (0, 1) for b in (0, 1) for c in (0, 1) for t in (0, 1)]
    s = np.array([codeword(*w) for w in words])                          # (16, 8)
    ks = np.array(list(itertools.product(range(8), repeat=8)), dtype=np.int16)  # (8^8, 8)
    ph = (ks @ s.T.astype(np.int16)) % 8                                  # (8^8, 16)
    out = {}
    for config, g in G.items():
        target = np.array([4 * c * g(a, b) for a, b, c, t in words])
        ok = np.where((ph == target).all(axis=1))[0]
        if not len(ok):
            raise RuntimeError(f"no transversal mask for {config}")
        cand = ks[ok]
        out[config] = cand[np.argmin((cand != 0).sum(axis=1))].astype(int)
    return out


def prep_plus() -> "QuantumCircuit":
    """|+++> logical: the uniform superposition of the 16 strings spanned by Fx, Fy, Fz and 1^8."""
    from qiskit import QuantumCircuit

    rows = [FACE[0].copy(), FACE[1].copy(), FACE[2].copy(), ONES.copy()]
    pivots = []
    for i in range(4):                                   # reduced row echelon form over GF(2)
        p = next(q for q in range(8) if rows[i][q] and q not in pivots)
        pivots.append(p)
        for j in range(4):
            if j != i and rows[j][p]:
                rows[j] = (rows[j] + rows[i]) % 2
    qc = QuantumCircuit(8)
    for p, r in zip(pivots, rows):
        qc.h(p)
    for p, r in zip(pivots, rows):
        for q in range(8):
            if r[q] and q != p:
                qc.cx(p, q)
    return qc


def compile_prep(qc, topology: str, seeds: int = 20):
    """(transpiled circuit, device qubit of each code qubit at the end)."""
    from qiskit import transpile
    from qiskit.transpiler import CouplingMap

    n = qc.num_qubits
    cmap = None
    if topology == "line":
        e = [(i, i + 1) for i in range(n - 1)]
        cmap = CouplingMap(e + [(j, i) for i, j in e])
    best = None
    for seed in range(seeds if cmap else 1):
        t = transpile(qc, basis_gates=BASIS, coupling_map=cmap, optimization_level=3, seed_transpiler=seed)
        if best is None or t.count_ops().get("cz", 0) < best.count_ops().get("cz", 0):
            best = t
    where = list(range(n)) if best.layout is None else [int(q) for q in best.layout.final_index_layout()][:n]
    return best, where


def add_x_readout(qc, qubits):
    for q in qubits:                                     # H = rz(pi/2) sx rz(pi/2)
        qc.rz(math.pi / 2, q), qc.sx(q), qc.rz(math.pi / 2, q)


def circuits_832(topology: str, physical_masks: bool) -> tuple:
    """{config: circuit}, measured device qubits in code order, cz count."""
    prep, where = compile_prep(prep_plus(), topology)
    powers = mask_powers()
    out = {}
    for config in CONFIGS8:
        qc = prep.copy()
        for v, k in enumerate(powers[config]):
            if k == 0:
                continue
            if physical_masks:                           # a real gate, with the noise attached to label "mask"
                qc.unitary(np.diag([1, np.exp(1j * math.pi / 4 * k)]), [where[v]], label="mask")
            else:                                        # frame change, as on IBM and Quantinuum hardware
                qc.rz(math.pi / 4 * k, where[v])
        add_x_readout(qc, where)
        out[config] = qc
    return out, where, prep.count_ops().get("cz", 0)


def circuits_bare3(topology: str) -> tuple:
    """Same heralded test on three bare qubits (a, b, c): the mask is a diagonal gate built from cz."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import DiagonalGate

    out, counts = {}, {}
    where = [0, 1, 2]
    for config in CONFIGS8:
        diag = [(-1.0) ** (((i >> 2) & 1) * G[config](i & 1, (i >> 1) & 1)) for i in range(8)]
        qc = QuantumCircuit(3)
        qc.h([0, 1, 2])
        qc.append(DiagonalGate(diag), [0, 1, 2])
        t, w = compile_prep(qc, topology, seeds=8)
        counts[config] = t.count_ops().get("cz", 0)
        add_x_readout(t, w)
        out[config] = (t, w)
    return out, counts


def noise_model(n, p2, p1, theta, eps1, mask_err, rng):
    from qiskit.circuit.library import RXGate, RZGate, RZZGate
    from qiskit_aer.noise import NoiseModel, coherent_unitary_error, depolarizing_error

    nm = NoiseModel(basis_gates=BASIS + ["unitary"])
    for i in range(n):
        e = depolarizing_error(p1, 1)
        if eps1:
            e = coherent_unitary_error(RXGate(math.pi / 2 * eps1 * rng.normal()).to_matrix()).compose(e)
        nm.add_quantum_error(e, ["sx"], [i])
        nm.add_quantum_error(depolarizing_error(p1, 1), ["x"], [i])
        m = depolarizing_error(p1, 1)
        if mask_err:
            m = coherent_unitary_error(RZGate(mask_err * rng.normal()).to_matrix()).compose(m)
        nm.add_quantum_error(m, ["mask"], [i])
        for j in range(i + 1, n):
            e2 = depolarizing_error(p2, 2)
            if theta:
                e2 = coherent_unitary_error(RZZGate(theta * rng.normal()).to_matrix()).compose(e2)
            nm.add_quantum_error(e2, ["cz"], [i, j])
            nm.add_quantum_error(e2, ["cz"], [j, i])
    return nm


def readout(p, n, r01, r10):
    m = np.array([[1 - r01, r10], [r01, 1 - r10]])
    t = p.reshape([2] * n)
    for ax in range(n):
        t = np.moveaxis(np.tensordot(m, t, axes=([1], [ax])), 0, ax)
    return t.reshape(-1)


def probabilities(sim, qc, where, ro):
    t = qc.copy()
    t.save_probabilities(qubits=where)
    p = np.asarray(sim.run(t, shots=1).result().data(0)["probabilities"], float)
    return readout(p, len(where), ro, 2 * ro)


def sorkin8(big_p: dict) -> dict:
    """big_p: {config: P[4]} unnormalised joint probabilities (flag +, outcome E)."""
    eps = (big_p["ABC"] - big_p["AB"] - big_p["AC"] - big_p["BC"] + big_p["A"] + big_p["B"] + big_p["C"] - big_p["0"])
    delta = sum(np.abs(big_p[x + y] - big_p[x] - big_p[y] + big_p["0"]) for x, y in ("AB", "AC", "BC"))
    return {"kappa": eps / delta, "eps": eps, "delta": delta}


def run_832(circs, where, nm, ro):
    from qiskit_aer import AerSimulator

    sim = AerSimulator(method="density_matrix", noise_model=nm)
    idx = np.arange(256)
    bits = np.array([(idx >> i) & 1 for i in range(8)])                 # (8, 256), code-qubit order
    check = bits.sum(axis=0) % 2 == 0
    la, lb, lc = [(bits * FACE[i][:, None]).sum(axis=0) % 2 for i in range(3)]
    big_p, acc = {}, []
    for config in CONFIGS8:
        p = probabilities(sim, circs[config], where, ro)
        ok = p[check].sum()
        acc.append(ok)
        big_p[config] = np.array([p[check & (lc == 0) & (la + 2 * lb == e)].sum() for e in range(4)]) / ok
    return sorkin8(big_p), float(np.mean(acc)), big_p


def run_bare3(circs, nm, ro):
    from qiskit_aer import AerSimulator

    sim = AerSimulator(method="density_matrix", noise_model=nm)
    big_p = {}
    for config in CONFIGS8:
        qc, where = circs[config]
        p = probabilities(sim, qc, where, ro)                           # index = a + 2b + 4c
        big_p[config] = p[:4]
    return sorkin8(big_p), 1.0, big_p


def run_binary(nm, ro):
    import predict_422 as p4

    if not hasattr(run_binary, "set"):
        run_binary.set = p4.compile_set("bare")
    kv, _ = p4.kappa("bare", run_binary.set, nm, ro, 2 * ro)
    return np.array([kv[e] for e in kt.EFFECTS])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=12)
    args = ap.parse_args()

    powers = mask_powers()
    print("mask layers (power of T on each cube corner):")
    for c in CONFIGS8:
        print(f"  {c:4} {powers[c].tolist()}")

    sets = {}
    for topo in ("all", "line"):
        for phys in (False, True):
            sets[(topo, phys)] = circuits_832(topo, phys)
        sets[(topo, "bare3")] = circuits_bare3(topo)
    print(f"\ncz gates: [[8,3,2]] preparation {sets[('all', False)][2]} (all-to-all), {sets[('line', False)][2]} (line); "
          f"masks 0. Bare 3-qubit masks: " + " ".join(f"{c}:{n}" for c, n in sets[("all", "bare3")][1].items()) + " (all-to-all)")

    res, acc, big_p = run_832(sets[("all", False)][0], sets[("all", False)][1], None, 0)
    print("\nno noise: max|kappa| = %.1e, acceptance %.3f, delta = %s" % (np.abs(res["kappa"]).max(), acc, np.round(res["delta"], 3)))
    for c in ("A", "AB", "ABC"):
        print(f"  P_{c} = {np.round(big_p[c], 4).tolist()}  (ideal {np.round(len(c) / 4 * kt.ideal_distribution(c), 4).tolist()})")

    devices = [  # label, topology, p2, p1, readout, zz angle, sx over-rotation
        ("Helios-like: all-to-all, p2 8e-4, p1 3e-5, readout 5e-4", "all", 8e-4, 3e-5, 5e-4, 0.01, 0.002),
        ("IBM-like: line, p2 3e-3, p1 3e-4, readout 1e-2", "line", 3e-3, 3e-4, 1e-2, 0.03, 0.01),
        ("bad device: line, p2 2e-2, p1 2e-3, readout 3e-2", "line", 2e-2, 2e-3, 3e-2, 0.1, 0.03),
    ]
    head = f"  {'':34} " + "  ".join(f"{'k(' + e + ')':>9}" for e in kt.EFFECTS) + f"  {'accepted':>8}  {'delta(++)':>9}"
    for label, topo, p2, p1, ro, theta, eps1 in devices:
        print(f"\n{label}; coherent errors zz {theta} rad, sx {eps1:.1%}; rms over {args.draws} draws\n{head}")
        variants = [
            ("binary (current tracker)", "binary", 0.0),
            ("bare 3 qubits, heralded masks", "bare3", 0.0),
            ("[[8,3,2]], masks as frame changes", False, 0.0),
            ("[[8,3,2]], masks as real gates", True, 0.0),
            ("[[8,3,2]], real gates, 1 mrad error", True, 1e-3),
            ("[[8,3,2]], real gates, 10 mrad error", True, 1e-2),
        ]
        for name, key, mask_err in variants:
            vals, accs, dl = [], [], []
            for d in range(args.draws):
                rng = np.random.default_rng(500 + d)
                if key == "binary":
                    vals.append(run_binary(noise_model(2, p2, p1, theta, eps1, 0, rng), ro))
                    accs.append(1.0), dl.append(math.nan)
                    continue
                if key == "bare3":
                    r, a, _ = run_bare3(sets[(topo, "bare3")][0], noise_model(3, p2, p1, theta, eps1, 0, rng), ro)
                else:
                    circs, where, _ = sets[(topo, key)]
                    r, a, _ = run_832(circs, where, noise_model(8, p2, p1, theta, eps1, mask_err, rng), ro)
                vals.append(r["kappa"]), accs.append(a), dl.append(r["delta"][0])
            rms = np.sqrt((np.array(vals) ** 2).mean(axis=0))
            print(f"  {name:34} " + "  ".join(f"{v:9.1e}" for v in rms) + f"  {np.mean(accs):8.3f}  {np.mean(dl):9.3f}")


if __name__ == "__main__":
    main()
