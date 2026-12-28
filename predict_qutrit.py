#!/usr/bin/env python3
"""
predict_qutrit.py - the Sorkin test in three levels of ONE atom or ion, with no two-qubit gate.
Simulation only (numpy, exact probabilities).

A lab with direct control of a multi-level system does not need the tracker's two-qubit encoding.
Paths are three levels A=|0>, B=|1>, C=|2>. Level 0 is a hub coupled to 1 and to 2 (as in a
hyperfine manifold driven by microwaves), so every pulse is a two-level rotation on 0-1 or 0-2:

    A: none        B: pi(01)          C: pi(02)
    AB: pi/2(01)   AC: pi/2(02)       BC: pi/2(01), pi(02)
    ABC: t(01), pi/2(02)   with sin^2(t/2) = 1/3

Readout is the same for every configuration: the inverse of the ABC preparation, then a
three-outcome measurement of the level. Outcome 0 projects on (|0>+|1>+|2>)/sqrt(3), the
interference maximum (the analogue of the tracker's ++). P_S = (|S|/3) freq(outcome | S).

Errors: a Pauli error with probability p1 after each pulse (in the driven two-level subspace), a
fixed fractional amplitude error and a fixed phase error per transition (random sign, drawn per
"device"), preparation in the wrong level (probabilities for level 1 and level 2), and readout
assignment error.

Phase randomisation (`randomise=True`): B, C and BC do not contain the hub level, so an imperfect
pi pulse leaves amplitude in level 0, outside the path subspace, and kappa responds at first order.
The phase chi of those states relative to the hub is unobservable in the ideal test; averaging
chi = 0 and pi cancels the first-order term.

    .venv/bin/python predict_qutrit.py
"""
from __future__ import annotations

import argparse
import math

import numpy as np

T1 = 2 * math.asin(1 / math.sqrt(3))
PREP = {
    "A": [], "B": [(1, math.pi)], "C": [(2, math.pi)],
    "AB": [(1, math.pi / 2)], "AC": [(2, math.pi / 2)], "BC": [(1, math.pi / 2), (2, math.pi)],
    "ABC": [(1, T1), (2, math.pi / 2)],
}
READ = [(2, -math.pi / 2), (1, -T1)]
CONFIGS = ["A", "B", "C", "AB", "AC", "BC", "ABC"]
SIGN = {1: 1, 2: -1, 3: 1}


def rotation(j: int, theta: float, phase: float = 0.0) -> np.ndarray:
    """Rotation by theta between the hub level 0 and level j: |0> -> cos|0> + sin|j> for phase 0."""
    u = np.eye(3, dtype=complex)
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    u[0, 0] = u[j, j] = c
    u[j, 0] = s * np.exp(1j * phase)
    u[0, j] = -s * np.exp(-1j * phase)
    return u


def paulis(j: int) -> list:
    out = []
    for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]):
        p = np.eye(3, dtype=complex)
        p[np.ix_([0, j], [0, j])] = np.array(m)
        out.append(p)
    return out


def run(config: str, p1: float, amp: dict, ph: dict, p_prep: tuple, ro: float, chi: float = 0.0) -> np.ndarray:
    """Outcome probabilities (3) of one configuration. chi: phase of a hub-free state relative to the hub."""
    rho = np.diag([1 - sum(p_prep), p_prep[0], p_prep[1]]).astype(complex)
    n_prep = len(PREP[config])
    for i, (j, theta) in enumerate(PREP[config] + READ):
        extra = chi if (i < n_prep and config in ("B", "C", "BC")) else 0.0
        u = rotation(j, theta * (1 + amp[j]), ph[j] * abs(theta) / math.pi + extra)
        rho = u @ rho @ u.conj().T
        if p1:
            rho = (1 - p1) * rho + p1 / 3 * sum(p @ rho @ p.conj().T for p in paulis(j))
    p = np.real(np.diag(rho))
    m = (1 - ro) * np.eye(3) + ro / 2 * (1 - np.eye(3))
    return m @ p


def sorkin(p1=0.0, amp=None, ph=None, p_prep=(0.0, 0.0), ro=0.0, randomise=False):
    """(kappa[3], delta[3], shot-noise constant C[3]) with C defined by sigma_kappa = C / sqrt(total shots)."""
    amp, ph = amp or {1: 0.0, 2: 0.0}, ph or {1: 0.0, 2: 0.0}
    chis = (0.0, math.pi) if randomise else (0.0,)
    f = {c: np.mean([run(c, p1, amp, ph, p_prep, ro, chi) for chi in chis], axis=0) for c in CONFIGS}
    big = {c: len(c) / 3 * f[c] for c in CONFIGS}
    eps = sum(SIGN[len(c)] * big[c] for c in CONFIGS)
    delta = sum(np.abs(big[x + y] - big[x] - big[y]) for x, y in ("AB", "AC", "BC"))
    # optimal split of shots between configurations: N_S proportional to w_S sqrt(f(1-f))
    c_opt = sum(len(c) / 3 * np.sqrt(np.clip(f[c] * (1 - f[c]), 0, None)) for c in CONFIGS) / delta
    return eps / delta, delta, c_opt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=200, help="random draws of the coherent-error signs")
    args = ap.parse_args()

    k, d, c = sorkin()
    print(f"no errors: max|kappa| = {np.abs(k).max():.1e}, delta = {np.round(d, 4).tolist()}, "
          f"sigma_kappa x sqrt(total shots) = {np.round(c, 2).tolist()} (outcomes 0, 1, 2)")

    for rand in (False, True):
        print(f"\none error source at a time, {'with' if rand else 'without'} phase randomisation (outcome 0 | 1 | 2):")
        for label, kw in [
            ("pulse error p1 = 1e-4", dict(p1=1e-4)),
            ("prepared in level 1, 1e-4", dict(p_prep=(1e-4, 0.0))),
            ("prepared in level 2, 1e-4", dict(p_prep=(0.0, 1e-4))),
            ("readout error 1e-2", dict(ro=1e-2)),
        ]:
            k, _, _ = sorkin(randomise=rand, **kw)
            print(f"  {label:34} " + "  ".join(f"{v:+9.1e}" for v in k))
        for label, key, size in [("amplitude error 1e-3 (rms)", "amp", 1e-3), ("amplitude error 1e-2 (rms)", "amp", 1e-2),
                                 ("phase error 1e-3 rad per pi (rms)", "ph", 1e-3), ("phase error 1e-2 rad per pi (rms)", "ph", 1e-2)]:
            vals = []
            for i in range(args.draws):
                rng = np.random.default_rng(i)
                e = {1: size * rng.normal(), 2: size * rng.normal()}
                vals.append(sorkin(randomise=rand, **{key: e})[0])
            print(f"  {label:34} " + "  ".join(f"{v:9.1e}" for v in np.sqrt((np.array(vals) ** 2).mean(axis=0))) + "   (rms)")

    labs = [  # label, p1, amplitude rms, phase rms (rad per pi pulse), wrong-level preparation (level 1, level 2), readout
        # 43Ca+ hyperfine levels driven by microwaves, Harty et al. 2014 (arXiv:1403.1524): about 0.5e-4 per transfer
        # pulse, preparation 2e-4, readout 5e-4. The pulse-area error is not published; 3e-4 is an assumption.
        # All of the preparation error is put in one path level (worst case; outside the three levels it cancels).
        ("43Ca+ microwaves (published)", 5e-5, 3e-4, 3e-4, (2e-4, 0.0), 5e-4),
        ("pulse error 1e-6, area 1e-4", 1e-6, 1e-4, 1e-4, (7e-6, 3e-6), 1e-4),
        ("pulse error 1e-5, area 1e-3", 1e-5, 1e-3, 1e-3, (7e-5, 3e-5), 1e-3),
        ("pulse error 1e-4, area 3e-3", 1e-4, 3e-3, 3e-3, (7e-4, 3e-4), 5e-3),
        ("pulse error 1e-3, area 1e-2", 1e-3, 1e-2, 1e-2, (3.5e-3, 1.5e-3), 2e-2),
    ]
    print(f"\ncombined, rms over {args.draws} draws of the coherent-error signs. Columns: pulse error, pulse-area error,")
    print("phase error per pi, wrong-level preparation (total), readout; kappa without | with phase randomisation")
    print(f"  {'':28} {'p1':>6} {'area':>6} {'phase':>6} {'prep':>6} {'read':>6}   {'k(0)':>8} {'k(1)':>8} {'k(2)':>8} | {'k(0)':>8} {'k(1)':>8} {'k(2)':>8}")
    for label, p1, a, ph, pp, ro in labs:
        out = []
        for rand in (False, True):
            vals = []
            for i in range(args.draws):
                rng = np.random.default_rng(10_000 + i)
                vals.append(sorkin(p1, {1: a * rng.normal(), 2: a * rng.normal()}, {1: ph * rng.normal(), 2: ph * rng.normal()}, pp, ro, rand)[0])
            out.append(np.sqrt((np.array(vals) ** 2).mean(axis=0)))
        print(f"  {label:28} {p1:6.0e} {a:6.0e} {ph:6.0e} {sum(pp):6.0e} {ro:6.0e}   " + " ".join(f"{v:8.1e}" for v in out[0]) + " | " + " ".join(f"{v:8.1e}" for v in out[1]))


if __name__ == "__main__":
    main()
