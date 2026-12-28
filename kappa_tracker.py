#!/usr/bin/env python3
"""
kappa_tracker.py - a recurring Sorkin (third-order interference) test on IBM Quantum hardware.

What one run does
-----------------
Three "paths" are three basis states of two qubits (a, b):  A=|00>, B=|01>, C=|10>.
For each of the 7 non-empty subsets S the normalised restriction of (|A>+|B>+|C>)/sqrt(3) to S is
prepared, both qubits are measured in the X basis, and with weights w_S = |S|/3

    P_S(E)  = w_S * freq(E | S)
    eps     = P_ABC - P_AB - P_AC - P_BC + P_A + P_B + P_C
    delta   = |I_AB| + |I_AC| + |I_BC|,   I_XY = P_XY - P_X - P_Y
    kappa   = eps / delta          (Born's rule: kappa = 0)

Each of the four X-basis outcomes E in {++, -+, +-, --} gives its own kappa from the same shots.
Many disjoint copies of the two-qubit test run in parallel on one processor; shots are sized to a
QPU-time budget so that the Open Plan allowance (10 min per 28 days) is used but not exceeded.

Designs
-------
binary : two qubits per copy; the three-path state is prepared with one controlled-Hadamard.
ccz    : three qubits per copy (a - b - flag on a line); the three-path state is heralded by
         CCZ|+++> followed by an X measurement of the flag. This is the physical-qubit analogue
         of the [[8,3,2]] logical design. It costs many more two-qubit gates on IBM connectivity.

Commands
--------
plan      show the backend, layout and shot plan; submits nothing
submit    build the circuits and submit one job; record it as pending
collect   fetch finished jobs, compute kappa, update history.csv and kappa_history.png
tick      collect, then submit if `interval_days` have passed (this is what the scheduler runs)
report    rebuild history.csv / the plot from stored raw counts and print the table
selftest  run the whole pipeline offline on a simulated IBM device (needs qiskit-aer)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONFIGS = ["A", "B", "C", "AB", "AC", "BC", "ABC"]
WEIGHT = {s: len(s) / 3 for s in CONFIGS}
SIGN = {1: 1.0, 2: -1.0, 3: 1.0}
# outcome index = a + 2*b where a, b are the measured bits of the two data qubits (0 means "+")
EFFECTS = ["++", "-+", "+-", "--"]
STRIDE = {"binary": 2, "balanced": 2, "ccz": 3}
PATH_BITS = {"A": (0, 0), "B": (0, 1), "C": (1, 0)}

DEFAULT_CONFIG = {
    "backend": None,            # null = pick the least busy on the first submit, then keep it
    "rotate_backends": ["ibm_fez", "ibm_kingston", "ibm_marrakesh"],  # null = one device; ["ibm_fez", "ibm_kingston", "ibm_marrakesh"]: each submission goes to the next
                                # one in the list after the last used, skipping any that is down; "backend" overrides it
    "design": "balanced",       # "binary", "balanced" (same gates in every circuit, qubit roles swapped half the time) or "ccz"
    "interval_days": 7,         # how often `tick` submits
    "allowance_seconds": 600,   # Open Plan: 10 minutes ...
    "window_days": 28,          # ... per 28 days
    "budget_fraction": 0.95,    # fraction of the pro-rata allowance to aim for
    "mix_configs": True,        # balanced design only: each circuit holds all configurations, spread over the pairs and
                                # rotated, so drift and neighbours are the same on average for every configuration
    "layouts": ["gap", "dense"],  # with mix_configs, e.g. ["gap", "dense"]: shots are split between a layout with an idle
                                # qubit between pairs and one without; null = only the layout given by "spacing"
    "spacing": 1,               # 1 = leave at least one idle qubit between copies, 0 = pack tightly
    "max_copies": None,         # null = as many as fit
    "rounds": 3,                # the 7 circuits are repeated this many times in shuffled order
    "rep_delay": None,          # seconds; null = backend default
    "twirl": True,              # Pauli twirling of two-qubit gates and measurement (kept as a separate series)
    "twirl_randomizations": 32, # random Pauli frames per circuit when twirl is on
    "zne_factors": None,        # e.g. [1, 3, 5]: also run noise-amplified circuits (3x, 5x) and extrapolate to
                                # zero noise (binary design only; a separate series)
    "zne_mode": "all",          # "all": every circuit as U (U^-1 U)^k, amplifying all gate noise before readout;
                                # "gates2q": only the two-qubit gate in BC and ABC is repeated
    "max_execution_time": None, # hard cap in seconds passed to IBM; null = not set
    "account_name": None,       # name of a saved qiskit-ibm-runtime account; null = default
    "instance": None,           # IBM Cloud instance CRN or name; null = account default
    "plot_effect": ["++", "+-"],  # X-basis outcomes to plot; the first is the headline in logs and tables
}


# ----------------------------------------------------------------------------- small utilities
def plot_effects(cfg: dict) -> list:
    pe = cfg.get("plot_effect") or ["++"]
    pe = [pe] if isinstance(pe, str) else list(pe)
    return [e for e in pe if e in EFFECTS] or ["++"]


def now_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso(t: dt.datetime) -> str:
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def read_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text())
    return default


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def load_config(data_dir: Path) -> dict:
    path = data_dir / "config.json"
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(read_json(path, {}))
    if not path.exists():
        write_json(path, cfg)
    return cfg


def log(msg: str) -> None:
    print(f"[{iso(now_utc())}] {msg}", flush=True)


# ----------------------------------------------------------------------------- analysis
ZNE_CONFIGS = {"gates2q": ["BC", "ABC"],   # the only circuits of the binary design that contain a two-qubit gate
               "all": list(CONFIGS)}


def zne_spec(cfg: dict):
    """None, or (factors, amplified configurations, mode) from a config or run record."""
    f = zne_factors(cfg)
    mode = cfg.get("zne_mode") or "gates2q"       # runs recorded before zne_mode existed used gates2q
    return (f, ZNE_CONFIGS[mode], mode) if f else None


def zne_factors(cfg: dict) -> list:
    """Validated gate-repetition factors from a config or run record; [] when extrapolation is off."""
    f = cfg.get("zne_factors") or []
    if cfg.get("design", "binary") != "binary" or len(f) < 2:
        return []
    f = [int(x) for x in f]
    if f[0] != 1 or any(x % 2 == 0 or x < 1 for x in f) or sorted(set(f)) != f:
        raise ValueError("zne_factors must be increasing odd integers starting with 1, e.g. [1, 3, 5]")
    return f


def circuit_labels(zne=None) -> list:
    """The 7 configurations, then the noise-amplified copies 'BC@3', 'ABC@3', 'BC@5', ..."""
    return CONFIGS + ([f"{c}@{f}" for f in zne[0][1:] for c in zne[1]] if zne else [])


def job_labels(design: str, zne=None) -> list:
    """Circuits of one round. "balanced" runs every configuration in both orientations; "ABC~" has the qubits swapped."""
    return CONFIGS + [f"{c}~" for c in CONFIGS] if design == "balanced" else circuit_labels(zne)


def zne_coefficients(factors: list) -> np.ndarray:
    """Weights of the straight-line least-squares extrapolation to factor 0."""
    x = np.asarray(factors, dtype=float)
    return 1 / len(x) - x.mean() * (x - x.mean()) / ((x - x.mean()) ** 2).sum()


def _nan_result() -> dict:
    return {e: {"kappa": math.nan, "sigma": math.nan, "eps": math.nan, "delta": math.nan} for e in EFFECTS}


def sorkin(counts, zne=None) -> dict:
    """counts: array (7, 4), rows in CONFIGS order, columns in EFFECTS order; with `zne` (see zne_spec), rows
    in circuit_labels(zne) order, and the amplified configurations' frequencies are extrapolated to zero noise.

    Returns {effect: {"kappa", "sigma", "eps", "delta"}} with first-order binomial error bars."""
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(axis=1)
    if (n <= 0).any():
        return _nan_result()
    p = counts / n[:, None]
    pvar = p * (1 - p) / n[:, None]
    if zne:
        factors = zne[0]
        labels, coef = circuit_labels(zne), zne_coefficients(factors)
        if len(counts) != len(labels):
            return _nan_result()
        for c in zne[1]:
            rows = [labels.index(c if f == 1 else f"{c}@{f}") for f in factors]
            i = CONFIGS.index(c)
            p[i], pvar[i] = (coef[:, None] * p[rows]).sum(axis=0), (coef[:, None] ** 2 * pvar[rows]).sum(axis=0)
    p, pvar = p[: len(CONFIGS)], pvar[: len(CONFIGS)]
    out = {}
    w = np.array([WEIGHT[s] for s in CONFIGS])[:, None]
    sg = np.array([SIGN[len(s)] for s in CONFIGS])[:, None]
    big_p = w * p
    var = w**2 * pvar
    eps = (sg * big_p).sum(axis=0)
    ix = {s: i for i, s in enumerate(CONFIGS)}
    delta = sum(np.abs(big_p[ix[x + y]] - big_p[ix[x]] - big_p[ix[y]]) for x, y in ("AB", "AC", "BC"))
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = eps / delta
        sigma = np.sqrt(var.sum(axis=0)) / delta
    for k, e in enumerate(EFFECTS):
        out[e] = {"kappa": float(kappa[k]), "sigma": float(sigma[k]), "eps": float(eps[k]), "delta": float(delta[k])}
    return out


def ideal_distribution(config: str) -> np.ndarray:
    """Born-rule outcome distribution (EFFECTS order) for a noiseless device."""
    amp = {"A": (1, 1, 1, 1), "B": (1, 1, -1, -1), "C": (1, -1, 1, -1)}  # <E|path>*2 for E in EFFECTS order
    a = sum(np.array(amp[ch], float) for ch in config) / 2 / math.sqrt(len(config))
    return a**2


def analyse_run(counts, zne=None) -> dict:
    """counts: (copies, circuits, 4). Pooled kappa per effect plus the scatter between copies."""
    counts = np.asarray(counts)
    pooled = sorkin(counts.sum(axis=0), zne)
    per_copy = [sorkin(c, zne) for c in counts]
    res = {}
    for e in EFFECTS:
        ks = np.array([pc[e]["kappa"] for pc in per_copy])
        ks = ks[np.isfinite(ks)]
        res[e] = dict(pooled[e])
        res[e]["copy_mean"] = float(ks.mean()) if ks.size else math.nan
        res[e]["copy_std"] = float(ks.std(ddof=1)) if ks.size > 1 else math.nan
        res[e]["copy_sem"] = float(ks.std(ddof=1) / math.sqrt(ks.size)) if ks.size > 1 else math.nan
        res[e]["copy_kappa"] = [float(pc[e]["kappa"]) for pc in per_copy]
    return res


# ----------------------------------------------------------------------------- circuits
def prep_circuit(config: str, design: str):
    """Logical test circuit on local qubits (a=0, b=1[, flag=2]) with measurement."""
    from qiskit import QuantumCircuit

    n = STRIDE[design]
    qc = QuantumCircuit(n, n)
    a, b = 0, 1
    if config == "B":
        qc.x(b)
    elif config == "C":
        qc.x(a)
    elif config == "AB":
        qc.h(b)
    elif config == "AC":
        qc.h(a)
    elif config == "BC":
        qc.h(a)
        qc.cx(a, b)
        qc.x(b)
    elif config == "ABC":
        if design == "binary":
            qc.ry(2 * math.asin(1 / math.sqrt(3)), a)  # sqrt(2/3)|0> + sqrt(1/3)|1>
            qc.x(a)
            qc.ch(a, b)                                # Hadamard on b when a = 0
            qc.x(a)
        else:
            qc.h([0, 1, 2])
            qc.ccz(0, 1, 2)
            qc.h(2)                                    # flag = 0 heralds |00>+|01>+|10>
    qc.h(a)
    qc.h(b)                                            # fixed X-basis readout for every configuration
    qc.measure(range(n), range(n))
    return qc


def balanced_layers(config: str):
    """Single-qubit unitaries ((a1, b1), (a2, b2)) around one CZ that prepare the state and rotate to the X basis."""
    m = np.zeros((2, 2))
    for ch in config:
        m[PATH_BITS[ch]] = 1 / math.sqrt(len(config))
    u, s, vh = np.linalg.svd(m)
    t = math.atan2(s[1], s[0])
    ry = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    h = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    return (ry, h), (h @ u, h @ vh.T @ h)


def balanced_circuit(config: str, swapped: bool):
    from qiskit import QuantumCircuit
    from qiskit.synthesis import OneQubitEulerDecomposer

    euler = OneQubitEulerDecomposer("U3")
    a, b = (1, 0) if swapped else (0, 1)
    qc = QuantumCircuit(2, 2)
    for k, layer in enumerate(balanced_layers(config)):
        if k:
            qc.cz(a, b)
        for q, u in zip((a, b), layer):
            th, ph, lam = euler.angles(u.astype(complex))
            qc.rz(lam, q), qc.sx(q), qc.rz(th + math.pi, q), qc.sx(q), qc.rz(ph + math.pi, q)
    qc.measure([a, b], [0, 1])  # classical bits hold the logical a, b in both orientations
    return qc


def two_qubit_gate(backend) -> str:
    for g in ("cz", "ecr", "cx"):
        if g in backend.target.operation_names:
            return g
    raise RuntimeError("backend has no cz/ecr/cx gate")


def local_subcircuit(config: str, design: str, backend):
    """Transpile one copy onto a line of 2 or 3 qubits in the backend's basis gates."""
    from qiskit import transpile
    from qiskit.transpiler import CouplingMap

    n = STRIDE[design]
    basis = [g for g in ("cz", "ecr", "cx", "rz", "sx", "x") if g in backend.target.operation_names]
    line = [(i, i + 1) for i in range(n - 1)]
    cmap = CouplingMap(line + [(j, i) for i, j in line])
    return transpile(prep_circuit(config, design), basis_gates=basis, coupling_map=cmap,
                     initial_layout=list(range(n)), optimization_level=3, seed_transpiler=11)


def fold_gates(sub, gate: str, factor: int):
    """Repeat every `gate` (self-inverse) `factor` times; barriers stop the repeats from being cancelled."""
    out = sub.copy_empty_like()
    for inst in sub.data:
        out.append(inst)
        if inst.operation.name == gate:
            for _ in range(factor - 1):
                out.barrier(*inst.qubits)
                out.append(inst)
    return out


def fold_all(sub, factor: int):
    """U -> U (U^-1 U)^k for everything before the measurements, written in the same basis gates, so that
    all gate noise (one- and two-qubit) is amplified `factor` times. Barriers stop the pairs from being cancelled."""
    ops = [i for i in sub.data if i.operation.name != "measure"]
    meas = [i for i in sub.data if i.operation.name == "measure"]
    out = sub.copy_empty_like()
    for i in ops:
        out.append(i)
    for _ in range((factor - 1) // 2):
        out.barrier()
        for i in reversed(ops):
            name, q = i.operation.name, list(i.qubits)
            if name == "rz":
                out.rz(-i.operation.params[0], q[0])
            elif name == "sx":                      # sx^-1 = rz(pi) sx rz(pi) up to a global phase
                out.rz(math.pi, q[0]), out.sx(q[0]), out.rz(math.pi, q[0])
            elif name in ("x", "cz", "ecr", "cx"):  # self-inverse
                out.append(i)
            elif name != "barrier":
                raise RuntimeError(f"cannot invert gate {name}")
        out.barrier()
        for i in ops:
            out.append(i)
    for i in meas:
        out.append(i)
    return out


def device_circuits(backend, design: str, copies: list, zne=None) -> dict:
    """One full-width ISA circuit per configuration, hosting every copy in parallel."""
    from qiskit import QuantumCircuit
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    n, s = backend.num_qubits, STRIDE[design]
    # level 0 for the balanced design: optimising would remove pulses from the simpler configurations
    pm = generate_preset_pass_manager(optimization_level=0 if design == "balanced" else 1, backend=backend,
                                      initial_layout=list(range(n)), routing_method="none")
    out = {}
    for config in job_labels(design, zne):
        base, _, fac = config.partition("@")
        if design == "balanced":
            sub = balanced_circuit(config.rstrip("~"), config.endswith("~"))
        else:
            sub = local_subcircuit(base, design, backend)
        if fac:
            sub = fold_all(sub, int(fac)) if zne[2] == "all" else fold_gates(sub, two_qubit_gate(backend), int(fac))
        qc = QuantumCircuit(n, s * len(copies))
        for j, phys in enumerate(copies):
            qc.compose(sub, qubits=list(phys), clbits=[s * j + k for k in range(s)], inplace=True)
        isa = pm.run(qc)
        isa.name = f"kappa_{design}_{config}"
        out[config] = isa
    return out


def gate_counts(circuits: dict, backend, n_copies: int) -> dict:
    g = two_qubit_gate(backend)
    return {c: circuits[c].count_ops().get(g, 0) // max(n_copies, 1) for c in circuits}


# ----------------------------------------------------------------------------- layout
def device_graph(backend):
    target = backend.target
    g = two_qubit_gate(backend)
    edge_err = {}
    for qargs, props in target[g].items():
        err = None if props is None else props.error
        if err is None or not (err < 0.5):  # IBM flags unusable gates with error 1
            continue
        key = tuple(sorted(qargs))
        edge_err[key] = min(err, edge_err.get(key, 1.0))
    ro_err = {}
    for q in range(backend.num_qubits):
        props = target["measure"].get((q,))
        err = None if props is None else props.error
        ro_err[q] = err if (err is not None and err < 0.5) else None
    nbrs = {q: set() for q in range(backend.num_qubits)}
    for u, v in edge_err:
        nbrs[u].add(v)
        nbrs[v].add(u)
    return edge_err, ro_err, nbrs


def choose_copies(backend, design: str, spacing: int = 1, max_copies=None,
                  max_edge_err: float = 0.02, max_ro_err: float = 0.1) -> list:
    """Greedy choice of the best disjoint (and, with spacing=1, non-adjacent) pairs or line-triples."""
    edge_err, ro_err, nbrs = device_graph(backend)
    ok_q = {q for q, e in ro_err.items() if e is not None and e <= max_ro_err}
    good = {e: err for e, err in edge_err.items() if err <= max_edge_err and e[0] in ok_q and e[1] in ok_q}

    def e_err(u, v):
        return good.get(tuple(sorted((u, v))))

    cands = []
    if STRIDE[design] == 2:
        for (u, v), err in good.items():
            cands.append((err + 0.1 * (ro_err[u] + ro_err[v]), (u, v)))
    else:  # a - b - flag on a line, b in the middle
        for b in ok_q:
            for a in nbrs[b]:
                for f in nbrs[b]:
                    if a == f or e_err(a, b) is None or e_err(b, f) is None:
                        continue
                    score = e_err(a, b) + e_err(b, f) + 0.1 * (ro_err[a] + ro_err[b] + ro_err[f])
                    cands.append((score, (a, b, f)))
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


def calibration_snapshot(backend, design: str, copies: list) -> dict:
    edge_err, ro_err, _ = device_graph(backend)
    e_list, r_list = [], []
    for qs in copies:
        for u, v in zip(qs[:-1], qs[1:]):
            e_list.append(edge_err.get(tuple(sorted((u, v))), math.nan))
        r_list += [ro_err[q] for q in qs if ro_err[q] is not None]
    return {"two_qubit_gate": two_qubit_gate(backend),
            "median_2q_err": float(np.nanmedian(e_list)), "max_2q_err": float(np.nanmax(e_list)),
            "median_readout_err": float(np.median(r_list)), "edge_err": [float(x) for x in e_list]}


def mixed_layouts(cfg: dict) -> list:
    """Layout names of a mixed run, or [] when every circuit holds a single configuration."""
    if cfg.get("design") != "balanced" or not cfg.get("mix_configs"):
        return []
    names = list(cfg.get("layouts") or ["gap" if cfg.get("spacing", 1) else "dense"])
    if not names or len(set(names)) != len(names) or not set(names) <= {"gap", "dense"}:
        raise ValueError('layouts must be a list of "gap" and/or "dense"')
    return names


def mixed_schedule(pairs: dict, rounds: int, rng) -> dict:
    """{circuit name: (layout, [index into job_labels("balanced") for every pair])}, in execution order.

    In one round of one layout every pair gets each of the 14 circuits once, and at any moment the 14 are spread
    evenly over the pairs. The order of the configurations and the pairs' offsets are redrawn every round."""
    nl = len(job_labels("balanced"))
    out = {}
    for r in range(rounds):
        block = []
        for name, copies in pairs.items():
            perm, offset = list(range(nl)), [j % nl for j in range(len(copies))]
            rng.shuffle(perm), rng.shuffle(offset)
            block += [(f"{name}:{r}:{k}", (name, [perm[(o + k) % nl] for o in offset])) for k in range(nl)]
        rng.shuffle(block)
        out.update(block)
    return out


def mixed_circuits(backend, pairs: dict, schedule: dict) -> dict:
    from qiskit import QuantumCircuit
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    pm = generate_preset_pass_manager(optimization_level=0, backend=backend,
                                      initial_layout=list(range(backend.num_qubits)), routing_method="none")
    subs = [balanced_circuit(c.rstrip("~"), c.endswith("~")) for c in job_labels("balanced")]
    out = {}
    for name, (layout, assigned) in schedule.items():
        qc = QuantumCircuit(backend.num_qubits, 2 * len(pairs[layout]))
        for j, (phys, i) in enumerate(zip(pairs[layout], assigned)):
            qc.compose(subs[i], qubits=list(phys), clbits=[2 * j, 2 * j + 1], inplace=True)
        out[name] = pm.run(qc)
        out[name].name = "kappa_" + name.replace(":", "_")
    for layout in pairs:
        gates = {tuple(sorted((g, n) for g, n in out[c].count_ops().items() if g != "rz")) for c in out if schedule[c][0] == layout}
        if len(gates) != 1:
            raise RuntimeError("balanced circuits do not all have the same physical gates")
    return out


# ----------------------------------------------------------------------------- IBM service
def get_service(cfg: dict):
    from qiskit_ibm_runtime import QiskitRuntimeService

    kwargs = {}
    if cfg.get("account_name"):
        kwargs["name"] = cfg["account_name"]
    if cfg.get("instance"):
        kwargs["instance"] = cfg["instance"]
    try:
        return QiskitRuntimeService(**kwargs)
    except Exception as exc:
        if type(exc).__name__ != "AccountNotFoundError":
            raise
        sys.exit("No saved IBM Quantum Platform account was found. Accounts saved for the old 'ibm_quantum' "
                 "channel no longer work.\nCreate an API key at https://quantum.cloud.ibm.com and save it once, "
                 "in your own terminal, with:\n  .venv/bin/python -c \"from getpass import getpass; "
                 "from qiskit_ibm_runtime import QiskitRuntimeService as S; "
                 "S.save_account(channel='ibm_quantum_platform', token=getpass('IBM Cloud API key: '), "
                 "set_as_default=True)\"")


def rotation_order(names: list, last) -> list:
    """The backends to try for the next run, starting with the one after `last`."""
    i = names.index(last) + 1 if last in names else 0
    return names[i:] + names[:i]


def get_backend(service, cfg: dict, state: dict):
    if cfg.get("rotate_backends") and not cfg.get("backend"):
        for name in rotation_order(list(cfg["rotate_backends"]), state.get("backend")):
            try:
                backend = service.backend(name)
                status = backend.status()
                if status.operational and status.status_msg == "active":
                    return backend
                log(f"backend {name} is not accepting runs ({status.status_msg}); trying the next one")
            except Exception as exc:
                log(f"backend {name} unavailable ({type(exc).__name__}); trying the next one")
        raise RuntimeError("none of the backends in rotate_backends is available; the next tick will try again")
    name = cfg.get("backend") or state.get("backend")
    if name:
        try:
            return service.backend(name)
        except Exception as exc:  # retired or not in this plan any more
            log(f"backend {name} unavailable ({type(exc).__name__}); falling back to least busy")
    return service.least_busy(min_num_qubits=20, operational=True, simulator=False)


def remaining_seconds(service):
    """Remaining QPU seconds in the current usage window, if the API reports it."""
    try:
        usage = service.usage()
    except Exception as exc:
        return None, {"error": f"{type(exc).__name__}: {exc}"}
    rem = None
    if isinstance(usage, dict):
        for key in ("usage_remaining_seconds", "remaining_seconds"):
            if isinstance(usage.get(key), (int, float)):
                rem = float(usage[key])
                break
        if rem is None:
            lim, used = usage.get("usage_limit_seconds"), usage.get("usage_consumed_seconds")
            if isinstance(lim, (int, float)) and isinstance(used, (int, float)):
                rem = float(lim) - float(used)
    return rem, usage


def default_rep_delay(backend):
    for getter in (lambda: backend.default_rep_delay, lambda: backend.configuration().default_rep_delay):
        try:
            val = getter()
            if val:
                return float(val)
        except Exception:
            pass
    return 250e-6


def backend_limits(backend):
    max_shots, max_circ = 100_000, 300
    try:
        conf = backend.configuration()
        max_shots = int(getattr(conf, "max_shots", max_shots) or max_shots)
        max_circ = int(getattr(conf, "max_experiments", max_circ) or max_circ)
    except Exception:
        pass
    return max_shots, max_circ


def shot_plan(cfg: dict, state: dict, backend, budget_s: float) -> dict:
    """Turn a QPU-time budget into (rounds, shots per circuit)."""
    rep = cfg.get("rep_delay") or default_rep_delay(backend)
    measured = state.get("sec_per_shot", {}).get(backend.name)
    if measured:
        sec_per_shot, safety, basis = measured, 0.9, "measured on the previous run"
    else:  # first run on this backend: per-circuit overheads are unknown, so stay well inside
        sec_per_shot, safety, basis = rep + 10e-6, 0.6, "estimated from rep_delay (first run, 60% of budget)"
    if cfg.get("rep_delay") and measured and state.get("rep_delay_used", {}).get(backend.name) not in (None, cfg["rep_delay"]):
        sec_per_shot, safety, basis = rep + 10e-6, 0.6, "rep_delay changed; re-estimating"
    if measured and bool(state.get("twirl_used", {}).get(backend.name, False)) != bool(cfg.get("twirl")):
        sec_per_shot, safety, basis = max(measured, rep + 10e-6), 0.6, "twirling setting changed; 60% of budget until re-measured"
    max_shots, max_circ = backend_limits(backend)
    total = int(budget_s * safety / sec_per_shot)
    rounds = max(1, int(cfg["rounds"]))
    nc = len(job_labels(cfg["design"], zne_spec(cfg))) * max(1, len(mixed_layouts(cfg)))
    shots = total // (nc * rounds)
    if shots > max_shots:
        rounds = min(max_circ // nc, math.ceil(total / (nc * max_shots)))
        shots = min(max_shots, total // (nc * rounds))
    return {"rounds": rounds, "shots_per_circuit": int(shots), "total_shots": int(shots * rounds * nc),
            "circuits_per_round": nc, "sec_per_shot": sec_per_shot, "basis": basis, "rep_delay": rep,
            "expected_seconds": shots * rounds * nc * sec_per_shot}


def run_budget(cfg: dict, service) -> tuple:
    budget = cfg["allowance_seconds"] * cfg["interval_days"] / cfg["window_days"] * cfg["budget_fraction"]
    rem, usage = (None, None) if service is None else remaining_seconds(service)
    if rem is not None:
        budget = min(budget, max(rem - 5.0, 0.0))
    return budget, rem, usage


# ----------------------------------------------------------------------------- submit / collect
def build_job(backend, cfg: dict, state: dict, budget_s: float, shots_override=None, rng_seed=None) -> dict:
    design = cfg["design"]
    layouts = mixed_layouts(cfg)
    if layouts:
        # without the idle gap, pairs with a poor two-qubit gate would be let in: keep those out
        pairs = {name: choose_copies(backend, design, 1 if name == "gap" else 0, cfg["max_copies"],
                                     max_edge_err=0.02 if name == "gap" else 0.01) for name in layouts}
        if not all(pairs.values()):
            raise RuntimeError("no usable qubit groups found on this backend")
        plan = shot_plan(cfg, state, backend, budget_s)
        if shots_override:
            plan["shots_per_circuit"] = int(shots_override)
            plan["total_shots"] = int(shots_override) * plan["rounds"] * plan["circuits_per_round"]
        schedule = mixed_schedule(pairs, plan["rounds"], random.Random(rng_seed))
        copies = [c for name in layouts for c in pairs[name]]
        return {"design": design, "copies": copies, "circuits": mixed_circuits(backend, pairs, schedule), "plan": plan,
                "order": list(schedule), "zne": None, "zne_factors": [], "zne_mode": None,
                "copy_layout": [name for name in layouts for _ in pairs[name]], "schedule": list(schedule.values()),
                "calibration": calibration_snapshot(backend, design, copies),
                "two_qubit_gates_per_copy": {c: 1 for c in CONFIGS}}
    copies = choose_copies(backend, design, cfg["spacing"], cfg["max_copies"])
    if not copies:
        raise RuntimeError("no usable qubit groups found on this backend")
    zne = zne_spec(cfg)
    labels = job_labels(design, zne)
    circuits = device_circuits(backend, design, copies, zne)
    if design == "balanced" and len({tuple(sorted((g, n) for g, n in c.count_ops().items() if g != "rz")) for c in circuits.values()}) != 1:
        raise RuntimeError("balanced circuits do not all have the same physical gates")
    plan = shot_plan(cfg, state, backend, budget_s)
    if shots_override:
        plan["shots_per_circuit"] = int(shots_override)
        plan["total_shots"] = int(shots_override) * plan["rounds"] * len(labels)
    rng = random.Random(rng_seed)
    order = []
    for _ in range(plan["rounds"]):
        block = list(labels)
        rng.shuffle(block)
        order += block
    return {"design": design, "copies": copies, "circuits": circuits, "plan": plan, "order": order,
            "zne": zne, "zne_factors": zne[0] if zne else [], "zne_mode": zne[2] if zne else None,
            "calibration": calibration_snapshot(backend, design, copies),
            "two_qubit_gates_per_copy": gate_counts(circuits, backend, len(copies))}


def make_sampler(backend, cfg: dict, plan: dict, local: bool):
    from qiskit_ibm_runtime import SamplerV2

    sampler = SamplerV2(mode=backend)
    if not local:
        sampler.options.environment.job_tags = ["kappa-tracker"]
        if cfg.get("rep_delay"):
            sampler.options.execution.rep_delay = float(cfg["rep_delay"])
        if cfg.get("twirl"):
            sampler.options.twirling.enable_gates = True
            sampler.options.twirling.enable_measure = True
            sampler.options.twirling.num_randomizations = int(cfg.get("twirl_randomizations") or 32)
        if cfg.get("max_execution_time"):
            sampler.options.max_execution_time = int(cfg["max_execution_time"])
    return sampler


def unpack_bits(bitarray) -> np.ndarray:
    """(shots, num_bits) array of 0/1 with column k = classical bit k."""
    arr = np.asarray(bitarray.array)
    arr = arr.reshape(-1, arr.shape[-1])
    return np.unpackbits(arr, axis=1)[:, ::-1][:, : bitarray.num_bits]


def counts_from_result(result, order: list, design: str, n_copies: int, zne=None):
    """Returns counts (copies, circuits, 4), circuits in job_labels order, and herald stats
    (copies, 2) = [accepted, total] for ABC."""
    s = STRIDE[design]
    labels = job_labels(design, zne)
    counts = np.zeros((n_copies, len(labels), 4), dtype=np.int64)
    herald = np.zeros((n_copies, 2), dtype=np.int64)
    for pub, config in zip(result, order):
        bits = unpack_bits(pub.data.c)[:, : s * n_copies].reshape(-1, n_copies, s)
        outcome = bits[:, :, 0].astype(np.int64) + 2 * bits[:, :, 1]
        ci = labels.index(config)
        for j in range(n_copies):
            col = outcome[:, j]
            if design == "ccz" and config == "ABC":
                keep = bits[:, j, 2] == 0
                herald[j] += (int(keep.sum()), int(keep.size))
                col = col[keep]
            counts[j, ci] += np.bincount(col, minlength=4)
    return counts, herald


def counts_from_mixed(result, schedule: list, copy_layout: list) -> np.ndarray:
    """(pairs, 14, 4) counts of a mixed run; pairs of all layouts in the order of copy_layout."""
    counts = np.zeros((len(copy_layout), len(job_labels("balanced")), 4), dtype=np.int64)
    where = {name: [i for i, x in enumerate(copy_layout) if x == name] for name in set(copy_layout)}
    for pub, (layout, assigned) in zip(result, schedule, strict=True):
        n = len(where[layout])
        bits = unpack_bits(pub.data.c)[:, : 2 * n].reshape(-1, n, 2)
        outcome = bits[:, :, 0].astype(np.int64) + 2 * bits[:, :, 1]
        for j, (i, label) in enumerate(zip(where[layout], assigned, strict=True)):
            counts[i, label] += np.bincount(outcome[:, j], minlength=4)
    return counts


def decode(result, spec: dict):
    """Counts and herald statistics of a finished job; `spec` is a job specification or a pending record."""
    if spec.get("schedule"):
        return counts_from_mixed(result, spec["schedule"], spec["copy_layout"]), np.zeros((len(spec["copies"]), 2), dtype=np.int64)
    return counts_from_result(result, spec["order"], spec["design"], len(spec["copies"]), zne_spec(spec))


def finish_run(data_dir: Path, meta: dict, counts, herald, usage_s, completed_at: str) -> dict:
    zne = zne_spec(meta)
    record = dict(meta)
    if meta["design"] == "balanced":  # kappa uses both orientations together; each one is kept as a diagnostic
        both = np.asarray(counts)
        direct, swapped = both[:, : len(CONFIGS)], both[:, len(CONFIGS) :]
        counts = direct + swapped
        record["counts_by_orientation"] = [direct.tolist(), swapped.tolist()]
        record["results_by_orientation"] = [analyse_run(direct), analyse_run(swapped)]
    results = analyse_run(counts, zne)
    if meta.get("copy_layout"):
        tag = np.array(meta["copy_layout"])
        record["results_by_layout"] = {name: analyse_run(np.asarray(counts)[tag == name]) for name in dict.fromkeys(meta["copy_layout"])}
    record.update({"completed_at": completed_at, "usage_seconds": usage_s,
                   "counts": np.asarray(counts).tolist(), "herald": np.asarray(herald).tolist(),
                   "results": results})
    if zne:  # the same run without extrapolation, from the unamplified circuits only
        record["results_unmitigated"] = analyse_run(np.asarray(counts)[:, : len(CONFIGS)])
    with (data_dir / "runs.jsonl").open("a") as fh:
        fh.write(json.dumps(record) + "\n")
    return record


def cmd_submit(args, cfg, data_dir, state) -> bool:
    service = get_service(cfg)
    backend = get_backend(service, cfg, state)
    budget, rem, _ = run_budget(cfg, service)
    if rem is not None:
        log(f"allowance remaining in this window: {rem:.0f} s")
    if budget < 15:
        log(f"budget for this run is only {budget:.0f} s; not submitting")
        return False
    job_spec = build_job(backend, cfg, state, budget)
    plan = job_spec["plan"]
    sampler = make_sampler(backend, cfg, plan, local=False)
    pubs = [job_spec["circuits"][c] for c in job_spec["order"]]
    job = sampler.run(pubs, shots=plan["shots_per_circuit"])
    est = None
    try:
        info = job.usage_estimation
        info = info() if callable(info) else info
        est = float(info.get("quantum_seconds")) if isinstance(info, dict) and info.get("quantum_seconds") else None
    except Exception:
        pass
    if est and est > 1.3 * budget:  # IBM's own estimate says the plan is too big: scale down once
        log(f"IBM estimates {est:.0f} s for a {budget:.0f} s budget; cancelling and resubmitting smaller")
        job.cancel()
        scaled = max(100, int(plan["shots_per_circuit"] * 0.9 * budget / est))
        plan["shots_per_circuit"], plan["total_shots"] = scaled, scaled * len(pubs)
        job = sampler.run(pubs, shots=scaled)
        est = None
    meta = {"run_id": job.job_id(), "submitted_at": iso(now_utc()), "backend": backend.name,
            "design": job_spec["design"], "copies": job_spec["copies"], "order": job_spec["order"],
            "shots_per_circuit": plan["shots_per_circuit"], "rounds": plan["rounds"],
            "rep_delay": plan["rep_delay"], "twirl": bool(cfg.get("twirl")),
            "zne_factors": job_spec["zne_factors"], "zne_mode": job_spec["zne_mode"], "budget_seconds": budget,
            "ibm_estimate_seconds": est, "calibration": job_spec["calibration"],
            "two_qubit_gates_per_copy": job_spec["two_qubit_gates_per_copy"]}
    if job_spec.get("schedule"):
        meta.update(copy_layout=job_spec["copy_layout"], schedule=job_spec["schedule"])
    pending = read_json(data_dir / "pending.json", [])
    pending.append(meta)
    write_json(data_dir / "pending.json", pending)
    state["backend"] = backend.name
    state["last_submit"] = meta["submitted_at"]
    write_json(data_dir / "state.json", state)
    log(f"submitted {meta['run_id']} to {backend.name}: {len(job_spec['copies'])} copies x "
        f"{plan['shots_per_circuit']} shots x {len(pubs)} circuits "
        f"(~{plan['expected_seconds']:.0f} s of a {budget:.0f} s budget; {plan['basis']})")
    return True


def cmd_collect(args, cfg, data_dir, state) -> int:
    pending = read_json(data_dir / "pending.json", [])
    if not pending:
        if args.command == "collect":
            runs = load_runs(data_dir)
            print("nothing to collect: no run is pending"
                  + (f" (last run collected {runs[-1]['completed_at']}; `report` prints the table)" if runs else ""))
        return 0
    service = get_service(cfg)
    still, done = [], 0
    for meta in pending:
        try:
            job = service.job(meta["run_id"])
            status = job.status()
            status = status if isinstance(status, str) else getattr(status, "name", str(status))
        except Exception as exc:
            log(f"could not query {meta['run_id']}: {type(exc).__name__}: {exc}")
            still.append(meta)
            continue
        if status == "DONE":
            result = job.result()
            counts, herald = decode(result, meta)
            usage_s, completed = None, iso(now_utc())
            try:
                usage_s = float(job.usage())
            except Exception:
                pass
            try:
                ts = job.metrics().get("timestamps", {})
                if ts.get("finished"):
                    completed = iso(dt.datetime.fromisoformat(ts["finished"].replace("Z", "+00:00")))
            except Exception:
                pass
            rec = finish_run(data_dir, meta, counts, herald, usage_s, completed)
            total = meta["shots_per_circuit"] * len(meta["order"])
            if usage_s and total:
                state.setdefault("sec_per_shot", {})[meta["backend"]] = usage_s / total
                state.setdefault("rep_delay_used", {})[meta["backend"]] = cfg.get("rep_delay")
                state.setdefault("twirl_used", {})[meta["backend"]] = bool(meta.get("twirl"))
                write_json(data_dir / "state.json", state)
            head = plot_effects(cfg)[0]
            e = rec["results"][head]
            raw = rec.get("results_unmitigated", {}).get(head)
            log(f"collected {meta['run_id']}: kappa({head}) = {e['kappa']:+.2e} +/- {e['sigma']:.1e}"
                + (f" (without extrapolation {raw['kappa']:+.2e} +/- {raw['sigma']:.1e})" if raw else "")
                + (f", used {usage_s:.0f} s" if usage_s else ""))
            for name, res in rec.get("results_by_layout", {}).items():
                log(f"  {name} layout ({rec['copy_layout'].count(name)} pairs): "
                    + "  ".join(f"{x} {res[x]['kappa']:+.4f} +/- {res[x]['sigma']:.4f}" for x in EFFECTS))
            done += 1
        elif status in ("ERROR", "CANCELLED"):
            msg = ""
            try:
                msg = job.error_message() or ""
            except Exception:
                pass
            with (data_dir / "failed.jsonl").open("a") as fh:
                fh.write(json.dumps({**meta, "status": status, "error": msg}) + "\n")
            log(f"job {meta['run_id']} ended as {status}: {msg[:200]}")
        else:
            log(f"job {meta['run_id']} is {status}")
            still.append(meta)
    write_json(data_dir / "pending.json", still)
    if done:
        cmd_report(args, cfg, data_dir, state, quiet=True)
    return done


def cmd_tick(args, cfg, data_dir, state) -> None:
    cmd_collect(args, cfg, data_dir, state)
    if read_json(data_dir / "pending.json", []):
        log("a job is still pending; not submitting another")
        return
    last = state.get("last_submit")
    if last and (now_utc() - parse_iso(last)).total_seconds() < cfg["interval_days"] * 86400 - 3600:
        due = parse_iso(last) + dt.timedelta(days=cfg["interval_days"])
        log(f"next submission due {iso(due)}")
        return
    cmd_submit(args, cfg, data_dir, state)


def cmd_plan(args, cfg, data_dir, state) -> None:
    service = get_service(cfg)
    backend = get_backend(service, cfg, state)
    budget, rem, usage = run_budget(cfg, service)
    job_spec = build_job(backend, cfg, state, budget)
    plan, cal = job_spec["plan"], job_spec["calibration"]
    k = len(job_spec["copies"])
    layouts = job_spec.get("copy_layout") or []
    per_cfg = plan["shots_per_circuit"] * plan["rounds"] * k  # each pair runs in its own layout's circuits only
    print(f"backend            {backend.name} ({backend.num_qubits} qubits)")
    print(f"usage API          {json.dumps(usage, default=str)[:400]}")
    print(f"remaining          {'unknown' if rem is None else f'{rem:.0f} s'}")
    print(f"budget this run    {budget:.0f} s")
    print(f"twirling           {'on, %d randomizations per circuit' % int(cfg.get('twirl_randomizations') or 32) if cfg.get('twirl') else 'off'}")
    print(f"design             {job_spec['design']}  ({STRIDE[job_spec['design']]} qubits per copy, spacing {cfg['spacing']})")
    print(f"copies             {k}" + (" = " + " + ".join(f"{layouts.count(x)} {x}" for x in dict.fromkeys(layouts))
                                       + ", configurations mixed within each circuit" if layouts else ""))
    print(f"2q gates per copy  {job_spec['two_qubit_gates_per_copy']}")
    print(f"median 2q error    {cal['median_2q_err']:.2e}   median readout error {cal['median_readout_err']:.2e}")
    zne = job_spec["zne"]
    what = {"all": "all gates before readout, every circuit", "gates2q": "the two-qubit gate in BC and ABC"}
    print(f"extrapolation      {'noise amplified x' + str(zne[0]) + ' on ' + what[zne[2]] + '; straight-line fit to zero' if zne else 'off'}")
    print(f"shot plan          {plan['rounds']} rounds x {plan['circuits_per_round']} circuits x {plan['shots_per_circuit']} shots"
          f" = {plan['total_shots']} device shots, ~{plan['expected_seconds']:.0f} s ({plan['basis']})")
    print(f"statistics         {per_cfg:.2e} copy-shots per circuit")
    if job_spec["design"] == "balanced":  # two orientations are added together
        per_cfg *= 2
    ideal = np.array([ideal_distribution(c.split("@")[0]) for c in circuit_labels(zne)])
    exp = sorkin(ideal * per_cfg, zne)
    print(f"expected sigma     kappa(++) ~ {exp['++']['sigma']:.1e}   kappa(+-) ~ {exp['+-']['sigma']:.1e}"
          f"   (shot noise only, ideal device)")


# ----------------------------------------------------------------------------- history and plot
def load_runs(data_dir: Path) -> list:
    path = data_dir / "runs.jsonl"
    if not path.exists():
        return []
    runs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    runs.sort(key=lambda r: r["completed_at"])
    return runs


def series_name(run: dict) -> str:
    """Runs with Pauli twirling, and runs with zero-noise extrapolation, are tracked as their own series."""
    return run["design"] + ("+mixed" if run.get("schedule") else "") + ("+twirl" if run.get("twirl") else "") + ("+zne" if zne_factors(run) else "")


def history_rows(runs: list) -> list:
    rows, acc = [], {}
    for r in runs:
        counts = np.asarray(r["counts"])
        res = analyse_run(counts, zne_spec(r))  # recomputed from raw counts every time
        row = {"run_id": r["run_id"], "completed_at": r["completed_at"], "backend": r["backend"],
               "design": series_name(r), "copies": len(r["copies"]),
               "copy_shots_per_config": int(counts.sum(axis=(0, 2)).mean()),
               "zne_factors": " ".join(str(f) for f in zne_factors(r)),
               "usage_seconds": r.get("usage_seconds"),
               "median_2q_err": r["calibration"]["median_2q_err"],
               "median_readout_err": r["calibration"]["median_readout_err"]}
        if r["design"] == "ccz":
            h = np.asarray(r["herald"]).sum(axis=0)
            row["herald_rate"] = float(h[0] / h[1]) if h[1] else math.nan
        for e in EFFECTS:
            k, s = res[e]["kappa"], res[e]["sigma"]
            row[f"kappa{e}"], row[f"sigma{e}"], row[f"copy_std{e}"] = k, s, res[e]["copy_std"]
            sw, swk = acc.get((row["design"], e), (0.0, 0.0))
            if math.isfinite(k) and math.isfinite(s) and s > 0:
                sw, swk = sw + 1 / s**2, swk + k / s**2
            acc[(row["design"], e)] = (sw, swk)
            row[f"running_mean{e}"] = swk / sw if sw else math.nan
            row[f"running_sigma{e}"] = 1 / math.sqrt(sw) if sw else math.nan
        rows.append(row)
    return rows


def write_history_csv(rows: list, path: Path) -> None:
    if not rows:
        return
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def make_plot(rows: list, path: Path, effects: list, outcome_fmt: str = "outcome |{}⟩") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
    s_run, s_mean = "#2a78d6", "#eb6834"  # categorical slots 1 and 2
    panels = [(d, e) for d in sorted({r["design"] for r in rows}) for e in effects]
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 3.9 * len(panels)), squeeze=False, facecolor=surface)
    for ax, (design, effect) in zip(axes[:, 0], panels):
        sub = [r for r in rows if r["design"] == design]
        x = [parse_iso(r["completed_at"]) for r in sub]
        y = np.array([r[f"kappa{effect}"] for r in sub])
        s = np.array([r[f"sigma{effect}"] for r in sub])
        m = np.array([r[f"running_mean{effect}"] for r in sub])
        ms = np.array([r[f"running_sigma{effect}"] for r in sub])
        span = np.nanmax(np.abs(np.concatenate([y - s, y + s, [0.0]]))) * 1.25 or 1e-3
        expo = int(math.floor(math.log10(span)))  # plot in units of 10^expo so no offset text is needed
        unit = 10.0**expo
        ax.set_facecolor(surface)
        ax.set_axisbelow(True)
        ax.axhline(0, color=ink2, lw=1.1, zorder=1)
        if len(x) > 1:  # with one run the running mean is that run: one series, so no legend
            ax.fill_between(x, (m - ms) / unit, (m + ms) / unit, color=s_mean, alpha=0.18, lw=0, zorder=2)
            ax.plot(x, m / unit, color=s_mean, lw=2, zorder=3, label="running mean, ±1σ band")
        ax.errorbar(x, y / unit, yerr=s / unit, fmt="o", ms=6.5, color=s_run, ecolor=s_run, elinewidth=1.3,
                    capsize=0, markeredgecolor=surface, markeredgewidth=1.5, zorder=4, label="single run, ±1σ")
        ax.set_ylim(-span / unit, span / unit)
        if len(x) == 1:
            ax.set_xlim(x[0] - dt.timedelta(days=3), x[0] + dt.timedelta(days=3))
        backends = ", ".join(sorted({r["backend"] for r in sub}))
        ax.set_title(f"Sorkin κ over time: {design} design, {outcome_fmt.format(effect)}, {backends}",
                     loc="left", color=ink, fontsize=12, pad=24)
        ax.text(0, 1.025, f"{len(sub)} run{'s' if len(sub) != 1 else ''}; running mean "
                          f"{m[-1]:+.2e} ± {ms[-1]:.1e} (statistical only); Born's rule predicts 0",
                transform=ax.transAxes, color=ink2, fontsize=9.5, va="bottom")
        ax.set_ylabel(f"κ  (units of 10$^{{{expo}}}$)", color=ink2, fontsize=9.5)
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        loc = mdates.AutoDateLocator(minticks=3, maxticks=8)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        ax.grid(axis="y", color=grid, lw=0.8, zorder=0)
        ax.tick_params(colors=ink2, length=0, labelsize=9.5)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        if len(x) > 1:
            leg = ax.legend(loc="upper right", frameon=False, fontsize=9.5, handlelength=1.6)
            for t in leg.get_texts():
                t.set_color(ink2)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=surface)
    plt.close(fig)


def cmd_report(args, cfg, data_dir, state, quiet=False) -> None:
    runs = load_runs(data_dir)
    if not runs:
        if not quiet:
            print("no completed runs yet")
        return
    rows = history_rows(runs)
    write_history_csv(rows, data_dir / "history.csv")
    make_plot(rows, data_dir / "kappa_history.png", plot_effects(cfg))
    if quiet:
        return
    e = plot_effects(cfg)[0]
    print(f"{'completed (UTC)':20} {'backend':14} {'design':7} {'copies':>6} {'shots/cfg':>10} "
          f"{'kappa'+e:>11} {'sigma':>8} {'copy std':>9} {'running mean':>13} {'± ':>8}")
    for r in rows:
        print(f"{r['completed_at']:20} {r['backend']:14} {r['design']:7} {r['copies']:6d} "
              f"{r['copy_shots_per_config']:10.2e} {r['kappa'+e]:+11.2e} {r['sigma'+e]:8.1e} "
              f"{r['copy_std'+e]:9.1e} {r['running_mean'+e]:+13.2e} {r['running_sigma'+e]:8.1e}")
    last = rows[-1]
    print("\nlatest run, all four outcomes:")
    for eff in EFFECTS:
        print(f"  kappa({eff}) = {last['kappa'+eff]:+.2e} +/- {last['sigma'+eff]:.1e}"
              f"   running mean {last['running_mean'+eff]:+.2e} +/- {last['running_sigma'+eff]:.1e}")
    if zne_factors(runs[-1]):
        raw = analyse_run(np.asarray(runs[-1]["counts"])[:, : len(CONFIGS)])
        print("\nlatest run without extrapolation (unrepeated circuits only):")
        for eff in EFFECTS:
            print(f"  kappa({eff}) = {raw[eff]['kappa']:+.2e} +/- {raw[eff]['sigma']:.1e}")
    print(f"\nwrote {data_dir / 'history.csv'} and {data_dir / 'kappa_history.png'}")


# ----------------------------------------------------------------------------- offline self-test
def cmd_selftest(args, cfg, data_dir, state) -> None:
    """Full pipeline on a simulated IBM device with its calibration-based noise model."""
    import qiskit_ibm_runtime.fake_provider as fp

    # 1. estimator check on exact probabilities, with and without an injected third-order term
    big = 10**12
    exact = np.array([ideal_distribution(c) for c in CONFIGS])
    k0 = sorkin(exact * big)
    assert all(abs(k0[e]["kappa"]) < 1e-9 for e in EFFECTS), k0
    bumped = exact.copy()
    bumped[CONFIGS.index("ABC")] += np.array([1e-3, -1e-3, 0, 0])
    k1 = sorkin(bumped * big)
    assert abs(k1["++"]["kappa"] - 1e-3 / k0["++"]["delta"]) < 1e-9, k1
    print("estimator check passed: kappa = 0 for Born-rule probabilities, eps/delta for an injected term")

    backend = getattr(fp, args.fake)()
    for design in (["binary", "balanced", "ccz"] if args.design == "both" else [args.design]):
        c = dict(cfg, design=design, max_copies=args.copies,
                 zne_factors=[1, 3, 5] if args.zne and design == "binary" else None, zne_mode=args.zne or "all")
        full = choose_copies(backend, design, c["spacing"], None)
        tight = choose_copies(backend, design, 0, None)
        job_spec = build_job(backend, c, {}, budget_s=100.0, shots_override=args.shots, rng_seed=1)
        k = len(job_spec["copies"])
        print(f"\n[{design}] {backend.name}: {len(full)} copies fit with spacing 1, {len(tight)} with spacing 0;"
              f" simulating {k}")
        print(f"[{design}] two-qubit gates per copy: {job_spec['two_qubit_gates_per_copy']}")
        sampler = make_sampler(backend, c, job_spec["plan"], local=True)
        pubs = [job_spec["circuits"][cc] for cc in job_spec["order"]]
        result = sampler.run(pubs, shots=job_spec["plan"]["shots_per_circuit"]).result()
        counts, herald = decode(result, {**job_spec, "design": design})
        pooled = counts.sum(axis=0)
        if design == "balanced":  # per pair and orientation, so a wrong pair-to-configuration map cannot hide
            each = counts / counts.sum(axis=2, keepdims=True)
            want = np.array([ideal_distribution(c.rstrip("~")) for c in job_labels(design)])
            print(f"[{design}] largest deviation of any single pair in either orientation: {np.abs(each - want).max():.3f}")
            assert np.abs(each - want).max() < 0.15, "a pair was decoded with the wrong configuration"
        freq = pooled / pooled.sum(axis=1, keepdims=True)
        worst = max(float(np.abs(freq[i] - ideal_distribution(cc)).max()) for i, cc in enumerate(CONFIGS))
        print(f"[{design}] largest deviation of any outcome frequency from the ideal value: {worst:.3f}")
        assert worst < 0.12, "outcome frequencies are far from ideal: bit ordering or circuit bug"
        meta = {"run_id": f"selftest-{design}-{iso(now_utc())}", "submitted_at": iso(now_utc()),
                "backend": backend.name, "design": design, "copies": job_spec["copies"],
                "order": job_spec["order"], "shots_per_circuit": job_spec["plan"]["shots_per_circuit"],
                "rounds": job_spec["plan"]["rounds"], "rep_delay": None, "twirl": False,
                "zne_factors": job_spec["zne_factors"], "zne_mode": job_spec["zne_mode"],
                "budget_seconds": None, "ibm_estimate_seconds": None,
                "calibration": job_spec["calibration"],
                "two_qubit_gates_per_copy": job_spec["two_qubit_gates_per_copy"]}
        if job_spec.get("schedule"):
            meta.update(copy_layout=job_spec["copy_layout"], schedule=job_spec["schedule"])
        rec = finish_run(data_dir, meta, counts, herald, None, iso(now_utc()))
        if design == "ccz":
            h = herald.sum(axis=0)
            print(f"[{design}] herald rate {h[0] / h[1]:.3f} (ideal 0.75)")
        for e in EFFECTS:
            r = rec["results"][e]
            raw = rec.get("results_unmitigated", {}).get(e)
            print(f"[{design}] kappa({e}) = {r['kappa']:+.2e} +/- {r['sigma']:.1e}   (copy scatter {r['copy_std']:.1e})"
                  + (f"   without extrapolation {raw['kappa']:+.2e} +/- {raw['sigma']:.1e}" if raw else ""))
    cmd_report(args, cfg, data_dir, state)


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "submit", "collect", "tick", "report", "selftest"])
    ap.add_argument("--data-dir", default=None, help="where config, raw counts and the plot live (default: ./data)")
    ap.add_argument("--design", default=None, choices=["binary", "balanced", "ccz", "both"],
                    help="override config (selftest accepts 'both', which runs all three)")
    ap.add_argument("--backend", default=None, help="override the backend in config.json")
    ap.add_argument("--fake", default="FakeKingston", help="selftest: fake backend class name")
    ap.add_argument("--copies", type=int, default=4, help="selftest: number of copies to simulate")
    ap.add_argument("--zne", default=None, choices=["all", "gates2q"],
                    help="selftest: include zero-noise extrapolation (factors 1, 3, 5) in this mode")
    ap.add_argument("--shots", type=int, default=20000, help="selftest: shots per circuit")
    args = ap.parse_args(argv)

    default_dir = "data_selftest" if args.command == "selftest" else "data"
    data_dir = Path(args.data_dir) if args.data_dir else HERE / default_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(data_dir)
    if args.design and args.command != "selftest":
        if args.design == "both":
            ap.error("'both' is only for selftest; a run uses one design")
        cfg["design"] = args.design
    if args.command == "selftest" and not args.design:
        args.design = "both"
    if args.backend:
        cfg["backend"] = args.backend
    state = read_json(data_dir / "state.json", {})
    {"plan": cmd_plan, "submit": cmd_submit, "collect": cmd_collect, "tick": cmd_tick,
     "report": cmd_report, "selftest": cmd_selftest}[args.command](args, cfg, data_dir, state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
