# kappa tracker

**Live results: https://lorcanconlon.github.io/born-rule-tracker/** · [how to contribute runs](https://lorcanconlon.github.io/born-rule-tracker/contribute.html)

Runs a Sorkin third-order-interference test on IBM Quantum hardware on a schedule and keeps a
running record of κ. Sized for the Open Plan (10 minutes of QPU time per 28 days).

## One-time setup

1. `./setup_env.sh` creates the environments (`./setup_env.sh ibm` for IBM only). Re-run it if the
   folder is moved.
2. Save an IBM Quantum Platform API key (create one at https://quantum.cloud.ibm.com). Run this in
   your own terminal; it prompts for the key so it is not stored in shell history:

       .venv/bin/python -c "from getpass import getpass; from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(channel='ibm_quantum_platform', token=getpass('IBM Cloud API key: '), set_as_default=True)"

   Accounts saved for the old `ibm_quantum` channel do not work.
3. `.venv/bin/python kappa_tracker.py plan` shows the backend, layout and shot plan without submitting.
4. `./install_schedule.sh` installs a daily macOS LaunchAgent (`./install_schedule.sh remove` undoes it).

## Other providers: IQM and Quandela

Each provider has its own script, environment and data folder, with the same six commands. The
daily schedule runs `tick_all.sh`, which ticks every provider; re-run `./install_schedule.sh` once
to switch the existing schedule over to it.

| Provider | Script | Environment | Data | Test |
|---|---|---|---|---|
| IBM | `kappa_tracker.py` | `.venv` | `data/` | two-qubit encoding, up to ~36 copies |
| IQM Resonance | `kappa_iqm.py` | `.venv-iqm` | `data_iqm/` | same two-qubit test, 4 copies on a 20-qubit chip (9 on 54) |
| Quandela Cloud | `kappa_quandela.py` | `.venv-quandela` | `data_quandela/` | photonic: one photon, three real paths |

Setup for either: save a token (running `plan` without one prints the exact command), then

    .venv-iqm/bin/python kappa_iqm.py plan            # or .venv-quandela/bin/python kappa_quandela.py plan
    .venv-iqm/bin/python kappa_iqm.py submit
    .venv-iqm/bin/python kappa_iqm.py collect

Neither provider reports remaining credits through its API, so the run size is set by hand in the
provider's `config.json` (`shots_per_circuit` for IQM, `samples_per_circuit` and `shifts` for
Quandela) and scheduled submissions stay off until you set `"enabled": true` there. Do one manual
`submit`, see what it cost on the provider's dashboard, then size and enable. The live calls to
both services are untested (only the simulators were available when this was written).

IQM: set `quantum_computer` in `data_iqm/config.json` to a machine your plan includes (the Resonance
dashboard lists them). Star-layout machines (Deneb, Sirius) are not supported.

Quandela: half of the light goes to a reference detector R in every circuit; the rest is split over
three modes, a closed path is swapped into a dump mode, and the paths are recombined. All 8
open/closed combinations are measured, one job each (about 13 s of QPU time per job at 2,000
samples on Belenos). P_S(d) = clicks in d / clicks in R, so no theory-supplied weights are needed
and detector efficiencies cancel in κ (in simulation a 20% imbalance leaves κ consistent with 0 at
10⁻³). Remaining systematics: the chip is reprogrammed for every configuration, multi-photon
emission (g2), and source drift. If the cloud refuses more than a few queued jobs, `submit` waits
for running ones and continues; anything left is submitted by the next `collect` or `tick`.

## Commands

| Command | What it does | Uses QPU time |
|---|---|---|
| `plan` | backend, number of copies, shot plan, expected error bar | no |
| `submit` | submit one job now | yes |
| `collect` | fetch finished jobs, update `data/history.csv` and `data/kappa_history.png` | no |
| `tick` | `collect`, then `submit` if `interval_days` have passed and nothing is pending | when due |
| `report` | recompute everything from the stored raw counts and print the table | no |
| `selftest` | whole pipeline on a simulated device with its noise model | no |

## The test

Paths are A=|00⟩, B=|01⟩, C=|10⟩ of two qubits. Seven circuits prepare the normalised restriction of
(|A⟩+|B⟩+|C⟩)/√3 to each non-empty subset S; both qubits are then read out in the X basis.
With P_S = (|S|/3)·freq(outcome | S):

    ε = P_ABC − P_AB − P_AC − P_BC + P_A + P_B + P_C
    δ = |I_AB| + |I_AC| + |I_BC|,  I_XY = P_XY − P_X − P_Y
    κ = ε/δ

Each of the four outcomes (++, −+, +−, −−) gives its own κ from the same shots; all four are stored.
The weights |S|/3 come from quantum theory, so this is a consistency test of Born's rule on the
device, with the same caveats as any gate-model Sorkin test.

Three designs (`"design"` in `data/config.json`):

- `binary`: 2 qubits per copy, one two-qubit gate in the BC and ABC circuits. Used for IQM, and for IBM
  until 14 December 2026.
- `balanced` (used for the weekly IBM run from 15 December 2026): the same test with identical physical gates
  in all seven circuits, each run in both qubit orientations; see "Balanced circuits". No extrapolation.
- `ccz`: 3 qubits per copy; the three-path state is heralded by CCZ|+++⟩ and an X measurement of a
  flag. Physical analogue of the [[8,3,2]] logical design; 8 two-qubit gates on IBM connectivity,
  so its bias is roughly ten times larger.

## Budget

Per-run budget = `allowance_seconds` × `interval_days` / `window_days` × `budget_fraction`
(600 × 7/28 × 0.95 ≈ 142 s by default), further capped by what IBM reports as remaining. The first
run on a backend uses 60% of that because per-circuit overheads are unknown; later runs use the
seconds-per-shot measured on the previous run with a 10% margin. If IBM's own estimate for a
submitted job exceeds the budget by 30%, the job is cancelled and resubmitted smaller.

With `"rotate_backends": ["ibm_fez", "ibm_kingston", "ibm_marrakesh"]` each weekly run goes to the next
device in the list, skipping any that is down, so every device is measured about every three weeks at no
extra QPU time. The running mean combines them; `history.csv` has the device of every run. Setting
`backend` overrides the rotation.

If you opt in to the 180-minute promotional allowance, raise `allowance_seconds`/`window_days`.

## Balanced circuits (`kappa_compare.py`)

The `binary` circuits use 1 to 7 pulses per pair depending on the configuration, so gate noise does not cancel
in κ. The `balanced` design replaces them with circuits (8 sx and one CZ for every configuration,
only virtual rz angles differ) and a copy with the two qubits' roles swapped, which cancels the leading effect
of imperfect reset.

`kappa_compare.py` runs both kinds interleaved in one job (`plan`/`submit --backend ibm_fez`, `collect`, `report`,
`selftest`; data in `data_compare/`). The balanced halves of its two jobs of 15 December are the first runs of
the weekly series.
A sx over-rotation common to all qubits is still first order (about 0.0013 in κ(++) per 1% in simulation).

With `"mix_configs": true` (weekly IBM run from 21 December 2026) each circuit holds all 14 variants
(7 configurations x 2 orientations) at once, spread evenly over the pairs and rotated so that every pair gets
each variant once per round. Drift between circuits and the state of the neighbours are then the same on average
for every configuration. `"layouts": ["gap", "dense"]` splits the shots between a layout with an idle qubit
between pairs (68-74 qubits) and one without (about 110 qubits, leaving out pairs with a CZ error above 1%),
interleaved in one job. The log and `results_by_layout` in `runs.jsonl` give κ for each layout; a difference
between them is crosstalk. The headline κ pools both. Mixed runs are their own series (`+mixed`).

## Website and contributed runs

`build_site.py` writes a static site to `docs/`: `index.html` (headline numbers, the record of published
tests, κ over time per provider and outcome, a table of every run, CSV downloads) and `contribute.html`
(a setup guide for other people). The daily schedule rebuilds it. It is plain files with no external
scripts, so any static host serves it; `site_config.json` can set `title`, `code_url` and `contact`.

`contribute.py export --name NAME` writes this machine's finished runs to `kappa_runs_NAME.jsonl` (raw
counts, devices and calibration data; no key or account details). `contribute.py add FILE` checks such a
file, recomputes κ from its counts and stores it in `contributions/`; those runs then appear in
`kappa_all.png` and on the site under the contributor's name and join the running mean of runs with the
same circuits and settings. The defaults in `kappa_tracker.py` are the current weekly settings, so a new
contributor's runs join the current series without editing a config.

### Publishing

The repository holds the code, the site in `docs/` (served by GitHub Pages), contributed runs in
`contributions/` and a copy of this machine's finished runs in `results/` (same layout as the working
folders, so `pair_histogram.py --data-dir results/data` works on a fresh clone). The working folders
`data*/` hold state, pending jobs and logs and are not committed, which is why a fresh clone starts with
no runs of its own. `publish.sh` refreshes `results/`, commits and pushes. The daily check calls it only
where `git config kappa.publish true` has been set, so a contributor's clone never tries to push.

## Files in `data/`

- `config.json`: settings (created with defaults on first use)
- `runs.jsonl`: one line per completed run with raw counts per copy and configuration, layout,
  calibration snapshot and QPU seconds used. Everything else is recomputed from this.
- `history.csv`: κ, σ, copy-to-copy scatter and inverse-variance running mean for each outcome
- `kappa_history.png`: the running plot
- `kappa_pairs.png` (next to the scripts): histogram of κ over the qubit pairs of one run, drawn by
  `.venv/bin/python pair_histogram.py [run_id] [--data-dir data_iqm]`
- `pending.json`, `state.json`, `failed.jsonl`, `tick.log`: bookkeeping

## Reading the numbers

- `sigma` is shot noise only. `copy_std` is the scatter of κ between qubit pairs; if it is much
  larger than a single copy's shot noise, the pairs have different biases.
- The running mean converges on the device's systematic offset, not on zero. For the binary design
  the expected offset is of the order of the two-qubit gate error.
- Readout error is the same for every configuration and cancels in ε; it only reduces δ slightly.
- `expected_bias.py` computes the κ that standard quantum mechanics plus the device's calibration-based
  noise model predicts (no sampling). On the simulated Kingston snapshot, binary design, 35 copies:
  κ(++) = −3.1×10⁻³, κ(−+) = +8×10⁻⁴, κ(+−) = −6×10⁻⁵, κ(−−) = +2.3×10⁻³. The +− outcome is nearly
  unbiased because the one two-qubit gate in BC and in ABC contribute with opposite sign; that
  cancellation assumes the two gates have equal error. The model has no coherent error, crosstalk,
  leakage or readout error. The plot shows ++ and +− by default (`plot_effect` in `config.json`).

## Twirling and which outcome to trust

- `"twirl": true` (IBM) applies Pauli twirling to the two-qubit gates and the measurement, with
  `twirl_randomizations` random frames per circuit. Twirled runs are a separate series
  (`binary+twirl`) with their own running mean and plot panels; `kappa_all.png` shows the series of
  the current setting. The first run after changing the setting uses 60% of the budget.
- The four outcomes carry three independent numbers: the ε of the four outcomes sum to zero exactly,
  because the outcome frequencies of each circuit sum to one. So κ(++) ≈ −[κ(−+) + κ(+−) + κ(−−)].
- ++ is the outcome to quote. In simulation an angle error of the two-qubit gate enters every outcome
  at second order, but single-qubit rotation errors enter all four at first order. ++ is the least
  affected when both qubits are mis-rotated in the same direction (the two contributions nearly
  cancel), which is the sign pattern of the first ibm_fez run; with independent signs it is not
  better than the others. Averaging over which physical state plays which path is the same as using
  ++, so no separate randomisation of path roles is implemented.

## Zero-noise extrapolation (IBM)

- `"zne_factors": [1, 3, 5]` adds noise-amplified copies of the circuits and extrapolates each outcome
  frequency to zero noise with a straight-line fit before κ is computed. Runs with it are a separate
  series (`+zne`); every such run also stores and reports κ from its unamplified circuits alone, so
  the two can be compared within one run.
- `"zne_mode": "all"` (default) runs every circuit as U(U⁻¹U)ᵏ, which amplifies all gate noise before
  readout: 21 circuits per round instead of 7. `"gates2q"` only repeats the two-qubit gate in BC and
  ABC (11 circuits). On the simulated Kingston device, `all` took κ(++) from −2.5×10⁻³ to
  0.0 ± 0.4×10⁻³; `gates2q` removed only a third of it.
- Not corrected: miscalibrated gate angles (U⁻¹ undoes them, so they are not amplified),
  initialisation error, leakage, and crosstalk between copies. Readout error cancels in ε anyway.
- `predict_422.py` and `predict_832.py` are simulations of the test inside the [[4,2,2]] and [[8,3,2]]
  codes; see their docstrings.

## Published results and other platforms

- `published_kappa.csv` lists the published three-path tests since 2010 (value, quoted uncertainty and
  its type, normalisation, source). `combined_plot.py` draws the rows with `plot = 1` in the top panel
  of `kappa_all.png`, with each provider's running mean for the outcome to quote (++ or d0). Only
  δ-normalised κ values are plotted; rows with another normalisation or no quoted value stay in the
  file with `plot = 0`. To add a result, add a row; `dx`, `dy` place its label in points.
- `predict_qutrit.py` simulates the test in three levels of one atom or ion, with two-level pulses
  and no two-qubit gate. κ responds at first order to pulse-area error (about 0.7 × the fractional
  error) because an imperfect π pulse leaves amplitude outside the path subspace; averaging the
  unobservable phase of the hub-free states over 0 and π makes outcome 0 second order.
- The same holds for the two-qubit design here: κ(++) is first order in single-qubit over-rotation
  (rms about 2.3 × the fractional error, random sign per qubit) and second order only in the ZZ error
  of the two-qubit gate. The transpiler also merges the preparation and readout rotations, so the
  readout is not physically identical between configurations.
