# Hegselmann–Krause dynamics with stubborn agents on networks

Python code for the computations reported in the manuscript *Hegselmann–Krause Dynamics with Stubborn Agents on Networks* (M. Boudourides). The model: synchronous Hegselmann–Krause averaging on a fixed undirected graph, where stubborn agents have confidence bound 0 and all other agents share a common bound σ.

All computations that involve critical edges (pairs at distance exactly σ) or switching of the interaction graph use exact rational arithmetic (`fractions.Fraction`), since rounding destroys ties at distance σ. All scripts use fixed random seeds. Section and table numbers refer to the manuscript.

## Interactive simulator

An interactive browser simulator of the dynamics, covering the examples of the manuscript and larger networks, is at
https://mboudour.github.io/Hegselmann_Krause_with_stubborn_agents_networks/ (source: `docs/index.html`). It shows each run side by side in opinion space and on the fixed graph layout, with play, step and scrub controls.

## Requirements

Python 3.10 or later and the packages in `requirements.txt` (`pygraphviz` needs the Graphviz system library).

```
pip install -r requirements.txt
```

Run each script from the repository root, e.g. `python3 hk_examples.py`. Several scripts import helper functions from `hk_critical_edges.py` and `hk_balanced_2d.py`, so keep all files in one folder.

## Scripts behind the manuscript

| Manuscript item | Script | Notes |
|---|---|---|
| Examples 7.1, 7.2, 7.4 | `hk_examples.py` | exact checks of every number in the examples |
| Example 7.5 | `hk_heterogeneous_counterexamples.py` | exact re-verification of the counterexamples of Hegarty–Ognissanti–Wedin (arXiv:2610.03229) and Etesami–Touri (arXiv:2610.20783), with the endpoint agents made stubborn |
| Figures 1 and 2 | `hk_figures.py` | writes `figures/fig_limit_structure.pdf` and `figures/fig_convergence.pdf`; the d = 2 run is certified frozen and its exact limit is computed from the terminal affine piece |
| Table 2, rows 1–2 (energy inequality; heterogeneous bounds) | `hk_stubborn_check.py` | floating point |
| Table 2, row 3 (critical edges at the limit, d = 1) | `hk_critical_edges.py` | also provides `step`, `frozen_limit`, `solve_exact` used elsewhere |
| Table 2, row 4 (monotonicity of active edges) | `hk_uu_vs_us.py` | 55,000 attempts, about 6 minutes |
| Table 2, row 5 (balanced limits, d = 1) | `hk_balanced_search.py` | |
| Table 2, row 6 (Lemma 5.8 identity, d = 2) | `hk_local_identity.py` | |
| Table 2, row 7 (balanced limits, d = 2, with freezing certificates) | `hk_certify_2d.py` | about 4 minutes; writes `hk_certificates_2d.json` |

## Simulation experiments

`hk_simulations.py` runs the factorial experiment on networks with n = 200 agents and mean degree about 8: three network models (Erdős–Rényi, redrawn until connected; Watts–Strogatz with rewiring probability 0.1; Barabási–Albert with 4 links per new node), confidence bounds σ ∈ {0.1, 0.2, 0.3}, 0, 5, 10 or 20 % stubborn agents placed at the highest-degree nodes or at random nodes, half of them at opinion 0 and half at 1, regular opinions uniform on [0, 1], and seeds 1–100 for every setting (6,300 runs; about 2 minutes on two cores).

```
python3 hk_simulations.py --out simulations --runs 100 --workers 2
python3 hk_simulation_figures.py --summary simulations/hk_sim_summary.csv --out simulations
```

Each run stops when freezing of the interaction graph is certified: every 10 steps the script computes the limit `y` of the affine piece in use (harmonic extensions of the stubborn opinions on trapped components, closed-degree-weighted means on free components) and checks that the pattern of `y` is the current pattern and that every edge length at `y` differs from σ by more than twice the sup distance between the current state and `y`. The freezing time is the last step at which the interaction graph changed. After certification each run continues for 500 steps to check that the pattern stays fixed and the distance to `y` does not grow.

| File | Contents |
|---|---|
| `simulations/hk_sim_runs.csv` | one row per run: setting, seed, freezing time, steps run, number of groups (components of the frozen interaction graph among regular agents), share of regular agents in trapped components, number of distinct limit opinions, standard deviation of the regular limit opinions, certificate margin, result of the 500-step check |
| `simulations/hk_sim_summary.csv` | means per setting with 95 % percentile-bootstrap intervals (2,000 resamples, seed 0) |
| `simulations/fig_freezing_time.png`, `fig_groups.png`, `fig_spread.png` | the three figures of the simulation section |

## Certificate data

`hk_certificates_2d.json` contains one record for each of the 144 runs of `hk_certify_2d.py`: the graph, the stubborn set, the final time `T`, the time of the last observed change, the exact state `x_T`, the fixed point `y` of the affine piece in use at time `T`, the bound `rbar` (an upper bound for max_i ‖x_i(T) − y_i‖), the state and squared length at `y` of every edge, whether the invariance certificate holds, and whether the candidate limit `y` has a critical edge. All numbers are exact rationals written as strings.

The certificate: if every edge lies on the same side of σ at `y` as in the current pattern, with margin larger than 2·`rbar`, then the ball of radius `rbar` about `y` is invariant under the current affine piece and lies in the region where the update uses that piece, so the interaction graph is constant from time `T` on.

## Exploratory scripts

These were used while developing the results and are not cited for numbers in the manuscript. Some use time budgets rather than fixed trial counts, so their counts can vary between machines.

| Script | Purpose |
|---|---|
| `hk_adversarial.py` | planted ties at distance σ on small graphs; exact re-runs of the worst cases |
| `hk_capture.py`, `hk_capture_large.py`, `hk_capture_followup.py` | tests of edge monotonicity (an edge that switches on never switches off), which fails |
| `hk_perron_coeff.py` | spectral decomposition of the gap along critical edges after freezing |
| `hk_stress.py` | perturbations along negative eigenvectors next to a stubborn agent at distance σ |
| `hk_balanced_2d.py` | time-budgeted search for balanced configurations in d = 2; superseded by `hk_certify_2d.py` |
| `hk_square_2d.py` | an agent at the centre of four stubborn agents at distance σ |

## Stopping rules and a check of a published study

`hk_audit_glass2021.py` reruns the design of Glass and Glass (2021), *Social Influence of Competing Groups and Leaders in Opinion Dynamics*, Computational Economics 58(3), doi:10.1007/s10614-020-10049-7: HK dynamics on a complete population of 200 regular agents with two stubborn groups (opinions 1 and 0, group sizes as averaging weights). Each run is stopped by their rule (no opinion changes by more than 1e-5 in one step) and the followers (agents within 1e-3 of a group's opinion) are counted; the run is then continued until the exact stopping test certifies the final interaction pattern, and the followers are counted again at the exact limit.

- `simulations/audit/glass_audit_summary.csv`: Figure 1 design, group sizes 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 100, 200, confidence bounds 0.2, 0.3, 0.4, 0.5, 200 runs per cell (156,800 runs).
- `simulations/audit/glass_fig3_lines.csv`: Figure 3 lines at confidence bound 0.5, 1,000 runs per point.
- `hk_audit_figure.py` draws `simulations/audit/fig_glass_audit.png` from the summary.
- `hk_worst_case.py` checks the construction showing that no tolerance and no fixed horizon is safe in general.

Run `python hk_audit_glass2021.py`, then `python hk_audit_figure.py` (about 10 minutes in all on a laptop).
