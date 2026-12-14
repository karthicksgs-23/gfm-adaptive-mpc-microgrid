# Adaptive MPC for a grid-forming inverter in a low-inertia microgrid

Simulation code and results for a book chapter on grid-forming (GFM) inverter control with adaptive model predictive control (AMPC) in an islanded renewable microgrid.

**Authors:** [Author names]

## What is simulated
- Reduced-order (averaged phasor) islanded microgrid: diesel genset (swing equation, governor, turbine), PV and load with Ornstein–Uhlenbeck fluctuations, and a 0.5 MVA battery inverter in grid-forming mode (droop-based power-synchronisation control, current limit 1.1 S).
- Five outer-loop controllers on the same GFM core:
  - `Droop`: fixed P–f / Q–V droop.
  - `VSG`: droop plus virtual inertia.
  - `MPC`: offset-free velocity-form ARX(3,3) model, identified offline, solved as a box-constrained least-squares problem (SciPy BVLS).
  - `AMPC-NS`: MPC with the ARX model updated online by recursive least squares, without supervision.
  - `AMPC`: as AMPC-NS, plus a rule-based supervisory agent (event freeze, model-stability guard, inertia-based RoCoF weight scheduling).
- Five scenarios (nominal, low inertia, weak coupling, PV cloud, genset trip), 10 seeds each, and a 100-case Monte Carlo study over random microgrid parameters.

## Main results (from `results/`)
| Comparison (100 random microgrids) | Result |
|---|---|
| AMPC vs Droop / VSG, frequency nadir | better in 100% of cases, median reduction 16.9% / 16.5% |
| AMPC vs fixed-model MPC, nadir | tie overall (49% of cases, p = 0.78); +6.7% for H < 2 s, −3.2% for H > 3.5 s |
| AMPC vs fixed-model MPC, RoCoF | lower in 74% of cases (p = 8×10⁻⁸) |
| AMPC vs AMPC-NS (supervisor ablation), nadir | better in 94% of cases |

## Reproduce
Python 3.11 with NumPy, SciPy, pandas and matplotlib.
```
cd code
python identify.py          # nominal ARX model        -> results/arx_nominal.json
python tune.py              # tuning at nominal point  -> results/tuning_*.csv / .json
python run_experiments.py   # scenarios + Monte Carlo  -> results/*_runs.csv, traces_seed1.pkl (~9 min, 8 processes)
python analyse.py           # summary statistics and Wilcoxon tests
python figures.py           # figures/*.png, results/mc_bands.json
python tables.py            # results/tables.json
python diag_s4.py           # PV-cloud diagnosis (bias of the RLS inertia estimate)
python quicktest.py S2      # single-scenario check of all controllers
```

## Layout
- `code/gfm_sim.py`: plant model, controllers, simulation loop and metrics.
- `results/`: every run (`scenario_runs.csv`, `montecarlo_runs.csv`), summaries and the seed-1 time series.
- `figures/`: figures used in the chapter.

## Limitations
The model is reduced-order, with one GFM unit and one aggregate genset. It includes no inner current loops, no network resonances and no fault ride-through, and it has not been validated against EMT or hardware-in-the-loop tests. Read the absolute values as comparisons between controllers on the same model.

## License
MIT. See `LICENSE`.
