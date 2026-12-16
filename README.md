# Adaptive MPC for a grid-forming inverter in a low-inertia microgrid

Simulation code and results for a study of grid-forming (GFM) inverter control with two adaptive model predictive control methods in an islanded renewable microgrid.

**Authors:** [Author names]

The repository holds two stages. **The extended study (`code_v4/`, `results_v4/`, `figures_v4/`) is the current one.** The first study (`code/`, `results/`, `figures/`) is kept for reference, and its identified model `results/arx_nominal.json` is still used by the extended study.

## What is simulated
A reduced-order (averaged phasor) islanded microgrid: diesel genset (swing equation, governor, turbine), PV and load with Ornstein–Uhlenbeck fluctuations, and a 0.5 MVA battery inverter in grid-forming mode (droop-based power-synchronisation control, current limit 1.1 S).

Seven outer-loop controllers run on the same GFM core:

| Controller | Description |
|---|---|
| `Droop` | Fixed P–f / Q–V droop |
| `VSG` | Droop plus virtual inertia |
| `MPC` | Offset-free ARX(3,3) model, identified offline |
| `AMPC-NS` | MPC with the model updated by recursive least squares, no supervision |
| `AMPC` | First method: AMPC-NS plus a rule-based supervisor |
| `DO-MPC` | One Kalman filter with a disturbance state, no adaptation |
| `MM-AMPC` | Second method: 15 Kalman filters over a grid of inertia and genset capacity, weighted by prediction likelihood, with disturbance estimation |

Experiments: six scenarios with 10 seeds each, 300 random microgrids, sweeps of control delay, measurement noise and PV fluctuation (30 microgrids each), an ablation of MM-AMPC (100 microgrids), and small-signal stability of the frozen models.

## Main results (from `results_v4/`)
| Frequency nadir, 300 random microgrids | Better in | Median reduction | p (Holm) |
|---|---|---|---|
| AMPC vs Droop | 100% | 16.7% | < 0.001 |
| MM-AMPC vs Droop | 100% | 20.1% | < 0.001 |
| AMPC vs MPC | 47% | −0.4% | 0.91 |
| MM-AMPC vs MPC | 89% | 3.4% | < 0.001 |
| DO-MPC vs MPC | 100% | 2.6% | < 0.001 |
| MM-AMPC vs DO-MPC | 60% | 0.8% | < 0.001 |

- Most of the nadir gain over MPC comes from the disturbance estimate. Adaptation mainly improves RoCoF: MM-AMPC is better than DO-MPC in 85% of cases, whereas DO-MPC is worse than MPC in all of them.
- For H < 2 s, AMPC gives the larger mean nadir gain over MPC (6.5% against 4.5% for MM-AMPC).
- VSG has a lower RoCoF than MM-AMPC in 69% of cases.

## Reproduce
Python 3.11 with NumPy, SciPy, pandas and matplotlib. Run the scripts from inside `code_v4`.
```
cd code_v4
python run_v4.py        # all experiments -> results_v4/runs.csv and trace_*.pkl
python analyse_v4.py    # statistics      -> results_v4/stats.json, ablation_means.json
python stability.py     # eigenvalues     -> results_v4/stability.json
python timing.py        # cycle times     -> results_v4/timing.json
python figures_v4.py    # figures 1-7
python fig_stab.py      # figure 8
```
`run_v4.py` skips rows already in `results_v4/runs.csv`. Move that file away first to rerun everything.

For the first study, run `identify.py`, `tune.py`, `run_experiments.py`, `analyse.py`, `figures.py` and `tables.py` in `code/`.

## Layout of the extended study
- `code_v4/gfm_sim.py`: plant, first-study controllers, simulation loop and metrics.
- `code_v4/mm_ampc.py`: MM-AMPC and DO-MPC.
- `code_v4/proto.py`, `proto2.py`: development checks on separate cases that are not used in the results.
- `code_v4/diag_delay.py`: diagnosis of the oscillation described below.
- `results_v4/runs.csv`: every run. `stats.txt` and `stats.json` hold the statistics.
- `results_v4/runs_adaptive_voltage.csv`: superseded runs. The first version of MM-AMPC also adapted the voltage model, which caused oscillation in some cases with a control delay of 40 ms or more. The voltage model was then fixed and all MM-AMPC runs were repeated.

## Limitations
The model is reduced-order, with one GFM unit and one aggregate genset. It includes no inner current loops, no network resonances and no fault ride-through, and it has not been validated against EMT or hardware-in-the-loop tests. Read the absolute values as comparisons between controllers on the same model. The `.pkl` files are Python pickles; load them only from a source you trust.

## License
MIT. See `LICENSE`.
