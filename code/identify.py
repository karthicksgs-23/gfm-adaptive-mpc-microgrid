"""Offline ARX identification at the nominal operating point (used by MPC and as AMPC prior)."""
import json
import numpy as np
from gfm_sim import Microgrid, NOMINAL, TS, Droop


def identify(prm=NOMINAL, T=120.0, seed=7, amp=0.02):
    mg = Microgrid(prm, seed)
    ctl = Droop()
    rng = np.random.default_rng(seed)
    n = int(T / TS)
    f = np.zeros(n); P = np.zeros(n); U = np.zeros(n)
    meas = dict(f=0.0, P=prm["P0"], Q=0.0, V=1.0)
    d = amp
    for k in range(n):
        u, E = ctl.step(meas)
        if rng.random() < 0.1:
            d = amp if rng.random() < 0.5 else -amp
        u += d
        meas = mg.step(u, E, 0.0, 0.0, 0.0)
        f[k], P[k], U[k] = meas["f"], meas["P"], u
    # u[k] is applied over [k, k+1) and f[k] is measured at the end of that interval,
    # so df[k] = f[k]-f[k-1] is driven by du[k-1] = u[k-1]-u[k-2] (one-sample delay)
    df, du = np.diff(f), np.diff(U)
    rows, y = [], []
    for k in range(4, len(df)):
        rows.append([df[k - 1], df[k - 2], df[k - 3], du[k - 1], du[k - 2], du[k - 3]])
        y.append(df[k])
    X, y = np.array(rows), np.array(y)
    theta, *_ = np.linalg.lstsq(X, y, rcond=None)
    fit = 1 - np.var(y - X @ theta) / np.var(y)
    return theta, fit


if __name__ == "__main__":
    th, fit = identify()
    print("theta", np.round(th, 5), "fit(R2 of increments)", round(fit, 3))
    json.dump(dict(theta=th.tolist(), fit=fit), open("../results/arx_nominal.json", "w"), indent=1)
