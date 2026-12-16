"""
Second method: multiple-model adaptive MPC with disturbance estimation (MM-AMPC).

A bank of grey-box models covers a grid of inertia H and genset capacity Ssg. Each model has a
Kalman filter with state x = [f, Pv, Pm, P, d]; d is the unknown power imbalance (random walk).
Bayesian model probabilities come from the filter innovations. MPC uses the probability-weighted
parameters and state, so power fluctuations are explained by d and not by a wrong inertia.

DO-MPC is the ablation: one filter at the nominal parameters (disturbance estimate, no adaptation).
Only plate data are used as prior knowledge (R, Tg, Tt, D at nominal value); H and Ssg are learnt.
"""
import time
import numpy as np
from scipy.linalg import expm
from scipy.optimize import lsq_linear
from gfm_sim import (NOMINAL, KP_PSC, WB, TS, MB, N_H, VoltageMPC)

NX = 5
H_GRID = np.array([1.0, 1.5, 2.2, 3.2, 4.5])
S_GRID = np.array([0.25, 0.45, 0.65])


def grey_model(H, Ssg, p=NOMINAL, tau_p=0.025):
    """Discrete model x+ = A x + B u at the controller sample time."""
    Ac = np.zeros((NX, NX)); Bc = np.zeros((NX, 1))
    Ac[0, [0, 2, 3, 4]] = np.array([-p["D"], 1.0, 1.0, 1.0]) / (2 * H)
    Ac[1, 0] = -Ssg / p["R"] / p["Tg"]; Ac[1, 1] = -1 / p["Tg"]
    Ac[2, 1] = 1 / p["Tt"]; Ac[2, 2] = -1 / p["Tt"]
    Ac[3, 0] = -1 / (KP_PSC * tau_p); Ac[3, 3] = -1 / tau_p; Bc[3, 0] = 1 / tau_p
    M = np.zeros((NX + 1, NX + 1)); M[:NX, :NX] = Ac; M[:NX, NX:] = Bc
    E = expm(M * TS)
    return E[:NX, :NX], E[:NX, NX]


class MMAMPC:
    tauJ = 0.0

    def __init__(self, adaptive=True, S=0.5, P0=0.1, q_f=1 / 0.004 ** 2, q_r=0.2 / 0.01 ** 2,
                 r_s=1 / 0.06 ** 2, r_d=1 / 0.16 ** 2, q_d=2.5e-3, sched=3.0, r_fm=2e-5, r_pm=3e-3,
                 forget=0.98, dither=0.004, seed=0, name=None):
        self.name = name or ("MM-AMPC" if adaptive else "DO-MPC")
        self.adaptive, self.S, self.P0 = adaptive, S, P0
        self.q_f, self.q_r, self.r_s, self.r_d = q_f, q_r, r_s, r_d
        self.sched = sched if adaptive else 1.0
        self.forget, self.dither = forget, dither if adaptive else 0.0
        grid = [(h, s) for h in H_GRID for s in S_GRID] if adaptive else [(NOMINAL["H"], NOMINAL["Ssg"])]
        self.grid = np.array(grid)
        self.nm = len(grid)
        mods = [grey_model(h, s) for h, s in grid]
        self.A = np.array([m[0] for m in mods]); self.B = np.array([m[1] for m in mods])
        self.C = np.zeros((2, NX)); self.C[0, 0] = 1; self.C[1, 3] = 1
        self.Q = np.diag([(5e-6) ** 2, 1e-8, 1e-8, (3e-3) ** 2, q_d ** 2])
        self.R = np.diag([r_fm ** 2, r_pm ** 2])
        self.x = np.zeros((self.nm, NX))
        self.Pk = np.tile(np.diag([1e-8, 1e-4, 1e-4, 1e-4, 1e-3]), (self.nm, 1, 1))
        self.logw = np.zeros(self.nm); self.w = np.full(self.nm, 1 / self.nm)
        # Voltage model kept fixed: its online update gave no benefit and oscillated with >= 40 ms delay (diag_delay.py)
        self.qv_ctrl = VoltageMPC(adaptive=False)
        self.u = 0.0
        self.rng = np.random.default_rng(seed + 991); self.dith = 0.0
        self.solve_times, self.step_times = [], []
        self.H_hat, self.d_hat = [], []
        self.cache = {}

    def filt(self, y):
        A, B = self.A, self.B
        x = np.einsum("mij,mj->mi", A, self.x) + B * self.u
        P = A @ self.Pk @ A.transpose(0, 2, 1) + self.Q
        Sinn = P[:, [0, 3]][:, :, [0, 3]] + self.R
        e = y - x[:, [0, 3]]
        Si = np.linalg.inv(Sinn)
        K = P[:, :, [0, 3]] @ Si
        self.x = x + np.einsum("mij,mj->mi", K, e)
        self.Pk = P - K @ P[:, [0, 3], :]
        if self.adaptive:
            d2 = np.einsum("mi,mij,mj->m", e, Si, e)
            # Student-t likelihood: a load step is an outlier for every model and changes the weights little
            ll = -0.5 * np.log(np.linalg.det(Sinn)) - 0.5 * (4 + 2) * np.log1p(d2 / 4)
            self.logw = self.forget * self.logw + ll
            self.logw -= self.logw.max()
            w = np.exp(self.logw) + 1e-4
            self.w = w / w.sum()

    def pred(self, H, Ssg):
        key = (round(H, 2), round(Ssg, 2))
        if key not in self.cache:
            A, B = grey_model(*key)
            Phi = np.zeros((N_H, NX)); h = np.zeros(N_H); Ak = np.eye(NX)
            for i in range(N_H):
                h[i] = (Ak @ B)[0]; Ak = A @ Ak; Phi[i] = Ak[0]
            i, j = np.indices((N_H, N_H))
            self.cache[key] = Phi, np.where(i >= j, h[np.clip(i - j, 0, None)], 0.0) @ MB
        return self.cache[key]

    def solve(self, meas, xh, Hh, Sh):
        Phi, G = self.pred(Hh, Sh)
        F0 = Phi @ xh; N = N_H
        Dm = np.eye(N) - np.eye(N, k=-1)
        d0 = np.zeros(N); d0[0] = xh[0]; u0 = np.zeros(N); u0[0] = self.u
        # same inertia-based RoCoF weight rule as AMPC
        q_r = self.q_r * float(np.clip(NOMINAL["H"] / Hh, 1.0, self.sched))
        a, b, c, d = np.sqrt(self.q_f), np.sqrt(q_r) / TS, np.sqrt(self.r_s), np.sqrt(self.r_d)
        Als = np.vstack([a * G, b * (Dm @ G), c * MB, d * (Dm @ MB)])
        bls = np.concatenate([-a * F0, -b * (Dm @ F0 - d0), np.zeros(N), d * u0])
        Pmax = np.sqrt(max(self.S ** 2 - meas["Q"] ** 2, 0.01)); off = meas["f"] / KP_PSC - self.P0
        t0 = time.perf_counter()
        s = lsq_linear(Als, bls, bounds=(-Pmax + off, Pmax + off), method="bvls")
        self.solve_times.append(time.perf_counter() - t0)
        return float(s.x[0])

    def step(self, meas):
        t0 = time.perf_counter()
        self.filt(np.array([meas["f"], meas["P"] - self.P0]))
        Hh, Sh = 1 / (self.w @ (1 / self.grid[:, 0])), self.w @ self.grid[:, 1]
        xh = self.w @ self.x
        self.H_hat.append(Hh); self.d_hat.append(xh[4])
        u = self.solve(meas, xh, Hh, Sh)
        if self.adaptive and self.rng.random() < 0.1:
            self.dith = self.dither * (1 if self.rng.random() < 0.5 else -1)
        self.u = u + self.dith
        self.step_times.append(time.perf_counter() - t0)
        return self.u + self.P0, self.qv_ctrl.step(meas)
