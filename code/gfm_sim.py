"""
Reduced-order (averaged phasor) model of an islanded renewable microgrid with one
grid-forming (GFM) battery inverter, a diesel genset, PV and load, plus five GFM
outer-loop controllers:

  DROOP  : P-f droop + Q-V droop (fixed gains)
  VSG    : droop + virtual inertia (derivative of measured frequency)
  MPC    : model predictive control with a fixed ARX model identified offline at the
           nominal operating point (offset-free velocity form)
  AMPC-NS: adaptive MPC, ARX parameters updated online by recursive least squares
           (RLS) with fixed forgetting, no supervision (ablation)
  AMPC   : adaptive MPC with the supervisory layer (event freeze, stability guard,
           inertia-aware weight scheduling, adaptive forgetting)

Frequency deviation f is in per unit of 50 Hz, powers in pu of the 1 MVA base.
The inverter inner layer is power-synchronisation control (PSC), common to all
controllers: omega_g - f = kp (P_ref - P_meas), d(theta)/dt = omega_b (omega_g - f).
"""
import time
import numpy as np
from scipy.optimize import lsq_linear

FN = 50.0
WB = 2 * np.pi * FN
DT = 5e-4          # plant integration step (s)
TS = 0.02          # controller sample time (s)
NSUB = int(round(TS / DT))

NOMINAL = dict(
    H=4.0, D=1.0, R=0.05, Ssg=0.6, Tg=0.3, Tt=0.6, sg_rate=0.5,
    Xf=0.15, Xs=0.30, Tv=0.05,
    S=0.5, P0=0.10, Q0=0.0,
    pv_sigma=0.015, pv_tau=1.0, load_sigma=0.005, load_tau=2.0,
    f_noise=1e-5, p_noise=1e-3,
)
M_DROOP = 0.02                    # 2 % P-f droop on the inverter rating
KP_PSC = M_DROOP / NOMINAL["S"]   # droop-based PSC gain (pu frequency per pu power)


# --------------------------------------------------------------------------- plant
class Microgrid:
    def __init__(self, prm, seed):
        self.p = dict(prm)
        self.rng = np.random.default_rng(seed)
        p = self.p
        self.f = 0.0
        self.Pv = 0.0       # governor valve
        self.Pm = 0.0       # genset mechanical power deviation
        Ks = 1.0 / p["Xf"]
        self.th0 = np.arcsin(p["P0"] / Ks)
        self.th = 0.0       # GFM angle deviation (rad)
        self.V = 1.0
        self.E = 1.0
        self.Pf = p["P0"]   # filtered measured P
        self.Qf = 0.0
        self.ff = 0.0       # filtered measured f
        self.pv_ou = 0.0
        self.ld_ou = 0.0
        self.Ploss = 0.0    # generation lost by a genset trip
        self.wg = 0.0       # inverter internal frequency deviation
        self.tauJ = 0.0     # virtual-inertia lag (VSG only)

    def P_gfm(self):
        Ks = self.V * self.E / self.p["Xf"]
        return Ks * np.sin(self.th0 + self.th)

    def Q_gfm(self):
        return (self.E - self.V) / self.p["Xf"]

    def step(self, Pref, Eref, dPL, dQL, pv_dip):
        p, rng = self.p, self.rng
        S = p["S"]
        for _ in range(NSUB):
            # stochastic PV and load (Ornstein-Uhlenbeck)
            self.pv_ou += -self.pv_ou / p["pv_tau"] * DT + p["pv_sigma"] * np.sqrt(2 * DT / p["pv_tau"]) * rng.standard_normal()
            self.ld_ou += -self.ld_ou / p["load_tau"] * DT + p["load_sigma"] * np.sqrt(2 * DT / p["load_tau"]) * rng.standard_normal()
            Pg = self.P_gfm()
            Pg = np.clip(Pg, -1.1 * S, 1.1 * S)      # converter current limit (hard)
            dPpv = self.pv_ou - pv_dip
            dP_L = dPL + self.ld_ou
            # swing equation of the aggregate (genset + load) frequency
            dPg = Pg - p["P0"]
            dfdt = (self.Pm + dPg + dPpv - dP_L - self.Ploss - p["D"] * self.f) / (2 * p["H"])
            # governor + turbine with rate limit
            dPv = (-self.Pv - p["Ssg"] / p["R"] * self.f) / p["Tg"]
            dPm = (-self.Pm + self.Pv) / p["Tt"]
            dPm = np.clip(dPm, -p["sg_rate"], p["sg_rate"])
            # PSC inner loop (inverter firmware, same for every controller)
            wcmd = KP_PSC * (Pref - self.Pf)
            if self.tauJ > 0:
                self.wg += DT * (wcmd - self.wg) / self.tauJ
            else:
                self.wg = wcmd
            dth = WB * (self.wg - self.f)
            # bus voltage (Thevenin of genset AVR source and GFM EMF, first-order lag)
            Xp = p["Xf"] * p["Xs"] / (p["Xf"] + p["Xs"])
            Vss = (self.E * p["Xs"] + 1.0 * p["Xf"]) / (p["Xf"] + p["Xs"]) - Xp * dQL
            dV = (Vss - self.V) / p["Tv"]
            self.f += DT * dfdt
            self.Pv += DT * dPv
            self.Pm += DT * dPm
            self.th += DT * dth
            self.V += DT * dV
            self.E += DT * (Eref - self.E) / 0.005
            self.Pf += DT * (Pg - self.Pf) / 0.01
            self.Qf += DT * (self.Q_gfm() - self.Qf) / 0.01
            self.ff += DT * (self.f - self.ff) / 0.02
        meas = dict(
            f=self.ff + p["f_noise"] * rng.standard_normal(),
            P=self.Pf + p["p_noise"] * rng.standard_normal(),
            Q=self.Qf + p["p_noise"] * rng.standard_normal(),
            V=self.V + 1e-4 * rng.standard_normal(),
        )
        return meas


# --------------------------------------------------------------------- controllers
class Droop:
    """Plain grid-forming droop: P_ref fixed at the dispatch set-point, Q-V droop on E."""
    name = "Droop"
    tauJ = 0.0

    def __init__(self, S=0.5, P0=0.1, nq=0.1):
        self.S, self.P0, self.nq = S, P0, nq

    def qv(self, meas):
        return float(np.clip(1.0 - self.nq * meas["Q"], 0.9, 1.1))

    def step(self, meas):
        return self.P0, self.qv(meas)


class VSG(Droop):
    """Virtual synchronous generator: droop core plus virtual inertia Hv (system base)."""
    name = "VSG"

    def __init__(self, Hv=1.0, **kw):
        super().__init__(**kw)
        self.tauJ = 2 * Hv * KP_PSC          # 2 Hv / D_v with D_v = 1 / kp


BLOCKS = [1, 1, 1, 2, 3, 4, 6, 8, 12, 12]     # move blocking, horizon N = 50 steps (1.0 s)
N_H = sum(BLOCKS)


def blocking_matrix():
    M = np.zeros((N_H, len(BLOCKS)))
    r = 0
    for j, b in enumerate(BLOCKS):
        M[r:r + b, j] = 1.0
        r += b
    return M


MB = blocking_matrix()
NZ = 7


def arx_ss(theta):
    """Velocity-form ARX(3,3) from P_ref to f as a state-space model.
    z_k = [f_k, df_k, df_k-1, df_k-2, u_k-1, du_k-1, du_k-2],  u_k = P_ref applied over [k, k+1).
    df_k+1 = a1 df_k + a2 df_k-1 + a3 df_k-2 + b1 du_k + b2 du_k-1 + b3 du_k-2."""
    a1, a2, a3, b1, b2, b3 = theta
    A = np.zeros((NZ, NZ))
    B = np.zeros(NZ)
    row = np.array([0, a1, a2, a3, -b1, b2, b3])
    A[1] = row
    B[1] = b1
    A[0] = row
    A[0, 0] += 1.0
    B[0] = b1
    A[2, 1] = 1.0
    A[3, 2] = 1.0
    B[4] = 1.0
    A[5, 4] = -1.0
    B[5] = 1.0
    A[6, 5] = 1.0
    return A, B


def prediction_matrices(A, B, N=N_H):
    Phi = np.zeros((N, NZ))
    Gam = np.zeros((N, N))
    Ak = np.eye(NZ)
    AkB = []
    for i in range(N):
        AkB.append((Ak @ B)[0])
        Ak = A @ Ak
        Phi[i] = Ak[0]
    for i in range(N):
        for j in range(i + 1):
            Gam[i, j] = AkB[i - j]
    return Phi, Gam


class MPC:
    """Offset-free MPC that shapes the droop power reference of the GFM inverter."""
    name = "MPC"
    tauJ = 0.0

    def __init__(self, theta, S=0.5, P0=0.1, q_f=1 / 0.004 ** 2, q_r=0.2 / 0.01 ** 2,
                 r_s=1 / 0.06 ** 2, r_d=1 / 0.16 ** 2, adaptive_v=False):
        self.theta = np.array(theta, float)
        self.S, self.P0 = S, P0
        self.q_f, self.q_r, self.r_s, self.r_d = q_f, q_r, r_s, r_d
        self.qv_ctrl = VoltageMPC(adaptive=adaptive_v)
        self.hist_f = [0.0] * 5           # f_k-4 .. f_k
        self.hist_u = [P0] * 4            # u_k-4 .. u_k-1
        self.solve_times = []
        self._rebuild()

    def _rebuild(self):
        A, B = arx_ss(self.theta)
        self.Phi, self.Gam = prediction_matrices(A, B)

    def weights(self):
        return self.q_f, self.q_r

    def state(self):
        f, u = self.hist_f, self.hist_u
        return np.array([f[-1], f[-1] - f[-2], f[-2] - f[-3], f[-3] - f[-4],
                         u[-1], u[-1] - u[-2], u[-2] - u[-3]])

    def solve(self, meas):
        q_f, q_r = self.weights()
        z = self.state()
        F0 = self.Phi @ z
        G = self.Gam @ MB
        N = N_H
        Dm = np.eye(N) - np.eye(N, k=-1)
        d0 = np.zeros(N); d0[0] = z[0]
        u0 = np.zeros(N); u0[0] = z[4]
        Als = np.vstack([np.sqrt(q_f) * G,
                         np.sqrt(q_r) / TS * (Dm @ G),
                         np.sqrt(self.r_s) * MB,
                         np.sqrt(self.r_d) * (Dm @ MB)])
        bls = np.concatenate([-np.sqrt(q_f) * F0,
                              -np.sqrt(q_r) / TS * (Dm @ F0 - d0),
                              np.sqrt(self.r_s) * self.P0 * np.ones(N),
                              np.sqrt(self.r_d) * u0])
        # converter rating: P ~ u - f/kp in quasi steady state, |P| <= Pmax
        Pmax = np.sqrt(max(self.S ** 2 - meas["Q"] ** 2, 0.01))
        off = meas["f"] / KP_PSC
        lo, hi = -Pmax + off, Pmax + off
        if hi <= lo + 1e-6:
            hi = lo + 1e-6
        t0 = time.perf_counter()
        sol = lsq_linear(Als, bls, bounds=(lo, hi), method="bvls")
        self.solve_times.append(time.perf_counter() - t0)
        return float(sol.x[0])

    def push_f(self, meas):
        self.hist_f = self.hist_f[1:] + [meas["f"]]

    def push_u(self, u):
        self.hist_u = self.hist_u[1:] + [u]

    def step(self, meas):
        self.push_f(meas)
        u = self.solve(meas)
        self.push_u(u)
        return u, self.qv_ctrl.step(meas)


class VoltageMPC:
    """Scalar offset-free MPC on the GFM EMF magnitude (velocity-form first-order model)."""

    def __init__(self, c=0.67, d=0.22, q_v=1 / 0.01 ** 2, r_e=1 / 0.08 ** 2, r_de=1 / 0.05 ** 2,
                 nq=0.1, adaptive=False, Xf=0.15, S=0.5):
        self.c, self.d = c, d
        self.q_v, self.r_e, self.r_de, self.nq = q_v, r_e, r_de, nq
        self.adaptive = adaptive
        self.Xf, self.S = Xf, S
        self.Vh = [1.0, 1.0, 1.0]
        self.Eh = [1.0, 1.0, 1.0]
        self.Pm = np.eye(2) * 10.0
        self.N = 15

    def step(self, meas):
        V = meas["V"]
        self.Vh = self.Vh[1:] + [V]
        dv0 = self.Vh[2] - self.Vh[1]
        if self.adaptive:
            phi = np.array([self.Vh[1] - self.Vh[0], self.Eh[1] - self.Eh[0]])
            Pp = self.Pm
            k = Pp @ phi / (0.99 + phi @ Pp @ phi)
            th = np.array([self.c, self.d]) + k * (dv0 - phi @ np.array([self.c, self.d]))
            if 0.0 < th[0] < 0.98 and 0.02 < th[1] < 1.0:
                self.c, self.d = th
            self.Pm = np.clip((Pp - np.outer(k, phi @ Pp)) / 0.99, -50, 50)
        N = self.N
        v0 = V - 1.0
        cj = self.c ** np.arange(1, N + 1)
        free = v0 + np.cumsum(cj * dv0)
        g = np.cumsum(cj / self.c * self.d)
        Edroop = 1.0 - self.nq * meas["Q"]
        Eprev = self.Eh[-1]
        num = -self.q_v * free @ g - self.r_e * (Eprev - Edroop)
        den = self.q_v * g @ g + self.r_e + self.r_de
        dE = num / den
        Qmax = np.sqrt(max(self.S ** 2 - meas["P"] ** 2, 0.01))
        Emax = min(1.1, V + self.Xf * Qmax)
        Emin = max(0.9, V - self.Xf * Qmax)
        E = float(np.clip(Eprev + dE, Emin, Emax))
        self.Eh = self.Eh[1:] + [E]
        return E


class AMPC(MPC):
    """Adaptive MPC: recursive least squares on the ARX model, optional supervisory agent."""

    def __init__(self, theta, supervised=True, lam=0.995, dither=0.004, seed=0, **kw):
        super().__init__(theta, adaptive_v=True, **kw)
        self.supervised = supervised
        self.name = "AMPC" if supervised else "AMPC-NS"
        self.lam_base = lam
        self.Pcov = np.eye(6) * 1e2
        self.dither = dither
        self.rng = np.random.default_rng(seed + 991)
        self.sig_e = 1e-5
        self.freeze = 0
        self.fast = 0
        self.H_nom = self.inertia_estimate(self.theta)
        self.H_hat = []
        self.events = 0
        self.rejects = 0
        self.theta_log = []
        self.dith_state = 0.0

    def inertia_estimate(self, theta):
        """Apparent inertia from the largest initial slope of the modelled step response."""
        A, B = arx_ss(theta)
        z = np.zeros(NZ)
        smax = 0.0
        for i in range(10):
            fprev = z[0]
            z = A @ z + B * 1.0
            smax = max(smax, (z[0] - fprev) / TS)
        return 1.0 / (2 * max(smax, 1e-6))

    def weights(self):
        if not self.supervised:
            return self.q_f, self.q_r
        H = self.H_hat[-1] if self.H_hat else self.H_nom
        return self.q_f, self.q_r * float(np.clip(self.H_nom / max(H, 0.2), 1.0, 3.0))

    def rls(self):
        df = np.diff(self.hist_f)        # df_k-3 .. df_k
        du = np.diff(self.hist_u)        # du_k-3 .. du_k-1
        y = df[-1]
        phi = np.array([df[-2], df[-3], df[-4], du[-1], du[-2], du[-3]])
        e = y - phi @ self.theta
        if self.supervised:
            if abs(e) > 5 * self.sig_e and abs(e) > 2e-5:
                self.freeze = 15          # 0.3 s: step disturbance, not model information
                self.fast = 100           # then 2 s with faster forgetting
                self.events += 1
            self.sig_e = np.sqrt(0.99 * self.sig_e ** 2 + 0.01 * min(e ** 2, (5 * self.sig_e) ** 2))
            if self.freeze > 0:
                self.freeze -= 1
                return
            lam = 0.98 if self.fast > 0 else self.lam_base
            self.fast = max(self.fast - 1, 0)
        else:
            lam = self.lam_base
        Pc = self.Pcov
        k = Pc @ phi / (lam + phi @ Pc @ phi)
        th_new = self.theta + k * e
        Pc_new = (Pc - np.outer(k, phi @ Pc)) / lam
        if self.supervised:
            A, _ = arx_ss(th_new)
            rho = np.max(np.abs(np.linalg.eigvals(A[1:4, 1:4])))
            if rho >= 0.995 or (th_new[3] + th_new[4] + th_new[5]) <= 0:
                self.rejects += 1
                return
            Pc_new = np.clip(Pc_new, -1e4, 1e4)
        self.theta = th_new
        self.Pcov = Pc_new

    def step(self, meas):
        self.push_f(meas)
        self.rls()
        self._rebuild()
        if self.supervised:
            self.H_hat.append(self.inertia_estimate(self.theta))
        self.theta_log.append(self.theta.copy())
        u = self.solve(meas)
        if self.rng.random() < 0.1:
            self.dith_state = self.dither * (1 if self.rng.random() < 0.5 else -1)
        u_out = u + self.dith_state
        self.push_u(u_out)
        return u_out, self.qv_ctrl.step(meas)



# ----------------------------------------------------------------------- simulation
def simulate(ctrl, prm, scen, seed, T=None):
    """scen: dict with keys T, events: list of (t, kind, value)."""
    T = T or scen["T"]
    mg = Microgrid(prm, seed)
    mg.tauJ = getattr(ctrl, "tauJ", 0.0)
    n = int(round(T / TS))
    log = {k: np.zeros(n) for k in ["t", "f", "fm", "P", "Pref", "V", "E", "Q"]}
    dPL = dQL = pv_dip = 0.0
    meas = dict(f=0.0, P=prm["P0"], Q=0.0, V=1.0)
    for k in range(n):
        t = k * TS
        for (te, kind, val) in scen["events"]:
            if kind == "load" and abs(t - te) < TS / 2:
                dPL += val
                dQL += 0.48 * val
            if kind == "trip" and abs(t - te) < TS / 2:
                newH, newSsg, Ploss = val
                mg.p["H"], mg.p["Ssg"] = newH, newSsg
                mg.Ploss += Ploss
            if kind == "pvdip" and te <= t < te + val[1] + TS:
                pv_dip = val[0] * min(1.0, (t - te) / val[1])
        Pref, Eref = ctrl.step(meas)
        meas = mg.step(Pref, Eref, dPL, dQL, pv_dip)
        log["t"][k] = t + TS
        log["f"][k] = mg.f
        log["fm"][k] = meas["f"]
        log["P"][k] = np.clip(mg.P_gfm(), -1.1 * prm["S"], 1.1 * prm["S"])
        log["Pref"][k] = Pref
        log["V"][k] = mg.V
        log["E"][k] = mg.E
        log["Q"][k] = mg.Q_gfm()
    return log


def metrics(log, t_ev, P0, window=6.0):
    t = log["t"]
    m = (t >= t_ev) & (t <= t_ev + window)
    f = log["f"][m] * FN
    tt = t[m]
    pre = (t >= t_ev - 1.0) & (t < t_ev)
    f_pre = np.mean(log["f"][pre]) * FN if pre.any() else 0.0
    df = f - f_pre
    nadir = df[np.argmax(np.abs(df))]
    w = int(round(0.1 / TS))
    rocof = np.max(np.abs(f[w:] - f[:-w])) / 0.1
    f_end = np.mean(df[-int(1.0 / TS):])
    band = max(0.02, 0.05 * abs(nadir))
    out = np.where(np.abs(df - f_end) > band)[0]
    settle = (tt[out[-1]] - t_ev) if len(out) else 0.0
    iae = np.sum(np.abs(df)) * TS
    V = log["V"][m]
    Vpre = np.mean(log["V"][pre]) if pre.any() else 1.0
    dv = np.max(np.abs(V - Vpre))
    P = log["P"][m]
    return dict(nadir_Hz=nadir, rocof_Hz_s=rocof, settle_s=settle, iae_Hz_s=iae,
                dV_max_pu=dv, P_peak_pu=np.max(np.abs(P)), dP_end_pu=np.mean(P[-int(1.0 / TS):]) - P0,
                effort=np.sum(np.abs(np.diff(log["Pref"][m]))),
                unstable=int(np.max(np.abs(df)) > 2.5))
