"""Small-signal stability of the sampled closed loop: linear plant with PSC core and both measurement filters,
Kalman filter at model (Hm, Sm), unconstrained first MPC move, optional input delay."""
import json, numpy as np
from scipy.linalg import expm
from gfm_sim import NOMINAL, KP_PSC, WB, TS, MB, N_H
from mm_ampc import MMAMPC, grey_model, NX, H_GRID, S_GRID
def plant(H, S, D=1.0, Xf=0.15, p=NOMINAL):
    A = np.zeros((6, 6)); B = np.zeros((6, 1))                # f Pv Pm th Pf ff
    A[0, [0, 2, 3]] = np.array([-D, 1, 1 / Xf]) / (2 * H); A[1, 0] = -S / p["R"] / p["Tg"]; A[1, 1] = -1 / p["Tg"]
    A[2, 1] = 1 / p["Tt"]; A[2, 2] = -1 / p["Tt"]; A[3, 0] = -WB; A[3, 4] = -WB * KP_PSC; B[3, 0] = WB * KP_PSC
    A[4, 3] = 1 / Xf / .01; A[4, 4] = -1 / .01; A[5, 0] = 1 / .02; A[5, 5] = -1 / .02
    E = expm(np.block([[A, B], [np.zeros((1, 7))]]) * TS); return E[:6, :6], E[:6, 6]
def gains(Hm, Sm, sched=True):
    c = MMAMPC(adaptive=False); qr = c.q_r * (np.clip(4 / Hm, 1, 3) if sched else 1)
    A, B = grey_model(Hm, Sm); C = c.C; P = np.eye(NX) * 1e-3
    for _ in range(4000): Pm = A @ P @ A.T + c.Q; K = Pm @ C.T @ np.linalg.inv(C @ Pm @ C.T + c.R); P = Pm - K @ C @ Pm
    Phi, G = c.pred(Hm, Sm); Dm = np.eye(N_H) - np.eye(N_H, k=-1); e0 = np.eye(N_H)[0]
    a, b, r, d = np.sqrt(c.q_f), np.sqrt(qr) / TS, np.sqrt(c.r_s), np.sqrt(c.r_d)
    Als = np.vstack([a * G, b * Dm @ G, r * MB, d * Dm @ MB]); Z = np.zeros((N_H, NX)); E1 = Z.copy(); E1[:, 0] = e0
    bx = np.vstack([-a * Phi, -b * (Dm @ Phi - E1), Z, Z]); bu = np.concatenate([np.zeros(3 * N_H), d * e0]); pi = np.linalg.pinv(Als)[0]
    return A, B, C, K, pi @ bx, pi @ bu
def closed(Ht, St, g, delay=0, **kw):
    Ap, Bp = plant(Ht, St, **kw); Cp = np.zeros((2, 6)); Cp[0, 5] = Cp[1, 4] = 1
    if g is None: return Ap
    A, B, C, K, Kx, ku = g; n = 6 + NX + 1 + delay           # plant, estimate, u(k-1), delayed inputs
    def f(z):
        x, xh, u1, q = z[:6], z[6:6 + NX], z[6 + NX], list(z[7 + NX:])
        y = Cp @ x; xp = A @ xh + B * u1; xh = xp + K @ (y - C @ xp); u = Kx @ xh + ku * u1
        q.append(u); ua = q.pop(0); return np.concatenate([Ap @ x + Bp * ua, xh, [u], q])
    return np.array([f(e) for e in np.eye(n)]).T
def summary(M):
    l = np.linalg.eigvals(M); rho = np.abs(l).max(); s = np.log(l[np.abs(l) > 0.1].astype(complex)) / TS      # modes that decay to below 10 % in one sample are ignored
    o = s[(np.abs(s.imag) > 0.5) & (np.abs(s.imag) < 0.9 * np.pi / TS)]; return float(rho), float((-o.real / np.abs(o)).min()) if len(o) else 1.0
if __name__ == "__main__":
    Hs = np.round(np.linspace(0.75, 6, 22), 3); res = {}
    def best(H, S): return min(H_GRID, key=lambda h: abs(1 / h - 1 / H)), min(S_GRID, key=lambda s: abs(s - S))
    cache = {}
    def G(h, s, sc=True):
        if (h, s, sc) not in cache: cache[(h, s, sc)] = gains(h, s, sc)
        return cache[(h, s, sc)]
    for S in (0.3, 0.6):
        for d in (0, 1, 2, 3, 5):
            res[f"DO|{S}|{d}"] = [summary(closed(h, S, G(4.0, 0.6, False), d)) for h in Hs]
            res[f"MM|{S}|{d}"] = [summary(closed(h, S, G(*best(h, S)), d)) for h in Hs]
        res[f"Droop|{S}|0"] = [summary(closed(h, S, None)) for h in Hs]
    for k, v in res.items(): print(k, "max rho %.4f" % max(x[0] for x in v), "zeta at H=0.75,1.5,3,4.5:", [round(v[i][1], 3) for i in (0, 3, 9, 15)])
    M = np.array([[max(summary(closed(h, s, G(hm, sm)))[0] for s in (0.25, 0.45, 0.65) for sm in S_GRID) for hm in H_GRID] for h in (1, 1.5, 2.2, 3.2, 4.5, 6)])
    print("worst spectral radius, rows true H, columns model H\n", M.round(4))
    # worst case over the Monte Carlo box and every model of the bank
    r = np.random.default_rng(1); w = [max(summary(closed(r.uniform(1, 5), r.uniform(.25, .6), G(hm, sm), D=r.uniform(.5, 1.5), Xf=r.uniform(.1, .35)))[0] for hm in H_GRID for sm in S_GRID) for _ in range(300)]
    print("300 random plants x 15 models (frozen): worst rho", max(w))
    json.dump(dict(H=Hs.tolist(), res=res, M=M.tolist(), worst=max(w)), open("../results_v4/stability.json", "w"))
