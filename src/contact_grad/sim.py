"""Batched 2-D point-mass simulator with two contact models and analytic Jacobians.

Everything is derived in docs/DERIVATIONS.md. State x = (q, v). Smooth forces are
affine, F = f0 - K q - C v + Bu u, and every contact has a linear gap
phi_i(q) = n_i . q - d_i with tangent row t_i, so both step maps are piecewise
smooth with closed-form Jacobians.

shortcut: bodies are point masses (discs that do not rotate) and contact normals
are constant; rotation or curved geometry needs state-dependent Jacobians.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

OPEN, STICK, SLIDE_POS, SLIDE_NEG, CLAMPED, CLOSED = 0, 1, 2, 3, 4, 5


@dataclass
class Contact:
    n: np.ndarray  # gap = n . q - d
    t: np.ndarray  # tangential velocity = t . v
    d: float = 0.0
    mu: float = 0.0
    # optional geometric predicate: (q (B,nq), gap (B,)) -> bool (B,)
    enabled: Optional[Callable] = None


@dataclass
class System:
    mass: np.ndarray  # (nq,) generalised masses
    h: float
    f0: np.ndarray = None
    K: np.ndarray = None
    C: np.ndarray = None
    Bu: np.ndarray = None
    contacts: list = field(default_factory=list)

    def __post_init__(self):
        self.mass = np.asarray(self.mass, float)
        nq = self.nq = len(self.mass)
        self.f0 = np.zeros(nq) if self.f0 is None else np.asarray(self.f0, float)
        self.K = np.zeros((nq, nq)) if self.K is None else np.asarray(self.K, float)
        self.C = np.zeros((nq, nq)) if self.C is None else np.asarray(self.C, float)
        self.Bu = np.zeros((nq, 1)) if self.Bu is None else np.asarray(self.Bu, float)
        self.nu = self.Bu.shape[1]
        self.Jn = np.array([c.n for c in self.contacts], float).reshape(-1, nq)
        self.Jt = np.array([c.t for c in self.contacts], float).reshape(-1, nq)
        self.d = np.array([c.d for c in self.contacts], float)
        self.mu = np.array([c.mu for c in self.contacts], float)
        self.nc = len(self.contacts)

    def gaps(self, q):
        return q @ self.Jn.T - self.d

    def enabled(self, q, gap):
        en = np.ones(gap.shape, bool)
        for i, c in enumerate(self.contacts):
            if c.enabled is not None:
                en[:, i] = c.enabled(q, gap[:, i])
        return en

    def energy(self, x):
        """Kinetic + potential energy of the smooth part (gravity and springs)."""
        q, v = x[:, : self.nq], x[:, self.nq :]
        return 0.5 * (self.mass * v**2).sum(1) - q @ self.f0 + 0.5 * np.einsum("bi,ij,bj->b", q, self.K, q)


class Penalty:
    """Spring-damper contact: f_n = k d (1 + c d_dot)_+, d = -gap > 0;
    f_t = -mu f_n clip(v_t / vs, -1, 1). Semi-implicit Euler."""

    def __init__(self, sys: System, k: float, c: float = 0.5, vs: float = 0.05):
        self.sys, self.k, self.c, self.vs = sys, float(k), float(c), float(vs)
        s = sys
        nq, h = s.nq, s.h
        if s.nc and h * np.sqrt(self.k / s.mass.min()) >= 2:
            raise ValueError("h * sqrt(k / m) >= 2: semi-implicit Euler is unstable for this contact stiffness")
        self.B = np.vstack([h * h * s.Bu / s.mass[:, None], h * s.Bu / s.mass[:, None]])

    def step(self, x, u, jac=False, params=False):
        s, k, c, vs = self.sys, self.k, self.c, self.vs
        nq, h = s.nq, s.h
        q, v = x[:, :nq], x[:, nq:]
        gap = s.gaps(q)
        delta, ddot, vt = -gap, -(v @ s.Jn.T), v @ s.Jt.T
        act = s.enabled(q, gap) & (delta > 0)
        damp = 1.0 + c * ddot
        on = act & (damp > 0)
        fn = np.where(on, k * delta * damp, 0.0)
        r = vt / vs
        sat = np.clip(r, -1.0, 1.0)
        ft = -s.mu * fn * sat
        F = s.f0 - q @ s.K.T - v @ s.C.T + u @ s.Bu.T + fn @ s.Jn + ft @ s.Jt
        v1 = v + h * F / s.mass
        x1 = np.hstack([q + h * v1, v1])
        band = np.abs(r) < 1
        mode = np.where(~act, OPEN, np.where(~on, CLAMPED, np.where(band, STICK, np.where(r > 0, SLIDE_POS, SLIDE_NEG))))
        code = (mode * 6 ** np.arange(s.nc)).sum(1)
        out = [x1, None, self.B, code]
        if jac:
            dfn_dq = -(k * damp * on)[:, :, None] * s.Jn
            dfn_dv = -(k * delta * c * on)[:, :, None] * s.Jn
            dsat_dv = (band / vs)[:, :, None] * s.Jt
            mus = (s.mu * sat)[:, :, None]
            dft_dq = -mus * dfn_dq
            dft_dv = -mus * dfn_dv - (s.mu * fn)[:, :, None] * dsat_dv
            dF_dq = -s.K + np.einsum("bkq,kp->bpq", dfn_dq, s.Jn) + np.einsum("bkq,kp->bpq", dft_dq, s.Jt)
            dF_dv = -s.C + np.einsum("bkq,kp->bpq", dfn_dv, s.Jn) + np.einsum("bkq,kp->bpq", dft_dv, s.Jt)
            dv_dq = h * dF_dq / s.mass[:, None]
            dv_dv = np.eye(nq) + h * dF_dv / s.mass[:, None]
            A = np.empty((len(x), 2 * nq, 2 * nq))
            A[:, :nq, :nq] = np.eye(nq) + h * dv_dq
            A[:, :nq, nq:] = h * dv_dv
            A[:, nq:, :nq] = dv_dq
            A[:, nq:, nq:] = dv_dv
            out[1] = A
        if params:  # d x1 / d (k, c, mu_i)
            def lift(dF):
                dv = h * dF / s.mass
                return np.hstack([h * dv, dv])
            dk = lift((fn / k) @ s.Jn + (ft / k) @ s.Jt)
            dfn_dc = np.where(on, k * delta * ddot, 0.0)
            dc = lift(dfn_dc @ s.Jn + (-s.mu * dfn_dc * sat) @ s.Jt)
            dmu = np.stack([lift((-fn * sat)[:, [i]] * s.Jt[i]) for i in range(s.nc)], -1)
            out.append({"k": dk, "c": dc, "mu": dmu})
        return tuple(out)


class Complementarity:
    """Inelastic time-stepping model with exact 2-D Coulomb friction:
    0 <= lam_n  _|_  gap/h + Jn v+ >= 0, friction by maximum dissipation,
    solved exactly by enumerating contact modes. Within a mode the step is affine,
    x+ = G_m x + H_m u + c_m, so the Jacobian is the constant matrix G_m."""

    TOL = 1e-9

    def __init__(self, sys: System):
        self.sys = s = sys
        nq, h, nc = s.nq, s.h, s.nc
        Minv = np.diag(1.0 / s.mass)
        J = np.vstack([s.Jn, s.Jt])
        self.W = W = J @ Minv @ J.T
        vf_q, vf_v, vf_u, vf_0 = -h * Minv @ s.K, np.eye(nq) - h * Minv @ s.C, h * Minv @ s.Bu, h * Minv @ s.f0
        pos = np.vstack([s.Jn / h, np.zeros_like(s.Jt)])
        self.s_x = np.hstack([J @ vf_q + pos, J @ vf_v])  # s = s_x x + s_u u + s_0
        self.s_u = J @ vf_u
        self.s_0 = J @ vf_0 - np.concatenate([s.d / h, np.zeros(nc)])
        per = [(OPEN, STICK, SLIDE_POS, SLIDE_NEG) if m > 0 else (OPEN, CLOSED) for m in s.mu]
        self.modes, self.L, G, H, c0, dT = [], [], [], [], [], []
        for m in itertools.product(*per):
            A, P, dA = np.zeros((2 * nc, 2 * nc)), np.zeros((2 * nc, 2 * nc)), np.zeros((nc, 2 * nc, 2 * nc))
            for i, mi in enumerate(m):
                if mi == OPEN:
                    A[i, i] = A[nc + i, nc + i] = 1
                    continue
                A[i], P[i, i] = W[i], 1
                if mi == STICK:
                    A[nc + i], P[nc + i, nc + i] = W[nc + i], 1
                else:
                    A[nc + i, nc + i] = 1
                    sign = {SLIDE_POS: 1.0, SLIDE_NEG: -1.0, CLOSED: 0.0}[mi]
                    A[nc + i, i] = sign * s.mu[i]
                    dA[i, nc + i, i] = sign
            if abs(np.linalg.det(A)) < 1e-12:  # redundant constraints in this mode
                continue
            Ainv = np.linalg.inv(A)
            L = -Ainv @ P  # lam = L s
            T = Minv @ J.T @ L
            vx = np.hstack([vf_q, vf_v]) + T @ self.s_x
            vu, v0 = vf_u + T @ self.s_u, vf_0 + T @ self.s_0
            qx = np.hstack([np.eye(nq), np.zeros((nq, nq))]) + h * vx
            self.modes.append(m)
            self.L.append(L)
            G.append(np.vstack([qx, vx]))
            H.append(np.vstack([h * vu, vu]))
            c0.append(np.concatenate([h * v0, v0]))
            dT.append(np.stack([Minv @ J.T @ (-Ainv @ dA[i] @ L) for i in range(nc)]))
        self.modes = np.array(self.modes)
        self.L, self.G, self.H, self.c0, self.dT = map(np.array, (self.L, G, H, c0, dT))

    def solve_mode(self, x, u):
        """Index of the valid contact mode per sample, and the slack vector s."""
        s, tol = self.sys, self.TOL
        nc, nq = s.nc, s.nq
        sv = x @ self.s_x.T + u @ self.s_u.T + self.s_0
        gap = s.gaps(x[:, :nq])
        en = s.enabled(x[:, :nq], gap)
        mode = np.full(len(x), -1)
        for j, m in enumerate(self.modes):
            lam = sv @ self.L[j].T
            sp = sv + lam @ self.W.T
            ok = mode < 0
            for i, mi in enumerate(m):
                ln, lt, sn, st = lam[:, i], lam[:, nc + i], sp[:, i], sp[:, nc + i]
                if mi == OPEN:
                    ok &= ~en[:, i] | (sn >= -tol)
                    continue
                ok &= en[:, i] & (ln >= -tol)
                if mi == STICK:
                    ok &= np.abs(lt) <= s.mu[i] * ln + tol
                elif mi == SLIDE_POS:
                    ok &= st >= -tol
                elif mi == SLIDE_NEG:
                    ok &= st <= tol
            mode[ok] = j
        if (mode < 0).any():
            raise RuntimeError("no valid contact mode for some sample")
        return mode, sv

    def step(self, x, u, jac=False, params=False):
        mode, sv = self.solve_mode(x, u)
        G, H = self.G[mode], self.H[mode]
        x1 = np.einsum("bij,bj->bi", G, x) + np.einsum("bij,bj->bi", H, u) + self.c0[mode]
        out = [x1, G if jac else None, H, mode]
        if params:  # d x1 / d mu_i
            dv = np.einsum("bkqs,bs->bqk", self.dT[mode], sv)
            out.append({"mu": np.concatenate([self.sys.h * dv, dv], 1)})
        return tuple(out)

    def impulses(self, x, u):
        mode, sv = self.solve_mode(x, u)
        return np.einsum("bij,bj->bi", self.L[mode], sv)


def rollout(model, x0, U, dx0=None, dU=None, traj=False):
    """Roll a batch forward. x0 (B,nx); U (B,H,nu). If dx0 (B,nx,d) is given,
    forward sensitivities S = dx/dtheta are propagated, with dU (B,H,nu,d) or None.

    Returns dict: x (B,nx) final state, S (B,nx,d) or None, sig (B,) hash of the
    collapsed mode sequence, switches (B,) number of mode changes, and with
    traj=True also xs (B,H+1,nx) and modes (B,H).
    """
    x, S = x0, dx0
    B = len(x0)
    sig, prev, nsw = np.zeros(B, np.int64), np.full(B, -1), np.zeros(B, int)
    xs, ms = [x0], []
    for t in range(U.shape[1]):
        x1, A, Bm, mode = model.step(x, U[:, t], jac=S is not None)
        if S is not None:
            S = A @ S
            if dU is not None:
                S = S + Bm @ dU[:, t]
        ch = mode != prev
        sig = np.where(ch, (sig * 1000003 + mode + 1) % (2**61 - 1), sig)
        nsw += ch
        prev, x = mode, x1
        if traj:
            xs.append(x1)
            ms.append(mode)
    if not np.isfinite(x).all():
        raise FloatingPointError("rollout diverged (explicit integrator unstable for this stiffness and step)")
    out = {"x": x, "S": S, "sig": sig, "switches": nsw - 1}
    if traj:
        out["xs"], out["modes"] = np.stack(xs, 1), np.stack(ms, 1)
    return out
