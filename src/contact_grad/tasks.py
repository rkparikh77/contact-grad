"""Three toy tasks. Each maps open-loop parameters theta (B, 2) to a scalar cost
through one rollout, with the exact pathwise gradient where it exists.

`k=None` selects the complementarity model, a number selects the penalty model
with that stiffness.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .sim import Complementarity, Contact, Penalty, System, rollout

G = 9.81
H_STEP = 0.002


def contact_model(sys, k, c=0.5, vs=0.05):
    return Complementarity(sys) if k is None else Penalty(sys, k, c, vs)


@dataclass
class Task:
    name: str
    model: object
    H: int
    lo: np.ndarray
    hi: np.ndarray
    labels: tuple
    init: Callable  # theta -> x0, dx0
    controls: Callable  # theta -> U, dU
    cost: Callable  # x -> f, df/dx

    def __call__(self, theta, grad=True, traj=False):
        """theta (B,2) -> f (B,), g (B,2) or None, rollout dict."""
        theta = np.atleast_2d(np.asarray(theta, float))
        x0, dx0 = self.init(theta)
        U, dU = self.controls(theta)
        r = rollout(self.model, x0, U, dx0 if grad else None, dU if grad else None, traj)
        f, fx = self.cost(r["x"])
        g = np.einsum("bi,bid->bd", fx, r["S"]) if grad else None
        return f, g, r

    def unit(self):
        """The task on the unit box: u (B,2) in [0,1]^2 -> f, df/du, sig."""
        w = self.hi - self.lo

        def fn(u, grad=True):
            f, g, r = self(self.lo + u * w, grad)
            return f, (g * w if grad else None), r["sig"]

        return fn

    def unit_slice(self, axis, other):
        """Scalar slice in unit coordinates: u (B,1) -> f, df/du (B,1), sig,
        with the other unit coordinate fixed at `other`."""
        fn2 = self.unit()

        def fn(u, grad=True):
            uu = np.full((len(u), 2), float(other))
            uu[:, axis] = u[:, 0]
            f, g, sig = fn2(uu, grad)
            return f, (g[:, [axis]] if grad else None), sig

        return fn


def _zeros_dU(theta, H, nu=1):
    return np.zeros((len(theta), H, nu)), None


def make_throw(k=None, H=800, x_wall=1.5, h_wall=1.0, x_goal=3.0, mu=0.5):
    """Point mass launched from (0, 0.05) with velocity theta = (vx, vy) at a
    ledge: for x > x_wall the ground is at height h_wall, with a vertical face
    at x_wall. Cost (x_T - x_goal)^2. The ball either lands on the ledge or
    hits its face and drops: the cost jumps between the two."""
    xw, hw = x_wall, h_wall
    if k is None:
        # the complementarity model never penetrates; 1e-6 absorbs round-off
        face_on = lambda q, gap: (q[:, 1] < hw) & (q[:, 0] <= xw + 1e-6)
        top_on = lambda q, gap: (q[:, 0] > xw + 1e-6) & (q[:, 1] > hw - 1e-6)
    else:
        # penalty: inside the corner, the nearer surface pushes (least penetration)
        face_on = lambda q, gap: (q[:, 1] < hw) & (q[:, 0] - xw < hw - q[:, 1])
        top_on = lambda q, gap: (q[:, 0] > xw) & (hw - q[:, 1] <= q[:, 0] - xw)
    sys = System(
        mass=[1.0, 1.0],
        h=H_STEP,
        f0=[0.0, -G],
        contacts=[
            Contact(n=[0, 1], t=[1, 0], d=0.0, mu=mu),
            Contact(n=[-1, 0], t=[0, 1], d=-xw, mu=0.0, enabled=face_on),
            Contact(n=[0, 1], t=[1, 0], d=hw, mu=mu, enabled=top_on),
        ],
    )

    def init(th):
        x0 = np.column_stack([np.zeros(len(th)), np.full(len(th), 0.05), th])
        dx0 = np.zeros((len(th), 4, 2))
        dx0[:, 2, 0] = dx0[:, 3, 1] = 1
        return x0, dx0

    def cost(x):
        fx = np.zeros_like(x)
        fx[:, 0] = 2 * (x[:, 0] - x_goal)
        return (x[:, 0] - x_goal) ** 2, fx

    return Task("throw", contact_model(sys, k), H, np.array([1.0, 1.0]), np.array([5.0, 8.0]),
                ("launch vx (m/s)", "launch vy (m/s)"), init, lambda th: _zeros_dU(th, H), cost)


def make_push(k=None, H=500, gap0=0.2, goal=0.6, mu=0.5, r=0.1, h=None):
    """A pusher disc (frictionless) is driven by force theta[0] for the first
    half of the horizon and theta[1] for the second, and pushes an object disc
    that has Coulomb friction with the ground. Coordinates (xp, yp, xo, yo).
    Cost (xo_T - xo_0 - goal)^2. The object only moves while the push beats
    friction: stick-slip."""
    xo0 = 2 * r + gap0
    sys = System(
        mass=[1.0] * 4,
        h=h or H_STEP,
        f0=[0, -G, 0, -G],
        Bu=[[1.0], [0], [0], [0]],
        contacts=[
            Contact(n=[0, 1, 0, 0], t=[1, 0, 0, 0], d=r, mu=0.0),
            Contact(n=[0, 0, 0, 1], t=[0, 0, 1, 0], d=r, mu=mu),
            Contact(n=[-1, 0, 1, 0], t=[0, -1, 0, 1], d=2 * r, mu=0.0),
        ],
    )
    # start at the resting height of each model so there is no initial transient
    y0 = r if k is None else r - G / k

    def init(th):
        x0 = np.tile([0.0, y0, xo0, y0, 0, 0, 0, 0], (len(th), 1))
        return x0, np.zeros((len(th), 8, 2))

    first = (np.arange(H) < H // 2).astype(float)
    dU = np.zeros((1, H, 1, 2))
    dU[0, :, 0, 0], dU[0, :, 0, 1] = first, 1 - first

    def controls(th):
        return (th[:, [0]] * first + th[:, [1]] * (1 - first))[:, :, None], dU

    def cost(x):
        e = x[:, 2] - xo0 - goal
        fx = np.zeros_like(x)
        fx[:, 2] = 2 * e
        return e**2, fx

    return Task("push", contact_model(sys, k), H, np.array([0.0, -6.0]), np.array([12.0, 6.0]),
                ("push force, first half (N)", "push force, second half (N)"), init, controls, cost)


def make_hop(k=None, H=1000, ks=400.0, cs=2.0, L0=0.5, m_foot=1.0, freq=3.0):
    """Vertical two-mass hopper, coordinates (y_foot, y_body), leg spring ks.
    The leg force is theta[0] * sin(2 pi freq t), open loop; theta[1] is the
    initial foot height (the hopper is dropped). Cost -y_body(T).
    The foot lands and lifts off many times."""
    Ks = ks * np.array([[1.0, -1.0], [-1.0, 1.0]])
    sys = System(
        mass=[m_foot, 1.0],
        h=H_STEP,
        f0=[-m_foot * G - ks * L0, -G + ks * L0],
        K=Ks,
        C=cs * np.array([[1.0, -1.0], [-1.0, 1.0]]),
        Bu=[[-1.0], [1.0]],
        contacts=[
            Contact(n=[1, 0], t=[0, 0], d=0.0, mu=0.0),  # foot on ground
            Contact(n=[-1, 1], t=[0, 0], d=0.1, mu=0.0),  # leg end stop
        ],
    )
    Lrest = L0 - G / ks

    def init(th):
        x0 = np.column_stack([th[:, 1], th[:, 1] + Lrest, np.zeros(len(th)), np.zeros(len(th))])
        dx0 = np.zeros((len(th), 4, 2))
        dx0[:, 0, 1] = dx0[:, 1, 1] = 1
        return x0, dx0

    wave = np.sin(2 * np.pi * freq * H_STEP * np.arange(H))
    dU = np.zeros((1, H, 1, 2))
    dU[0, :, 0, 0] = wave

    def controls(th):
        return (th[:, [0]] * wave)[:, :, None], dU

    def cost(x):
        fx = np.zeros_like(x)
        fx[:, 1] = -1
        return -x[:, 1], fx

    return Task("hop", contact_model(sys, k), H, np.array([0.0, 0.1]), np.array([40.0, 0.4]),
                ("leg force amplitude (N)", "drop height (m)"), init, controls, cost)


MAKERS = {"throw": make_throw, "push": make_push, "hop": make_hop}
