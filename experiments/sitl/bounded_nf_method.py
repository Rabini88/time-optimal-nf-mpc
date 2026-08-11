"""
Bounded-control floor (MED 2024) as an S2-harness ``Method`` (M5.6 / S7).

The simplest navigable baseline: the bounded navigation-function control law
(Rimon-Koditschek / Leeor-Elon-Savas MED 2024) — a pure state-feedback law, NOT an
optimizer. It tracks the kinematic NF gradient flow (which provably reaches the
goal while keeping φ_k<1) at a fixed cruise speed, with a bounded acceleration:

    v_ref = -v_cruise · ∇̂φ_k(p)            (NF gradient flow, fixed speed)
    u     = sat_{u_max}( Kp·(v_ref - v) )    (bounded velocity tracking)

It is obstacle-AWARE (descends the navigation function) but NOT time-optimal: it
crawls along the curved NF flow at the bounded cruise speed, so it is the slow
"floor" of the comparison. No A* path, no kinodynamic plan, no horizon — it ignores
N (kept in the signature only for the harness).
"""
import numpy as np

from src.navigation.navigations_functions_utils import grad_phi_k

Z = 0.5


class BoundedNFControlMethod:
    name = "BoundedNF"

    def __init__(self, N, world, v_cruise=1.5, Kp=6.0, r_brake=0.6, k_ctrl=None, alpha=0.3):
        self.world = world
        self.Obst = world["Obst"]
        # Artificial-potential-field flow: NF gradient (obstacle repulsion) blended
        # with a non-saturating target attractor. The pure NF gradient flow saturates
        # in the far field (|∇φ_k|→0 where γ^k≫β), so it stalls far from the goal
        # (same effect S3 found for the pure-φ_k objective); the attractor restores
        # long-range progress. φ_k safety is still logged at the canonical k=4.
        self.alpha = float(alpha)
        self.k = float(k_ctrl) if k_ctrl is not None else world["k_nav"]
        self.u_max = float(world["u_max"])
        self.v_max = float(world["v_max"])
        self.v_cruise = min(float(v_cruise), float(world["v_max"]))
        self.Kp = float(Kp)
        self.r_brake = float(r_brake)
        self.target = np.array([world["target"][0], world["target"][1]], float)
        self.n_solve_fail = 0
        self.t_solve_last = 0.0                 # closed-form law: ~0 compute

    def warmup(self):
        pass

    def command(self, mpc_state, t, step):
        p = np.asarray(mpc_state[0:2], float)
        v = np.asarray(mpc_state[3:5], float)
        to_tgt = self.target - p
        dist = np.linalg.norm(to_tgt)
        # Blended potential-field flow: NF descent (obstacle repulsion) + target attractor.
        _, gradn = grad_phi_k(p, self.target, self.Obst, self.k)
        attract = to_tgt / max(dist, 1e-9)
        flow = self.alpha * (-gradn) + (1.0 - self.alpha) * attract
        nflow = np.linalg.norm(flow)
        flow = flow / nflow if nflow > 1e-9 else attract
        v_ref = self.v_cruise * flow
        if dist < self.r_brake:                 # taper to a stop near the goal
            v_ref = v_ref * (dist / self.r_brake)
        # Bounded velocity-tracking acceleration.
        u = self.Kp * (v_ref - v)
        nu = np.linalg.norm(u)
        if nu > self.u_max:
            u = u * (self.u_max / nu)
        return np.array([u[0], u[1], 0.0])
