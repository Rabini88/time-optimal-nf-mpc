"""
CLF-CBF-QP competitor as an S2-harness ``Method`` (R19 / M6).

Reactive pointwise safe-stabilization baseline. Splits the navigation function's
dual role into two separate objects: an LQR control-Lyapunov function (goal
reaching) and per-obstacle control barrier functions (safety), reconciled in a
single QP at each control step (Ames et al., TAC 2017). Because the distance
barrier h_i = |p - c_i|^2 - r_i^2 is relative-degree 2 for the double integrator,
a high-order (exponential) CBF is used (Xiao & Belta, CDC 2019).

    min_{u, delta}  1/2 |u|^2 + p_slack * delta^2
    s.t.  CLF:   Lf V + Lg V u <= -gamma V + delta        (soft, goal)
          CBF_i: -Lg h_i u <= Lf h_i + (a1+a2) hdot_i + a1 a2 h_i   (hard, per obstacle)
          speed: 2 v^T u <= a_v (v_max^2 - |v|^2)          (hard)
          |u| <= u_max, delta >= 0

Unlike the NF-MPC it has no horizon and no single global field: safety is a set of
local per-obstacle constraints, so it is myopic and, in a cluttered world, either
conservative-and-slow or aggressive-and-unsafe (gain sensitive). Requires cvxpy.

Interface matches BoundedNFControlMethod: __init__(N, world), warmup(), command().
The horizon N is ignored (reactive law), kept only for the harness signature.
"""
import numpy as np

try:
    import cvxpy as cp
    from scipy.linalg import solve_continuous_are
    _HAVE_CVXPY = True
except Exception:                                    # pragma: no cover
    _HAVE_CVXPY = False

Z = 0.5
# Double-integrator system for the LQR-CLF (planar).
_A = np.block([[np.zeros((2, 2)), np.eye(2)], [np.zeros((2, 2)), np.zeros((2, 2))]])
_B = np.vstack([np.zeros((2, 2)), np.eye(2)])


class CLFCBFQPMethod:
    name = "CLF-CBF-QP"

    def __init__(self, N, world, gamma_clf=2.0, cbf_a1=2.0, cbf_a2=2.0, speed_a=6.0,
                 p_slack=1e3, q_pos=4.0, q_vel=2.0, r_ctrl=1.0, drone_radius=0.1):
        if not _HAVE_CVXPY:
            raise ImportError("CLFCBFQPMethod needs cvxpy + scipy (pip install cvxpy scipy)")
        self.world = world
        self.Obst = np.asarray(world["Obst"], float)
        self.u_max = float(world["u_max"]); self.v_max = float(world["v_max"])
        self.target = np.array([world["target"][0], world["target"][1]], float)
        self.dr = float(drone_radius)
        self.gc, self.a1, self.a2, self.av, self.ps = gamma_clf, cbf_a1, cbf_a2, speed_a, p_slack
        Q = np.diag([q_pos, q_pos, q_vel, q_vel]); R = r_ctrl * np.eye(2)
        self.P = solve_continuous_are(_A, _B, Q, R)
        self.n_solve_fail = 0
        self.t_solve_last = 0.0
        self._build_qp()

    def _build_qp(self):
        n = len(self.Obst)
        self.u = cp.Variable(2); self.d = cp.Variable()
        self.LfV = cp.Parameter(); self.LgV = cp.Parameter(2); self.V = cp.Parameter(nonneg=True)
        self.Acbf = cp.Parameter((n, 2)); self.bcbf = cp.Parameter(n)
        self.Av = cp.Parameter(2); self.bv = cp.Parameter()
        cons = [self.LfV + self.LgV @ self.u <= -self.gc * self.V + self.d,
                self.Acbf @ self.u <= self.bcbf,
                self.Av @ self.u <= self.bv,
                cp.norm(self.u, 2) <= self.u_max, self.d >= 0]
        self.prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(self.u) + self.ps * self.d ** 2), cons)

    def warmup(self):
        # one throwaway solve so the first real command is warm/compiled
        try:
            self.command(np.array([self.world["start"][0], self.world["start"][1], Z, 0.0, 0.0, 0.0]), 0.0, 0)
        except Exception:
            pass
        self.n_solve_fail = 0

    def command(self, mpc_state, t, step):
        import time as _time
        p = np.asarray(mpc_state[0:2], float); v = np.asarray(mpc_state[3:5], float)
        x = np.concatenate([p - self.target, v]); Px = self.P @ x
        self.V.value = float(x @ Px)
        self.LfV.value = float(2 * x @ self.P @ (_A @ x))
        self.LgV.value = 2 * (Px @ _B)
        Ar = np.zeros((len(self.Obst), 2)); br = np.zeros(len(self.Obst))
        for i in range(len(self.Obst)):
            c = self.Obst[i, :2]
            if i == 0:                                       # outer boundary: stay inside
                r = self.Obst[i, 2] - self.dr
                h = r ** 2 - np.sum((p - c) ** 2); hdot = -2 * (p - c) @ v
                Lf = -2 * (v @ v); Lg = -2 * (p - c)
            else:                                            # inner obstacle: stay outside
                r = self.Obst[i, 2] + self.dr
                h = np.sum((p - c) ** 2) - r ** 2; hdot = 2 * (p - c) @ v
                Lf = 2 * (v @ v); Lg = 2 * (p - c)
            Ar[i] = -Lg; br[i] = Lf + (self.a1 + self.a2) * hdot + self.a1 * self.a2 * h
        self.Acbf.value = Ar; self.bcbf.value = br
        self.Av.value = 2 * v; self.bv.value = self.av * (self.v_max ** 2 - v @ v)
        t0 = _time.perf_counter()
        try:
            self.prob.solve(solver=cp.CLARABEL, warm_start=True)
        except Exception:
            self.prob.value = None
        self.t_solve_last = _time.perf_counter() - t0
        if self.u.value is None:                             # infeasible: braking fallback
            self.n_solve_fail += 1
            nv = np.linalg.norm(v)
            u = -self.u_max * v / nv if nv > 1e-6 else np.zeros(2)
            return np.array([u[0], u[1], 0.0])
        u = np.array(self.u.value); nu = np.linalg.norm(u)
        if nu > self.u_max:
            u = u * (self.u_max / nu)
        return np.array([u[0], u[1], 0.0])
