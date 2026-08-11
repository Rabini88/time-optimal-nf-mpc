"""
Open-loop time-optimal ground truth for the disc-world navigation problem.

Python / CasADi / IPOPT replacement for the Falcon.m baseline. Computes the
minimum-time double-integrator trajectory from start to target subject to the
Navigation Function safety constraint phi_k(x) <= 1.

KEY NUMERICAL IDEA
------------------
phi_k(x) = gamma / (gamma^k + beta)^(1/k), with gamma = ||x - x_d||^2 >= 0 and
beta = beta_0 * prod_i beta_i. Therefore:

    phi_k(x) <= 1   <=>   gamma^k <= gamma^k + beta   <=>   beta >= 0.

For *disjoint* discs inside the outer boundary, beta >= 0 holds iff every factor
is non-negative (inside the outer disc and outside each obstacle). So the NF
constraint is enforced *exactly* via its factored form -- single well-conditioned
quadratics rather than their product (the product is what makes IPOPT/Falcon
stall). We verify phi_k <= 1 on the solution afterwards.

Robustness measures:
  * config matched to the SITL suite,
  * two-phase homotopy (fixed-T feasibility -> free-T minimization),
  * MULTI-START over several warm-start paths (straight line + NF gradient flow)
    to escape suboptimal homotopy classes -- min-time TO is nonconvex, so we
    solve from each and keep the best feasible result.
"""

import os
import time
import argparse

import numpy as np
import scipy.io
import casadi as ca
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def default_obstacles():
    """7 obstacles + outer boundary, matching run_experiments_suite.py."""
    return np.array([
        [0.0, 0.0, 5.5],    # outer boundary R_n
        [-2.5, 2.5, 0.84],
        [2.5, 2.5, 0.98],
        [-1.0, 1.0, 0.7],
        [-1.0, -3.0, 0.7],
        [1.0, -2.0, 0.7],
        [-1.0, -1.0, 0.7],
        [1.0, 0.0, 0.7],
    ])


def plot_obstacles(ax, Obst):
    outer = plt.Circle((Obst[0][0], Obst[0][1]), Obst[0][2],
                       color='k', fill=False, linewidth=1.5)
    ax.add_patch(outer)
    for i in range(1, len(Obst)):
        c = plt.Circle((Obst[i][0], Obst[i][1]), Obst[i][2],
                       edgecolor='k', facecolor=[0.5, 0.5, 0.5], linewidth=1.5, zorder=10)
        ax.add_patch(c)
        ax.text(Obst[i][0], Obst[i][1],
                rf'$O_{{{i}}}$', fontsize=14, zorder=11, ha='center', va='center')


class TimeOptimalNFGroundTruth:
    def __init__(self, start_pos, target_pos, Obst,
                 u_max=1.0, v_max=2.0, k_nav=6.0, N=100, margin=0.05):
        self.start = np.asarray(start_pos, dtype=float)[:2]
        self.target = np.asarray(target_pos, dtype=float)[:2]
        self.Obst = np.asarray(Obst, dtype=float)
        self.u_max = float(u_max)
        self.v_max = float(v_max)
        self.k_nav = float(k_nav)
        self.N = int(N)
        self.margin = float(margin)

    # ---------- Navigation function (for warm start + validation) ----------
    def phi_expr(self, p):
        """Symbolic/array phi_k. Works for casadi MX/SX or numpy (2,) array."""
        sym = isinstance(p, (ca.MX, ca.SX))
        if sym:
            gamma = ca.sumsqr(p[0:2] - self.target)
            beta = self.Obst[0, 2] ** 2 - ca.sumsqr(p[0:2] - self.Obst[0, 0:2])
            for i in range(1, self.Obst.shape[0]):
                beta = beta * (ca.sumsqr(p[0:2] - self.Obst[i, 0:2]) - self.Obst[i, 2] ** 2)
            base = ca.fmax(gamma ** self.k_nav + beta, 1e-9)
            return gamma / base ** (1.0 / self.k_nav)
        gamma = float(np.sum((p[0:2] - self.target) ** 2))
        beta = self.Obst[0, 2] ** 2 - np.sum((p[0:2] - self.Obst[0, 0:2]) ** 2)
        for i in range(1, self.Obst.shape[0]):
            beta = beta * (np.sum((p[0:2] - self.Obst[i, 0:2]) ** 2) - self.Obst[i, 2] ** 2)
        base = max(gamma ** self.k_nav + beta, 1e-9)
        return gamma / base ** (1.0 / self.k_nav)

    def phi_along(self, P):
        return np.array([self.phi_expr(P[:, j]) for j in range(P.shape[1])])

    # ---------- Factored NF constraint (exact equivalent of phi_k <= 1) ----------
    def _add_collision(self, opti, p):
        opti.subject_to(ca.sumsqr(p - self.Obst[0, 0:2]) <= (self.Obst[0, 2] - self.margin) ** 2)
        discs = []   # internal-disc avoidance constraint EXPRESSIONS; their duals flag u*_Obst
        for i in range(1, self.Obst.shape[0]):
            c = ca.sumsqr(p - self.Obst[i, 0:2]) >= (self.Obst[i, 2] + self.margin) ** 2
            opti.subject_to(c)
            discs.append(c)   # keep the expression (subject_to returns None; opti.dual needs the expr)
        return discs

    # ---------- Warm-start paths ----------
    def _straight_path(self):
        P = np.vstack([np.linspace(self.start[0], self.target[0], self.N + 1),
                       np.linspace(self.start[1], self.target[1], self.N + 1)])
        return P, float(np.linalg.norm(self.target - self.start))

    def _nf_gradient_path(self, max_steps=5000, step=0.02):
        p = ca.MX.sym('p', 2)
        g = ca.Function('g', [p], [ca.gradient(self.phi_expr(p), p)])
        x = self.start.copy()
        pts = [x.copy()]
        for _ in range(max_steps):
            grad = np.array(g(x)).flatten()
            n = np.linalg.norm(grad)
            if n < 1e-9:
                break
            x = x - step * grad / n
            pts.append(x.copy())
            if np.linalg.norm(x - self.target) < step:
                break
        pts.append(self.target.copy())
        pts = np.array(pts)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        s = np.linspace(0, d[-1], self.N + 1)
        P = np.vstack([np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])])
        return P, d[-1]

    def _make_guess(self, P0, path_len):
        T_guess = max(1.5 * path_len / self.v_max, 2.0)
        dt_g = T_guess / self.N
        V0 = np.zeros((2, self.N + 1))
        V0[:, 1:self.N] = (P0[:, 2:] - P0[:, :-2]) / (2 * dt_g)
        nv = np.linalg.norm(V0, axis=0)
        V0 *= np.where(nv > self.v_max, self.v_max / np.maximum(nv, 1e-9), 1.0)
        U0 = (V0[:, 1:] - V0[:, :-1]) / dt_g
        return V0, U0, T_guess

    # ---------- Core NLP ----------
    def _build(self, P0, V0, U0, T_guess, fixed_T, verbose):
        N = self.N
        opti = ca.Opti()
        T = ca.MX(fixed_T) if fixed_T is not None else opti.variable()
        P = opti.variable(2, N + 1)
        V = opti.variable(2, N + 1)
        U = opti.variable(2, N)
        dt = T / N
        if fixed_T is None:
            opti.subject_to(T >= 0.1)
        opti.subject_to(P[:, 0] == self.start)
        opti.subject_to(V[:, 0] == 0)
        opti.subject_to(P[:, N] == self.target)
        opti.subject_to(V[:, N] == 0)
        g_speed = []   # speed-bound constraint per state (dual > 0 <=> u*_Vel active)
        g_obst = []    # internal-disc avoidance per state (dual > 0 <=> u*_Obst active)
        for k in range(N):
            opti.subject_to(P[:, k + 1] == P[:, k] + V[:, k] * dt + 0.5 * U[:, k] * dt ** 2)
            opti.subject_to(V[:, k + 1] == V[:, k] + U[:, k] * dt)
            opti.subject_to(ca.sumsqr(U[:, k]) <= self.u_max ** 2)
            cs = ca.sumsqr(V[:, k]) <= self.v_max ** 2
            opti.subject_to(cs); g_speed.append(cs)
            g_obst.append(self._add_collision(opti, P[:, k]))
        csN = ca.sumsqr(V[:, N]) <= self.v_max ** 2
        opti.subject_to(csN); g_speed.append(csN)
        g_obst.append(self._add_collision(opti, P[:, N]))
        opti.set_initial(P, P0)
        opti.set_initial(V, V0)
        opti.set_initial(U, U0)
        if fixed_T is None:
            opti.set_initial(T, T_guess)
        self._cons = {"speed": g_speed, "obst": g_obst}
        opti.solver('ipopt', {
            "expand": True, "print_time": verbose,
            "ipopt.print_level": 5 if verbose else 0,
            "ipopt.max_iter": 3000, "ipopt.tol": 1e-6,
            "ipopt.acceptable_tol": 1e-4, "ipopt.mu_strategy": "adaptive",
            "ipopt.hessian_approximation": "limited-memory",
        })
        return opti, T, P, V, U

    def _solve_from(self, P0, path_len, verbose):
        V0, U0, T_guess = self._make_guess(P0, path_len)
        # Phase 1: fixed-T feasibility (min control effort) -> clean dynamic warm start
        o1, T1, P1, V1, U1 = self._build(P0, V0, U0, T_guess, T_guess, verbose)
        o1.minimize(ca.sumsqr(U1))
        try:
            s1 = o1.solve()
            P0, V0, U0 = s1.value(P1), s1.value(V1), s1.value(U1)
        except Exception:
            pass
        # Phase 2: free-T minimization
        o2, T, P, V, U = self._build(P0, V0, U0, T_guess, None, verbose)
        o2.minimize(T)
        try:
            sol = o2.solve()
            success = True
        except Exception:
            sol = o2.debug
            success = False
        Pv = sol.value(P)
        phi = self.phi_along(Pv)
        # Constraint activity from KKT multipliers (the rigorous primitive indicator;
        # phi_k itself is not one): u*_Vel where the speed-bound dual is nonzero, u*_Obst
        # where an internal-disc avoidance dual is nonzero, both -> u*_Obst,Vel.
        mu_v = np.full(self.N + 1, np.nan)
        mu_obst = np.full(self.N + 1, np.nan)
        if success:
            try:
                cons = self._cons
                mu_v = np.array([abs(float(sol.value(o2.dual(cons["speed"][k]))))
                                 for k in range(self.N + 1)])
                mu_obst = np.array([max((abs(float(sol.value(o2.dual(g)))) for g in cons["obst"][k]),
                                        default=0.0) for k in range(self.N + 1)])
            except Exception as e:
                print(f"  [dual extraction failed: {e}]")
        return {"success": success, "T": float(sol.value(T)), "P": Pv,
                "V": sol.value(V), "U": sol.value(U),
                "time_grid": np.linspace(0, float(sol.value(T)), self.N + 1),
                "phi_max": float(np.max(phi)), "phi": phi,
                "mu_v": mu_v, "mu_obst": mu_obst}

    def solve(self, verbose=False):
        candidates = [("straight",) + self._straight_path(),
                      ("nf_flow",) + self._nf_gradient_path()]
        results = []
        for name, P0, plen in candidates:
            r = self._solve_from(P0, plen, verbose)
            r["start_name"] = name
            print(f"  [warm start: {name:8s}] T={r['T']:.3f}s  max phi={r['phi_max']:.3f}  ok={r['success']}")
            results.append(r)
        feasible = [r for r in results if r["success"] and r["phi_max"] <= 1.0 + 1e-3]
        best = min(feasible if feasible else results, key=lambda r: r["T"])
        print(f"  -> best: warm start '{best['start_name']}' with T={best['T']:.3f}s")
        return best


def main():
    ap = argparse.ArgumentParser(description="Time-optimal NF ground truth (CasADi/IPOPT)")
    ap.add_argument("--N", type=int, default=100)
    ap.add_argument("--v_max", type=float, default=2.0)
    ap.add_argument("--u_max", type=float, default=1.0)
    ap.add_argument("--k_nav", type=float, default=6.0)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=None, help="output .mat path (default: data/optimal_trajectory_7obst.mat)")
    args = ap.parse_args()

    Obst = default_obstacles()
    solver = TimeOptimalNFGroundTruth([-1.0, -4.5], [0.0, 3.0], Obst,
                                      u_max=args.u_max, v_max=args.v_max,
                                      k_nav=args.k_nav, N=args.N, margin=args.margin)
    print("Solving NF-constrained time-optimal problem (CasADi/IPOPT), multi-start...")
    t0 = time.time()
    res = solver.solve(verbose=args.verbose)
    print(f"Total wall time: {time.time() - t0:.1f}s")

    status = "OK" if res["success"] else "FAILED/last-iterate"
    print(f"[{status}] optimal T = {res['T']:.4f}s   max phi_k along path = {res['phi_max']:.4f} (must be <= 1)")

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    out = args.out or os.path.join(repo, "data", "optimal_trajectory_7obst.mat")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    acc = np.vstack([res["U"].T, res["U"].T[-1]])
    scipy.io.savemat(out, {
        "pos_opt": res["P"].T, "vel_opt": res["V"].T, "acc_opt": acc,
        "t": res["time_grid"].reshape(-1, 1), "T_opt": res["T"],
        "Obst": Obst, "k_nav": args.k_nav, "v_max": args.v_max, "u_max": args.u_max,
    })
    print(f"Saved ground truth -> {out}")

    fig, ax = plt.subplots(figsize=(8, 8))
    plot_obstacles(ax, Obst)
    ax.plot(res["P"][0], res["P"][1], 'b.-', ms=3, lw=1.3, label='Time-optimal path')
    ax.plot(*solver.start, 'go', ms=10, label='Start')
    ax.plot(*solver.target, 'ro', ms=10, label='Target')
    ax.set_xlim(-6.5, 6.5); ax.set_ylim(-6.5, 6.5)
    ax.set_aspect('equal'); ax.grid(True); ax.legend(loc='best')
    ax.set_title(f"NF Time-Optimal (T={res['T']:.3f}s, max phi={res['phi_max']:.3f})")
    png = os.path.join(os.path.dirname(__file__), "optimal_trajectory_plot.png")
    fig.savefig(png, dpi=130, bbox_inches='tight')
    print(f"Saved plot -> {png}")


if __name__ == "__main__":
    main()
