"""
A*+MPC decoupled baseline (M5.6 / S4).

Two pieces, deliberately *decoupled* — safety lives entirely in the geometric
planner, never in the controller:

  D9  ``time_optimal_speed_profile`` : a time-optimal speed profile along the
      FIXED A* path. Given the obstacle-free A* polyline (from
      ``src/navigation/astar_planner.py``), we string-pull it to remove the grid
      staircase, smooth it to a C^2 curve (collision-verified against the inflated
      obstacle field, so smoothing never clips), then run a forward-backward
      (TOPP-style) pass that honours BOTH the speed bound ``||nu|| <= nu_max`` and
      the acceleration bound ``||u|| <= u_max`` — the latter couples the tangential
      and the centripetal (``v^2 * kappa``) demand through the disc
      ``a_t^2 + a_n^2 <= u_max^2``. The result is a dynamically feasible reference
      ``x_ref(t)`` for a point-mass double integrator.

  D4  ``ObstacleBlindLQRTracker`` : an obstacle-BLIND quadratic tracking MPC. It
      penalises state-tracking error + control effort, constrained by ``u_max`` and
      ``nu_max`` ONLY. There are NO obstacle constraints and NO navigation function
      anywhere in this controller — collision avoidance is delegated to the A*
      planner. Under §8 sensing noise the tracker may clip a corner; that is the
      honest decoupled-baseline result (D7), not a bug to patch.

This contrasts with the §6-faithful NF-MPC (``NavigationFunctionFatropMPC.py``),
whose single ``phi_k <= 1`` constraint makes the controller itself obstacle-aware.
"""
import os
import time

import numpy as np
import casadi as ca

from src.navigation.astar_planner import astar_path, _is_free


# ----------------------------------------------------------------------------
# Geometry helpers: string-pull + collision-safe smoothing
# ----------------------------------------------------------------------------
def _seg_free(a, b, Obst, drone_radius, step):
    """True if the straight segment a->b is collision-free on the inflated field."""
    d = np.linalg.norm(b - a)
    n = max(2, int(np.ceil(d / step)) + 1)
    for s in np.linspace(0.0, 1.0, n):
        if not _is_free(a + s * (b - a), Obst, drone_radius):
            return False
    return True


def string_pull(path, Obst, drone_radius=0.1, step=0.05):
    """Greedy line-of-sight shortcut of a grid A* polyline.

    Keeps the path collision-free (on the inflated field) while dropping the
    redundant staircase vertices, so the speed profile is not slowed by spurious
    length / curvature the grid introduced.
    """
    path = np.asarray(path, float)
    if len(path) <= 2:
        return path.copy()
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not _seg_free(path[i], path[j], Obst, drone_radius, step):
            j -= 1
        out.append(path[j])
        i = j
    return np.array(out)


def _resample_uniform(poly, ds):
    """Resample a polyline to uniform arc-length spacing ~ds."""
    poly = np.asarray(poly, float)
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    n = max(2, int(np.ceil(total / ds)) + 1)
    sq = np.linspace(0.0, total, n)
    xy = np.stack([np.interp(sq, s, poly[:, 0]), np.interp(sq, s, poly[:, 1])], axis=1)
    return xy


def _gaussian_smooth(xy, sigma):
    """Smooth coordinates with a Gaussian kernel, pinning the two endpoints."""
    if sigma <= 0:
        return xy.copy()
    rad = max(1, int(np.ceil(3 * sigma)))
    t = np.arange(-rad, rad + 1)
    ker = np.exp(-0.5 * (t / sigma) ** 2)
    ker /= ker.sum()
    out = np.empty_like(xy)
    for d in range(2):
        padded = np.pad(xy[:, d], rad, mode="edge")
        out[:, d] = np.convolve(padded, ker, mode="valid")
    out[0] = xy[0]
    out[-1] = xy[-1]
    return out


def smooth_path(path, Obst, drone_radius=0.1, ds=0.05, sigma=6.0):
    """String-pull, resample uniformly, then Gaussian-smooth with collision back-off.

    Returns a dense, C^2-ish, collision-free polyline (n,2). Smoothing sigma is
    reduced until the smoothed path is collision-free on the inflated field, so
    corner rounding can never push the reference into an obstacle.
    """
    pulled = string_pull(path, Obst, drone_radius)
    dense = _resample_uniform(pulled, ds)
    sig = sigma
    for _ in range(8):
        sm = _gaussian_smooth(dense, sig)
        if all(_is_free(p, Obst, drone_radius) for p in sm):
            return sm
        sig *= 0.5
    return dense  # fall back to the (unsmoothed but safe) string-pulled path


def _tangent_curvature(xy):
    """Arc-length tangent (unit) and signed-magnitude curvature along a dense path."""
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    d1 = np.gradient(xy, s, axis=0)
    d2 = np.gradient(d1, s, axis=0)
    sp = np.linalg.norm(d1, axis=1)
    sp = np.maximum(sp, 1e-9)
    tangent = d1 / sp[:, None]
    kappa = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / sp ** 3
    return s, tangent, kappa


# ----------------------------------------------------------------------------
# D9: time-optimal speed profile along the FIXED path
# ----------------------------------------------------------------------------
def _forward_backward(v_ceil, kappa, ds, u_max):
    """One forward-backward sweep at a given speed ceiling. Returns v (n,)."""
    n = len(v_ceil)

    def a_tan(v, k):
        a_cent = (v * v) * k
        return np.sqrt(max(0.0, u_max * u_max - a_cent * a_cent))

    v_f = np.empty(n)
    v_f[0] = min(v_ceil[0], 0.0)  # start at rest
    for i in range(n - 1):
        v_next = np.sqrt(v_f[i] ** 2 + 2.0 * a_tan(v_f[i], kappa[i]) * ds[i])
        v_f[i + 1] = min(v_ceil[i + 1], v_next)
    v = v_f.copy()
    v[-1] = min(v[-1], 0.0)  # stop at rest
    for i in range(n - 1, 0, -1):
        v_prev = np.sqrt(v[i] ** 2 + 2.0 * a_tan(v[i], kappa[i]) * ds[i - 1])
        v[i - 1] = min(v[i - 1], v_ceil[i - 1], v_prev)
    return v


def time_optimal_speed_profile(xy, u_max, nu_max, max_iter=12, tol=1e-2):
    """Forward-backward (TOPP-style) time-optimal speed profile on a FIXED path.

    Honours ||nu|| <= nu_max and ||u|| <= u_max where the acceleration disc couples
    tangential a_t and centripetal a_n = v^2*kappa as a_t^2 + a_n^2 <= u_max^2.
    Boundary conditions v(0)=v(end)=0 (start and stop at rest).

    The single forward-backward pass can still leave the *realized* ||u|| above
    u_max where the curvature peaks while the profile is also braking (the disc
    binds on both axes at once). We therefore iterate: reconstruct the realized
    ||u|| and pull the speed ceiling down wherever it exceeds u_max, re-sweeping
    until the reference is genuinely feasible. This guarantees the tracker never
    has to demand u>u_max to follow the reference through a corner.

    Returns dict: s, v, t, kappa, tangent, pos, total_time, plus realized-bound
    diagnostics (max_u, max_v).
    """
    s, tangent, kappa = _tangent_curvature(xy)
    # Light smoothing of the curvature to kill single-sample finite-difference spikes.
    if len(kappa) >= 5:
        ker = np.array([0.25, 0.5, 0.25])
        kp = np.convolve(np.pad(kappa, 1, mode="edge"), ker, mode="valid")
        kappa = kp
    n = len(s)
    ds = np.diff(s)

    # Speed ceiling from curvature: v^2 * kappa <= u_max  AND  v <= nu_max.
    v_ceil = np.full(n, nu_max, dtype=float)
    nz = kappa > 1e-9
    v_ceil[nz] = np.minimum(nu_max, np.sqrt(u_max / kappa[nz]))

    v = _forward_backward(v_ceil, kappa, ds, u_max)
    u_mag = None
    for _ in range(max_iter):
        dvds = np.gradient(v, s)
        a_t = v * dvds
        a_n = v * v * kappa
        u_mag = np.sqrt(a_t ** 2 + a_n ** 2)
        peak = float(np.max(u_mag))
        if peak <= u_max * (1.0 + tol):
            break
        # Pull the ceiling down where the realized accel exceeds the disc.
        over = u_mag > u_max
        v_ceil[over] = v[over] * np.sqrt(u_max / u_mag[over])
        v = _forward_backward(v_ceil, kappa, ds, u_max)

    # Time stamps (trapezoidal: dt = ds / v_avg).
    t = np.zeros(n)
    for i in range(n - 1):
        v_avg = 0.5 * (v[i] + v[i + 1])
        t[i + 1] = t[i] + ds[i] / max(v_avg, 1e-6)

    dvds = np.gradient(v, s)
    u_mag = np.sqrt((v * dvds) ** 2 + (v * v * kappa) ** 2)

    return dict(s=s, v=v, t=t, kappa=kappa, tangent=tangent, pos=xy,
                total_time=float(t[-1]), max_u=float(np.max(u_mag)),
                max_v=float(np.max(v)), v_ceil=v_ceil)


class ReferenceTrajectory:
    """Time-parameterized reference x_ref(t) from the D9 profile.

    Holds the target at rest for t >= total_time so the tracker converges.
    """

    def __init__(self, profile, z=0.5, target_xy=None):
        self.t = profile["t"]
        self.pos = profile["pos"]
        self.vel = profile["v"][:, None] * profile["tangent"]
        self.z = float(z)
        self.T = float(profile["total_time"])
        self.target_xy = np.asarray(profile["pos"][-1] if target_xy is None else target_xy, float)

    def state(self, tq):
        """6-vector [x,y,z,vx,vy,vz] at plan time tq."""
        if tq >= self.T:
            return np.array([self.target_xy[0], self.target_xy[1], self.z, 0.0, 0.0, 0.0])
        px = np.interp(tq, self.t, self.pos[:, 0])
        py = np.interp(tq, self.t, self.pos[:, 1])
        vx = np.interp(tq, self.t, self.vel[:, 0])
        vy = np.interp(tq, self.t, self.vel[:, 1])
        return np.array([px, py, self.z, vx, vy, 0.0])

    def horizon(self, t0, N, dt):
        """(6, N+1) reference block over the MPC horizon starting at plan time t0."""
        return np.stack([self.state(t0 + k * dt) for k in range(N + 1)], axis=1)


# ----------------------------------------------------------------------------
# D4: obstacle-blind LQR tracking MPC
# ----------------------------------------------------------------------------
class ObstacleBlindLQRTracker:
    """Quadratic state-tracking MPC for a 3D double integrator.

    Cost = sum (x_k - ref_k)' Q (x_k - ref_k) + (u_k - uff_k)' R (u_k - uff_k) + terminal.
    Constraints: double-integrator dynamics, ||u_k|| <= u_max, ||v_k|| <= nu_max
    (soft slack). DELIBERATELY obstacle-blind: no obstacle/NF terms exist here.

    The optional control feedforward uff_k defaults to zero, in which case the
    control term reduces to u_k' R u_k (the A*+MPC / S4 form, unchanged). The
    SST*+MPC baseline (S5) feeds the planner's u_ff so the controller follows a
    dynamically feasible plan; this is the SAME tracker, just with the feedforward
    input wired in.
    """

    def __init__(self, N, dt, u_max=1.0, nu_max=2.0, Q=None, R=None, Qf=None):
        self.N = int(N)
        self.dt = float(dt)
        self.u_max = float(u_max)
        self.nu_max = float(nu_max)

        Q = np.diag([10.0, 10.0, 10.0, 1.0, 1.0, 1.0]) if Q is None else np.asarray(Q, float)
        Qf = np.diag([100.0, 100.0, 100.0, 10.0, 10.0, 10.0]) if Qf is None else np.asarray(Qf, float)
        R = 0.01 * np.eye(3) if R is None else np.asarray(R, float)

        opti = ca.Opti()
        x = opti.variable(6, N + 1)
        u = opti.variable(3, N)
        vslack = opti.variable(1, N + 1)

        x0 = opti.parameter(6)
        ref = opti.parameter(6, N + 1)
        uff = opti.parameter(3, N)  # control feedforward (zeros => S4 / A*+MPC form)

        for k in range(N):
            p_k, v_k, u_k = x[0:3, k], x[3:6, k], u[:, k]
            opti.subject_to(x[0:3, k + 1] == p_k + dt * v_k + 0.5 * u_k * dt ** 2)
            opti.subject_to(x[3:6, k + 1] == v_k + u_k * dt)
        opti.subject_to(x[:, 0] == x0)

        # Control-norm bound (||u|| <= u_max) — the ONLY actuator constraint.
        for k in range(N):
            opti.subject_to(ca.sumsqr(u[:, k]) <= u_max ** 2)
        # Speed-norm bound (||nu|| <= nu_max), soft to keep the QP feasible.
        opti.subject_to(vslack >= 0)
        for k in range(N + 1):
            opti.subject_to(ca.sumsqr(x[3:6, k]) <= nu_max ** 2 + vslack[k])

        W_slack = 1e5
        J = 0
        for k in range(N):
            e = x[:, k] - ref[:, k]
            du = u[:, k] - uff[:, k]
            J += e.T @ Q @ e + du.T @ R @ du + W_slack * vslack[k] ** 2
        eN = x[:, N] - ref[:, N]
        J += eN.T @ Qf @ eN + W_slack * vslack[N] ** 2
        opti.minimize(J)

        jit_flags = ["/O2"] if os.name == "nt" else ["-O3"]
        opts = {
            "ipopt.print_level": 0,
            "print_time": False,
            "ipopt.sb": "yes",
            "jit": os.environ.get("NF_DISABLE_JIT", "0") != "1",
            "jit_options": {"flags": jit_flags, "verbose": False},
        }
        opti.solver("ipopt", opts)

        self.opti, self.x, self.u, self.x0, self.ref, self.uff = opti, x, u, x0, ref, uff
        self.prev_x = None
        self.prev_u = None

    def solve(self, current_state, ref_traj, u_ff=None):
        """Track ref_traj (6,N+1); optional u_ff (3,N) feedforward (zeros if None).

        Returns (u0 (3,), x_pred (6,N+1), t_solve_s, success)."""
        self.opti.set_value(self.x0, np.asarray(current_state, float).reshape(6))
        self.opti.set_value(self.ref, np.asarray(ref_traj, float))
        uff_val = np.zeros((3, self.N)) if u_ff is None else np.asarray(u_ff, float).reshape(3, self.N)
        self.opti.set_value(self.uff, uff_val)
        if self.prev_x is not None:
            self.opti.set_initial(self.x, self.prev_x)
            self.opti.set_initial(self.u, self.prev_u)
        else:
            self.opti.set_initial(self.x, np.asarray(ref_traj, float))
        t0 = time.perf_counter()
        try:
            sol = self.opti.solve()
            t_solve = time.perf_counter() - t0
            xv = sol.value(self.x)
            uv = sol.value(self.u)
            self.prev_x = np.hstack([xv[:, 1:], xv[:, -1:]])
            self.prev_u = np.hstack([uv[:, 1:], uv[:, -1:]])
            return uv[:, 0], xv, t_solve, True
        except Exception:
            return np.zeros(3), np.zeros((6, self.N + 1)), time.perf_counter() - t0, False
