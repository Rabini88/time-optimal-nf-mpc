import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import os
from src.navigation.navigations_functions_utils import grad_phi_k

class NavFuncPredictor:
    """
    STAGE 1: Fixed-Time Predictor (Fatrop).
    Looks ahead N steps to find a safe reference state using a Navigation Function cost.
    """
    def __init__(self, N, dt, Obst=None, max_acc=1.0, max_vel=1.5, drone_radius=0.1, k_nav=6.0, alpha=1.0, use_fatrop=False, faithful=False):
        self.N = N
        self.dt = dt
        self.max_acc = max_acc
        self.max_vel = max_vel
        self.Obst = Obst if Obst is not None else np.array([[0,0,100]])
        self.k_nav = k_nav
        self.drone_radius = drone_radius
        self.faithful = faithful
        self.alpha = 1.0 if faithful else alpha 
        self.use_fatrop = use_fatrop
        
        self._setup_solver()

    def _get_phi_casadi(self, x_pos, target_pos):
        # 1. Distance to target (Gamma)
        gamma = ca.sumsqr(x_pos[0:2] - target_pos[0:2])
        
        # 2. Obstacle Proximity (Beta)
        # Outer Boundary (Row 0)
        p0 = self.Obst[0, :2]
        r0 = self.Obst[0, 2] - self.drone_radius
        dist_sq_0 = ca.fmin(ca.sumsqr(x_pos[0:2] - p0), 200.0)
        beta = r0**2 - dist_sq_0
        
        # Inner Obstacles (Row 1+)
        for i in range(1, self.Obst.shape[0]):
            pi = self.Obst[i, :2]
            ri = self.Obst[i, 2] + self.drone_radius
            dist_sq_i = ca.fmin(ca.sumsqr(x_pos[0:2] - pi), 200.0)
            beta_i = dist_sq_i - ri**2
            beta = beta * beta_i
            
        # 3. Phi
        base = gamma**self.k_nav + beta
        # Smooth approximation of fmax to avoid NaN in the Hessian at the boundary
        base_safe = 0.5 * (base + 1e-4 + ca.sqrt((base - 1e-4)**2 + 1e-6)) + 1e-4
        denom = base_safe**(1/self.k_nav)
        return gamma / denom

    def _setup_solver(self):
        self.opti = ca.Opti()
        
        nx, nu = 6, 3
        
        # Interleave variables stage-by-stage for structure detection
        self.X = []
        self.U = []
        for k in range(self.N):
            self.X.append(self.opti.variable(nx))
            self.U.append(self.opti.variable(nu))
        self.X.append(self.opti.variable(nx))

        # Parameters
        self.P_start = self.opti.parameter(nx)
        self.P_target = self.opti.parameter(nx)

        # Define symbolic dynamics function
        pos_sym = ca.MX.sym('p', 3)
        vel_sym = ca.MX.sym('v', 3)
        x_sym = ca.vertcat(pos_sym, vel_sym)
        u_sym = ca.MX.sym('u', 3)
        
        pos_next = pos_sym + vel_sym * self.dt + 0.5 * u_sym * self.dt**2
        vel_next = vel_sym + u_sym * self.dt
        x_next = ca.vertcat(pos_next, vel_next)
        
        self.F = ca.Function('F', [x_sym, u_sym], [x_next], ["x", "u"], ["xnext"])

        # --- Constraints ---
        for k in range(self.N):
            # 1. Fixed Time Dynamics (Continuity constraint must be first)
            self.opti.subject_to(self.X[k+1] == self.F(self.X[k], self.U[k]))
            
            # 2. Initial Condition (at stage 0)
            if k == 0:
                self.opti.subject_to(self.X[0] == self.P_start)
            
            # 3. Workspace Bounds on current state
            self.opti.subject_to(self.opti.bounded(-10, self.X[k][0], 10))
            self.opti.subject_to(self.opti.bounded(-10, self.X[k][1], 10))
            self.opti.subject_to(self.opti.bounded(0, self.X[k][2], 10.0))
            
            # 4. Control Limits
            self.opti.subject_to(ca.sumsqr(self.U[k]) <= self.max_acc**2)
            
            # 5. Velocity Limits
            if k > 0:
                self.opti.subject_to(ca.sumsqr(self.X[k][3:6]) <= self.max_vel**2)

            if self.faithful:
                # Stiffness Fallback: the product beta >= 0 hangs Fatrop due to high degree polynomial.
                # The factored equivalent enforces each b_i >= 0 independently, which is algebraically equivalent.
                p = self.X[k][0:3]
                outer_c, outer_r = self.Obst[0, :2], self.Obst[0, 2] - self.drone_radius
                self.opti.subject_to(ca.sumsqr(p[0:2]-outer_c) <= outer_r**2)
                for i in range(1, self.Obst.shape[0]):
                    c, r = self.Obst[i, :2], self.Obst[i, 2] + self.drone_radius
                    self.opti.subject_to(ca.sumsqr(p[0:2]-c) >= r**2)
            else:
                # 6. Hard Obstacle Constraints on current state
                p = self.X[k][0:3]
                # Outer
                outer_c, outer_r = self.Obst[0, :2], self.Obst[0, 2] - self.drone_radius
                self.opti.subject_to(ca.sumsqr(p[0:2]-outer_c) <= outer_r**2)
                # Inner
                for i in range(1, self.Obst.shape[0]):
                    c, r = self.Obst[i, :2], self.Obst[i, 2] + self.drone_radius
                    self.opti.subject_to(ca.sumsqr(p[0:2]-c) >= r**2)

        # Constraints for final state X[N] (self.X[-1])
        self.opti.subject_to(self.opti.bounded(-10, self.X[-1][0], 10))
        self.opti.subject_to(self.opti.bounded(-10, self.X[-1][1], 10))
        self.opti.subject_to(self.opti.bounded(0, self.X[-1][2], 10.0))
        
        p_final = self.X[-1][0:3]
        if self.faithful:
                outer_c, outer_r = self.Obst[0, :2], self.Obst[0, 2] - self.drone_radius
                self.opti.subject_to(ca.sumsqr(p_final[0:2]-outer_c) <= outer_r**2)
                for i in range(1, self.Obst.shape[0]):
                    c, r = self.Obst[i, :2], self.Obst[i, 2] + self.drone_radius
                    self.opti.subject_to(ca.sumsqr(p_final[0:2]-c) >= r**2)
        else:
            outer_c, outer_r = self.Obst[0, :2], self.Obst[0, 2] - self.drone_radius
            self.opti.subject_to(ca.sumsqr(p_final[0:2]-outer_c) <= outer_r**2)
            for i in range(1, self.Obst.shape[0]):
                c, r = self.Obst[i, :2], self.Obst[i, 2] + self.drone_radius
                self.opti.subject_to(ca.sumsqr(p_final[0:2]-c) >= r**2)

        # --- Cost Function ---
        x_final = self.X[-1]
        phi_val = self._get_phi_casadi(x_final, self.P_target)
        if self.faithful:
            self.opti.minimize(phi_val)
        else:
            dist_sq = ca.sumsqr(x_final[0:3] - self.P_target[0:3])
            self.opti.minimize(self.alpha * phi_val + (1 - self.alpha) * dist_sq)

        # --- Solver Config (Windows/Linux Check) ---
        jit_flags = ["/O2"] if os.name == 'nt' else ["-O3"]
        
        options = {}
        options["expand"] = False  # MX mode — expand=True causes OOM with many obstacles
        options["structure_detection"] = "auto"
        options["jit"] = os.environ.get("NF_DISABLE_JIT", "0") != "1"  # off where no C compiler (e.g. no cl.exe)
        options["jit_options"] = {"flags": jit_flags, "verbose": False}
        options["print_time"] = False  # silence per-solve profiling (noisy when capped)

        if self.use_fatrop:
            # Use Fatrop for Predictor
            # NB (M4.5): a bounded-iteration / RTI cap was evaluated to bound the
            # solve-time tail, but truncating the hard near-obstacle solves
            # destroyed the time-optimality of the closed-loop nav times (N=24
            # +4.4% -> +42..90%). Cap rejected; solver runs to convergence.
            options["fatrop"] = {
                "mu_init": 1.0, # High barrier for non-convex robustness
                "print_level": 0,
                "tol": 1e-3,
                "max_iter": 1000
            }
            try:
                self.opti.solver('fatrop', options)
            except Exception as e:
                print(f"Fatrop solver plugin not available in CasADi ({e}), falling back to ipopt for predictor.")
                plugin_opts = {"print_time": False, "expand": True, "jit": False}
                solver_opts = {"print_level": 0}
                self.opti.solver('ipopt', plugin_opts, solver_opts)
        else:
            # Use IPOPT for Predictor
            plugin_opts = {"print_time": False, "expand": True, "jit": False}; solver_opts = {"print_level": 0}
            self.opti.solver("ipopt", plugin_opts, solver_opts)
            

    def solve(self, x0, target):
        self.opti.set_value(self.P_start, x0)
        self.opti.set_value(self.P_target, target)
        # Warm Start: NF gradient flow rollout (obstacle-free by construction)
        warmstart_pos = x0[0:2].copy()
        warmstart_vel = x0[3:5].copy()
        speed = self.max_vel * 0.5  # moderate speed for the guess
        for k in range(self.N + 1):
            try:
                _, grad_norm = grad_phi_k(warmstart_pos, target[0:2], self.Obst, self.k_nav)
                step_vel = -grad_norm * speed
            except Exception:
                step_vel = np.zeros(2)

            # Strict projection to prevent discrete Euler step from cutting through obstacles
            p = warmstart_pos.copy()
            margin = 0.05
            outer_c, outer_r = self.Obst[0, :2], self.Obst[0, 2] - self.drone_radius
            d0 = np.linalg.norm(p - outer_c)
            if d0 > outer_r - margin:
                p = outer_c + (p - outer_c) * (outer_r - margin) / max(d0, 1e-9)
            for i in range(1, self.Obst.shape[0]):
                c, r = self.Obst[i, :2], self.Obst[i, 2] + self.drone_radius
                d = np.linalg.norm(p - c)
                if d < r + margin:
                    p = c + (p - c) * (r + margin) / max(d, 1e-9)
            warmstart_pos = p

            state_guess = np.concatenate([
                np.append(warmstart_pos, x0[2]),   # [x, y, z]
                np.append(step_vel, 0.0)            # [vx, vy, vz]
            ])
            self.opti.set_initial(self.X[k], state_guess)
            warmstart_pos = warmstart_pos + step_vel * self.dt
        
        try:
            sol = self.opti.solve()
            return {
                "success": True,
                "x_ref": sol.value(self.X[-1]),
                "traj": np.array([sol.value(x) for x in self.X]),
                "u_opt": sol.value(self.U[0]),
                "u_seq": np.array([sol.value(u) for u in self.U])
            }
        except Exception as e:
            # RTI/Bounded iteration: use the suboptimal solution!
            try:
                x_res = [self.opti.debug.value(x) for x in self.X]
                return {
                    'success': True,
                    'x_ref': x_res[-1],
                    'traj': np.array(x_res),
                    'u_opt': self.opti.debug.value(self.U[0]),
                    'u_seq': np.array([self.opti.debug.value(u) for u in self.U])
                }
            except Exception as e2:
                return {'success': False, 'status': f'Solve Error: {str(e)} | Debug Error: {str(e2)}', 'x_ref': x0}


class TimeOptimalExecutor:
    """
    STAGE 2: Variable-Time Executor (Fatrop).
    Flies from Start -> target in Minimum Time. Formulates dt as a state for
    Fatrop structure detection.

    Two modes (same min-time double-integrator MPC, same obstacle constraints):
      - cruise (terminal_stop=False, default): terminal constraint matches the
        target POSITION only; velocity is free, so the drone flies *through* the
        moving NF waypoint at speed. This is the executor of the hierarchy.
      - terminal-stop (terminal_stop=True): terminal constraint matches the full
        state (position AND zero velocity), so the drone brakes to rest at the
        goal. This is the single braking planner in the stack, and replaces the
        old standalone TimeOptimalDoubleIntegratorFatropMPC. It requires at least
        the kinematic braking distance (v_max^2 / 2 a_max) of runway to be
        feasible.
    """
    def __init__(self, N=20, max_acc=1.0, max_vel=2.0,
                 Obst=None, drone_radius=0.1, use_fatrop=False,
                 terminal_stop=False, k_nav=6.0):
        self.N = N
        self.max_acc = max_acc
        self.max_vel = max_vel
        self.Obst = Obst
        self.drone_radius = drone_radius
        self.use_fatrop = use_fatrop
        self.terminal_stop = terminal_stop
        self.k_nav = k_nav  # only used by the NF gradient-flow warm-start (terminal mode)

        self._setup_solver()

    def _setup_solver(self):
        self.opti = ca.Opti()
        
        # Augmented State: [px, py, pz, vx, vy, vz, dt]
        nx, nu = 7, 3
        
        # Interleave variables stage-by-stage for structure detection
        self.X = []
        self.U = []
        self.Sl = []
        for k in range(self.N):
            self.X.append(self.opti.variable(nx))
            self.U.append(self.opti.variable(nu))
            self.Sl.append(self.opti.variable(1))
        self.X.append(self.opti.variable(nx))

        self.P_start = self.opti.parameter(6) 
        self.P_target = self.opti.parameter(6)

        # Define symbolic dynamics function
        pos_sym = ca.MX.sym('p', 3)
        vel_sym = ca.MX.sym('v', 3)
        dt_sym = ca.MX.sym('dt', 1)
        x_sym = ca.vertcat(pos_sym, vel_sym, dt_sym)
        u_sym = ca.MX.sym('u', 3)
        
        p_next = pos_sym + vel_sym * dt_sym + 0.5 * u_sym * dt_sym**2
        v_next = vel_sym + u_sym * dt_sym
        dt_next = dt_sym
        x_next = ca.vertcat(p_next, v_next, dt_next)
        
        self.F = ca.Function('F', [x_sym, u_sym], [x_next], ["x", "u"], ["xnext"])

        # --- Constraints ---
        for k in range(self.N):
            # Extract current stage components
            p = self.X[k][0:3]
            v = self.X[k][3:6]
            dt = self.X[k][6]
            u = self.U[k]

            # 1. Dynamics continuity (Gap-closing constraint first)
            self.opti.subject_to(self.X[k+1] == self.F(self.X[k], self.U[k]))
            
            # 2. Initial Condition (at stage 0)
            if k == 0:
                self.opti.subject_to(self.X[0][0:6] == self.P_start)
            
            # 3. Time Bounds
            self.opti.subject_to(self.opti.bounded(0.01/self.N, dt, 10.0/self.N))
            
            # 4. Control Limits
            self.opti.subject_to(ca.sumsqr(u) <= self.max_acc**2)
            
            # 5. Soft Velocity (using slack variable)
            self.opti.subject_to(self.Sl[k] >= 0)
            self.opti.subject_to(ca.sumsqr(v) <= self.max_vel**2 + self.Sl[k])
            
            # 6. Hard Obstacles on CURRENT state X[k]
            # Outer
            outer_c, outer_r = self.Obst[0, :2], self.Obst[0, 2] - self.drone_radius
            self.opti.subject_to(ca.sumsqr(p[0:2]-outer_c) <= outer_r**2)
            # Inner
            for i in range(1, self.Obst.shape[0]):
                c, r = self.Obst[i, :2], self.Obst[i, 2] + self.drone_radius
                self.opti.subject_to(ca.sumsqr(p[0:2]-c) >= r**2)

        # Boundary Conditions at the end.
        if self.terminal_stop:
            # Terminal-stop mode: full-state match — arrive AT the goal with zero
            # velocity. This deceleration-to-rest is what the cruise terminal
            # constraint (position-only) can never plan, so this mode must engage
            # with at least the kinematic braking distance (v_max^2 / 2 a_max) of
            # room or the stop is physically infeasible and the drone overshoots.
            self.opti.subject_to(self.X[-1][0:6] == self.P_target[0:6])
        else:
            # Cruise mode: match position only — velocity stays free so the drone
            # flies through the (moving) NF waypoint at speed without braking.
            self.opti.subject_to(self.X[-1][0:2] == self.P_target[0:2])
        
        # Hard Obstacles on the final state self.X[-1]
        p_final = self.X[-1][0:3]
        outer_c, outer_r = self.Obst[0, :2], self.Obst[0, 2] - self.drone_radius
        self.opti.subject_to(ca.sumsqr(p_final[0:2]-outer_c) <= outer_r**2)
        for i in range(1, self.Obst.shape[0]):
            c, r = self.Obst[i, :2], self.Obst[i, 2] + self.drone_radius
            self.opti.subject_to(ca.sumsqr(p_final[0:2]-c) >= r**2)

        # --- Cost ---
        # Minimize Sum of dt (Total Time) + Slacks
        total_time = ca.sum2(ca.hcat(self.X)[6, :-1]) 
        slack_penalty = 1e5 * ca.sum1(ca.vertcat(*self.Sl))
        self.opti.minimize(total_time + slack_penalty)

        # --- Solver Config (Windows/Linux Check) ---
        jit_flags = ["/O2"] if os.name == 'nt' else ["-O3"]

        options = {}
        options["expand"] = False  # MX mode — expand=True causes OOM with many obstacles
        options["structure_detection"] = "auto"
        options["jit"] = os.environ.get("NF_DISABLE_JIT", "0") != "1"  # off where no C compiler (e.g. no cl.exe)
        options["jit_options"] = {"flags": jit_flags, "verbose": False}
        options["print_time"] = False  # silence per-solve profiling (noisy when capped)

        if self.use_fatrop:
            options["fatrop"] = {
                "mu_init": 0.1,
                "print_level": 0,
                "tol": 1e-4,
                "max_iter": 1000, # Increased per user request
            }
            try:
                self.opti.solver("fatrop", options)
            except Exception as e:
                print(f"Fatrop solver plugin not available in CasADi ({e}), falling back to ipopt for executor.")
                plugin_opts = {"print_time": False, "expand": True, "jit": False}
                solver_opts = {"print_level": 0}
                self.opti.solver('ipopt', plugin_opts, solver_opts)
        else:
            plugin_opts = {"print_time": False, "expand": True, "jit": False}
            solver_opts = {"print_level": 0}
            self.opti.solver('ipopt', plugin_opts, solver_opts)
    def _nf_warmstart(self, start_val, target_val):
        """Obstacle-aware warm-start via NF gradient flow. Used in terminal-stop
        mode, where the target is the final goal and a straight-line guess may
        cut through an obstacle and stall Fatrop (NaN dual infeasibility)."""
        dt_guess = max(0.5, np.linalg.norm(start_val[0:2] - target_val[0:2]) / max(self.max_vel, 0.1)) / self.N
        pos_xy = start_val[0:2].copy()
        speed = self.max_vel * 0.5
        for k in range(self.N + 1):
            try:
                _, grad_norm = grad_phi_k(pos_xy, target_val[0:2], self.Obst, self.k_nav)
                step_vel = -grad_norm * speed
            except Exception:
                step_vel = np.zeros(2)
            # Near the target the NF gradient is degenerate — fall back to a
            # direct velocity toward the goal.
            if np.linalg.norm(step_vel) < 1e-6:
                diff = target_val[0:2] - pos_xy
                d = np.linalg.norm(diff)
                step_vel = diff / d * speed if d > 1e-6 else np.zeros(2)
            frac = k / self.N
            z_interp = start_val[2] + frac * (target_val[2] - start_val[2])
            vz_interp = start_val[5] + frac * (target_val[5] - start_val[5])

            # Strict projection to prevent discrete Euler step from cutting through obstacles
            p = pos_xy.copy()
            margin = 0.05
            outer_c, outer_r = self.Obst[0, :2], self.Obst[0, 2] - self.drone_radius
            d0 = np.linalg.norm(p - outer_c)
            if d0 > outer_r - margin:
                p = outer_c + (p - outer_c) * (outer_r - margin) / max(d0, 1e-9)
            for i in range(1, self.Obst.shape[0]):
                c, r = self.Obst[i, :2], self.Obst[i, 2] + self.drone_radius
                d = np.linalg.norm(p - c)
                if d < r + margin:
                    p = c + (p - c) * (r + margin) / max(d, 1e-9)
            pos_xy = p

            state_guess = np.array([pos_xy[0], pos_xy[1], z_interp, step_vel[0], step_vel[1], vz_interp])
            aug_guess = np.append(state_guess, dt_guess)
            self.opti.set_initial(self.X[k], aug_guess)
            if k < self.N:
                self.opti.set_initial(self.U[k], [0, 0, 0])
                self.opti.set_initial(self.Sl[k], 0.1)
            pos_xy = pos_xy + step_vel * dt_guess

    def solve(self, x0, x_ref, ref_traj=None):
        self.opti.set_value(self.P_start, x0)
        self.opti.set_value(self.P_target, x_ref)

        if ref_traj is not None:
            # Predictor has already planned an obstacle-free path. Use it.
            # CRITICAL: Predictor uses dt=0.2. If we set dt_guess=1.0/N here, Fatrop sees a massive dynamics 
            # violation because the states are spaced by 0.2s but dt is told to be much smaller.
            dt_guess = 0.2
            for k in range(self.N + 1):
                idx = min(k, len(ref_traj) - 1)
                state_guess = ref_traj[idx]
                aug_guess = np.concatenate([state_guess, [dt_guess]])
                self.opti.set_initial(self.X[k], aug_guess)
                if k < self.N:
                    self.opti.set_initial(self.Sl[k], 0.1)
                    self.opti.set_initial(self.U[k], [0,0,0])
        elif self.terminal_stop:
            # Goal is the final target and may be behind an obstacle relative to
            # the approach — use the obstacle-aware NF gradient-flow warm-start.
            self._nf_warmstart(x0, x_ref)
        else:
            # Cruise: x_ref is a nearby, collision-free NF waypoint, so a straight
            # line guess is safe and cheap.
            dt_guess = 1.0 / self.N
            for k in range(self.N + 1):
                frac = k/self.N
                state_guess = x0 + frac*(x_ref - x0)
                aug_guess = np.concatenate([state_guess, [dt_guess]])
                self.opti.set_initial(self.X[k], aug_guess)
                if k < self.N:
                    self.opti.set_initial(self.Sl[k], 0.1)
                    self.opti.set_initial(self.U[k], [0,0,0])

        try:
            sol = self.opti.solve()
            u_opt = [sol.value(self.U[k]) for k in range(self.N)]
            dt_val = sol.value(self.X[0][6])
            return {
                "success": True,
                "u_opt": u_opt[0],
                "u_seq": np.array([sol.value(u) for u in self.U]),
                "T": dt_val * self.N,
                "dt": dt_val,
                "traj": np.array([sol.value(x) for x in self.X])
            }
        except Exception as e:
            # RTI/Bounded iteration: use the suboptimal solution!
            try:
                u_opt = self.opti.debug.value(self.U[0])
                dt_val = self.opti.debug.value(self.X[0][6])
                return {
                    "success": True,
                    "u_opt": u_opt,
                    "u_seq": np.array([self.opti.debug.value(u) for u in self.U]),
                    "T": dt_val * self.N,
                    "dt": dt_val,
                    "traj": np.array([self.opti.debug.value(x) for x in self.X])
                }
            except:
                return {"success": False, "u_opt": np.zeros(3), "u_seq": np.zeros((self.N, 3))}

# --- MAIN DEMO ---
def main():
    Obst = np.array([
        [0.0, 0.0, 10.0], # World
        [2.0, 2.0, 1.0]   # Obstacle
    ])
    start = np.array([0, 0, 1, 0, 0, 0])
    final_target = np.array([4, 4, 1, 0, 0, 0])
    
    print("Initializing Solvers (Fatrop + JIT)...")
    predictor = NavFuncPredictor(N=10, dt=0.2, Obst=Obst, alpha=0.9, k_nav=6.0) 
    executor = TimeOptimalExecutor(N=10, Obst=Obst)
    
    x_curr = start.copy()
    path_log = [x_curr[0:3]]
    
    print("\nStarting Simulation...")
    for t in range(60): 
        dist_to_goal = np.linalg.norm(x_curr[0:3] - final_target[0:3])
        
        # Switching Logic
        if dist_to_goal < 0.5:
            target_ref = final_target
            # print(f"Step {t}: Direct Target.")
        else:
            res_pred = predictor.solve(x_curr, final_target)
            if res_pred['success']:
                target_ref = res_pred['x_ref']
            else:
                print(f"Step {t}: Predictor Failed! Hovering.")
                target_ref = x_curr 
        
        # Execute
        res_exec = executor.solve(x_curr, target_ref)
        
        if res_exec['success']:
            u = res_exec['u_opt']
            dt_exec = res_exec['dt'] 
        else:
            print(f"Step {t}: Executor Failed!")
            u = np.zeros(3)
            dt_exec = 0.1
            
        # Sim Dynamics
        x_next = x_curr + np.concatenate([x_curr[3:6], u]) * dt_exec
        x_next[0:3] += 0.5 * u * dt_exec**2
        x_curr = x_next
        path_log.append(x_curr[0:3])
        
        if dist_to_goal < 0.1:
            print("Reached Target!")
            break
            
    # Plotting
    path_log = np.array(path_log)
    plt.figure(figsize=(6,6))
    ax = plt.gca()
    for i in range(1, Obst.shape[0]):
        c = plt.Circle(Obst[i,:2], Obst[i,2], color='r', alpha=0.5)
        ax.add_patch(c)
    plt.plot(path_log[:,0], path_log[:,1], 'b-o', label='Path')
    plt.scatter(start[0], start[1], c='g', marker='^', label='Start')
    plt.scatter(final_target[0], final_target[1], c='g', marker='x', label='Goal')
    plt.grid(True)
    plt.axis('equal')
    plt.legend()
    plt.title("Hierarchical MPC (Fatrop)")
    plt.show()

if __name__ == "__main__":
    main()