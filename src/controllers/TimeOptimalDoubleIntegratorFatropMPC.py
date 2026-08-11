import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import scipy.io
import os
from src.navigation.navigations_functions_utils import grad_phi_k

class TimeOptimalDoubleIntegratorFatropMPC:
    """Standalone time-optimal double-integrator MPC that drives to the goal and
    stops (full-state terminal constraint).

    NOTE (B1 unification): in the hierarchical NF-MPC experiment stack this is
    superseded by ``TimeOptimalExecutor(terminal_stop=True)`` in
    NavigationFunctionFatropMPC.py — the same formulation behind a mode flag.
    Retained only for the standalone (non-NF) baseline and the legacy MuJoCo /
    simple demos. Prefer the unified executor for new code.
    """
    def __init__(self, N=20, max_acc=1.0, max_vel=1.0,
                 Obst=None, 
                 T_init_guess=5.0,
                 drone_radius=0.0,
                 use_fatrop=False,
                 k_nav=6.0):
        """
        Time Optimal Double Integrator MPC using Fatrop/CasADi.
        
        Args:
            N: Number of control intervals
            max_acc: Maximum acceleration (spherical limit)
            max_vel: Maximum velocity (spherical limit)
            Obst: Obstacle matrix (N_obs x 3). Row 0 is outer boundary (stay inside),
                  Rows 1+ are inner obstacles (stay outside). [x, y, r]
            T_init_guess: Initial guess for total time
            drone_radius: Radius of the drone to account for in collision avoidance
            use_fatrop: Whether to use specialized Fatrop solver or general-purpose IPOPT
        """
        self.N = N
        self.max_acc = max_acc
        self.max_vel = max_vel
        if Obst is None:
            self.Obst = np.array([[0,0,100]]) # Default large world
        else:
            self.Obst = Obst
        self.T_init_guess = T_init_guess
        self.drone_radius = drone_radius
        self.use_fatrop = use_fatrop
        self.k_nav = k_nav

        self._setup_solver()

    def _setup_solver(self):
        # --- Dynamics Definition ---
        # States: [px, py, pz, vx, vy, vz, dt] (7)
        # We augment the state with 'dt' to make time optimization OCP-structured
        pos = ca.MX.sym('p', 3)
        vel = ca.MX.sym('v', 3)
        dt_state = ca.MX.sym('dt', 1)
        x = ca.vertcat(pos, vel, dt_state)

        # Controls: [ux, uy, uz] (3)
        acc = ca.MX.sym('a', 3)
        u = acc

        # Dynamics: Double Integrator + Constant dt
        # p_{k+1} = p_k + v_k * dt + 0.5 * u_k * dt^2
        # v_{k+1} = v_k + u_k * dt
        # dt_{k+1} = dt_k
        pos_next = pos + vel * dt_state + 0.5 * u * dt_state**2
        vel_next = vel + u * dt_state
        dt_next = dt_state 
        
        x_next = ca.vertcat(pos_next, vel_next, dt_next)
        
        # Function F(x, u) -> x_next
        self.F = ca.Function('F', [x, u], [x_next], ["x", "u"], ["xnext"])

        nx = x.numel()
        nu = u.numel()

        # --- Optimization Setup ---
        self.opti = ca.Opti()

        self.X = []
        self.U = []
        self.Sl = []

        # Create variables for each stage
        for k in range(self.N):
            self.X.append(self.opti.variable(nx))
            self.U.append(self.opti.variable(nu))
            self.Sl.append(self.opti.variable(1))
        
        # Final state
        self.X.append(self.opti.variable(nx))

        # Parameters for MPC (Start and Target)
        self.X0_param = self.opti.parameter(6)       # Start State (pos, vel)
        self.Target_param = self.opti.parameter(6)   # Target State (pos, vel)

        # --- Constraints ---
        for k in range(self.N):
            # Multiple shooting gap-closing constraint
            self.opti.subject_to(self.X[k+1] == self.F(self.X[k], self.U[k]))
            
            if k == 0:
                # Initial condition constraint (excluding dt, which is free but constant)
                self.opti.subject_to(self.X[0][0:6] == self.X0_param)

            # Control Constraints (Spherical)
            self.opti.subject_to(ca.sumsqr(self.U[k]) <= self.max_acc**2)

            # Velocity Constraints (Spherical) - Soft Constraint
            # Slack variable for velocity constraint
            self.opti.subject_to(self.Sl[k] >= -1e-7)
            self.opti.subject_to(ca.sumsqr(self.X[k][3:6]) <= self.max_vel**2 + self.Sl[k])

            # Time Constraints (Positive and bounded)
            # X[k][6] is dt. Bounds ensure numerical stability.
            self.opti.subject_to(0.1/self.N <= self.X[k][6]) 
            self.opti.subject_to(self.X[k][6] <= 20.0/self.N)

            # Obstacle Avoidance
            p_curr = self.X[k][0:3]
            
            # Outer Boundary (Row 0) - Stay Inside
            # Effective radius = Obstacle Radius - Drone Radius
            r_outer = self.Obst[0,2] - self.drone_radius
            self.opti.subject_to((p_curr[0] - self.Obst[0,0])**2 + (p_curr[1] - self.Obst[0,1])**2 <= r_outer**2)

            # Inner Obstacles (Row 1+) - Stay Outside
            # Effective radius = Obstacle Radius + Drone Radius
            for i in range(1, self.Obst.shape[0]):
                r_inner = self.Obst[i,2] + self.drone_radius
                self.opti.subject_to((p_curr[0] - self.Obst[i,0])**2 + (p_curr[1] - self.Obst[i,1])**2 >= r_inner**2)
            
        # Final Constraints
        self.opti.subject_to(self.X[-1][0:6] == self.Target_param)
        
        # --- Cost Function ---
        # Convert lists to CasADi matrices for cost calculation
        X_mat = ca.hcat(self.X)
        Sl_mat = ca.hcat(self.Sl)
        
        # Minimize Total Time (Sum of dt's) + Soft Constraint Penalty
        self.opti.minimize(ca.sum2(X_mat[6, :]) + 1e5 * ca.sum2(Sl_mat))

        # --- Solver Options ---
        jit_flags = ["/O2"] if os.name == 'nt' else ["-O3"]
        options = {}
        options["expand"] = False  # MX mode — expand=True causes OOM with many obstacles
        options["structure_detection"] = "auto"  # Crucial for Fatrop
        options["jit"] = False
        options["jit_options"] = {"flags": jit_flags, "verbose": False}
        
        if self.use_fatrop:
            options["fatrop"] = {
                "mu_init": 1.0,
                "print_level": 0,
                "tol": 1e-4,
            }
            try:
                self.opti.solver("fatrop", options)
            except Exception as e:
                print(f"Fatrop solver plugin not available in CasADi ({e}), falling back to ipopt.")
                plugin_opts = {"print_time": False, "expand": True, "jit": False}
                solver_opts = {"print_level": 0}
                self.opti.solver("ipopt", plugin_opts, solver_opts)
        else:
            plugin_opts = {"print_time": False, "expand": True, "jit": False}
            solver_opts = {"print_level": 0}
            self.opti.solver("ipopt", plugin_opts, solver_opts)

    def _nf_warmstart(self, start_val, target_val):
        """Generate an obstacle-aware warm-start by rolling out the NF gradient.
        When NF gradient is degenerate (near target), uses direct velocity toward target."""
        dt_guess = max(0.5, np.linalg.norm(start_val[0:2] - target_val[0:2]) / max(self.max_vel, 0.1)) / self.N
        pos_xy = start_val[0:2].copy()
        speed = self.max_vel * 0.5
        
        for k in range(self.N + 1):
            # Get NF gradient direction
            try:
                _, grad_norm = grad_phi_k(pos_xy, target_val[0:2], self.Obst, self.k_nav)
                step_vel = -grad_norm * speed
            except Exception:
                step_vel = np.zeros(2)
            
            # If gradient is degenerate (near target), use direct velocity
            if np.linalg.norm(step_vel) < 1e-6:
                diff = target_val[0:2] - pos_xy
                d = np.linalg.norm(diff)
                if d > 1e-6:
                    step_vel = diff / d * speed
                else:
                    step_vel = np.zeros(2)
            
            frac = k / self.N
            z_interp = start_val[2] + frac * (target_val[2] - start_val[2])
            vz_interp = start_val[5] + frac * (target_val[5] - start_val[5])
            
            state_guess = np.array([
                pos_xy[0], pos_xy[1], z_interp,
                step_vel[0], step_vel[1], vz_interp
            ])
            aug_guess = np.append(state_guess, dt_guess)
            self.opti.set_initial(self.X[k], aug_guess)
            
            if k < self.N:
                self.opti.set_initial(self.U[k], [0, 0, 0])
                self.opti.set_initial(self.Sl[k], 0.1)
            
            pos_xy = pos_xy + step_vel * dt_guess

    def solve(self, start_val, target_val):
        # Set Values for Parameters
        self.opti.set_value(self.X0_param, start_val)
        self.opti.set_value(self.Target_param, target_val)

        # Obstacle-aware warm-start using NF gradient flow
        self._nf_warmstart(start_val, target_val)

        try:
            sol = self.opti.solve()
            success = True
            stats = sol.stats()
        except Exception as e:
            success = False
            sol = self.opti.debug
            stats = {}

        # Extract results
        X_mat = ca.hcat(self.X)
        U_mat = ca.hcat(self.U)
        
        try:
            X_val = sol.value(X_mat).T
            U_val = sol.value(U_mat).T
            dt_val = sol.value(X_mat[6, :]).flatten()
        except Exception:
            # Complete failure — return zeros
            return {
                "success": False,
                "X": np.zeros((self.N + 1, 7)),
                "U": np.zeros((self.N, 3)),
                "dt": np.full(self.N + 1, self.T_init_guess / self.N),
                "T": self.T_init_guess,
                "stats": stats
            }
        
        final_T = np.sum(dt_val[:-1]) # Sum of N intervals
        
        return {
            "success": success,
            "X": X_val,
            "U": U_val,
            "dt": dt_val,
            "T": final_T,
            "stats": stats
        }

def main():
    # Settings
    start_pos = np.array([0, 0, 0, 0, 0, 0])
    target_pos = np.array([4, 4, 1, 0, 0, 0])
    
    # Obstacle definition: Row 0 = Outer, Row 1 = Inner
    Obst = np.array([
        [0.0, 0.0, 10.0],
        [2.5, 2.5, 1.0]
    ])

    # Instantiate MPC
    mpc = TimeOptimalDoubleIntegratorFatropMPC(
        N=20, max_acc=1.0, max_vel=1.0,
        Obst=Obst, drone_radius=0.1
    )
    
    print("Solving Time Optimal Control Problem with Fatrop MPC...")
    res = mpc.solve(start_pos, target_pos)
    
    if res['success']:
        print("\nSuccess!")
        print(f"Minimum Time: {res['T']:.4f} s")
        print(f"Solver Time: {res['stats'].get('t_wall_total', 0.0):.6f} s")
        
        # Visualization
        X_val = res['X']
        U_val = res['U']
        final_T_val = res['T']
        
        # Time axis construction
        dt_steps = res['dt'][:-1] # N steps
        time_axis = np.concatenate(([0], np.cumsum(dt_steps)))

        # Load comparison trajectory
        comp_traj = None
        try:
            import os
            _gt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "optimal_trajectory_7obst.mat")
            data = scipy.io.loadmat(_gt)
            comp_traj = {}
            comp_traj['t'] = data['t'].flatten()
            comp_traj['pos'] = data['pos_opt']
            comp_traj['vel'] = data['vel_opt']
            comp_traj['acc'] = data['acc_opt']
            print("Loaded comparison trajectory from optimal_trajectory_fatrop.mat")
        except Exception as e:
            print(f"Could not load comparison file: {e}")
        
        # 3D Path
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(X_val[:, 0], X_val[:, 1], X_val[:, 2], 'b.-', label="Trajectory")
        
        if comp_traj is not None:
            ax.plot(comp_traj['pos'][:,0], comp_traj['pos'][:,1], comp_traj['pos'][:,2], 'k--', label="Reference (One-Shot)")
        
        # Draw Start/End
        ax.scatter(start_pos[0], start_pos[1], start_pos[2], c='g', s=50, label="Start")
        ax.scatter(target_pos[0], target_pos[1], target_pos[2], c='r', s=50, label="Target")
        
        # Draw Cylinder
        z_min, z_max = np.min(X_val[:, 2]), np.max(X_val[:, 2])
        z_range = np.linspace(z_min - 1.0, z_max + 1.0, 50)
        theta = np.linspace(0, 2*np.pi, 50)
        theta_grid, z_grid = np.meshgrid(theta, z_range)
        
        for i in range(1, mpc.Obst.shape[0]):
            x_cyl = mpc.Obst[i,0] + mpc.Obst[i,2] * np.cos(theta_grid)
            y_cyl = mpc.Obst[i,1] + mpc.Obst[i,2] * np.sin(theta_grid)
            ax.plot_surface(x_cyl, y_cyl, z_grid, color='red', alpha=0.3)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f"3D Path (Total Time: {final_T_val:.2f}s)")
        ax.legend()
        
        # Comparison Plots
        if comp_traj is not None:
            plt.figure(figsize=(12, 6))
            
            # Velocity Comparison
            plt.subplot(1, 2, 1)
            v_norm = np.linalg.norm(X_val[:, 3:6], axis=1)
            plt.plot(time_axis, v_norm, 'b-', label='MPC |v|')
            v_norm_ref = np.linalg.norm(comp_traj['vel'], axis=1)
            plt.plot(comp_traj['t'], v_norm_ref, 'k--', label='Ref |v|')
            plt.xlabel('Time [s]')
            plt.ylabel('Speed [m/s]')
            plt.title('Velocity Profile Comparison')
            plt.legend()
            plt.grid(True)
            
            # Control Comparison
            plt.subplot(1, 2, 2)
            u_norm = np.linalg.norm(U_val, axis=1)
            u_norm_plot = np.append(u_norm, u_norm[-1])
            plt.step(time_axis, u_norm_plot, 'b-', where='post', label='MPC |u|')
            
            u_norm_ref = np.linalg.norm(comp_traj['acc'], axis=1)
            plt.step(comp_traj['t'], u_norm_ref, 'k--', where='post', label='Ref |u|')
            plt.xlabel('Time [s]')
            plt.ylabel('Control Norm [m/s^2]')
            plt.title('Control Input Comparison')
            plt.legend()
            plt.grid(True)

        plt.show()

if __name__ == "__main__":
    main()