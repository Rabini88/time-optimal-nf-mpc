import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel

class DoubleIntegratorAcados3D:
    def __init__(self, Q, R, Obst_n, dt=0.1, N=20, max_acc=1.0, max_vel=1.0,robot_radius=0.12):
        """
        3D Double Integrator MPC using Acados.
        State: [px, py, pz, vx, vy, vz] (6)
        Control: [ux, uy, uz] (3)
        Obst_n: Array (N_obs, 3) -> [x, y, r]. 
                Cylinders are infinite in Z.
                Row 0 = Outer World Boundary (Inside).
                Row 1+ = Inner Obstacles (Outside).
        """
        self.dt = dt
        self.N = int(N)
        self.num_obstacles = int(Obst_n.shape[0])
        self.max_acc = max_acc
        self.max_vel = max_vel
        self.robot_radius = robot_radius
        

        # --- 1. Define Model ---
        model = AcadosModel()
        model.name = 'double_integrator_3d_obs'
        
        # States
        px = ca.SX.sym('px'); py = ca.SX.sym('py'); pz = ca.SX.sym('pz')
        vx = ca.SX.sym('vx'); vy = ca.SX.sym('vy'); vz = ca.SX.sym('vz')
        x = ca.vertcat(px, py, pz, vx, vy, vz)
        
        # Controls
        ux = ca.SX.sym('ux'); uy = ca.SX.sym('uy'); uz = ca.SX.sym('uz')
        u = ca.vertcat(ux, uy, uz)
        
        # Dynamics x_dot = [v; u]
        model.f_expl_expr = ca.vertcat(vx, vy, vz, ux, uy, uz)
        model.x = x
        model.u = u
        
        # Parameters: Obstacles [x, y, r] flattened
        p_obs = ca.SX.sym('p_obs', self.num_obstacles * 3)
        model.p = p_obs
        
        # --- 2. Constraints (h(x) >= 0) ---
        h_expr = []
        lh_list = []
        uh_list = []
        
        # A) Control Limit (Spherical): ux^2 + uy^2 + uz^2 <= max_acc^2
        h_expr.append(ux**2 + uy**2 + uz**2)
        lh_list.append(0.0)
        uh_list.append(float(max_acc**2))
        
        # B) Velocity Limit (Soft): vx^2 + vy^2 + vz^2 <= max_vel^2
        h_expr.append(vx**2 + vy**2 + vz**2)
        lh_list.append(0.0)
        uh_list.append(float(max_vel**2))
        idx_soft_vel = 1
        
        # C) Obstacles (Cylinders in XY plane)
        # Row 0: Outer (Inside) -> r^2 - dist^2 >= 0
        ox, oy, r = p_obs[0], p_obs[1], p_obs[2]
        dist_sq = (px-ox)**2 + (py-oy)**2
        h_expr.append((r-robot_radius)**2 - dist_sq)
        lh_list.append(0.0); uh_list.append(1e9)
        
        # Row 1+: Inner (Outside) -> dist^2 - r^2 >= 0
        for i in range(1, self.num_obstacles):
            idx = i*3
            ox, oy, r = p_obs[idx], p_obs[idx+1], p_obs[idx+2]
            dist_sq = (px-ox)**2 + (py-oy)**2
            h_expr.append(dist_sq - (r+robot_radius)**2)
            lh_list.append(0.0); uh_list.append(1e9)
            
        model.con_h_expr = ca.vertcat(*h_expr)

        # --- 3. OCP Setup ---
        ocp = AcadosOcp()
        ocp.model = model
        ocp.dims.N = self.N
        ocp.solver_options.tf = self.N * self.dt
        
        # Initialize parameters
        ocp.parameter_values = np.zeros(self.num_obstacles * 3, dtype=np.float64)

        # --- 4. Cost (LQR) ---
        nx, nu = 6, 3
        ny = nx + nu # 9
        
        ocp.cost.cost_type = 'LINEAR_LS'
        ocp.cost.cost_type_e = 'LINEAR_LS'
        
        # Build Weight Matrix W (9x9)
        # Input Q is expected to be 6x6 (or diag), R is 3x3
        W = np.zeros((ny, ny), dtype=np.float64)
        W[0:6, 0:6] = np.array(Q, dtype=np.float64) # State Cost
        W[6:9, 6:9] = np.array(R, dtype=np.float64) # Control Cost
        
        ocp.cost.W = W
        ocp.cost.W_e = W[0:6, 0:6] * 10.0 # Terminal cost (higher)
        
        # Map x, u to y
        ocp.cost.Vx = np.eye(ny, nx, dtype=np.float64)
        ocp.cost.Vu = np.zeros((ny, nu), dtype=np.float64)
        ocp.cost.Vu[nx:, :] = np.eye(nu, dtype=np.float64)
        ocp.cost.Vx_e = np.eye(nx, dtype=np.float64)
        
        ocp.cost.yref = np.zeros(ny, dtype=np.float64)
        ocp.cost.yref_e = np.zeros(nx, dtype=np.float64)

        # --- 5. Solver Options ---
        # Control Box Constraints
        ocp.constraints.idxbu = np.array([0, 1, 2])
        ocp.constraints.lbu = np.array([-max_acc, -max_acc, -max_acc])
        ocp.constraints.ubu = np.array([max_acc, max_acc, max_acc])

        # Slack for Velocity Constraint (Index 1)
        ocp.constraints.idxsh = np.array([idx_soft_vel], dtype=int)
        ocp.cost.Zl = np.array([1.0], dtype=np.float64)
        ocp.cost.Zu = np.array([200000.0], dtype=np.float64)
        ocp.cost.zl = np.array([0.0], dtype=np.float64)
        ocp.cost.zu = np.array([0.0], dtype=np.float64)

        ocp.constraints.lh = np.array(lh_list, dtype=np.float64)
        ocp.constraints.uh = np.array(uh_list, dtype=np.float64)
        ocp.constraints.x0 = np.zeros(nx, dtype=np.float64)

        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.hessian_approx = 'EXACT'
        ocp.solver_options.integrator_type = 'ERK'
        ocp.solver_options.nlp_solver_type = 'SQP'
        ocp.solver_options.globalization = 'MERIT_BACKTRACKING'
        ocp.solver_options.nlp_solver_max_iter = 20
        ocp.solver_options.regularize_method = 'PROJECT'
        ocp.solver_options.reg_epsilon = 1e-4

        # Generate
        self.solver = AcadosOcpSolver(ocp, json_file='acados_3d.json')
        self.initial_obs_flat = Obst_n.flatten().astype(np.float64)
        
        # Initialize u to avoid singularity at u=0 for spherical constraint (grad=0)
        for k in range(self.N):
            self.solver.set(k, "u", np.array([0.01, 0.01, 0.01]))
        self.first_run = True

    def solve(self, current_state, target_state, current_obstacles=None):
        # 1. Update Obstacles
        if current_obstacles is not None:
            p_val = current_obstacles.flatten().astype(np.float64)
        else:
            p_val = self.initial_obs_flat
            
        for k in range(self.N + 1):
            self.solver.set(k, "p", p_val)

        # 2. Update Ref (Target)
        # yref = [target_state(6), zero_u(3)]
        y_ref = np.concatenate((target_state, np.zeros(3))).astype(np.float64)
        for k in range(self.N):
            self.solver.set(k, "yref", y_ref)
        self.solver.set(self.N, "yref", target_state.astype(np.float64))

        # 3. Solve
        self.solver.set(0, "lbx", current_state.astype(np.float64))
        self.solver.set(0, "ubx", current_state.astype(np.float64))
        
        status = self.solver.solve()
        
        # Warmup for first run to handle spherical constraint linearization
        if self.first_run:
            for _ in range(10):
                status = self.solver.solve()
            self.first_run = False
            
        u0 = self.solver.get(0, "u")
        t_solve = self.solver.get_stats("time_tot")
        
        # Get Trajectory for Plotting
        X_traj = np.zeros((self.N+1, 6))
        for k in range(self.N+1):
            X_traj[k,:] = self.solver.get(k, "x")
            
        return u0, X_traj, t_solve

# --- TEST BLOCK ---
if __name__ == "__main__":
    # Settings
    # Q: [px, py, pz, vx, vy, vz]
    Q_diag = [1.0, 1.0, 1.0, 0.5, 0.5, 0.5]
    Q = np.diag(Q_diag)
    R = np.eye(3) * 0.01 # Control Cost
    dt = 0.1
    N = 20
    
    # Row 0: World Boundary (Radius 5.0)
    # Row 1: Obstacle at (1.5, 0.1) radius 0.5
    Obst_n = np.array([
        [0.0, 0.0, 5.5], 
        [0.5, 1.0, 0.55]
    ])
    
    mpc = DoubleIntegratorAcados3D(Q, R, Obst_n, dt=dt, N=N, robot_radius=0.0)
    
    curr = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    target = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0]) # Go through obstacle + Lift Z
    
    print("Running 3D Simulation...")
    hist_x = [curr.copy()]
    hist_u = []
    solve_times = []
    
    for i in range(100):
        u, path, t = mpc.solve(curr, target)
        solve_times.append(t)
        hist_u.append(u)
        
        # Physics Step
        curr[:3] += curr[3:]*dt + 0.5*u*dt**2
        curr[3:] += u*dt
        hist_x.append(curr.copy())
        
        if np.linalg.norm(curr[:3] - target[:3]) < 0.001:
            print(f"Arrived at step {i}")
            break
            
    # Plotting
    X = np.array(hist_x)
    U = np.array(hist_u)
    print(f"Avg Solve Time: {np.mean(solve_times)*1000:.2f} ms")
    
    fig = plt.figure(figsize=(18, 10))
    
    # 3D Path
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    ax1.plot(X[:,0], X[:,1], X[:,2], 'b.-', label='Path')
    ax1.scatter(target[0], target[1], target[2], c='g', marker='*', s=100, label='Target')
    
    # Draw Obstacles
    z_max = max(np.max(X[:, 2]), target[2]) + 1.0
    z_cyl = np.linspace(0, z_max, 20)
    theta = np.linspace(0, 2*np.pi, 20)
    T_grid, Z_grid = np.meshgrid(theta, z_cyl)
    
    for i in range(1, len(Obst_n)):
        ox, oy, r = Obst_n[i]
        X_cyl = ox + r * np.cos(T_grid)
        Y_cyl = oy + r * np.sin(T_grid)
        ax1.plot_surface(X_cyl, Y_cyl, Z_grid, color='r', alpha=0.3)
    
    ax1.set_xlabel('X'); ax1.set_ylabel('Y'); ax1.set_zlabel('Z')
    ax1.set_title("3D Trajectory")
    ax1.legend()
    ax1.set_aspect('equal')
    
    # Position
    ax2 = fig.add_subplot(2, 3, 2)
    t_axis = np.arange(len(X)) * dt
    ax2.plot(t_axis, X[:,0], label='x')
    ax2.plot(t_axis, X[:,1], label='y')
    ax2.plot(t_axis, X[:,2], label='z')
    ax2.set_title("Position")
    ax2.legend()
    ax2.grid(True)

    # Velocity
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(t_axis, X[:,3], label='vx')
    ax3.plot(t_axis, X[:,4], label='vy')
    ax3.plot(t_axis, X[:,5], label='vz')
    v_norm = np.linalg.norm(X[:, 3:6], axis=1)
    ax3.plot(t_axis, v_norm, 'k--', label='|v|')
    ax3.set_title("Velocity")
    ax3.legend()
    ax3.grid(True)

    # Control
    ax4 = fig.add_subplot(2, 3, 4)
    t_u = np.arange(len(U)) * dt
    ax4.step(t_u, U[:,0], label='ux')
    ax4.step(t_u, U[:,1], label='uy')
    ax4.step(t_u, U[:,2], label='uz')
    u_norm = np.linalg.norm(U, axis=1)
    ax4.step(t_u, u_norm, 'k--', label='|u|')
    ax4.set_title("Control Inputs")
    ax4.legend()
    ax4.grid(True)

    # Solve Times
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.plot(np.array(solve_times)*1000, '.-')
    ax5.set_title("Solve Time (ms)")
    ax5.grid(True)
    
    plt.tight_layout()
    plt.show()