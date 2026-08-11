import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel

class DoubleIntegratorAcados2D:
    def __init__(self, Q, R, Obst_n, dt=0.1, N=20, max_acc=1.0, max_vel=1.0):
        """
        2D Double Integrator MPC using Acados.
        State: [px, py, vx, vy] (4)
        Control: [ux, uy] (2)
        Obst_n: Array (N_obs, 3) -> [x, y, r]. Row 0 = Outer, Row 1+ = Inner.
        """
        self.dt = dt
        self.N = int(N)
        self.num_obstacles = int(Obst_n.shape[0])
        
        # --- 1. Define Model ---
        model = AcadosModel()
        model.name = 'double_integrator_2d_obs'
        
        # States
        px = ca.SX.sym('px'); py = ca.SX.sym('py')
        vx = ca.SX.sym('vx'); vy = ca.SX.sym('vy')
        x = ca.vertcat(px, py, vx, vy)
        
        # Controls
        ux = ca.SX.sym('ux'); uy = ca.SX.sym('uy')
        u = ca.vertcat(ux, uy)
        
        # Dynamics x_dot = [v; u]
        model.f_expl_expr = ca.vertcat(vx, vy, ux, uy)
        model.x = x
        model.u = u
        
        # Parameters: Obstacles [x, y, r] flattened
        p_obs = ca.SX.sym('p_obs', self.num_obstacles * 3)
        model.p = p_obs
        
        # --- 2. Constraints (h(x) >= 0) ---
        h_expr = []
        lh_list = []
        uh_list = []
        
        # A) Control Limit (Spherical): ux^2 + uy^2 <= max_acc^2
        h_expr.append(ux**2 + uy**2)
        lh_list.append(0.0)
        uh_list.append(float(max_acc**2))
        
        # B) Velocity Limit (Soft): vx^2 + vy^2 <= max_vel^2
        h_expr.append(vx**2 + vy**2)
        lh_list.append(0.0)
        uh_list.append(float(max_vel**2))
        idx_soft_vel = 1
        
        # C) Obstacles
        # Row 0: Outer (Inside) -> r^2 - dist^2 >= 0
        ox, oy, r = p_obs[0], p_obs[1], p_obs[2]
        dist_sq = (px-ox)**2 + (py-oy)**2
        h_expr.append(r**2 - dist_sq)
        lh_list.append(0.0); uh_list.append(1e9)
        
        # Row 1+: Inner (Outside) -> dist^2 - r^2 >= 0
        for i in range(1, self.num_obstacles):
            idx = i*3
            ox, oy, r = p_obs[idx], p_obs[idx+1], p_obs[idx+2]
            dist_sq = (px-ox)**2 + (py-oy)**2
            h_expr.append(dist_sq - r**2)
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
        nx, nu = 4, 2
        ny = nx + nu # 6
        
        ocp.cost.cost_type = 'LINEAR_LS'
        ocp.cost.cost_type_e = 'LINEAR_LS'
        
        # Construct Weight Matrix W
        # Q is 2x2 (or diagonal), R is 2x2
        # We assume input Q is [q_pos, q_vel] diagonal values or matrices
        
        # Build diagonal weights for simplicity based on scalar inputs
        # or use the matrix inputs if provided. 
        # Here we manually construct the 6x6 W matrix
        W = np.zeros((ny, ny), dtype=np.float64)
        W[0:2, 0:2] = Q[0:2, 0:2] # Position
        W[2:4, 2:4] = Q[2:4, 2:4] # Velocity
        W[4:6, 4:6] = R           # Control
        
        ocp.cost.W = W
        ocp.cost.W_e = W[0:4, 0:4] * 10.0 # Terminal cost (higher)
        
        # Map x, u to y
        ocp.cost.Vx = np.eye(ny, nx, dtype=np.float64)
        ocp.cost.Vu = np.zeros((ny, nu), dtype=np.float64)
        ocp.cost.Vu[nx:, :] = np.eye(nu, dtype=np.float64)
        ocp.cost.Vx_e = np.eye(nx, dtype=np.float64)
        
        ocp.cost.yref = np.zeros(ny, dtype=np.float64)
        ocp.cost.yref_e = np.zeros(nx, dtype=np.float64)

        # --- 5. Solver Options ---
        # Control Box Constraints
        ocp.constraints.idxbu = np.array([0, 1])
        ocp.constraints.lbu = np.array([-max_acc, -max_acc])
        ocp.constraints.ubu = np.array([max_acc, max_acc])

        # Slack for Velocity Constraint (Index 1)
        ocp.constraints.idxsh = np.array([idx_soft_vel], dtype=int)
        ocp.cost.Zl = np.array([1.0], dtype=np.float64)
        ocp.cost.Zu = np.array([10000.0], dtype=np.float64)
        ocp.cost.zl = np.array([0.0], dtype=np.float64)
        ocp.cost.zu = np.array([0.0], dtype=np.float64)

        ocp.constraints.lh = np.array(lh_list, dtype=np.float64)
        ocp.constraints.uh = np.array(uh_list, dtype=np.float64)
        ocp.constraints.x0 = np.zeros(nx, dtype=np.float64)

        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type = 'ERK'
        ocp.solver_options.nlp_solver_type = 'SQP_RTI'

        # Generate
        self.solver = AcadosOcpSolver(ocp, json_file='acados_2d.json')
        self.initial_obs_flat = Obst_n.flatten().astype(np.float64)
        
        # Initialize u to avoid singularity at u=0 for spherical constraint (grad=0)
        for k in range(self.N):
            self.solver.set(k, "u", np.array([0.01, 0.01]))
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
        # yref = [target_pos(2), target_vel(2), zero_u(2)]
        y_ref = np.concatenate((target_state, np.zeros(2))).astype(np.float64)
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
        X_traj = np.zeros((self.N+1, 4))
        for k in range(self.N+1):
            X_traj[k,:] = self.solver.get(k, "x")
            
        return u0, X_traj, t_solve

# --- TEST BLOCK ---
if __name__ == "__main__":
    # Settings
    Q = np.diag([10.0, 10.0, 1.0, 1.0]) # PosX, PosY, VelX, VelY
    R = np.eye(2) * 0.1                 # Control Cost
    dt = 0.1
    N = 40
    
    # Row 0: World Boundary (Radius 5.0)
    # Row 1: Obstacle at (1.5, 0.1) radius 0.5
    Obst_n = np.array([
        [0.0, 0.0, 5.0], 
        [1.5, 0.1, 0.5]
    ])
    
    mpc = DoubleIntegratorAcados2D(Q, R, Obst_n, dt=dt, N=N)
    
    curr = np.array([0.0, 0.0, 0.0, 0.0])
    target = np.array([3.0, 0.0, 0.0, 0.0]) # Go through obstacle
    
    print("Running Simulation...")
    hist_x = [curr]
    hist_u = []
    solve_times = []
    
    for i in range(60):
        u, path, t = mpc.solve(curr, target)
        solve_times.append(t)
        hist_u.append(u)
        
        # Physics Step
        curr[:2] += curr[2:]*dt + 0.5*u*dt**2
        curr[2:] += u*dt
        hist_x.append(curr.copy())
        
        if np.linalg.norm(curr[:2] - target[:2]) < 0.05:
            print(f"Arrived at step {i}")
            break
            
    # Plotting
    X = np.array(hist_x)
    U = np.array(hist_u)
    print(f"Avg Solve Time: {np.mean(solve_times)*1000:.2f} ms")
    
    plt.figure(figsize=(12, 10))
    
    plt.subplot(2, 2, 1)
    plt.plot(X[:,0], X[:,1], 'b.-', label='Path')
    
    # Draw Obstacle
    theta = np.linspace(0, 2*np.pi, 50)
    ox, oy, r = Obst_n[1]
    plt.plot(ox + r*np.cos(theta), oy + r*np.sin(theta), 'r-', label='Obstacle')
    
    plt.plot(target[0], target[1], 'gx', label='Target')
    plt.title("2D Path")
    plt.grid(True)
    plt.axis('equal')
    plt.legend()

    plt.subplot(2, 2, 2)
    t_axis = np.arange(len(X)) * dt
    plt.plot(t_axis, X[:, 0], label="px")
    plt.plot(t_axis, X[:, 1], label="py")
    plt.plot(t_axis, X[:, 2], '--', label="vx")
    plt.plot(t_axis, X[:, 3], '--', label="vy")
    plt.title("States")
    plt.legend()
    plt.grid()

    plt.subplot(2, 2, 3)
    if len(U) > 0:
        plt.step(t_axis[:-1], U[:, 0], label="ux")
        plt.step(t_axis[:-1], U[:, 1], label="uy")
    plt.title("Controls")
    plt.legend()
    plt.grid()

    plt.subplot(2, 2, 4)
    plt.plot(t_axis[:-1], np.array(solve_times) * 1000, '.-')
    plt.title("Solve Time (ms)")
    plt.ylabel("ms")
    plt.grid()

    plt.tight_layout()
    plt.show()