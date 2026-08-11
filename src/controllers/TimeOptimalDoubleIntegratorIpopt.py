import casadi as ca
import numpy as np
import matplotlib.pyplot as plt

class TimeOptimalDoubleIntegratorIpopt:
    def __init__(self, start_pos, start_vel, target_pos, target_vel, 
                 u_max=1.0, v_max=1.0, N=20):
        """
        Time Optimal 3D Double Integrator using IPOPT/CasADi.
        
        Args:
            start_pos, start_vel: Initial state [x, y, z] and [vx, vy, vz]
            target_pos, target_vel: Target state
            u_max: Maximum acceleration (Spherical limit)
            v_max: Maximum velocity (Spherical limit)
            N: Number of discretization intervals
        """
        self.start_pos = np.array(start_pos)
        self.start_vel = np.array(start_vel)
        self.target_pos = np.array(target_pos)
        self.target_vel = np.array(target_vel)
        self.u_max = u_max
        self.v_max = v_max
        self.N = N
        
    def solve(self):
        opti = ca.Opti()
        
        # --- Variables ---
        # Total time (Decision variable for Time Optimality)
        T = opti.variable()
        dt = T / self.N
        
        # States: Position (3xN+1), Velocity (3xN+1)
        P = opti.variable(3, self.N + 1)
        V = opti.variable(3, self.N + 1)
        
        # Controls: Acceleration (3xN)
        U = opti.variable(3, self.N)
        
        # --- Objective ---
        # Minimize total time
        opti.minimize(T)
        
        # --- Constraints ---
        # 1. Time must be strictly positive (avoid singularity)
        opti.subject_to(T >= 0.01)
        
        # 2. Initial Conditions
        opti.subject_to(P[:, 0] == self.start_pos)
        opti.subject_to(V[:, 0] == self.start_vel)
        
        # 3. Final Conditions
        opti.subject_to(P[:, self.N] == self.target_pos)
        opti.subject_to(V[:, self.N] == self.target_vel)
        
        # Obstacle (Cylinder at x=2.5, y=2.5 with radius 1.0)
        obs_x = 2.5
        obs_y = 2.5
        obs_r = 1.0

        # 4. Dynamics and Path Constraints
        for k in range(self.N):
            # Double Integrator Dynamics (Exact discretization for constant U)
            # p_{k+1} = p_k + v_k*dt + 0.5*u_k*dt^2
            # v_{k+1} = v_k + u_k*dt
            
            p_k = P[:, k]
            v_k = V[:, k]
            u_k = U[:, k]
            p_next = P[:, k+1]
            v_next = V[:, k+1]
            
            opti.subject_to(p_next == p_k + v_k * dt + 0.5 * u_k * dt**2)
            opti.subject_to(v_next == v_k + u_k * dt)
            
            # Spherical Control Limit: ||u||^2 <= u_max^2
            opti.subject_to(ca.sumsqr(u_k) <= self.u_max**2)
            
            # Spherical Velocity Limit: ||v||^2 <= v_max^2
            opti.subject_to(ca.sumsqr(v_k) <= self.v_max**2)

            # Obstacle Avoidance: (px - ox)^2 + (py - oy)^2 >= r^2 (Cylinder)
            opti.subject_to((p_k[0] - obs_x)**2 + (p_k[1] - obs_y)**2 >= obs_r**2)
            
        # Apply velocity limit and obstacle constraint to final state as well
        opti.subject_to(ca.sumsqr(V[:, self.N]) <= self.v_max**2)
        opti.subject_to((P[0, self.N] - obs_x)**2 + (P[1, self.N] - obs_y)**2 >= obs_r**2)
        
        # --- Initial Guess ---
        # Heuristic: Distance / Max Velocity (approx) * safety factor
        dist = np.linalg.norm(self.target_pos - self.start_pos)
        T_guess = max(dist / self.v_max, 1.0) * 1.5
        opti.set_initial(T, T_guess)
        
        # Linear interpolation for P, Constant V
        for i in range(3):
            p_lin = np.linspace(self.start_pos[i], self.target_pos[i], self.N + 1)
            opti.set_initial(P[i, :], p_lin)
            v_guess = (self.target_pos[i] - self.start_pos[i]) / T_guess
            opti.set_initial(V[i, :], np.full(self.N + 1, v_guess))
            
        # --- Solver Setup ---
        # IPOPT options
        opts = {
            "expand": True,
            "ipopt.print_level": 5,
            "ipopt.max_iter": 1000,
            "ipopt.tol": 1e-6,
            "print_time": True
        }
        
        opti.solver('ipopt', opts)
        
        try:
            sol = opti.solve()
            success = True
            stats = sol.stats()
        except Exception as e:
            print(f"Solver failed: {e}")
            sol = opti.debug
            success = False
            stats = {}
            
        # --- Extract Results ---
        return {
            "success": success,
            "T": sol.value(T),
            "dt": sol.value(T) / self.N,
            "P": sol.value(P),
            "V": sol.value(V),
            "U": sol.value(U),
            "time_grid": np.linspace(0, sol.value(T), self.N + 1),
            "obs": (obs_x, obs_y, obs_r),
            "stats": stats
        }

if __name__ == "__main__":
    # Settings
    start_p = [0, 0, 0]
    start_v = [0, 0, 0]
    target_p = [5, 5, 5]
    target_v = [0, 0, 0]
    
    solver = TimeOptimalDoubleIntegratorIpopt(
        start_p, start_v, target_p, target_v,
        u_max=1.0, v_max=1.0, N=20
    )
    
    print("Solving Time Optimal Control Problem with IPOPT...")
    res = solver.solve()
    
    if res['success']:
        print(f"Optimal Time: {res['T']:.4f} s")
        
        stats = res['stats']
        print(f"Solver Time: {stats.get('t_wall_total', 0.0):.6f} s")
        
        # Visualization
        fig = plt.figure(figsize=(12, 5))
        
        # 3D Path
        ax = fig.add_subplot(121, projection='3d')
        ax.plot(res['P'][0,:], res['P'][1,:], res['P'][2,:], 'b.-', label='Trajectory')
        ax.scatter(start_p[0], start_p[1], start_p[2], c='g', s=50, label="Start")
        ax.scatter(target_p[0], target_p[1], target_p[2], c='r', s=50, label="Target")
        
        # Draw Cylinder
        obs_x, obs_y, obs_r = res['obs']
        z_min, z_max = np.min(res['P'][2,:]), np.max(res['P'][2,:])
        z_range = np.linspace(z_min - 1.0, z_max + 1.0, 50)
        theta = np.linspace(0, 2*np.pi, 50)
        theta_grid, z_grid = np.meshgrid(theta, z_range)
        x_cyl = obs_x + obs_r * np.cos(theta_grid)
        y_cyl = obs_y + obs_r * np.sin(theta_grid)
        ax.plot_surface(x_cyl, y_cyl, z_grid, color='red', alpha=0.3)
        
        ax.set_title(f"Time Optimal Path (T={res['T']:.2f}s)")
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.legend()
        
        # Velocity Profile
        ax2 = fig.add_subplot(122)
        v_norm = np.linalg.norm(res['V'], axis=0)
        ax2.plot(res['time_grid'], v_norm, label='||v||')
        ax2.axhline(solver.v_max, color='r', linestyle='--', label='v_max')
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Velocity Norm (m/s)')
        ax2.set_title('Velocity Profile')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.show()
    else:
        print("Optimization failed.")
