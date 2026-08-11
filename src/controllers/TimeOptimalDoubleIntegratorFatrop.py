import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import scipy.io



def main():
    # --- 1. Settings ---
    max_acc = 1.0  # Spherical Control Limit
    max_vel = 1.0  # Spherical Velocity Limit
    N = 20         # Control intervals
    T_init_guess = 5.0 # Initial guess for total time

    # --- 2. Dynamics Definition ---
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
    pos_next = pos + vel * dt_state + 0.5 * u * dt_state**2
    vel_next = vel + u * dt_state
    dt_next = dt_state # dt is constant
    
    x_next = ca.vertcat(pos_next, vel_next, dt_next)
    
    # Function F(x, u) -> x_next
    F = ca.Function('F', [x, u], [x_next], ["x", "u"], ["xnext"])

    nx = x.numel()
    nu = u.numel()

    # --- 3. Optimization Setup ---
    opti = ca.Opti()

    X = []
    U = []

    # Create variables for each stage
    for k in range(N):
        X.append(opti.variable(nx))
        U.append(opti.variable(nu))
    
    # Final state and time
    X.append(opti.variable(nx))

    # Parameters
    X0_param = opti.parameter(6)       # Start State (pos, vel)
    Target_param = opti.parameter(6)   # Target State (pos, vel)
    
    # Set Values for Parameters
    start_val = np.array([0, 0, 0, 0, 0, 0])
    target_val = np.array([4, 4, 1, 0, 0, 0])
    
    opti.set_value(X0_param, start_val)
    opti.set_value(Target_param, target_val)

    # Obstacle (Cylinder at x=2.5, y=2.5 with radius 1.0)
    obs_x = 2.5
    obs_y = 2.5
    obs_r = 1.0

    # --- 4. Constraints ---
    for k in range(N):
        # Multiple shooting gap-closing constraint
        opti.subject_to(X[k+1] == F(X[k], U[k]))
        
        if k == 0:
            opti.subject_to(X[0][0:6] == X0_param)

        # Control Constraints (Spherical)
        # ||u|| <= max_acc  =>  sumsqr(u) <= max_acc^2
        opti.subject_to(ca.sumsqr(U[k]) <= max_acc**2)

        # Velocity Constraints (Spherical)
        # ||v|| <= max_vel  =>  sumsqr(v) <= max_vel^2
        # Velocity is indices 3,4,5
        opti.subject_to(ca.sumsqr(X[k][3:6]) <= max_vel**2)

        # Time Constraints (Positive and bounded)
        # X[k][6] is dt
        opti.subject_to(0.1/N <= X[k][6]) 
        opti.subject_to(X[k][6] <= 20.0/N)

        # Obstacle Avoidance: (px - ox)^2 + (py - oy)^2 >= r^2 (Cylinder)
        p_curr = X[k][0:3]
        opti.subject_to((p_curr[0] - obs_x)**2 + (p_curr[1] - obs_y)**2 >= obs_r**2)
        
        # Initialization (Warm Start)
        opti.set_initial(U[k], [0.1, 0.1, 0.1])
        
        # Linear Interp Guess for State
        frac = k / N
        guess = start_val + frac * (target_val - start_val)
        # Append dt guess
        guess_aug = np.append(guess, T_init_guess/N)
        opti.set_initial(X[k], guess_aug)

    # Final Constraints
    opti.subject_to(X[-1][0:6] == Target_param)
    
    # Init final variables
    opti.set_initial(X[-1][0:6], target_val)
    opti.set_initial(X[-1][6], T_init_guess/N)

    # --- 5. Cost Function ---
    # Convert lists to CasADi matrices for cost calculation
    X_mat = ca.hcat(X)
    
    # Minimize Total Time
    # Sum of dt's (X[6, :])
    opti.minimize(ca.sum2(X_mat[6, :]))

    # --- 6. Solver Options ---
    options = {}
    options["expand"] = True
    options["structure_detection"] = "auto" # Crucial for Fatrop

    #enable code generation
    options["jit"] = True
    options["jit_options"] = {"flags": ["-O3"], "verbose": False}

    options["fatrop"] = {
        "mu_init": 0.1,
        "print_level": 1,
        "tol": 1e-6
    }
    
    opti.solver("fatrop", options)
    

    # --- 7. Solve ---
    print("Solving with Fatrop...")
    try:
        sol = opti.solve()
        
        print("\n Success!")
        final_T_val = sol.value(X[0][6]) * N
        print(f"Minimum Time: {final_T_val:.4f} s")
        
        stats = sol.stats()
        print(f"Solver Time: {stats.get('t_wall_total', 0.0):.6f} s")
        
        # --- 8. Plotting ---
        # Extract values
        X_val = sol.value(X_mat).T # Shape (N+1, 6)
        dt_val = sol.value(X_mat[6, :]).flatten()
        
        # Save to .mat file
        U_mat = ca.hcat(U)
        U_val = sol.value(U_mat).T
        U_save = np.vstack((U_val, U_val[-1, :]))
        time_axis = np.linspace(0, final_T_val, N+1)
        
        save_data = {
            "t": time_axis,
            "pos_opt": X_val[:, 0:3],
            "vel_opt": X_val[:, 3:6],
            "acc_opt": U_save,
            "dt": dt_val
        }
        scipy.io.savemat("optimal_trajectory_fatrop.mat", save_data)
        print("Trajectory saved to optimal_trajectory_fatrop.mat")

        # Plot Time variable consistency
        plt.figure(figsize=(6,4))
        plt.plot(dt_val, 'o-')
        plt.xlabel("Step k")
        plt.ylabel("dt[k] value")
        plt.title("dt Variable Consistency (Should be flat)")
        plt.grid(True)
        
        # Plot Trajectory vs Time
        dt_final = final_T_val / N
        time_axis = np.linspace(0, final_T_val, N+1)
        
        plt.figure(figsize=(10,5))
        plt.subplot(1,2,1)
        plt.plot(time_axis, X_val[:,0], label="px")
        plt.plot(time_axis, X_val[:,1], label="py")
        plt.plot(time_axis, X_val[:,2], label="pz")
        plt.xlabel("Time [s]")
        plt.ylabel("Position [m]")
        plt.legend()
        plt.grid(True)
        plt.title("Position vs Time")
        
        plt.subplot(1,2,2)
        vel_norm = np.linalg.norm(X_val[:,3:6], axis=1)
        plt.plot(time_axis, vel_norm, 'r-', label="||Velocity||")
        plt.axhline(max_vel, color='k', linestyle='--', label="Max Vel")
        plt.xlabel("Time [s]")
        plt.ylabel("Speed [m/s]")
        plt.legend()
        plt.grid(True)
        plt.title("Speed Profile")
        
        # Control Plot
        U_mat = ca.hcat(U)
        U_val = sol.value(U_mat).T
        u_norm = np.linalg.norm(U_val, axis=1)
        
        # Extend for plotting (step plot requires N+1 points to match time_axis)
        U_plot = np.vstack([U_val, U_val[-1,:]])
        u_norm_plot = np.append(u_norm, u_norm[-1])
        
        plt.figure(figsize=(10,5))
        plt.step(time_axis, U_plot[:,0], where='post', label='ux')
        plt.step(time_axis, U_plot[:,1], where='post', label='uy')
        plt.step(time_axis, U_plot[:,2], where='post', label='uz')
        plt.step(time_axis, u_norm_plot, 'k--', where='post', label='||u||')
        plt.axhline(max_acc, color='r', linestyle='--', label='Max Acc')
        plt.xlabel("Time [s]")
        plt.ylabel("Control [m/s^2]")
        plt.title("Control Inputs")
        plt.legend()
        plt.grid(True)
        
        # 3D Path
        fig = plt.figure(figsize=(8,8))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(X_val[:,0], X_val[:,1], X_val[:,2], 'b.-', label="Trajectory")
        
        # Draw Start/End
        ax.scatter(start_val[0], start_val[1], start_val[2], c='g', s=50, label="Start")
        ax.scatter(target_val[0], target_val[1], target_val[2], c='r', s=50, label="Target")
        
        # Draw Cylinder
        z_min, z_max = min(X_val[:,2]), max(X_val[:,2])
        z_range = np.linspace(z_min - 1.0, z_max + 1.0, 50)
        theta = np.linspace(0, 2*np.pi, 50)
        theta_grid, z_grid = np.meshgrid(theta, z_range)
        x_cyl = obs_x + obs_r * np.cos(theta_grid)
        y_cyl = obs_y + obs_r * np.sin(theta_grid)
        ax.plot_surface(x_cyl, y_cyl, z_grid, color='red', alpha=0.3)

        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f"3D Path (Total Time: {final_T_val:.2f}s)")
        ax.legend()
        
        plt.show()

    except Exception as e:
        print(f"Solver Failed: {e}")

if __name__ == "__main__":
    main()
