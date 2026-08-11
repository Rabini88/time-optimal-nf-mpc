import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import time
import numpy as np
import matplotlib.pyplot as plt

# Import custom modules
from src.dynamics import drone_params
from src.dynamics.drone_dynamics import drone_dynamic_eqs, rk4_step, normalize_rotation_matrix
from src.controllers.drone_controller import DroneAccelerationController
from src.utils.drone_plot import plot_drone_stats, plot_mpc_stats, plot_3d_trajectory
from src.controllers.DoubleIntegratorLQR import DoubleIntegratorLQR_WithObstacles
from src.controllers.DoubleIntegratorAcados3D import DoubleIntegratorAcados3D
from src.navigation.navigations_functions_utils import construct_obst_from_xml

# Path to XML for obstacles
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
XML_path = str(_PROJECT_ROOT / "third_party" / "mujoco_menagerie" / "bitcraze_crazyflie_2" / "SimpleSceneSingleObstacle.xml")

def main():
    # 1. Load Obstacles
    try:
        Obst_n = construct_obst_from_xml(XML_path, world_radius=5.5)
        print(f"Loaded obstacles from {XML_path}")
    except Exception as e:
        print(f"Warning: Could not load obstacles from XML ({e}). Using default.")
        Obst_n = np.array([[0.0, 0.0, 5.5]]) # Default world boundary

    print(f"Obstacles: \n{Obst_n}")

    # 2. Initialize Controllers
    # Geometric Controller for Attitude
    k_rot = 0.03
    C_drone = DroneAccelerationController(k_R= k_rot*np.array([1,1,1]),
                                          k_w= 0.1*k_rot*np.array([1,1,1]))
    
    # MPC Controller for Position/Velocity
    Q_diag = np.array([1,1,1,0.5,0.5,0.5])
    Q = np.diag(Q_diag)
    R = 0.01*np.eye(3)
    mpc_dt = 0.1
    N = 20
    
    C_mpc = DoubleIntegratorLQR_WithObstacles(Q, R, Obst_n, dt=mpc_dt, N=N, max_acc=1.0, max_vel=1.0)
    # C_mpc = DoubleIntegratorAcados3D(Q, R, Obst_n, dt=mpc_dt, N=N, max_acc=1.0, max_vel=1.0)

    # 3. Simulation Setup
    p_target = np.array([1.0, 2.0, 3.0])
    v_target = np.array([0.0, 0.0, 0.0])
    
    dt = 0.01  # Simulation time step
    t_end = 10.0
    t_arr = np.arange(0, t_end, dt)

    # Initial State: [px, py, pz, vx, vy, vz, R(9), wx, wy, wz]
    x = np.zeros(18)
    x[0:3] = np.array([0.0, 0.0, 0.015])  # Initial position
    x[3:6] = np.array([0.0, 0.0, 0.0])    # Initial velocity
    R0 = np.eye(3)
    x[6:15] = R0.flatten()                # Initial orientation
    x[15:18] = np.array([0.0, 0.0, 0.0])  # Initial angular velocity

    # Data Logging
    sim_results = {
        'time': [], 
        'pos': [], 
        'vel': [],
        'R_flat': [], 
        'w': [], 
        'u': [], 
        'acc_cmd': [], 
        'solve_time': []
    }

    # MPC Timing
    mpc_counter = int(mpc_dt / dt)
    mpc_steps = int(mpc_dt / dt)
    acc_cmd = np.zeros(3)

    print("========================================")
    print(" Simulation Started (Python Dynamics) ")
    print("========================================")

    for i, t in enumerate(t_arr):
        # --- MPC Step ---
        if mpc_counter >= mpc_steps:
            # Extract state for MPC: [pos, vel]
            mpc_state = x[0:6]
            mpc_target = np.concatenate((p_target, v_target))
            
            # Solve MPC
            acc_cmd, path, t_solve = C_mpc.solve(mpc_state, mpc_target)
            sim_results['solve_time'].append(t_solve)
            mpc_counter = 0
        
        mpc_counter += 1
        sim_results['acc_cmd'].append(acc_cmd)

        # --- Geometric Control Step ---
        # Compute control inputs u = [Thrust, tau_x, tau_y, tau_z]
        u = C_drone.compute_control(x, target_acc=acc_cmd)

        # --- Dynamics Integration Step ---
        # Integrate one step using RK4
        x_next = rk4_step(drone_dynamic_eqs, t, x, u, dt)
        
        # Normalize rotation matrix to prevent drift
        R_mat = x_next[6:15].reshape((3,3))
        R_mat = normalize_rotation_matrix(R_mat)
        x_next[6:15] = R_mat.flatten()
        
        # Update state
        x = x_next

        # --- Logging ---
        sim_results['time'].append(t)
        sim_results['pos'].append(x[0:3])
        sim_results['vel'].append(x[3:6])
        sim_results['R_flat'].append(x[6:15])
        sim_results['w'].append(x[15:18])
        sim_results['u'].append(u)

        # Check for arrival
        if np.linalg.norm(x[0:3] - p_target) < 0.01:
            print(f"Arrived at target! Position: {x[0:3]}, Time: {t:.2f}s")
            break

    # 4. Plotting
    print(f"Avg MPC Solve Time: {np.mean(sim_results['solve_time'])*1000:.2f} ms")
    
    # Create a dummy target trajectory for plotting
    target_traj = np.tile(p_target, (len(sim_results['time']), 1))
    
    plot_3d_trajectory(sim_results, target_traj, obstacles=Obst_n)
    plot_drone_stats(sim_results, control_limits=None)
    plot_mpc_stats(sim_results, max_acc=C_mpc.max_acc, max_vel=C_mpc.max_vel, mpc_dt=mpc_dt)
    
    plt.show()

if __name__ == "__main__":
    main()
