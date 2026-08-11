import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.integrate import solve_ivp
import scipy.io
from scipy.interpolate import interp1d

# import drone model and controller
from src.dynamics import drone_params
from src.dynamics.drone_dynamics import drone_dynamic_eqs, rk4_step, normalize_rotation_matrix
from src.controllers.drone_controller import DroneAccelerationController
from src.utils.drone_plot import plot_drone_stats, plot_3d_trajectory, plot_mpc_stats, plot_xy_trajectory
from src.controllers.TimeOptimalDoubleIntegratorFatropMPC import TimeOptimalDoubleIntegratorFatropMPC

#define drone controller
k_rot = 0.03
C_drone = DroneAccelerationController(k_R= k_rot*np.array([1,1,1]),
                                          k_w= 0.1*k_rot*np.array([1,1,1]))

# define time optimal mpc
mpc_dt = 0.1
N = 20
Obst = np.array([
    [0.0, 0.0, 5.5], # Outer boundary
    [2, 2, 1.8],
    [-1.5, 1.5, 1],
    [1.3,-1.5,1]   # Inner obstacle
])
C_mpc = TimeOptimalDoubleIntegratorFatropMPC(N=N, max_acc=1.0, max_vel=1.0, 
                 Obst=Obst, 
                 T_init_guess=5.0,
                 drone_radius=0.1)

compare_to_mat = False
#simulation set up
p_target = np.array([-1, -0.8, 1.0])
v_target = np.array([0.0, 0.0, 0.0])

dt = 0.01  # Simulation time step
t_end = 15.0
t_arr = np.arange(0, t_end, dt)

# Initial State: [px, py, pz, vx, vy, vz, R(9), wx, wy, wz]
x = np.zeros(18)
x[0:3] = np.array([3.4, 3.5, 0.015])  # Initial position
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

print(" Simulation Started (Python Dynamics) ")

for i, t in enumerate(t_arr): # is i required?
    # --- MPC Step
    if mpc_counter >= mpc_steps:
        # Extract state for mpc
        mpc_state = x[0:6]
        mpc_target = np.concatenate((p_target, v_target))
        
        # Solve mpc
        mpc_result = C_mpc.solve(mpc_state, mpc_target)
        if mpc_result['success']:
            if mpc_result['dt'][0]>=mpc_dt:
                acc_cmd = mpc_result['U'][0]
            else:
                # If optimal step is smaller than MPC update, average controls
                # to approximate the impulse over mpc_dt
                opt_dt = mpc_result['dt'][0]
                steps_needed = int(np.ceil(mpc_dt / opt_dt))
                steps_available = len(mpc_result['U'])
                k = min(steps_needed, steps_available)
                if k > 0:
                    acc_cmd = np.mean(mpc_result['U'][:k], axis=0)
                else:
                    acc_cmd = mpc_result['U'][0]
            print(f"MPC Solved at t={t:.2f} with dt={mpc_result['dt'][0]:.4f} and acc cmd {acc_cmd}")
            sim_results['solve_time'].append(mpc_result['stats'].get('t_wall_total', 0.0))
        else:
            print(f"MPC Failed at t={t:.2f}")
            sim_results['solve_time'].append(-1.0)

        mpc_counter = 0
    else:
        sim_results['solve_time'].append(0.0)
    
    mpc_counter += 1
    
    # Log Data
    sim_results['time'].append(t)
    sim_results['pos'].append(x[0:3])
    sim_results['vel'].append(x[3:6])
    sim_results['R_flat'].append(x[6:15])
    sim_results['w'].append(x[15:18])
    sim_results['acc_cmd'].append(acc_cmd)

    # --- Geometric Control Step ---
    # Compute control inputs u = [Thrust, tau_x, tau_y, tau_z]
    u = C_drone.compute_control(x, target_acc=acc_cmd)
    sim_results['u'].append(u)

    # --- Dynamics Integration Step ---
    # Integrate one step using RK4
    x_next = rk4_step(drone_dynamic_eqs, t, x, u, dt)
    
    # Normalize rotation matrix to prevent drift
    R_mat = x_next[6:15].reshape((3,3))
    R_mat = normalize_rotation_matrix(R_mat)
    x_next[6:15] = R_mat.flatten()
    
    # Update state
    x = x_next
    # Check for arrival
    if np.linalg.norm(x[0:3] - p_target) < 0.01 and np.linalg.norm(x[3:6]-v_target) < 0.1 :
            print(f"Arrived at target! Position: {x[0:3]}, Time: {t:.2f}s")
            break



# Convert to numpy arrays
for key in sim_results:
    sim_results[key] = np.array(sim_results[key])

print("Simulation Complete.")

# Load optimal trajectory for comparison
if compare_to_mat == True:
    try:
        import os
        _gt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "optimal_trajectory_7obst.mat")
        data = scipy.io.loadmat(_gt)
        pos_raw = data['pos_opt']
        vel_raw = data['vel_opt']
        acc_raw = data['acc_opt']
        t_raw = data['t'].flatten()
    
        # Handle 2D trajectory data by padding Z-axis
        if pos_raw.shape[1] == 2:
            print("2D trajectory detected. Augmenting to 3D with constant Z=1.0.")
            pos_raw = np.hstack((pos_raw, np.ones((pos_raw.shape[0], 1))))
            vel_raw = np.hstack((vel_raw, np.zeros((vel_raw.shape[0], 1))))
            acc_raw = np.hstack((acc_raw, np.zeros((acc_raw.shape[0], 1))))

            sim_t = sim_results['time']
            f_pos = interp1d(t_raw, pos_raw, axis=0, kind='cubic', fill_value=(pos_raw[0], pos_raw[-1]), bounds_error=False)
            f_vel = interp1d(t_raw, vel_raw, axis=0, kind='cubic', fill_value=(vel_raw[0], vel_raw[-1]), bounds_error=False)
            f_acc = interp1d(t_raw, acc_raw, axis=0, kind='cubic', fill_value=(acc_raw[0], acc_raw[-1]), bounds_error=False)
    
        ref_pos = f_pos(sim_t)
        ref_vel = f_vel(sim_t)
        ref_acc = f_acc(sim_t)
        ref_t = sim_t
        print("Loaded and interpolated optimal_trajectory.mat for comparison")
    except Exception as e:
        print(f"Could not load optimal_trajectory.mat: {e}")
        ref_pos = np.tile(p_target, (len(sim_results['time']), 1))
        ref_vel, ref_acc, ref_t = None, None, None

else:
    ref_pos = np.tile(p_target, (len(sim_results['time']), 1))
    ref_vel, ref_acc, ref_t = None, None, None

# Plotting
plot_drone_stats(sim_results, target_pos=ref_pos, target_vel=ref_vel, target_acc=ref_acc, trajectory_t=ref_t)
plot_3d_trajectory(sim_results, ref_pos, obstacles=Obst)
plot_xy_trajectory(sim_results, ref_pos, obstacles=Obst)
plot_mpc_stats(sim_results, max_acc=C_mpc.max_acc, max_vel=C_mpc.max_vel, mpc_dt=mpc_dt)
plt.show()