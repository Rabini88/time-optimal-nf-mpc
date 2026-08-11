import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import time
from experiments.sitl.disc_world_env import DiscWorldEnv
import pybullet as p
import matplotlib.pyplot as plt
import os
from src.controllers.NavigationFunctionFatropMPC import NavFuncPredictor, TimeOptimalExecutor
from src.controllers.pycffirmware_wrapper import PycffirmwareWrapper
from src.navigation.navigations_functions_utils import phi_k

def main():
    """
    Main entry point for the SITL experiment.
    This script initializes the custom PyBullet environment, runs the Hierarchical MPC
    (NavFuncPredictor + TimeOptimalExecutor) from src/controllers/, and passes the commands to the drone.
    
    NOTE: To use pycffirmware, we will replace standard PyBullet control
    with the Mellinger firmware controller via pycffirmware bindings.
    """
    # 1. Initialize environment
    # Define start and goal positions
    start_pos = np.array([-1.0, -4.5, 0.5]) # Z_HOVER = 0.5
    start_rpy = np.array([0.0, 0.0, 0.0])

    print("Initializing SITL Environment...")
    env = DiscWorldEnv(gui=False, 
                       pyb_freq=240, 
                       ctrl_freq=48, 
                       initial_xyzs=start_pos.reshape(1,3), 
                       initial_rpys=start_rpy.reshape(1,3))
    
    obs, info = env.reset()
    
    # 2. Initialize Hierarchical MPC Controller
    Obst_n = np.array([
        [0.0, 0.0, 5.5],  # Outer boundary (R_n=5.5)
        [-2.5, 2.5, 0.84],
        [2.5, 2.5, 0.98],
        [-1.0, 1.0, 0.7],
        [-1.0, -3.0, 0.7],
        [1.0, -2.0, 0.7],
        [-1.0, -1.0, 0.7],
        [1.0, 0.0, 0.7]
    ])
    
    print("Initializing Hierarchical MPC...")
    # alpha=0.9 provides a quadratic bounding cost to prevent unbounded optimization
    predictor = NavFuncPredictor(N=10, dt=0.2, Obst=Obst_n, alpha=0.9, k_nav=6.0, use_fatrop=True)
    # The TimeOptimalExecutor still uses fatrop for high-speed tracking
    executor = TimeOptimalExecutor(N=10, Obst=Obst_n, max_acc=1.0, use_fatrop=True)
    fw_wrapper = PycffirmwareWrapper(dt=1.0/48.0)
    
    final_target = np.array([0.0, 3.0, env.get_constant_height(), 0, 0, 0]) # x_s=[2.5, 3.5] in MATLAB is start, we use as target or vice versa
    
    # 3. Simulation loop
    print("Starting simulation loop (10 seconds)...")
    sim_steps = 480
    
    path_log = []
    sim_results = {'time': [], 'pos': [], 'vel': [], 'target_ref': [], 'acc_cmd': [], 'rpm': []}
    
    for i in range(sim_steps):
        # Read state from environment (gym-pybullet-drones returns obs[0] with length 20)
        state_arr = obs[0]
        # current_state for the predictor/executor expects [x, y, z, vx, vy, vz]
        current_state = np.concatenate([state_arr[0:3], state_arr[10:13]])
        
        dist_to_goal = np.linalg.norm(current_state[0:3] - final_target[0:3])
        
        if dist_to_goal < 0.5:
            target_ref = final_target
        else:
            res_pred = predictor.solve(current_state, final_target)
            if res_pred['success']:
                target_ref = res_pred['x_ref'].copy()
            else:
                print(f"Predictor Failed! status: {res_pred.get('status', 'unknown')} state: {current_state}")
                target_ref = current_state.copy()
            
            # Force altitude tracking independent of 2D predictor
            target_ref[2] = final_target[2]
            target_ref[5] = 0.0
        
        res_exec = executor.solve(current_state, target_ref)
        if not res_exec['success']:
            print(f"Executor Failed! status: {res_exec.get('status', 'unknown')} state: {current_state}")
        if res_exec['success']:
            acc_cmd = res_exec['u_opt']
        else:
            acc_cmd = np.zeros(3)
        
        # Pass commands to pycffirmware Mellinger controller to get motor RPMs
        target_pos = target_ref[0:3]
        target_vel = target_ref[3:6]
        rpm_cmd = fw_wrapper.compute_rpms(state_arr, target_pos, target_vel, acc_cmd)
        
        obs, reward, terminated, truncated, info = env.step(rpm_cmd)
        
        # Render/sleep to maintain real-time if desired
        time.sleep(1.0 / 240.0)
        
        path_log.append(current_state[0:3])
        sim_results['time'].append(i * (1.0/48.0))
        sim_results['pos'].append(current_state[0:3])
        sim_results['vel'].append(current_state[3:6])
        print(f'target_ref: {target_ref}')
        sim_results['target_ref'].append(target_ref)
        sim_results['acc_cmd'].append(acc_cmd)
        sim_results['rpm'].append(rpm_cmd.flatten())
        
    env.close()
    
    # Save numerical results to CSV
    print("Saving full numerical results to results/mpc_sitl_results.csv...")
    os.makedirs("results", exist_ok=True)
    with open("results/mpc_sitl_results.csv", "w") as f:
        f.write("time,x,y,z,vx,vy,vz,ref_x,ref_y,ref_z,acc_x,acc_y,acc_z,rpm0,rpm1,rpm2,rpm3\n")
        for i in range(sim_steps):
            t = sim_results['time'][i]
            p = sim_results['pos'][i]
            v = sim_results['vel'][i]
            r = sim_results['target_ref'][i]
            a = sim_results['acc_cmd'][i]
            rpm = sim_results['rpm'][i]
            f.write(f"{t:.4f},{p[0]:.4f},{p[1]:.4f},{p[2]:.4f},{v[0]:.4f},{v[1]:.4f},{v[2]:.4f},")
            f.write(f"{r[0]:.4f},{r[1]:.4f},{r[2]:.4f},{a[0]:.4f},{a[1]:.4f},{a[2]:.4f},")
            f.write(f"{rpm[0]:.1f},{rpm[1]:.1f},{rpm[2]:.1f},{rpm[3]:.1f}\n")
    
    # 4. Save Plot
    print("Generating comprehensive plots and saving to results/sitl_trajectory...")
    path_log = np.array(path_log)
    time_log = np.array(sim_results['time'])
    vel_log = np.array(sim_results['vel'])
    acc_cmd_log = np.array(sim_results['acc_cmd'])
    os.makedirs("results", exist_ok=True)
    
    import seaborn as sns
    sns.set_theme(style="whitegrid")
    
    fig, axs = plt.subplots(2, 2, figsize=(14, 12))
    
    # Subplot 1: 2D Trajectory
    ax_traj = axs[0, 0]
    
    # Draw Outer Boundary
    outer_circle = plt.Circle((Obst_n[0,0], Obst_n[0,1]), Obst_n[0,2], color='k', fill=False, linestyle='-', linewidth=1.5, label='Outer Boundary')
    ax_traj.add_patch(outer_circle)
    
    # 5. Plot Navigation Function Contours
    print("Computing Navigation Function contours...")
    x_range = np.linspace(-5.5, 5.5, 100)
    y_range = np.linspace(-5.5, 5.5, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = np.zeros_like(X)
    
    target_xy = final_target[0:2]
    for idx in range(X.shape[0]):
        for jdx in range(X.shape[1]):
            pos = np.array([X[idx, jdx], Y[idx, jdx]])
            try:
                val = phi_k(pos, target_xy, Obst_n, 6.0)
                Z[idx, jdx] = np.clip(val, 0, 1.0)
            except Exception:
                Z[idx, jdx] = 1.0

    levs_1 = np.logspace(-12, -1, 50)
    levs_2 = np.arange(0.02, 0.98 + 1e-5, 0.01)
    levs_3 = np.array([0.985])
    levs_4 = np.arange(0.99, 1.0 + 1e-5, 0.001)
    levels = np.concatenate([levs_1, levs_2, levs_3, levs_4])[:-1]
    levels = np.unique(np.sort(levels))
    
    cf = ax_traj.contour(X, Y, Z, levels=levels[::2], linewidths=0.8, linestyles=':', cmap='jet')
    plt.colorbar(cf, ax=ax_traj, label='Navigation Function $\phi_k$')

    # Draw Inner Obstacles
    for i in range(1, Obst_n.shape[0]):
        inner_circle = plt.Circle((Obst_n[i,0], Obst_n[i,1]), Obst_n[i,2], edgecolor='k', facecolor=(0.5, 0.5, 0.5), linewidth=1.5, zorder=3)
        ax_traj.add_patch(inner_circle)
        ax_traj.text(Obst_n[i,0], Obst_n[i,1], f"$O_{i}$", fontsize=14, ha='center', va='center', zorder=4)
        if i == 1:
            inner_circle.set_label('Inner Obstacles')
            
    # Plot Path
    ax_traj.plot(path_log[:, 0], path_log[:, 1], 'g-', linewidth=3, label='SITL Drone Path')
    
    # Start & Goal
    ax_traj.scatter(start_pos[0], start_pos[1], c='lime', marker='^', s=150, edgecolor='black', label='Start', zorder=5)
    ax_traj.scatter(final_target[0], final_target[1], c='magenta', marker='X', s=150, edgecolor='black', label='Goal', zorder=5)
    
    ax_traj.set_xlim(-5.5, 5.5)
    ax_traj.set_ylim(-5.5, 5.5)
    ax_traj.set_aspect('equal')
    ax_traj.grid(True)
    ax_traj.legend(loc='lower right')
    ax_traj.set_xlabel('X [m]')
    ax_traj.set_ylabel('Y [m]')
    ax_traj.set_title('Crazyflie SITL Trajectory (Mellinger + Fatrop MPC)')
    
    # Subplot 2: Position X & Y vs Time
    ax_pos = axs[0, 1]
    ax_pos.plot(time_log, path_log[:, 0], 'g-', label='X')
    ax_pos.plot(time_log, path_log[:, 1], 'g--', label='Y')
    ax_pos.grid(True)
    ax_pos.legend()
    ax_pos.set_xlabel('Time [s]')
    ax_pos.set_ylabel('Position [m]')
    ax_pos.set_title('Position Tracking')
    
    # Subplot 3: Velocity Norm vs Time
    ax_vel = axs[1, 0]
    vel_norm = np.linalg.norm(vel_log, axis=1)
    ax_vel.plot(time_log, vel_norm, 'g-', linewidth=2, label='Velocity Norm')
    ax_vel.axhline(2.0, color='purple', linestyle=':', label='Max Vel Limit')
    ax_vel.grid(True)
    ax_vel.legend()
    ax_vel.set_xlabel('Time [s]')
    ax_vel.set_ylabel('||Velocity|| [m/s]')
    ax_vel.set_title('Velocity Profile')
    
    # Subplot 4: Control Command Norm vs Time
    ax_acc = axs[1, 1]
    acc_norm = np.linalg.norm(acc_cmd_log, axis=1)
    ax_acc.step(time_log, acc_norm, 'g-', where='post', label='Acceleration Norm')
    ax_acc.axhline(1.0, color='purple', linestyle=':', label='Max Acc Limit')
    ax_acc.grid(True)
    ax_acc.legend()
    ax_acc.set_xlabel('Time [s]')
    ax_acc.set_ylabel('||Acceleration Command|| [m/s^2]')
    ax_acc.set_title('Control Input Command')
    
    plt.tight_layout()
    plt.savefig("results/sitl_trajectory.png")
    plt.savefig("results/sitl_trajectory.pdf")
    plt.savefig("results/sitl_trajectory.svg")
    print("Saved plot to results/sitl_trajectory.png (and PDF, SVG)!")
    
    print("Simulation complete.")

if __name__ == "__main__":
    main()
