import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# Ensure stdout is unbuffered so prints flush immediately to logs
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import time
import os
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="whitegrid")

from experiments.sitl.disc_world_env import DiscWorldEnv
from src.controllers.TimeOptimalDoubleIntegratorFatropMPC import TimeOptimalDoubleIntegratorFatropMPC
from src.controllers.NavigationFunctionFatropMPC import NavFuncPredictor, TimeOptimalExecutor
from src.controllers.pycffirmware_wrapper import PycffirmwareWrapper
from src.navigation.navigations_functions_utils import phi_k
from experiments.sitl.run_experiments_suite import compute_obstacle_free_radius

def run_experiment(use_nf, gui=False):
    """
    Runs the SITL navigation experiment.
    use_nf = False: Phase 1 (Standard Time-Optimal MPC without NF)
    use_nf = True: Phase 2 (Hierarchical MPC with NF)
    """
    print(f"\n==================================================")
    print(f"Starting Phase: MPC {'WITH' if use_nf else 'WITHOUT'} NF")
    print(f"==================================================")

    # 1. Setup parameters
    start_pos = np.array([-1.0, -4.5, 0.5])
    start_rpy = np.array([0.0, 0.0, 0.0])
    final_target = np.array([0.0, 3.0, 0.5, 0.0, 0.0, 0.0]) # [x, y, z, vx, vy, vz]
    
    # Obstacles: Row 0 = Outer boundary, Rows 1-7 = Inner obstacles
    Obst = np.array([
        [0.0, 0.0, 5.5],    # Outer (R_n=5.5)
        [-2.5, 2.5, 0.84],
        [2.5, 2.5, 0.98],
        [-1.0, 1.0, 0.7],
        [-1.0, -3.0, 0.7],
        [1.0, -2.0, 0.7],
        [-1.0, -1.0, 0.7],
        [1.0, 0.0, 0.7]
    ])

    # 2. Initialize environment (ctrl_freq=240, pyb_freq=240)
    env = DiscWorldEnv(gui=gui, 
                       pyb_freq=240, 
                       ctrl_freq=240, 
                       initial_xyzs=start_pos.reshape(1,3), 
                       initial_rpys=start_rpy.reshape(1,3),
                       obstacles=True)
    
    obs, info = env.reset()
    fw_wrapper = PycffirmwareWrapper(dt=1.0/240.0)
    
    # 3. Initialize Controllers
    if use_nf:
        print("Initializing Hierarchical NF-MPC Predictor + Executor + Terminal Controller...")
        predictor = NavFuncPredictor(N=10, dt=0.2, Obst=Obst, alpha=0.9, k_nav=6.0, drone_radius=0.1, max_vel=2.0, use_fatrop=True)
        executor = TimeOptimalExecutor(N=10, Obst=Obst, max_acc=1.0, drone_radius=0.1, max_vel=2.0, use_fatrop=True)
        # Terminal goal-stop controller: the same executor with a full-state
        # terminal constraint (B1 unification).
        terminal_controller = TimeOptimalExecutor(
            N=20, max_acc=1.0, max_vel=2.0, Obst=Obst, drone_radius=0.1,
            use_fatrop=True, terminal_stop=True
        )
    else:
        print("Initializing Standard Time-Optimal MPC (Without NF)...")
        # Direct time-optimal MPC solver targeting the final goal
        mpc_controller = TimeOptimalDoubleIntegratorFatropMPC(
            N=20, max_acc=1.0, max_vel=2.0, Obst=Obst, drone_radius=0.1, use_fatrop=True
        )
    
    # 4. Simulation loop
    sim_steps = 3500  # 3500 steps at 240Hz = 14.5 seconds
    path_log = []
    vel_log = []
    acc_cmd_log = []
    time_log = []
    target_ref_log = []
    
    # Stored commands between MPC updates (runs at 48 Hz)
    acc_cmd = np.zeros(3)
    target_ref = final_target
    solve_times = []
    
    # Terminal switching radius = kinematic braking distance + margin. Must exceed
    # v_max^2/(2 a_max) for a feasible stop; the terminal controller is itself
    # obstacle-aware, so collision safety does not constrain it.
    r_switch = (2.0**2) / (2.0 * 1.0) + 0.5   # 2.5 m for v=2, a=1
    
    for step in range(sim_steps):
        state_arr = obs[0]
        # Current state is [x, y, z, vx, vy, vz]
        current_state = np.concatenate([state_arr[0:3], state_arr[10:13]])
        
        dist_to_goal = np.linalg.norm(current_state[0:3] - final_target[0:3])
        vel_norm = np.linalg.norm(current_state[3:6])
        
        # Check termination condition (checked at MPC rate)
        if step % 5 == 0 and dist_to_goal < 0.15 and vel_norm < 0.1:
            print(f"Reached goal successfully in {step} steps!")
            break
            
        # Outer Loop MPC: Runs at 48 Hz (every 5 steps of the 240 Hz loop)
        if step % 5 == 0:
            t_solve_start = time.time()
            if use_nf:
                # Hierarchical Control
                if dist_to_goal < r_switch:
                    # Switch to direct terminal MPC for goal convergence and deceleration
                    res_mpc = terminal_controller.solve(current_state, final_target)
                    if res_mpc['success']:
                        acc_cmd = res_mpc['u_opt']
                    else:
                        acc_cmd = np.zeros(3)
                    target_ref = final_target
                else:
                    res_pred = predictor.solve(current_state, final_target)
                    if res_pred['success']:
                        target_ref = res_pred['x_ref'].copy()
                    else:
                        print(f"Step {step}: Predictor Failed! status: {res_pred.get('status')}")
                        target_ref = current_state.copy()
                    
                    # Keep height constant
                    target_ref[2] = final_target[2]
                    target_ref[5] = 0.0
                
                    res_exec = executor.solve(current_state, target_ref)
                    if res_exec['success']:
                        acc_cmd = res_exec['u_opt']
                    else:
                        print(f"Step {step}: Executor Failed!")
                        acc_cmd = np.zeros(3)
            else:
                # Direct MPC Control
                target_ref = final_target
                res_mpc = mpc_controller.solve(current_state, target_ref)
                if res_mpc['success']:
                    acc_cmd = res_mpc['U'][0]
                else:
                    acc_cmd = np.zeros(3)
            t_solve_end = time.time()
            solve_times.append(t_solve_end - t_solve_start)
        
        # Inner Loop Attitude Control: Runs at 240 Hz (every step)
        rpm_cmd = fw_wrapper.compute_rpms_from_acc(state_arr, acc_cmd)
        
        # Step simulation (240 Hz)
        obs, reward, terminated, truncated, info = env.step(rpm_cmd)
        
        # Log data at 48 Hz to maintain identical dataset sizes and plots
        if step % 5 == 0:
            t_curr = step * (1.0 / 240.0)
            time_log.append(t_curr)
            path_log.append(current_state[0:3])
            vel_log.append(current_state[3:6])
            acc_cmd_log.append(acc_cmd)
            target_ref_log.append(target_ref[0:3])
            
            if step % 250 == 0:
                avg_solve = np.mean(solve_times[-50:]) * 1000 if len(solve_times) > 0 else 0
                print(f"Step {step:04d} | Pos: [{current_state[0]:.2f}, {current_state[1]:.2f}, {current_state[2]:.2f}] | Dist: {dist_to_goal:.3f} | Vel: {vel_norm:.3f} | Solve: {avg_solve:.1f}ms")
                
    env.close()
    
    return {
        'time': np.array(time_log),
        'path': np.array(path_log),
        'vel': np.array(vel_log),
        'acc_cmd': np.array(acc_cmd_log),
        'target_ref': np.array(target_ref_log),
        'Obst': Obst
    }

def main():
    parser = argparse.ArgumentParser(description="3-Obstacle SITL Navigation Verification")
    parser.add_argument('--gui', action='store_true', help='Enable PyBullet visual GUI')
    args = parser.parse_args()
    
    # Run Phase 1: MPC without NF
    results_no_nf = run_experiment(use_nf=False, gui=args.gui)
    
    # Run Phase 2: MPC with NF
    results_nf = run_experiment(use_nf=True, gui=args.gui)
    
    # Save numerical data
    os.makedirs("results", exist_ok=True)
    csv_path = "results/three_obst_results.csv"
    print(f"\nSaving numerical results to {csv_path}...")
    with open(csv_path, "w") as f:
        f.write("phase,time,x,y,z,vx,vy,vz,acc_x,acc_y,acc_z\n")
        # Phase 1
        for i in range(len(results_no_nf['time'])):
            t = results_no_nf['time'][i]
            p = results_no_nf['path'][i]
            v = results_no_nf['vel'][i]
            a = results_no_nf['acc_cmd'][i]
            f.write(f"no_nf,{t:.4f},{p[0]:.4f},{p[1]:.4f},{p[2]:.4f},{v[0]:.4f},{v[1]:.4f},{v[2]:.4f},{a[0]:.4f},{a[1]:.4f},{a[2]:.4f}\n")
        # Phase 2
        for i in range(len(results_nf['time'])):
            t = results_nf['time'][i]
            p = results_nf['path'][i]
            v = results_nf['vel'][i]
            a = results_nf['acc_cmd'][i]
            f.write(f"nf,{t:.4f},{p[0]:.4f},{p[1]:.4f},{p[2]:.4f},{v[0]:.4f},{v[1]:.4f},{v[2]:.4f},{a[0]:.4f},{a[1]:.4f},{a[2]:.4f}\n")
            
    # Plotting
    plot_path = "results/three_obst_comparison.png"
    print(f"Generating comparison plots and saving to {plot_path}...")
    
    fig, axs = plt.subplots(2, 2, figsize=(14, 12))
    
    # Subplot 1: 2D Trajectory
    ax_traj = axs[0, 0]
    Obst = results_no_nf['Obst']
    
    # Draw Outer Boundary
    outer_circle = plt.Circle((Obst[0,0], Obst[0,1]), Obst[0,2], color='k', fill=False, linestyle='-', linewidth=1.5, label='Outer Boundary')
    ax_traj.add_patch(outer_circle)
    
    # Plot Navigation Function Contours
    print("Computing Navigation Function contours...")
    x_range = np.linspace(-5.5, 5.5, 100)
    y_range = np.linspace(-5.5, 5.5, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = np.zeros_like(X)
    
    target_xy = np.array([0.0, 3.0])
    for idx in range(X.shape[0]):
        for jdx in range(X.shape[1]):
            pos = np.array([X[idx, jdx], Y[idx, jdx]])
            try:
                val = phi_k(pos, target_xy, Obst, 6.0)
                Z[idx, jdx] = np.clip(val, 0, 1.0)
            except Exception:
                Z[idx, jdx] = 1.0

    # MATLAB contour levels: levs = [logspace(-12,-1,50) 0.02:0.01:0.98 0.985 0.99:0.001:1]
    levs_1 = np.logspace(-12, -1, 50)
    levs_2 = np.arange(0.02, 0.98 + 1e-5, 0.01)
    levs_3 = np.array([0.985])
    levs_4 = np.arange(0.99, 1.0 + 1e-5, 0.001)
    levels = np.concatenate([levs_1, levs_2, levs_3, levs_4])[:-1]
    levels = np.unique(np.sort(levels))
    
    cf = ax_traj.contour(X, Y, Z, levels=levels[::2], linewidths=0.8, linestyles=':', cmap='jet')
    plt.colorbar(cf, ax=ax_traj, label='Navigation Function $\phi_k$')
    
    # Draw Inner Obstacles
    for i in range(1, Obst.shape[0]):
        inner_circle = plt.Circle((Obst[i,0], Obst[i,1]), Obst[i,2], edgecolor='k', facecolor=(0.5, 0.5, 0.5), linewidth=1.5, zorder=3)
        ax_traj.add_patch(inner_circle)
        ax_traj.text(Obst[i,0], Obst[i,1], f"$O_{i}$", fontsize=14, ha='center', va='center', zorder=4)
        if i == 1:
            inner_circle.set_label('Inner Obstacles')
            
    # Plot Paths
    ax_traj.plot(results_no_nf['path'][:, 0], results_no_nf['path'][:, 1], 'b-', linewidth=3, label='MPC Without NF')
    ax_traj.plot(results_nf['path'][:, 0], results_nf['path'][:, 1], 'g--', linewidth=3, label='MPC With NF')
    
    # Start & Goal
    ax_traj.scatter(-1.0, -4.5, c='lime', marker='^', s=150, edgecolor='black', label='Start', zorder=5)
    ax_traj.scatter(0.0, 3.0, c='magenta', marker='X', s=150, edgecolor='black', label='Goal', zorder=5)
    
    ax_traj.set_xlim(-5.5, 5.5)
    ax_traj.set_ylim(-5.5, 5.5)
    ax_traj.set_aspect('equal')
    ax_traj.grid(True)
    ax_traj.legend(loc='lower right')
    ax_traj.set_xlabel('X [m]')
    ax_traj.set_ylabel('Y [m]')
    ax_traj.set_title('2D Trajectory Comparison')
    
    # Subplot 2: Position X & Y vs Time
    ax_pos = axs[0, 1]
    ax_pos.plot(results_no_nf['time'], results_no_nf['path'][:, 0], 'b-', label='X (No NF)')
    ax_pos.plot(results_no_nf['time'], results_no_nf['path'][:, 1], 'b--', label='Y (No NF)')
    ax_pos.plot(results_nf['time'], results_nf['path'][:, 0], 'g-', label='X (NF)')
    ax_pos.plot(results_nf['time'], results_nf['path'][:, 1], 'g--', label='Y (NF)')
    ax_pos.grid(True)
    ax_pos.legend()
    ax_pos.set_xlabel('Time [s]')
    ax_pos.set_ylabel('Position [m]')
    ax_pos.set_title('Position Tracking')
    
    # Subplot 3: Velocity Norm vs Time
    ax_vel = axs[1, 0]
    vel_norm_no_nf = np.linalg.norm(results_no_nf['vel'], axis=1)
    vel_norm_nf = np.linalg.norm(results_nf['vel'], axis=1)
    ax_vel.plot(results_no_nf['time'], vel_norm_no_nf, 'b-', linewidth=2, label='Without NF')
    ax_vel.plot(results_nf['time'], vel_norm_nf, 'g-', linewidth=2, label='With NF')
    ax_vel.axhline(2.0, color='purple', linestyle=':', label='Max Vel Limit')
    ax_vel.grid(True)
    ax_vel.legend()
    ax_vel.set_xlabel('Time [s]')
    ax_vel.set_ylabel('||Velocity|| [m/s]')
    ax_vel.set_title('Velocity Profile')
    
    # Subplot 4: Control Command Norm vs Time
    ax_acc = axs[1, 1]
    acc_norm_no_nf = np.linalg.norm(results_no_nf['acc_cmd'], axis=1)
    acc_norm_nf = np.linalg.norm(results_nf['acc_cmd'], axis=1)
    ax_acc.step(results_no_nf['time'], acc_norm_no_nf, 'b-', where='post', label='Without NF')
    ax_acc.step(results_nf['time'], acc_norm_nf, 'g-', where='post', label='With NF')
    ax_acc.axhline(1.0, color='purple', linestyle=':', label='Max Acc Limit')
    ax_acc.grid(True)
    ax_acc.legend()
    ax_acc.set_xlabel('Time [s]')
    ax_acc.set_ylabel('||Acceleration Command|| [m/s^2]')
    ax_acc.set_title('Control Input Command')
    
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.savefig(plot_path.replace(".png", ".pdf"))
    plt.savefig(plot_path.replace(".png", ".svg"))
    print("Saved comparison plot (PNG, PDF, SVG)!")
    
    print("\nExperiment execution complete.")

if __name__ == "__main__":
    main()
