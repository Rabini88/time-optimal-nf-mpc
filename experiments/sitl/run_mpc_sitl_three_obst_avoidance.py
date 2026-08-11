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
import PIL.Image
import seaborn as sns
sns.set_theme(style="whitegrid")

# Apply monkeypatch to handle int64 image arrays from PyBullet
original_fromarray = PIL.Image.fromarray
def safe_fromarray(obj, mode=None):
    if isinstance(obj, np.ndarray) and obj.dtype == np.int64:
        obj = obj.astype(np.uint8)
    return original_fromarray(obj, mode)
PIL.Image.fromarray = safe_fromarray

from experiments.sitl.disc_world_env import DiscWorldEnv
from src.controllers.NavigationFunctionFatropMPC import NavFuncPredictor, TimeOptimalExecutor
from src.controllers.pycffirmware_wrapper import PycffirmwareWrapper
from experiments.sitl.run_experiments_suite import compute_obstacle_free_radius

def run_experiment(gui=False):
    """
    Runs the SITL navigation experiment with Hierarchical NF-MPC
    on a trajectory requiring obstacle avoidance.
    """
    print(f"\n==================================================")
    print(f"Starting Phase: Hierarchical NF-MPC with Obstacle Avoidance")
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
                       obstacles=True,
                       record=True)
    
    # Wrap env.step to keep camera fixed at top-down view
    original_step = env.step
    def tracking_step(action):
        if hasattr(env, 'pos') and env.RECORD and not env.GUI:
            import pybullet as p
            env.CAM_VIEW = p.computeViewMatrixFromYawPitchRoll(
                distance=8.0,
                yaw=0,
                pitch=-90,
                roll=0,
                cameraTargetPosition=[0.0, 0.0, 0.5],
                upAxisIndex=2,
                physicsClientId=env.CLIENT
            )
        return original_step(action)
    env.step = tracking_step
    
    obs, info = env.reset()
    fw_wrapper = PycffirmwareWrapper(dt=1.0/240.0)
    
    # 3. Initialize Controllers
    print("Initializing Hierarchical NF-MPC Predictor + Executor + Terminal Controller...")
    # High-level Predictor: generates collision-free reference using Navigation Function gradients
    predictor = NavFuncPredictor(N=10, dt=0.2, Obst=Obst, alpha=0.9, k_nav=6.0, drone_radius=0.1, max_vel=2.0, use_fatrop=True)
    # Low-level Executor: tracks the reference using time-optimal MPC solver
    executor = TimeOptimalExecutor(N=10, Obst=Obst, max_acc=1.0, drone_radius=0.1, max_vel=2.0, use_fatrop=True)
    # Terminal goal-stop controller: the same executor with a full-state terminal
    # constraint (B1 unification).
    terminal_controller = TimeOptimalExecutor(
        N=20, max_acc=1.0, max_vel=2.0, Obst=Obst, drone_radius=0.1,
        use_fatrop=True, terminal_stop=True
    )
    
    # 4. Simulation loop
    sim_steps = 3000  # 3000 steps at 240Hz = 12.5 seconds (slightly longer to allow detour)
    path_log = []
    vel_log = []
    acc_cmd_log = []
    time_log = []
    target_ref_log = []
    
    # Stored commands between MPC updates (runs at 48 Hz)
    acc_cmd = np.zeros(3)
    target_ref = final_target
    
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
            # Hierarchical Control
            if dist_to_goal < r_switch:
                # Switch to direct terminal MPC for goal convergence and deceleration
                res_mpc = terminal_controller.solve(current_state, final_target)
                if res_mpc['success']:
                    acc_cmd = res_mpc['u_opt']
                else:
                    print(f"Terminal MPC Solver Failed! state: {current_state}")
                    acc_cmd = np.zeros(3)
                target_ref = final_target
            else:
                res_pred = predictor.solve(current_state, final_target)
                if res_pred['success']:
                    target_ref = res_pred['x_ref'].copy()
                else:
                    print(f"Predictor Failed! state: {current_state}")
                    target_ref = current_state.copy()
                
                # Keep height constant
                target_ref[2] = final_target[2]
                target_ref[5] = 0.0
            
                res_exec = executor.solve(current_state, target_ref)
                if res_exec['success']:
                    acc_cmd = res_exec['u_opt']
                else:
                    print(f"Executor Failed! state: {current_state}")
                    acc_cmd = np.zeros(3)
        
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
                print(f"Step {step:04d} | Pos: {current_state[0:3]} | Target Ref: {target_ref[0:3]} | Dist: {dist_to_goal:.3f} | Vel: {vel_norm:.3f}")
                
    recording_dir = env.IMG_PATH if hasattr(env, 'IMG_PATH') else None
    env.close()
    
    return {
        'time': np.array(time_log),
        'path': np.array(path_log),
        'vel': np.array(vel_log),
        'acc_cmd': np.array(acc_cmd_log),
        'target_ref': np.array(target_ref_log),
        'Obst': Obst,
        'recording_dir': recording_dir
    }

def main():
    parser = argparse.ArgumentParser(description="3-Obstacle SITL Navigation with Obstacle Avoidance")
    parser.add_argument('--gui', action='store_true', help='Enable PyBullet visual GUI')
    args = parser.parse_args()
    
    # Run Phase: MPC with NF
    results_nf = run_experiment(gui=args.gui)
    
    # Save numerical data
    os.makedirs("results", exist_ok=True)
    csv_path = "results/three_obst_avoidance_results.csv"
    print(f"\nSaving numerical results to {csv_path}...")
    with open(csv_path, "w") as f:
        f.write("phase,time,x,y,z,vx,vy,vz,acc_x,acc_y,acc_z\n")
        for i in range(len(results_nf['time'])):
            t = results_nf['time'][i]
            p = results_nf['path'][i]
            v = results_nf['vel'][i]
            a = results_nf['acc_cmd'][i]
            f.write(f"nf,{t:.4f},{p[0]:.4f},{p[1]:.4f},{p[2]:.4f},{v[0]:.4f},{v[1]:.4f},{v[2]:.4f},{a[0]:.4f},{a[1]:.4f},{a[2]:.4f}\n")
            
    # Compile PNG frames to animated GIF
    recording_dir = results_nf.get('recording_dir')
    if recording_dir and os.path.exists(recording_dir):
        import glob
        import shutil
        from PIL import Image
        
        gif_path = "results/three_obst_avoidance.gif"
        print(f"Locating frames in {recording_dir}...")
        frames = sorted(glob.glob(os.path.join(recording_dir, "frame_*.png")), 
                        key=lambda f: int(Path(f).stem.split('_')[1]))
        if frames:
            print(f"Compiling {len(frames)} frames into {gif_path}...")
            images = [Image.open(f) for f in frames]
            # 24 FPS -> duration of 1000/24 ≈ 41 ms per frame
            images[0].save(gif_path, save_all=True, append_images=images[1:], duration=41, loop=0)
            print(f"Saved animation to {gif_path}!")
            shutil.rmtree(recording_dir)
            print("Cleaned up temporary frame folder.")
            
    # Plotting
    plot_path = "results/three_obst_avoidance_nf.png"
    print(f"Generating avoidance plots and saving to {plot_path}...")
    
    fig, axs = plt.subplots(2, 2, figsize=(14, 12))
    
    # Subplot 1: 2D Trajectory
    ax_traj = axs[0, 0]
    Obst = results_nf['Obst']
    
    # Draw Outer Boundary
    outer_circle = plt.Circle((Obst[0,0], Obst[0,1]), Obst[0,2], color='k', fill=False, linestyle='-', linewidth=1.5, label='Outer Boundary')
    ax_traj.add_patch(outer_circle)
    
    # Draw Inner Obstacles
    for i in range(1, Obst.shape[0]):
        inner_circle = plt.Circle((Obst[i,0], Obst[i,1]), Obst[i,2], edgecolor='k', facecolor=(0.5, 0.5, 0.5), linewidth=1.5, zorder=3)
        ax_traj.add_patch(inner_circle)
        ax_traj.text(Obst[i,0], Obst[i,1], f"$O_{i}$", fontsize=14, ha='center', va='center', zorder=4)
        if i == 1:
            inner_circle.set_label('Inner Obstacles')
            
    # Plot Path
    ax_traj.plot(results_nf['path'][:, 0], results_nf['path'][:, 1], 'g-', linewidth=3, label='Hierarchical NF-MPC')
    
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
    ax_traj.set_title('2D Trajectory (Obstacle Avoidance)')
    
    # Subplot 2: Position X & Y vs Time
    ax_pos = axs[0, 1]
    ax_pos.plot(results_nf['time'], results_nf['path'][:, 0], 'g-', label='X')
    ax_pos.plot(results_nf['time'], results_nf['path'][:, 1], 'g--', label='Y')
    ax_pos.grid(True)
    ax_pos.legend()
    ax_pos.set_xlabel('Time [s]')
    ax_pos.set_ylabel('Position [m]')
    ax_pos.set_title('Position Tracking')
    
    # Subplot 3: Velocity Norm vs Time
    ax_vel = axs[1, 0]
    vel_norm_nf = np.linalg.norm(results_nf['vel'], axis=1)
    ax_vel.plot(results_nf['time'], vel_norm_nf, 'g-', linewidth=2, label='Velocity')
    ax_vel.axhline(2.0, color='purple', linestyle=':', label='Max Vel Limit')
    ax_vel.grid(True)
    ax_vel.legend()
    ax_vel.set_xlabel('Time [s]')
    ax_vel.set_ylabel('||Velocity|| [m/s]')
    ax_vel.set_title('Velocity Profile')
    
    # Subplot 4: Control Command Norm vs Time
    ax_acc = axs[1, 1]
    acc_norm_nf = np.linalg.norm(results_nf['acc_cmd'], axis=1)
    ax_acc.step(results_nf['time'], acc_norm_nf, 'g-', where='post', label='Acceleration Cmd')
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
