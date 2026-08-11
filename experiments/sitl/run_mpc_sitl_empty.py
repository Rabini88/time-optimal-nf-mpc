import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import time
from experiments.sitl.empty_world_env import EmptyWorldEnv
import pybullet as p
import matplotlib.pyplot as plt
import os
from src.controllers.TimeOptimalDoubleIntegratorFatropMPC import TimeOptimalDoubleIntegratorFatropMPC
from src.controllers.pycffirmware_wrapper import PycffirmwareWrapper

def main():
    """
    SITL experiment for an empty environment using just standard MPC (TimeOptimalExecutor).
    """
    # 1. Initialize environment
    start_pos = np.array([-3.0, -3.0, 0.5])
    start_rpy = np.array([0.0, 0.0, 0.0])

    print("Initializing SITL Empty Environment (Option C - Attitude Bypass)...")
    env = EmptyWorldEnv(gui=False, 
                        pyb_freq=240, 
                        ctrl_freq=48, 
                        initial_xyzs=start_pos.reshape(1,3), 
                        initial_rpys=start_rpy.reshape(1,3),
                        obstacles=False)
    
    obs, info = env.reset()
    
    # 2. Initialize Time Optimal MPC
    print("Initializing Time Optimal MPC...")
    executor = TimeOptimalDoubleIntegratorFatropMPC(
        N=20, max_acc=1.0, max_vel=2.0,
        Obst=np.array([[0.0, 0.0, 100.0]]), drone_radius=0.1
    )
    fw_wrapper = PycffirmwareWrapper(dt=1.0/48.0)
    
    final_target = np.array([3.0, 3.0, 0.5, 0, 0, 0])
    
    # 3. Simulation loop
    print("Starting simulation loop (Option C - Attitude Bypass)...")
    sim_steps = 500 # 500 steps at 48Hz = 10.4 seconds
    
    path_log = []
    vel_log = []
    ang_vel_log = []
    thrust_log = []
    torque_log = []
    time_log = []
    acc_cmd_log = []
    rpm_cmd_log = []
    
    for i in range(sim_steps):
        # Read state from environment
        state_arr = obs[0]
        current_state = np.concatenate([state_arr[0:3], state_arr[10:13]])
        
        dist_to_goal = np.linalg.norm(current_state[0:3] - final_target[0:3])
        
        # In an empty environment, the target is always the final goal
        target_ref = final_target
        
        # Time Optimal MPC solves for optimal trajectory to target
        import time
        t_start = time.time()
        res = executor.solve(current_state, target_ref)
        t_solve = time.time() - t_start
        
        if not res['success']:
            print(f"Executor Failed! state: {current_state}")
            acc_cmd = np.zeros(3)
        else:
            acc_cmd = res['U'][0]
        
        # Option C: Bypass Mellinger and use direct algebraic translation (Attitude Mode)
        rpm_cmd = fw_wrapper.compute_rpms_from_acc(state_arr, acc_cmd)
        
        obs, reward, terminated, truncated, info = env.step(rpm_cmd)
        
        # Sleep to keep it around real-time
        # time.sleep(1.0 / 240.0)
        
        t_current = i * (1.0 / 48.0) # Control frequency is 48 Hz
        time_log.append(t_current)
        path_log.append(current_state[0:3])
        vel_log.append(current_state[3:6])
        ang_vel_log.append(state_arr[13:16])
        acc_cmd_log.append(acc_cmd)
        
        rpm = rpm_cmd.flatten()
        rpm_cmd_log.append(rpm)
        
        forces = (rpm**2) * env.KF
        thrust = np.sum(forces)
        z_torques = (rpm**2) * env.KM
        z_torque = (-z_torques[0] + z_torques[1] - z_torques[2] + z_torques[3])
        x_torque = - (forces[0] + forces[1] - forces[2] - forces[3]) * (env.L/np.sqrt(2))
        y_torque = (- forces[0] + forces[1] + forces[2] - forces[3]) * (env.L/np.sqrt(2))
        thrust_log.append(thrust)
        torque_log.append([x_torque, y_torque, z_torque])
        
        if dist_to_goal < 0.1 and np.linalg.norm(current_state[3:6]) < 0.2:
            pass # print(f"Reached Target smoothly at step {i}!")
            # break
            
    env.close()
    
    # 4. Save Plot
    print("Plotting trajectory...")
    path_log = np.array(path_log)
    vel_log = np.array(vel_log)
    time_log = np.array(time_log)
    acc_cmd_log = np.array(acc_cmd_log)
    rpm_cmd_log = np.array(rpm_cmd_log)
    os.makedirs("results", exist_ok=True)
    
    fig, axs = plt.subplots(3, 2, figsize=(14, 18))
    
    # --- Top-Left: X-Y Trajectory ---
    axs[0, 0].plot(path_log[:,0], path_log[:,1], 'b-', linewidth=3, label='SITL Drone Path')
    axs[0, 0].scatter(start_pos[0], start_pos[1], c='lime', marker='^', s=150, edgecolor='black', label='Start')
    axs[0, 0].scatter(final_target[0], final_target[1], c='red', marker='X', s=150, edgecolor='black', label='Goal')
    axs[0, 0].grid(True)
    axs[0, 0].axis('equal')
    axs[0, 0].legend(loc='lower right')
    axs[0, 0].set_xlabel('X [m]')
    axs[0, 0].set_ylabel('Y [m]')
    axs[0, 0].set_title("X-Y Trajectory")
    
    # --- Top-Right: Position vs Time ---
    axs[0, 1].plot(time_log, path_log[:, 0], 'r-', label='X')
    axs[0, 1].plot(time_log, path_log[:, 1], 'g-', label='Y')
    axs[0, 1].plot(time_log, path_log[:, 2], 'b-', label='Z')
    axs[0, 1].axhline(final_target[0], color='r', linestyle='--', alpha=0.5, label='Target X')
    axs[0, 1].axhline(final_target[1], color='g', linestyle='--', alpha=0.5, label='Target Y')
    axs[0, 1].axhline(final_target[2], color='b', linestyle='--', alpha=0.5, label='Target Z')
    axs[0, 1].set_ylabel('Position [m]')
    axs[0, 1].set_xlabel('Time [s]')
    axs[0, 1].legend()
    axs[0, 1].grid(True)
    axs[0, 1].set_title('Position Tracking')
    
    # --- Mid-Left: Velocity vs Time ---
    axs[1, 0].plot(time_log, vel_log[:, 0], 'r-', label='Vel X')
    axs[1, 0].plot(time_log, vel_log[:, 1], 'g-', label='Vel Y')
    axs[1, 0].plot(time_log, vel_log[:, 2], 'b-', label='Vel Z')
    vel_norm = np.linalg.norm(vel_log, axis=1)
    axs[1, 0].plot(time_log, vel_norm, 'k--', linewidth=2, label='||Vel||')
    axs[1, 0].axhline(2.0, color='purple', linestyle=':', linewidth=2, label='Max Vel limit')
    axs[1, 0].set_ylabel('Velocity [m/s]')
    axs[1, 0].set_xlabel('Time [s]')
    axs[1, 0].legend()
    axs[1, 0].grid(True)
    axs[1, 0].set_title('Velocity Tracking')
    
    # --- Mid-Right: MPC Acceleration Commands ---
    axs[1, 1].step(time_log, acc_cmd_log[:, 0], 'r-', label='Acc X', where='post')
    axs[1, 1].step(time_log, acc_cmd_log[:, 1], 'g-', label='Acc Y', where='post')
    axs[1, 1].step(time_log, acc_cmd_log[:, 2], 'b-', label='Acc Z', where='post')
    acc_norm = np.linalg.norm(acc_cmd_log, axis=1)
    axs[1, 1].step(time_log, acc_norm, 'k--', linewidth=2, label='||Acc||', where='post')
    axs[1, 1].axhline(1.0, color='purple', linestyle=':', linewidth=2, label='Max Acc limit')
    axs[1, 1].set_ylabel('MPC Acc Cmd [m/s^2]')
    axs[1, 1].set_xlabel('Time [s]')
    axs[1, 1].legend()
    axs[1, 1].grid(True)
    axs[1, 1].set_title('Outer Loop: MPC Commands')
    
    # --- Bottom-Left: Angular Velocity vs Time ---
    ang_vel_log = np.array(ang_vel_log)
    axs[2, 0].plot(time_log, ang_vel_log[:, 0], 'r-', label='w_x')
    axs[2, 0].plot(time_log, ang_vel_log[:, 1], 'g-', label='w_y')
    axs[2, 0].plot(time_log, ang_vel_log[:, 2], 'b-', label='w_z')
    axs[2, 0].set_ylabel('Ang. Vel [rad/s]')
    axs[2, 0].set_xlabel('Time [s]')
    axs[2, 0].legend()
    axs[2, 0].grid(True)
    axs[2, 0].set_title('Angular Velocity')
    
    # --- Bottom-Right: Thrust & Torques ---
    thrust_log = np.array(thrust_log)
    torque_log = np.array(torque_log)
    ax2 = axs[2, 1].twinx()
    axs[2, 1].step(time_log, thrust_log, 'k-', linewidth=2, label='Thrust', where='post')
    ax2.step(time_log, torque_log[:, 0], 'r--', label='Tau_x', where='post')
    ax2.step(time_log, torque_log[:, 1], 'g--', label='Tau_y', where='post')
    ax2.step(time_log, torque_log[:, 2], 'b--', label='Tau_z', where='post')
    
    axs[2, 1].set_ylabel('Thrust [N]')
    ax2.set_ylabel('Torque [N.m]')
    axs[2, 1].set_xlabel('Time [s]')
    
    # Combine legends
    lines_1, labels_1 = axs[2, 1].get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    axs[2, 1].legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper right')
    axs[2, 1].grid(True)
    axs[2, 1].set_title('Inner Loop: Thrust & Torques')
    
    plt.tight_layout()
    plt.savefig("results/sitl_metrics_empty_TimeOptimal.png")
    
    print("Saving numerical data to results/sitl_metrics_empty_TimeOptimal.csv...")
    with open("results/sitl_metrics_empty_TimeOptimal.csv", "w") as f:
        f.write("time,x,y,z,vx,vy,vz,acc_x,acc_y,acc_z,rpm1,rpm2,rpm3,rpm4\n")
        for i in range(len(time_log)):
            t = time_log[i]
            p = path_log[i]
            v = vel_log[i]
            a = acc_cmd_log[i]
            r = rpm_cmd_log[i]
            f.write(f"{t:.4f},{p[0]:.4f},{p[1]:.4f},{p[2]:.4f},{v[0]:.4f},{v[1]:.4f},{v[2]:.4f},{a[0]:.4f},{a[1]:.4f},{a[2]:.4f},{r[0]:.1f},{r[1]:.1f},{r[2]:.1f},{r[3]:.1f}\n")
            
    print("Saved numerical data to results/sitl_metrics_empty_TimeOptimal.csv!")
    print("Simulation complete.")

if __name__ == "__main__":
    main()
