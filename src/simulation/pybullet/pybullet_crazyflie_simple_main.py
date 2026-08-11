import sys
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.controllers.drone_controller import DroneController
from src.utils.drone_trajectory_generator import DroneTrajectoryGenerator
from src.dynamics import drone_params

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics

def main():
    # 1. Simulation parameters
    pyb_freq = 240
    ctrl_freq = 48
    dt = 1.0 / ctrl_freq
    t_end = 10.0
    trajectory_t = np.arange(0, t_end, dt)
    num_steps = len(trajectory_t)

    # 2. Generate Reference Trajectory
    traj_gen = DroneTrajectoryGenerator()
    target_pos, target_vel, target_acc, target_yaw = traj_gen.helix_trajectory(
        trajectory_t, 
        center_pos=np.array([1.0, 1.0]),
        start_altitude=1.0, 
        radius=1.0, 
        climb_rate=0.0, 
        angular_velocity=np.pi/4
    )

    # Initial position slightly offset to see control in action
    init_pos = np.array([target_pos[0,0], target_pos[0,1], 0.015]).reshape(1, 3)
    init_rpy = np.array([0.0, 0.0, target_yaw[0]]).reshape(1, 3)

    # 3. Initialize PyBullet Environment
    env = CtrlAviary(
        drone_model=DroneModel.CF2X,
        num_drones=1,
        initial_xyzs=init_pos,
        initial_rpys=init_rpy,
        physics=Physics.PYB,
        pyb_freq=pyb_freq,
        ctrl_freq=ctrl_freq,
        gui=True,
        record=False,
        obstacles=False
    )
    
    # Grab drone hardware constants directly from PyBullet model
    L = env.L  # Arm length (~0.0397 for CF2X)
    # Wait, the CF2X properties have L as arm length. In our matrix, x and y are L/sqrt(2).
    # In CF2X.urdf, props are at x=0.028, y=0.028. If L=0.0397, L/sqrt(2) = 0.028.
    # So the distance in x and y is L/sqrt(2). Let's call it l_xy.
    l_xy = L / np.sqrt(2)
    
    KF = env.KF
    KM = env.KM
    c = KM / KF
    MAX_RPM = env.MAX_RPM

    # Mixer Matrix Mapping F_i -> [T, tau_x, tau_y, tau_z]
    # For CF2X configuration where:
    # Prop 0: (+x, -y)
    # Prop 1: (-x, -y)
    # Prop 2: (-x, +y)
    # Prop 3: (+x, +y)
    A = np.array([
        [1, 1, 1, 1],
        [-l_xy, -l_xy, l_xy, l_xy],
        [-l_xy, l_xy, l_xy, -l_xy],
        [-c, c, -c, c]
    ])
    A_inv = np.linalg.inv(A)

    obs, info = env.reset()

    # 4. Initialize Controller
    # Decoupled gains: Gentle XY for stability, strong Z for gravity compensation
    k_x_xy = 0.73
    k_x_z = 2.0
    k_rot = 0.03
    
    k_x = np.array([k_x_xy, k_x_xy, k_x_z])
    # Velocity gain based on critical damping ratio (0.7)
    k_v = 2.0 * 0.7 * np.sqrt(drone_params.m * k_x)
    
    controller = DroneController(
        k_x=k_x,
        k_v=k_v,
        k_R=k_rot * np.array([1, 1, 1]),
        k_w=0.1 * k_rot * np.array([1, 1, 1])
    )

    # For plotting and logging
    pos_history = np.zeros((num_steps, 3))
    sim_results = {'time': [], 'pos': [], 'vel': [], 'R_flat': [], 'w': [], 'u': [], 'rpm': []}
    
    print("Starting PyBullet Simulation Loop...")
    for i in range(num_steps):
        # Extract state from gym-pybullet-drones obs (which is shape (1, 20))
        # state vector layout in BaseAviary:
        # [0:3] pos
        # [3:7] quat (x,y,z,w)
        # [7:10] rpy
        # [10:13] vel
        # [13:16] ang_vel
        # [16:20] last_clipped_action
        state_arr = obs[0]
        pos = state_arr[0:3]
        quat_xyzw = state_arr[3:7]  # PyBullet returns x,y,z,w
        vel = state_arr[10:13]
        ang_vel = state_arr[13:16]

        pos_history[i, :] = pos

        # Convert quaternion (x,y,z,w) to rotation matrix
        # Note: mujoco uses w,x,y,z but scipy/pybullet use x,y,z,w
        import pybullet as p
        R_flat = p.getMatrixFromQuaternion(quat_xyzw)
        R = np.array(R_flat).reshape((3, 3))

        # PyBullet returns angular velocity in world frame.
        # The geometric controller expects angular velocity in body frame.
        ang_vel_body = R.T @ ang_vel

        # Build state vector for DroneController [pos, vel, R.flatten(), w]
        current_state = np.zeros(18)
        current_state[0:3] = pos
        current_state[3:6] = vel
        current_state[6:15] = R.flatten()
        current_state[15:18] = ang_vel_body

        # Compute geometric control u = [T, tau_x, tau_y, tau_z]
        u = controller.compute_control(
            current_state,
            target_pos=target_pos[i],
            target_vel=target_vel[i],
            target_acc=target_acc[i],
            target_yaw=target_yaw[i]
        )

        # Convert geometric u into 4 Motor Forces
        F_motors = A_inv @ u

        # Clip negative forces to 0
        F_motors = np.clip(F_motors, 0.0, np.inf)

        # Convert Force to RPM: F = KF * rpm^2 -> rpm = sqrt(F/KF)
        rpm_cmd = np.sqrt(F_motors / KF)
        
        # Clip to MAX_RPM
        rpm_cmd = np.clip(rpm_cmd, 0.0, MAX_RPM)

        # PyBullet CtrlAviary expects a 2D array of RPMs: (NUM_DRONES, 4)
        action = rpm_cmd.reshape(1, 4)

        # Log Data
        sim_results['time'].append(trajectory_t[i])
        sim_results['pos'].append(pos)
        sim_results['vel'].append(vel)
        sim_results['R_flat'].append(R.flatten())
        sim_results['w'].append(ang_vel_body)
        sim_results['u'].append(u)
        sim_results['rpm'].append(rpm_cmd)

        # Step Environment
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Keep real-time pace in GUI
        time.sleep(dt)

    env.close()

    print(f"Final Position: {pos_history[-1]}")
    print(f"Max Z: {np.max(pos_history[:, 2])}")
    print(f"Min Z: {np.min(pos_history[:, 2])}")

    # 5. Save results to a text file
    print("Saving full numerical results to results/pybullet_results.csv...")
    os.makedirs("results", exist_ok=True)
    with open("results/pybullet_results.csv", "w") as f:
        f.write("time,x,y,z,vx,vy,vz,w_x,w_y,w_z,u_T,u_taux,u_tauy,u_tauz,rpm0,rpm1,rpm2,rpm3\n")
        for i in range(num_steps):
            t = sim_results['time'][i]
            p = sim_results['pos'][i]
            v = sim_results['vel'][i]
            w = sim_results['w'][i]
            u = sim_results['u'][i]
            rpm = sim_results['rpm'][i]
            
            f.write(f"{t:.4f},{p[0]:.4f},{p[1]:.4f},{p[2]:.4f},{v[0]:.4f},{v[1]:.4f},{v[2]:.4f},")
            f.write(f"{w[0]:.4f},{w[1]:.4f},{w[2]:.4f},")
            f.write(f"{u[0]:.4f},{u[1]:.4f},{u[2]:.4f},{u[3]:.4f},")
            f.write(f"{rpm[0]:.1f},{rpm[1]:.1f},{rpm[2]:.1f},{rpm[3]:.1f}\n")

    # 6. Plot the Trajectory
    print("Plotting results...")
    plt.figure(figsize=(8,8))
    ax = plt.axes(projection='3d')
    ax.plot3D(target_pos[:, 0], target_pos[:, 1], target_pos[:, 2], 'r--', label='Target Trajectory')
    ax.plot3D(pos_history[:, 0], pos_history[:, 1], pos_history[:, 2], 'b-', label='Actual Flight Path')
    ax.scatter(init_pos[0,0], init_pos[0,1], init_pos[0,2], c='green', marker='o', s=100, label='Start')
    ax.scatter(target_pos[-1,0], target_pos[-1,1], target_pos[-1,2], c='red', marker='x', s=100, label='End')
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.legend()
    ax.set_title('PyBullet Geometric Control (Helix Tracking)')
    
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/pybullet_trajectory.png")
    print("Trajectory plot saved to results/pybullet_trajectory.png")

if __name__ == "__main__":
    main()
