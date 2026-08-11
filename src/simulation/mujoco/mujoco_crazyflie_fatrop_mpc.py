import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import time
import numpy as np
import mujoco
import mujoco.viewer as mujoco_viewer
import matplotlib.pyplot as plt
import scipy.io
from scipy.interpolate import interp1d

from src.controllers.drone_controller import DroneAccelerationController
from src.dynamics import drone_params
from src.utils.drone_plot import plot_drone_stats, plot_mpc_stats, plot_3d_trajectory
from src.controllers.TimeOptimalDoubleIntegratorFatropMPC import TimeOptimalDoubleIntegratorFatropMPC
from src.navigation.navigations_functions_utils import construct_obst_from_xml

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
XML_path = str(_PROJECT_ROOT / "third_party" / "mujoco_menagerie" / "bitcraze_crazyflie_2" / "SimpleScene.xml")

def main():
    # 1. Load MuJoCo Model
    try:
        model = mujoco.MjModel.from_xml_path(XML_path)
        data = mujoco.MjData(model)
    except ValueError:
        print(f"Error: Could not find {XML_path}. Make sure it is in the same folder.")
        return
    
    print(f"Loaded: {XML_path}")

    # 2. Load Obstacles
    Obst_n = construct_obst_from_xml(XML_path, world_radius=5.5)
    print(f"Obstacles:\n{Obst_n}")

    # 3. Get Robot Parameters
    # Gear ratio
    gear_ratio = np.zeros(4)
    gear_ratio[0] = model.actuator_gear[0,2]
    gear_ratio[1] = model.actuator_gear[1,3]
    gear_ratio[2] = model.actuator_gear[2,4]
    gear_ratio[3] = model.actuator_gear[3,5]
    
    # Control limits
    control_limits = model.actuator_ctrlrange
    thrust_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "body_thrust")
    tau_x_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "x_moment")
    tau_y_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "y_moment")
    tau_z_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "z_moment")

    # 4. Initialize Controllers
    # Geometric Controller
    k_rot = 0.03
    C_drone = DroneAccelerationController(k_R= k_rot*np.array([1,1,1]),
                                          k_w= 0.1*k_rot*np.array([1,1,1]))
    
    # Fatrop MPC
    mpc_dt = 0.1
    N = 20
    C_mpc = TimeOptimalDoubleIntegratorFatropMPC(N=N, max_acc=1.0, max_vel=1.0, 
                                                 Obst=Obst_n, 
                                                 T_init_guess=5.0,
                                                 drone_radius=0.05)

    # 5. Simulation Setup
    p_target = np.array([-1, -0.8, 1.0]) # Target position
    v_target = np.array([0.0, 0.0, 0.0]) # Target velocity
    
    # Data Logging
    sim_results = {
        'time': [], 'pos': [], 'vel': [],
        'R_flat': [], 'w': [], 'u': [], 
        'acc_cmd': [], 'solve_time': []
    }
    
    # Launch Viewer
    with mujoco_viewer.launch_passive(model, data) as viewer:
        start_time = time.time()
        t_end = 15.0  # seconds
        dt = model.opt.timestep 
        
        # Initial State
        data.qpos[0:3] = np.array([3.4, 3.5, 0.015])  # initial position
        data.qvel[0:3] = np.array([0.0, 0.0, 0.0])    # initial velocity
        data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0]) # initial orientation (quaternion w,x,y,z)
        data.qvel[3:6] = np.array([0.0, 0.0, 0.0])    # initial angular velocity
        mujoco.mj_forward(model, data)
        
        # Camera Setup
        safe_distance = 3.0
        viewer.cam.lookat[:] = data.qpos[0:3]
        viewer.cam.distance = safe_distance
        viewer.cam.elevation = -45.0
        viewer.cam.azimuth = 0.0

        viewer.sync()
        print("========================================")
        print(" Simulation Loaded. Press ENTER to start ")
        print("========================================")
        # input() 

        # MPC Timing
        mpc_counter = int(mpc_dt / dt)
        mpc_steps = int(mpc_dt / dt)
        acc_cmd = np.zeros(3)
        
        while viewer.is_running():
            step_start = time.time()
            
            if data.time < t_end:
                # Extract State
                current_state = np.zeros(18)
                pos = data.qpos[0:3]
                vel = data.qvel[0:3]
                quat = data.qpos[3:7]
                w = data.qvel[3:6]
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, quat)
                R = np.array(R).reshape((3,3))

                current_state[0:3] = pos
                current_state[3:6] = vel
                current_state[6:15] = R.flatten()
                current_state[15:18] = w

                # --- MPC Step ---
                if mpc_counter >= mpc_steps:
                    mpc_state = current_state[0:6]
                    mpc_target = np.concatenate((p_target, v_target))
                    
                    # Solve MPC
                    mpc_result = C_mpc.solve(mpc_state, mpc_target)
                    
                    if mpc_result['success']:
                        # Handle variable dt from Time Optimal MPC
                        if mpc_result['dt'][0] >= mpc_dt:
                            acc_cmd = mpc_result['U'][0]
                        else:
                            # Average controls if optimal step is small
                            opt_dt = mpc_result['dt'][0]
                            steps_needed = int(np.ceil(mpc_dt / opt_dt)) if opt_dt > 1e-6 else 1
                            steps_available = len(mpc_result['U'])
                            k = min(steps_needed, steps_available)
                            if k > 0:
                                acc_cmd = np.mean(mpc_result['U'][:k], axis=0)
                            else:
                                acc_cmd = mpc_result['U'][0]
                        
                        t_solve = mpc_result['stats'].get('t_wall_total', 0.0)
                        sim_results['solve_time'].append(t_solve)
                    else:
                        print(f"MPC Failed at t={data.time:.2f}")
                        sim_results['solve_time'].append(0.0)

                    mpc_counter = 0
                
                mpc_counter += 1
                sim_results['acc_cmd'].append(acc_cmd)

                # --- Control Step ---
                u = C_drone.compute_control(current_state, target_acc=acc_cmd)
                
                # Normalize by gear ratio
                u_norm = u / gear_ratio
                
                # Saturate
                u_sat = np.zeros(4)
                for i in range(4):
                    u_sat[i] = np.clip(u_norm[i], control_limits[i,0], control_limits[i,1])

                # Apply Control
                data.ctrl[thrust_id] = u_sat[0]
                data.ctrl[tau_x_id] = u_sat[1]
                data.ctrl[tau_y_id] = u_sat[2]
                data.ctrl[tau_z_id] = u_sat[3]

                # Log Data
                sim_results['time'].append(data.time)
                sim_results['pos'].append(current_state[0:3])
                sim_results['vel'].append(current_state[3:6])
                sim_results['R_flat'].append(current_state[6:15])
                sim_results['w'].append(current_state[15:18])
                sim_results['u'].append(u_sat)

                # Step Simulation
                mujoco.mj_step(model, data)
                
                # Update Camera
                viewer.cam.lookat[:] = pos
                viewer.cam.distance = safe_distance

                # Check Arrival
                if np.linalg.norm(pos - p_target) < 0.05 and np.linalg.norm(vel) < 0.01:
                    print(f"Arrived at target! Position: {pos}, Time: {data.time:.2f}s")
                    break
            else:
                break
            
            # Sync Viewer
            viewer.sync()
            
            # Real-time sync
            elapsed = time.time() - step_start
            if elapsed < dt:
                time.sleep(dt - elapsed)

    # 6. Plotting
    print(f"Avg Solve Time: {np.mean(sim_results['solve_time'])*1000:.2f} ms")
    
    # Load comparison trajectory
    ref_pos = None
    ref_vel = None
    ref_acc = None
    
    try:
        import os
        _gt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "optimal_trajectory_7obst.mat")
        mat_data = scipy.io.loadmat(_gt)
        t_ref = mat_data['t'].flatten()
        pos_ref = mat_data['pos_opt']
        vel_ref = mat_data['vel_opt']
        acc_ref = mat_data['acc_opt']
        
        # Handle 2D trajectory data by padding Z-axis
        if pos_ref.shape[1] == 2:
            print("2D trajectory detected. Augmenting to 3D with constant Z=1.0.")
            pos_ref = np.hstack((pos_ref, np.ones((pos_ref.shape[0], 1))))
            vel_ref = np.hstack((vel_ref, np.zeros((vel_ref.shape[0], 1))))
            acc_ref = np.hstack((acc_ref, np.zeros((acc_ref.shape[0], 1))))

        # Interpolate to simulation time
        sim_t = np.array(sim_results['time'])
        
        # Create interpolators
        f_pos = interp1d(t_ref, pos_ref, axis=0, kind='linear', bounds_error=False, fill_value=(pos_ref[0], pos_ref[-1]))
        f_vel = interp1d(t_ref, vel_ref, axis=0, kind='linear', bounds_error=False, fill_value=(vel_ref[0], vel_ref[-1]))
        f_acc = interp1d(t_ref, acc_ref, axis=0, kind='linear', bounds_error=False, fill_value=(acc_ref[0], acc_ref[-1]))
        
        ref_pos = f_pos(sim_t)
        ref_vel = f_vel(sim_t)
        ref_acc = f_acc(sim_t)
        print("Loaded optimal_trajectory.mat for comparison.")
        
    except Exception as e:
        print(f"Could not load optimal_trajectory.mat for comparison: {e}")
        # Fallback to static target
        ref_pos = np.tile(p_target, (len(sim_results['time']), 1))
        ref_vel = np.tile(v_target, (len(sim_results['time']), 1))
        ref_acc = np.zeros_like(ref_pos)
    
    plot_drone_stats(sim_results, target_pos=ref_pos, target_vel=ref_vel, target_acc=ref_acc, control_limits=control_limits)
    plot_mpc_stats(sim_results, max_acc=C_mpc.max_acc, max_vel=C_mpc.max_vel, mpc_dt=mpc_dt)
    plot_3d_trajectory(sim_results, ref_pos, obstacles=Obst_n)
    
    plt.show()

if __name__ == "__main__":
    main()