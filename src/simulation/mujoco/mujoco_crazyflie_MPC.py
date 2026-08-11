import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import time
import numpy as np
import mujoco
import mujoco.viewer as mujoco_viewer
import matplotlib.pyplot as plt

from src.controllers.drone_controller import DroneAccelerationController
from src.dynamics import drone_params
from src.utils.drone_plot import plot_drone_stats, plot_mpc_stats
from src.controllers.DoubleIntegratorLQR import DoubleIntegratorMPC, DoubleIntegratorLQR_WithObstacles
from src.navigation.navigations_functions_utils import construct_obst_from_xml
from src.controllers.DoubleIntegratorAcados3D import DoubleIntegratorAcados3D

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
XML_path = str(_PROJECT_ROOT / "third_party" / "mujoco_menagerie" / "bitcraze_crazyflie_2" / "SimpleSceneSingleObstacle.xml")


def main():
    try:
        model = mujoco.MjModel.from_xml_path(XML_path)
        data = mujoco.MjData(model)
    except ValueError:
        print(f"Error: Could not find {XML_path}. Make sure it is in the same folder.")
        return
    
    print(f"Loaded: {XML_path}")

    Obst_n = construct_obst_from_xml(XML_path, world_radius=5.5)
    print(Obst_n)
    # get gear ratio from xml
    gear_ratio = np.zeros(4)
    gear_ratio[0] = model.actuator_gear[0,2]
    gear_ratio[1] = model.actuator_gear[1,3]
    gear_ratio[2] = model.actuator_gear[2,4]
    gear_ratio[3] = model.actuator_gear[3,5]
    # get control limits from xml
    control_limits = model.actuator_ctrlrange
    thrust_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "body_thrust")
    tau_x_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "x_moment")
    tau_y_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "y_moment")
    tau_z_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "z_moment")

    k_rot = 0.03
    C_drone = DroneAccelerationController(k_R= k_rot*np.array([1,1,1]),
                              k_w= 0.1*k_rot*np.array([1,1,1]))
    Q_diag = np.array([1,1,1,0.5,0.5,0.5])
    Q = np.diag(Q_diag)
    R = 0.01*np.eye(3)
    mpc_dt = 0.1
    N = 20
    #C_mpc = DoubleIntegratorMPC(Q,R,dt = mpc_dt, N=N, max_acc = 1,max_vel = 1)
    C_mpc = DoubleIntegratorLQR_WithObstacles(Q,R,Obst_n,dt = mpc_dt, N=N, max_acc = 1,max_vel = 1)
    #C_mpc = DoubleIntegratorAcados3D(Q, R, Obst_n, dt=mpc_dt, N=N, max_acc=1.0, max_vel=1.0)

    #target state

    p_target = np.array([1.0, 2.0, 3.0])
    v_target = np.array([0.0, 0.0, 0.0])
    
    #data logging for plots
    sim_results = {'time': [], 'pos': [], 'vel': [],
                    'R_flat': [], 'w': [], 'u': [], 'acc_cmd': [], 'solve_time': []}
    
    #simulate
    with mujoco_viewer.launch_passive(model, data) as viewer:
        start_time = time.time()
        t_end = 10.0  # seconds
        dt = model.opt.timestep #0.01  # time step
        
        #initial state
        data.qpos[0:3] = np.array([0.0, 0.0, 0.015])  # initial position
        data.qvel[0:3] = np.array([0.0, 0.0, 0.0])  # initial velocity
        data.qpos[3:7] = np.array([np.cos(0.0), 0.0, 0.0, np.sin(0.0)])  # initial orientation (quaternion)
        data.qvel[3:6] = np.array([0.0, 0.0, 0.0])  # initial angular velocity
        mujoco.mj_forward(model, data)
        #camera setup
        safe_distance = 3.0 #max(2.0*max_span, 3.0)
        viewer.cam.lookat[:] = data.qpos[0:3]
        viewer.cam.distance = safe_distance
        viewer.cam.elevation = -45.0
        viewer.cam.azimuth = 0.0

        viewer.sync()
        print("========================================")
        print(" Simulation Loaded. Press ENTER to start ")
        print("========================================")
        input()
        mpc_counter = int(mpc_dt/dt)
        mpc_steps = int(mpc_dt/dt)
        acc_cmd = np.zeros(3)
        while viewer.is_running():
            step_start = time.time()
            if data.time < t_end:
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

                #update mpc every dt_mpc
                if mpc_counter >= mpc_steps:
                    acc_cmd, path, t_solve = C_mpc.solve(current_state[0:6],np.concatenate((p_target,v_target)))
                    sim_results['solve_time'].append(t_solve)
                    mpc_counter = 0
                mpc_counter += 1
                sim_results['acc_cmd'].append(acc_cmd)

                u = C_drone.compute_control(current_state,target_acc=acc_cmd)
                u[0] = u[0]/gear_ratio[0]
                u[1] = u[1]/gear_ratio[1]
                u[2] = u[2]/gear_ratio[2]
                u[3] = u[3]/gear_ratio[3]

                # saturate control according to xml limits
                u_sat = np.zeros(4)
                u_sat[0] = np.clip(u[0], control_limits[0,0], control_limits[0,1])
                u_sat[1] = np.clip(u[1], control_limits[1,0], control_limits[1,1])
                u_sat[2] = np.clip(u[2], control_limits[2,0], control_limits[2,1])
                u_sat[3] = np.clip(u[3], control_limits[3,0], control_limits[3,1])

                if np.any(u != u_sat):
                    print(f"Warning: Control input saturated at time {data.time:.2f}s from {u} to {u_sat}")
            
                data.ctrl[thrust_id] = u_sat[0]
                data.ctrl[tau_x_id] = u_sat[1]
                data.ctrl[tau_y_id] = u_sat[2]
                data.ctrl[tau_z_id] = u_sat[3]

                #log data
                sim_results['time'].append(data.time)
                sim_results['pos'].append(current_state[0:3])
                sim_results['vel'].append(current_state[3:6])
                sim_results['R_flat'].append(current_state[6:15])
                sim_results['w'].append(current_state[15:18])
                sim_results['u'].append(u_sat)

                mujoco.mj_step(model, data)
                viewer.cam.lookat[:] = pos
                viewer.cam.distance = safe_distance
                # early termination if arrived
                if np.linalg.norm(pos - p_target) < 0.01:
                    print(f"Arrived at target! Position: {pos}, Time: {data.time:.2f}s")
                    break
            
            viewer.sync()
            elapsed_computation_time = time.time() - step_start
            time_until_next_step = model.opt.timestep - elapsed_computation_time
            # real-time sync
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
        
        #plot results after simulation
    #plot_3d_trajectory(sim_results,p_target)
    plot_drone_stats(sim_results, control_limits = control_limits)
    plot_mpc_stats(sim_results, max_acc=C_mpc.max_acc, max_vel=C_mpc.max_vel, mpc_dt=mpc_dt)

    print(f"Avg Solve Time: {np.mean(sim_results['solve_time'])*1000:.2f} ms")
    plt.show()


if __name__ == "__main__":
    main()
