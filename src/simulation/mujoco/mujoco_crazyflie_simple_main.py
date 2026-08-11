import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import time
import numpy as np
import mujoco
import mujoco.viewer as mujoco_viewer

from src.controllers.drone_controller import DroneController
from src.utils.drone_trajectory_generator import DroneTrajectoryGenerator
from src.dynamics import drone_params
from src.utils.drone_plot import plot_drone_stats, plot_3d_trajectory

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
XML_path = str(_PROJECT_ROOT / "third_party" / "mujoco_menagerie" / "bitcraze_crazyflie_2" / "scene.xml")

def main():
    try:
        model = mujoco.MjModel.from_xml_path(XML_path)
        data = mujoco.MjData(model)
    except ValueError:
        print(f"Error: Could not find {XML_path}. Make sure it is in the same folder.")
        return

    print(f"Loaded: {XML_path}")
    # get gear ratio from xml
    gear_ratio = np.zeros(4)
    gear_ratio[0] = model.actuator_gear[0,2]
    gear_ratio[1] = model.actuator_gear[1,3]
    gear_ratio[2] = model.actuator_gear[2,4]
    gear_ratio[3] = model.actuator_gear[3,5]
    # get control limits from xml
    control_limits = model.actuator_ctrlrange



    #initiate controller 
    k_p = 0.73
    k_rot = 0.03
    C_drone = DroneController(k_x = k_p*np.array([1,1,1]),
                              k_v= 2.0*0.7*np.sqrt(drone_params.m*k_p)*np.array([1,1,1]),
                              k_R= k_rot*np.array([1,1,1]),
                              k_w= 0.1*k_rot*np.array([1,1,1]))
    traj_gen = DroneTrajectoryGenerator()
    

    thrust_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "body_thrust")
    tau_x_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "x_moment")
    tau_y_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "y_moment")
    tau_z_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "z_moment")

    #data logging for plots
    sim_results = {'time': [], 'pos': [], 'vel': [],
                    'R_flat': [], 'w': [], 'u': []}
    
    #simulate
    with mujoco_viewer.launch_passive(model, data) as viewer:
        start_time = time.time()
        t_end = 10.0  # seconds
        dt = 0.01  # time step
        trajectory_t = np.arange(0, t_end, dt)

        #target_pos, target_vel, target_acc, target_yaw = traj_gen.hover_trajectory(trajectory_t, np.array([1.0, 1.0, 1.0]), yaw_angle=np.radians(60.0))
        target_pos, target_vel, target_acc, target_yaw = traj_gen.helix_trajectory(trajectory_t, center_pos=np.array([1.0, 1.0]),start_altitude=1.0, radius=1.0, climb_rate=0.0, angular_velocity=np.pi/4)
        #target_pos, target_vel, target_acc, target_yaw = traj_gen.linear_trajectory(trajectory_t,np.array([0.0, 0.0, 1.0]), np.array([3.0, 0.0, 1.0]))
        #target_pos, target_vel, target_acc, target_yaw = traj_gen.load_2d_trajectory_from_file(trajectory_t, filename="optimal_trajectory.mat")

        #initial state
        data.qpos[0:3] = np.array([target_pos[0,0],target_pos[0,1] , 0.015])  # initial position
        data.qvel[0:3] = np.array([0.0, 0.0, 0.0])  # initial velocity
        data.qpos[3:7] = np.array([np.cos(target_yaw[1]/2), 0.0, 0.0, np.sin(target_yaw[1]/2)])  # initial orientation (quaternion)
        data.qvel[3:6] = np.array([0.0, 0.0, 0.0])  # initial angular velocity
        mujoco.mj_forward(model, data)
        #camera setup
        min_pos = np.min(target_pos, axis=0)
        max_pos = np.max(target_pos, axis=0)
        center_pos = (min_pos + max_pos) / 2.0
        max_span = np.max(max_pos - min_pos)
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
        while viewer.is_running():
            
            step_start = time.time()
            if data.time < t_end:
                current_state = np.zeros(18)
                pos = data.qpos[0:3]
                vel = data.qvel[0:3]
                quat = data.qpos[3:7] # quaternion orientation
                w = data.qvel[3:6]  # angular velocity
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, quat)
                R = np.array(R).reshape((3,3))

                current_state[0:3] = pos
                current_state[3:6] = vel
                current_state[6:15] = R.flatten()
                current_state[15:18] = w

                if data.time<= trajectory_t[-1]:
                    u = C_drone.compute_control(current_state,
                                                target_pos=target_pos[int(data.time/dt)],
                                                target_vel=target_vel[int(data.time/dt)],
                                                target_acc=target_acc[int(data.time/dt)],
                                                target_yaw=target_yaw[int(data.time/dt)])
                else:
                    u = C_drone.compute_control(current_state,
                                                target_pos=target_pos[-1],
                                                target_vel=target_vel[-1],
                                                target_acc=target_acc[-1],
                                                target_yaw=target_yaw[-1])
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
            
            viewer.sync()
            elapsed_computation_time = time.time() - step_start
            time_until_next_step = model.opt.timestep - elapsed_computation_time
            # real-time sync
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
        
        #plot results after simulation
    plot_3d_trajectory(sim_results, target_pos)
    plot_drone_stats(sim_results,target_pos, target_vel, target_acc, target_yaw, trajectory_t, control_limits)


if __name__ == "__main__":
    main()
    