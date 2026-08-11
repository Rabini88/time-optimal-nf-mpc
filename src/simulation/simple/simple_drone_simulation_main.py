import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.integrate import solve_ivp

# import drone model and controller
from src.dynamics import drone_params
from src.dynamics.drone_dynamics import drone_dynamic_eqs, rk4_step, normalize_rotation_matrix
from src.controllers.drone_controller import DroneController
from src.utils.drone_trajectory_generator import DroneTrajectoryGenerator
from src.utils.drone_plot import plot_drone_stats, plot_3d_trajectory, animate_drone_flight

# set up simulation parameters
dt = 0.01  # time step
t_end = 10.0  # total simulation time
t = np.arange(0, t_end, dt)

#initial state - start at origin, zero velocity, level orientation, zero angular velocity
p0 = np.array([0.0, 0.0, 0.0])  # initial position
v0 = np.array([0.0, 0.0, 0.0])  # initial velocity
R0 = np.eye(3) # initial rotation matrix
w0 = np.array([0.0, 0.0, 0.0])  # initial angular velocity

x0 = np.zeros(18)
x0[0:3] = p0
x0[3:6] = v0
x0[6:15] = R0.flatten()
x0[15:18] = w0

current_state = x0
k_p = 0.73
C_drone = DroneController(k_x = k_p*np.array([1,1,1]),
                 k_v= 2.0*np.sqrt(k_p)*np.array([1,1,1]),
                 k_R= 0.03*np.array([1,1,1]),
                 k_w= 0.003*np.array([1,1,1])) 

traj_gen = DroneTrajectoryGenerator()
# generate hover trajectory at (1,1,1)

#target_pos, target_vel, target_acc, target_yaw = traj_gen.hover_trajectory(t, np.array([1.0, 1.0, 1.0]), yaw_angle=np.radians(60.0))
target_pos, target_vel, target_acc, target_yaw = traj_gen.linear_trajectory(t,np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]))
#target_pos, target_vel, target_acc, target_yaw = traj_gen.circular_trajectory(t,np.array([1.0, 1.0,]),altitude=1.0, radius=2.0, angular_velocity=np.pi/4)
#target_pos, target_vel, target_acc, target_yaw = traj_gen.helix_trajectory(t, center_pos=np.array([1.0, 1.0]),start_altitude=0.0, radius=1.0, climb_rate=0.1, angular_velocity=np.pi/4)

# log state and control for plots
sim_results = {'time': [], 'pos': [], 'vel': [],
                'R_flat': [], 'w': [], 'u': []}

for i in range(len(t)-1):
    sim_results['time'].append(t[i])
    sim_results['pos'].append(current_state[0:3])
    sim_results['vel'].append(current_state[3:6])
    sim_results['R_flat'].append(current_state[6:15])
    sim_results['w'].append(current_state[15:18])

    
    u = C_drone.compute_control(current_state,
                                target_pos=target_pos[i],
                                target_vel=target_vel[i],
                                target_acc=target_acc[i],
                                target_yaw=target_yaw[i])
    sim_results['u'].append(u)

    t_now = t[i]
    current_state = rk4_step(drone_dynamic_eqs, t_now, current_state, u, dt)
    
    R_mat = current_state[6:15].reshape((3,3))
    R_mat = normalize_rotation_matrix(R_mat)
    current_state[6:15] = R_mat.flatten()

    # display time and u every 10 steps
    if i % 1 == 0:
        print(f"Time: {t_now:.2f} s, Control Input: {u}")

sim_results['time'].append(t[-1])
sim_results['pos'].append(current_state[0:3])
sim_results['vel'].append(current_state[3:6])
sim_results['R_flat'].append(current_state[6:15])
sim_results['w'].append(current_state[15:18])
sim_results['u'].append(u)

sim_results['pos'] = np.array(sim_results['pos'])
sim_results['vel'] = np.array(sim_results['vel'])
sim_results['R_flat'] = np.array(sim_results['R_flat'])
sim_results['w'] = np.array(sim_results['w'])
sim_results['u'] = np.array(sim_results['u'])

# compute euler angles from rotation matrices for plotting
def rotation_matrix_to_euler_angles(R):
    """Convert rotation matrix to Euler angles (roll, pitch, yaw)"""
    sy = np.sqrt(R[0,0] * R[0,0] +  R[1,0] * R[1,0])
    singular = sy < 1e-6

    if not singular:
        x = np.arctan2(R[2,1] , R[2,2])
        y = np.arctan2(-R[2,0], sy)
        z = np.arctan2(R[1,0], R[0,0])
    else:
        x = np.arctan2(-R[1,2], R[1,1])
        y = np.arctan2(-R[2,0], sy)
        z = 0

    return np.array([x, y, z])  # roll, pitch, yaw 

euler_angles = []
for R_flat in sim_results['R_flat']:
    R_mat = R_flat.reshape((3,3))
    euler = rotation_matrix_to_euler_angles(R_mat)
    euler_angles.append(euler)

euler_angles = np.array(euler_angles)

plot_3d_trajectory(sim_results, target_pos)

plot_drone_stats(sim_results, target_pos, target_vel, target_acc, target_yaw)

#anim = animate_drone_flight(sim_results, target_pos, dt, skip_frames=10)
#print("Saving animation to 'drone_flight.mp4'...")
#anim.save('drone_flight.gif', writer='pillow', fps=30)
#print("Done!")