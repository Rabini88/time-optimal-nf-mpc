import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D

def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))

def plot_drone_stats(sim_results, target_pos=None,target_vel=None,target_acc=None,target_yaw=None, trajectory_t=None,control_limits=None):
    """
    Generates a 3x2 dashboard of drone flight data.
    
    Args:
        sim_results (dict): Dictionary containing 'time', 'pos', 'vel', 'R_flat', 'w', 'u'
        target_pos (np.array, optional): Reference trajectory for position plotting
    """
    
    # 1. Unpack and Convert Data
    time = np.array(sim_results['time'])
    pos = np.array(sim_results['pos'])
    vel = np.array(sim_results['vel'])
    w = np.array(sim_results['w'])
    u = np.array(sim_results['u'])

    # Convert Rotation Matrices to Euler Angles
    euler_angles = []
    for R_flat in sim_results['R_flat']:
        R = R_flat.reshape(3, 3)
        # Z-Y-X Euler Angles (Yaw-Pitch-Roll)
        phi = np.arctan2(R[2, 1], R[2, 2])   # Roll
        theta = np.arcsin(-R[2, 0])          # Pitch
        psi = np.arctan2(R[1, 0], R[0, 0])   # Yaw
        euler_angles.append([phi, theta, psi])
    euler_angles = np.array(euler_angles)

    # Estimate Acceleration (Gradient of velocity)
    acc = np.gradient(vel, time, axis=0)

    # 2. Plotting
    fig, axes = plt.subplots(3, 2, figsize=(16, 12), sharex=True)
    fig.suptitle("Drone Flight Data Analysis", fontsize=16)

    # Subplot 1: Position
    ax = axes[0, 0]
    ax.plot(time, pos[:, 0], label='x')
    ax.plot(time, pos[:, 1], label='y')
    ax.plot(time, pos[:, 2], label='z')
    if target_pos is not None:
        if trajectory_t is not None:
            ax.plot(trajectory_t, target_pos[:, 0], 'r--', alpha=0.3, label='Ref x')
            ax.plot(trajectory_t, target_pos[:, 1], 'g--', alpha=0.3, label='Ref y')
            ax.plot(trajectory_t, target_pos[:, 2], 'b--', alpha=0.3, label='Ref z')
        else:   
            ax.plot(time, target_pos[:, 0], 'r--', alpha=0.3, label='Ref x')
            ax.plot(time, target_pos[:, 1], 'g--', alpha=0.3, label='Ref y')
            ax.plot(time, target_pos[:, 2], 'b--', alpha=0.3, label='Ref z')
    ax.set_ylabel('Position (m)')
    ax.set_title('Position')
    ax.legend(loc='lower right')
    ax.grid(True)

    # Subplot 2: Euler Angles
    ax = axes[0, 1]
    ax.plot(time, np.degrees(euler_angles[:, 0]), label='Roll')
    ax.plot(time, np.degrees(euler_angles[:, 1]), label='Pitch')
    ax.plot(time, np.degrees(euler_angles[:, 2]), label='Yaw')
    if target_yaw is not None:
        if trajectory_t is not None:
            ax.plot(trajectory_t, np.rad2deg(wrap_angle(target_yaw)), 'b--', alpha=0.3, label='Ref yaw')    
        else:
            ax.plot(time, np.rad2deg(wrap_angle(target_yaw)), 'g--', alpha=0.3, label='Ref yaw')
    ax.set_ylabel('Angle (deg)')
    ax.set_title('Euler Angles')
    ax.legend(loc='lower right')
    ax.grid(True)

    # Subplot 3: Velocity
    ax = axes[1, 0]
    ax.plot(time, vel[:, 0], label='vx')
    ax.plot(time, vel[:, 1], label='vy')
    ax.plot(time, vel[:, 2], label='vz')
    if target_vel is not None:
        if trajectory_t is not None:
            ax.plot(trajectory_t, target_vel[:, 0], 'r--', alpha=0.3, label='Ref v_x')
            ax.plot(trajectory_t, target_vel[:, 1], 'g--', alpha=0.3, label='Ref v_y')
            ax.plot(trajectory_t, target_vel[:, 2], 'b--', alpha=0.3, label='Ref v_z')
        else:
            ax.plot(time, target_vel[:, 0], 'r--', alpha=0.3, label='Ref v_x')
            ax.plot(time, target_vel[:, 1], 'g--', alpha=0.3, label='Ref v_y')
            ax.plot(time, target_vel[:, 2], 'b--', alpha=0.3, label='Ref v_z')
    ax.set_ylabel('Velocity (m/s)')
    ax.set_title('Linear Velocity')
    ax.legend(loc='upper right')
    ax.grid(True)

    # Subplot 4: Angular Velocity
    ax = axes[1, 1]
    ax.plot(time, np.degrees(w[:, 0]), label='wx')
    ax.plot(time, np.degrees(w[:, 1]), label='wy')
    ax.plot(time, np.degrees(w[:, 2]), label='wz')
    ax.set_ylabel('Rate (deg/s)')
    ax.set_title('Angular Velocity')
    ax.legend(loc='upper right')
    ax.grid(True)

    # Subplot 5: Acceleration
    ax = axes[2, 0]
    ax.plot(time, acc[:, 0], label='ax')
    ax.plot(time, acc[:, 1], label='ay')
    ax.plot(time, acc[:, 2], label='az')
    if target_acc is not None:
        if trajectory_t is not None:
            ax.plot(trajectory_t, target_acc[:, 0], 'r--', alpha=0.3, label='Ref a_x')
            ax.plot(trajectory_t, target_acc[:, 1], 'g--', alpha=0.3, label='Ref a_y')
            ax.plot(trajectory_t, target_acc[:, 2], 'b--', alpha=0.3, label='Ref a_z')
        else:
            ax.plot(time, target_acc[:, 0], 'r--', alpha=0.3, label='Ref a_x')
            ax.plot(time, target_acc[:, 1], 'g--', alpha=0.3, label='Ref a_y')
            ax.plot(time, target_acc[:, 2], 'b--', alpha=0.3, label='Ref a_z')
    ax.set_ylabel('Accel (m/s^2)')
    ax.set_xlabel('Time (s)')
    ax.set_title('Estimated Acceleration')
    ax.legend(loc='upper right')
    ax.grid(True)

    # Subplot 6: Controls
    ax = axes[2, 1]
    ax.plot(time, u[:, 0], 'k-', label='Thrust (N)')
    ax.set_ylabel('Thrust (N)')
    ax.set_xlabel('Time (s)')
    ax.grid(True)
    
    # Twin axis for moments
    ax2 = ax.twinx()
    ax2.plot(time, u[:, 1], '-', label='Tau_x')
    ax2.plot(time, u[:, 2], '-', label='Tau_y')
    ax2.plot(time, u[:, 3], '-', label='Tau_z')

    ax2.set_ylabel('Moments (Nm)')
    
    # Unified Legend
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc='center right')
    ax.set_title('Control Inputs')

    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    #plt.show()

    if control_limits is not None and len(control_limits) == 4:
        # Create a second figure for the control limits plots
        fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
        fig2.suptitle("Control Input vs. Limits", fontsize=16)
        
        control_labels = ['Thrust ($u_0$ / N)', 'Roll Moment ($u_1$ / Nm)', 
                          'Pitch Moment ($u_2$ / Nm)', 'Yaw Moment ($u_3$ / Nm)']
        
        for i in range(4):
            ax = axes2.flatten()[i]
            
            # Plot the actual control signal
            ax.plot(time, u[:, i], label=control_labels[i].split(' ')[0], linewidth=2)
            
            # Plot the limits
            min_val, max_val = control_limits[i]
            
            # Plot Max Limit
            ax.hlines(max_val, time[0], time[-1], color='r', linestyle='--', 
                      label='Max Limit: {:.4f}'.format(max_val))
            
            # Plot Min Limit
            ax.hlines(min_val, time[0], time[-1], color='r', linestyle='--', 
                      label='Min Limit: {:.4f}'.format(min_val))
            
            ax.set_ylabel(control_labels[i])
            ax.set_title(control_labels[i])
            ax.legend(loc='best')
            ax.grid(True)
        
        # Set x-label for bottom row
        axes2[1, 0].set_xlabel('Time (s)')
        axes2[1, 1].set_xlabel('Time (s)')
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.92)
    
    plt.show() # Show the figure(s)


def plot_3d_trajectory(sim_results, target_pos, obstacles=None):
    """Separate 3D plot function"""
    pos = np.array(sim_results['pos'])
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(target_pos[:, 0], target_pos[:, 1], target_pos[:, 2], 'r--', label='Reference')
    ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], 'b-', linewidth=2, label='Drone Path')
    
    if obstacles is not None:
        # Determine Z range for cylinders
        z_min = min(np.min(pos[:, 2]), np.min(target_pos[:, 2]))
        z_max = max(np.max(pos[:, 2]), np.max(target_pos[:, 2]))
        z_bottom = min(0, z_min)
        z_top = z_max + 1.0
        
        z_mesh = np.linspace(z_bottom, z_top, 50)
        theta_mesh = np.linspace(0, 2*np.pi, 50)
        theta_grid, z_grid = np.meshgrid(theta_mesh, z_mesh)
        
        # Plot inner obstacles (index 1 onwards, index 0 is outer boundary)
        for i in range(1, len(obstacles)):
            ox, oy, r = obstacles[i]
            x_cyl = ox + r * np.cos(theta_grid)
            y_cyl = oy + r * np.sin(theta_grid)
            ax.plot_surface(x_cyl, y_cyl, z_grid, color='red', alpha=0.3)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('3D Flight Trajectory')
    ax.legend()
    #plt.show()


def animate_drone_flight(sim_results, target_pos, dt, skip_frames=10):
    """
    Animates the drone flight in 3D.
    
    Args:
        sim_results: Dictionary containing 'pos' and 'R_flat'
        target_pos: Reference trajectory (N x 3)
        dt: Simulation time step
        skip_frames: Number of simulation steps to skip per video frame 
                     (increases animation speed)
    """
    
    # 1. Unpack Data
    pos = np.array(sim_results['pos'])
    R_flat = np.array(sim_results['R_flat'])
    time_steps = len(pos)
    
    # Subsample data to make animation smoother/faster
    indices = range(0, time_steps, skip_frames)
    pos_anim = pos[indices]
    R_anim = R_flat[indices]
    target_anim = target_pos[indices]
    
    # 2. Setup Plot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Set axis limits
    margin = 1.0
    x_min, x_max = np.min(target_pos[:,0]), np.max(target_pos[:,0])
    y_min, y_max = np.min(target_pos[:,1]), np.max(target_pos[:,1])
    z_min, z_max = np.min(target_pos[:,2]), np.max(target_pos[:,2])
    
    ax.set_xlim(x_min - margin, x_max + margin)
    ax.set_ylim(y_min - margin, y_max + margin)
    ax.set_zlim(z_min - margin, z_max + margin)
    
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("Drone Flight Animation")
    
    # 3. Static Elements
    # Reference Trajectory (Dashed Red)
    ax.plot(target_pos[:, 0], target_pos[:, 1], target_pos[:, 2], 'r--', alpha=0.3, label='Reference')
    
    # Drone Path History (Solid Blue)
    trail, = ax.plot([], [], [], 'b-', alpha=0.5, label='Flight Path')
    
    # Drone Body Axes (The "Quadcopter")
    # We draw 3 lines representing the Body X, Y, Z axes
    # Red = Body X (Front), Green = Body Y (Left), Blue = Body Z (Up)
    axis_length = 0.3
    body_x, = ax.plot([], [], [], 'r-', linewidth=2)
    body_y, = ax.plot([], [], [], 'g-', linewidth=2)
    body_z, = ax.plot([], [], [], 'b-', linewidth=2)

    def update(frame_idx):
        # Current Position
        p = pos_anim[frame_idx]
        
        # Current Rotation Matrix
        R = R_anim[frame_idx].reshape(3, 3)
        
        # Update Trail (History up to this frame)
        # Note: Plotting long trails in 3D can be slow, so we plot last 100 points
        history_len = 100
        start_idx = max(0, frame_idx - history_len)
        trail.set_data(pos_anim[start_idx:frame_idx, 0], pos_anim[start_idx:frame_idx, 1])
        trail.set_3d_properties(pos_anim[start_idx:frame_idx, 2])
        
        # Update Body Axes
        # Calculate endpoints of the body axes vectors
        # v_end = position + R * (unit_vector * length)
        
        b1 = p + R @ np.array([axis_length, 0, 0]) # Body X
        b2 = p + R @ np.array([0, axis_length, 0]) # Body Y
        b3 = p + R @ np.array([0, 0, axis_length]) # Body Z
        
        # Draw X-axis (Red)
        body_x.set_data([p[0], b1[0]], [p[1], b1[1]])
        body_x.set_3d_properties([p[2], b1[2]])
        
        # Draw Y-axis (Green)
        body_y.set_data([p[0], b2[0]], [p[1], b2[1]])
        body_y.set_3d_properties([p[2], b2[2]])
        
        # Draw Z-axis (Blue)
        body_z.set_data([p[0], b3[0]], [p[1], b3[1]])
        body_z.set_3d_properties([p[2], b3[2]])
        
        return trail, body_x, body_y, body_z

    # 4. Create Animation
    # Interval is in milliseconds. Adjust based on skip_frames and dt to match real-time roughly.
    # e.g., if dt=0.01 and skip=5, that's 0.05s of sim time per frame. 
    # interval=50ms would be 1x speed.
    anim = animation.FuncAnimation(fig, update, frames=len(pos_anim), interval=30, blit=False)
    
    plt.legend()
    #plt.show()
    return anim

def plot_mpc_stats(sim_results, max_acc=None, max_vel=None, mpc_dt = None):
    """
    Plots MPC specific statistics: solve time, acceleration command constraints, and velocity constraints.
    
    Args:
        sim_results (dict): Dictionary containing 'time', 'solve_time', 'acc_cmd', 'vel'
        max_acc (float, optional): Maximum acceleration constraint used in MPC
        max_vel (float, optional): Maximum velocity constraint used in MPC
    """
    time_data = np.array(sim_results['time'])
    
    # Handle solve_time
    solve_time = np.array(sim_results.get('solve_time', []), dtype=float)
    solve_time[solve_time < 0] = np.nan
    
    # Handle acc_cmd
    if 'acc_cmd' in sim_results and len(sim_results['acc_cmd']) > 0:
        acc_cmd = np.array(sim_results['acc_cmd'])
        if acc_cmd.ndim > 1:
            acc_norm = np.linalg.norm(acc_cmd, axis=1)
        else:
            acc_norm = np.abs(acc_cmd)
    else:
        acc_norm = None

    # Handle vel
    acc_est_norm = None
    if 'vel' in sim_results and len(sim_results['vel']) > 0:
        vel = np.array(sim_results['vel'])
        if vel.ndim > 1:
            vel_norm = np.linalg.norm(vel, axis=1)
            if len(vel) == len(time_data) and len(time_data) > 1:
                acc_est = np.gradient(vel, time_data, axis=0)
                acc_est_norm = np.linalg.norm(acc_est, axis=1)
        else:
            vel_norm = np.abs(vel)
    else:
        vel_norm = None

    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=False)
    fig.suptitle("MPC Performance and Constraints", fontsize=16)

    # 1. Solve Time
    ax = axes[0]
    if len(solve_time) > 0:
        if len(solve_time) == len(time_data):
            ax.plot(time_data, solve_time, label='Solve Time')
            ax.set_xlabel('Time (s)')
        elif len(solve_time) == len(time_data) - 1:
             ax.plot(time_data[1:], solve_time, label='Solve Time')
             ax.set_xlabel('Time (s)')
        else:
            ax.plot(solve_time, 'o-', label='Solve Time')
            ax.set_xlabel('MPC Step Index')
        if mpc_dt is not None:
            ax.axhline(mpc_dt, color='r', linestyle='--', label=f'MPC dt ({mpc_dt})')
        ax.set_ylabel('Time (s)')
        ax.set_title('MPC Solve Time')
        ax.legend()
        ax.grid(True)
    else:
        ax.text(0.5, 0.5, 'No solve_time data', ha='center', transform=ax.transAxes)

    # 2. Acceleration Constraint
    ax = axes[1]
    if acc_norm is not None:
        t_acc = time_data
        if len(acc_norm) == len(time_data) - 1:
            t_acc = time_data[1:]
        elif len(acc_norm) != len(time_data):
             t_acc = np.arange(len(acc_norm))
             ax.set_xlabel('Step Index')
        else:
             ax.set_xlabel('Time (s)')

        ax.plot(t_acc, acc_norm, label='||acc_cmd||')

        if acc_est_norm is not None:
            if len(acc_norm) == len(time_data):
                ax.plot(time_data, acc_est_norm, 'g--', alpha=0.5, label='||acc_est||')
            elif len(acc_norm) == len(time_data) - 1:
                ax.plot(time_data[1:], acc_est_norm[1:], 'g--', alpha=0.5, label='||acc_est||')

        if max_acc is not None:
            ax.axhline(max_acc, color='r', linestyle='--', label=f'Max Acc ({max_acc})')
        ax.set_ylabel('Acceleration (m/s^2)')
        ax.set_title('Acceleration Command Norm')
        ax.legend()
        ax.grid(True)
    else:
        ax.text(0.5, 0.5, 'No acc_cmd data', ha='center', transform=ax.transAxes)

    # 3. Velocity Constraint
    ax = axes[2]
    if vel_norm is not None:
        t_vel = time_data
        if len(vel_norm) == len(time_data) - 1:
            t_vel = time_data[1:]
        elif len(vel_norm) != len(time_data):
             t_vel = np.arange(len(vel_norm))
             ax.set_xlabel('Step Index')
        else:
             ax.set_xlabel('Time (s)')

        ax.plot(t_vel, vel_norm, label='||vel||')
        if max_vel is not None:
            ax.axhline(max_vel, color='r', linestyle='--', label=f'Max Vel ({max_vel})')
        ax.set_ylabel('Velocity (m/s)')
        ax.set_title('Velocity Norm')
        ax.legend()
        ax.grid(True)
    else:
        ax.text(0.5, 0.5, 'No vel data', ha='center', transform=ax.transAxes)

    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    #plt.show()

    #5. histogram of solve time with mean and std

    if len(solve_time) > 0:
        fig_hist, ax_hist = plt.subplots(1, 1, figsize=(8, 6))
        ax_hist.hist(solve_time[~np.isnan(solve_time)], bins=50, edgecolor='black')
        
        mean_solve_time = np.nanmean(solve_time)
        std_solve_time = np.nanstd(solve_time)
        
        ax_hist.axvline(mean_solve_time, color='r', linestyle='dashed', linewidth=1, 
                        label=f'Mean: {mean_solve_time:.4f} s')
        ax_hist.axvline(mean_solve_time + std_solve_time, color='g', linestyle='dashed', linewidth=1, 
                        label=f'Std: {std_solve_time:.4f} s')
        ax_hist.axvline(mean_solve_time - std_solve_time, color='g', linestyle='dashed', linewidth=1)
        
        ax_hist.set_title('Histogram of MPC Solve Times')
        ax_hist.set_xlabel('Solve Time (s)')
        ax_hist.set_ylabel('Frequency')
        ax_hist.legend()
        plt.tight_layout()



def plot_xy_trajectory(sim_results, target_pos, obstacles=None):
    """Plots the 2D trajectory on the XY plane with obstacles."""
    pos = np.array(sim_results['pos'])
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Plot paths
    
    ax.plot(pos[:, 0], pos[:, 1], 'b-', linewidth=2, label='Drone Path')
    ax.plot(target_pos[:, 0], target_pos[:, 1], 'r--', label='Reference')
    # Plot Start and Target markers
    ax.plot(pos[0, 0], pos[0, 1], 'go', markersize=10, label='Start')
    ax.plot(target_pos[-1, 0], target_pos[-1, 1], 'rx', markersize=10, label='Target')

    if obstacles is not None and len(obstacles) > 0:
        # Plot outer boundary (index 0)
        ox, oy, r = obstacles[0]
        boundary = plt.Circle((ox, oy), r, color='k', fill=False, linestyle='--', label='Boundary')
        ax.add_patch(boundary)
        
        # Plot inner obstacles (index 1 onwards)
        has_plotted_obs_label = False
        for i in range(1, len(obstacles)):
            ox, oy, r = obstacles[i]
            label = 'Obstacles' if not has_plotted_obs_label else ""
            obstacle = plt.Circle((ox, oy), r, color='red', alpha=0.5, label=label)
            ax.add_patch(obstacle)
            has_plotted_obs_label = True

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title('2D Flight Trajectory (XY Plane)')
    ax.legend()
    ax.grid(True)
    ax.set_aspect('equal', adjustable='box')