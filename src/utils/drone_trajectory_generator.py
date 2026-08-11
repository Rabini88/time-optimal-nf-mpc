import numpy as np
import scipy.io
from scipy.interpolate import interp1d

class DroneTrajectoryGenerator:
    """
    Generates simple trajectories for a quadrotor drone.
    Returns:
        pos_traj: Array of positions over time
        vel_traj: Array of velocities over time
        acc_traj: Array of accelerations over time
        yaw_traj: Array of yaw angles over time
    """

    def __init__(self):
        pass

    def hover_trajectory(self, t, hover_position, yaw_angle=0.0):
        """Generates a hover trajectory at a specified position.

        Args:
            t: Time array
            hover_position: 3D position [x, y, z] to hover at
        """
        n = len(t)
        pos_traj = np.tile(hover_position, (n, 1))
        vel_traj = np.zeros((n, 3))
        acc_traj = np.zeros((n, 3))
        yaw_traj = np.full(n, yaw_angle) # constant yaw
        return pos_traj, vel_traj, acc_traj, yaw_traj
    
    def linear_trajectory(self, t, start_pos, end_pos):
        """Generates a "bang bang" trajectory from start_pos to end_pos.

        Args:
            t: Time array
            start_pos: 3D starting position [x, y, z]
            end_pos: 3D ending position [x, y, z]
        """

        n = len(t)
        total_time = t[-1] - t[0]
        mid_time = total_time / 2.0

        pos_traj = np.zeros((n, 3))
        vel_traj = np.zeros((n, 3))
        acc_traj = np.zeros((n, 3))
        yaw_traj = np.zeros(n)

        for i in range(n):
            if t[i] <= mid_time:
                # Accelerate
                pos_traj[i] = start_pos + 2 * (end_pos - start_pos) * (t[i]**2) / (total_time**2)
                vel_traj[i] = 4 * (end_pos - start_pos) * t[i] / (total_time**2)
                acc_traj[i] = 4 * (end_pos - start_pos) / (total_time**2)
            else:
                # Decelerate
                dt = t[i] - mid_time
                pos_traj[i] = end_pos - 2 * (end_pos - start_pos) * (total_time - t[i])**2 / (total_time**2)
                vel_traj[i] = 4 * (end_pos - start_pos) * (total_time - t[i]) / (total_time**2)
                acc_traj[i] = -4 * (end_pos - start_pos) / (total_time**2)

            yaw_traj[i] = np.arctan2(vel_traj[i,1], vel_traj[i,0]) if np.linalg.norm(vel_traj[i,0:2]) > 1e-3 else 0.0

        return pos_traj, vel_traj, acc_traj, yaw_traj
    
    def circular_trajectory(self, t, center_pos, radius, altitude, angular_velocity):
        """Generates a circular trajectory in the XY plane at a specified altitude.

        Args:
            t: Time array
            center_pos: 3D center position [x, y, z] of the circle
            radius: Radius of the circle
            altitude: Altitude (z-coordinate) of the circle
            angular_velocity: Angular velocity (rad/s)
        """
        n = len(t)
        pos_traj = np.zeros((n, 3))
        vel_traj = np.zeros((n, 3))
        acc_traj = np.zeros((n, 3))
        yaw_traj = np.zeros(n)

        for i in range(n):
            theta = angular_velocity * t[i]
            pos_traj[i, 0] = center_pos[0] + radius * np.cos(theta)
            pos_traj[i, 1] = center_pos[1] + radius * np.sin(theta)
            pos_traj[i, 2] = altitude

            vel_traj[i, 0] = -radius * angular_velocity * np.sin(theta)
            vel_traj[i, 1] = radius * angular_velocity * np.cos(theta)
            vel_traj[i, 2] = 0.0

            acc_traj[i, 0] = -radius * (angular_velocity**2) * np.cos(theta)
            acc_traj[i, 1] = -radius * (angular_velocity**2) * np.sin(theta)
            acc_traj[i, 2] = 0.0

            yaw_traj[i] = theta + np.pi / 2.0  # Facing tangent to the circle

        return pos_traj, vel_traj, acc_traj, yaw_traj
    
    def helix_trajectory(self, t, center_pos, radius, start_altitude, climb_rate, angular_velocity):
        """
        Generates a helical trajectory (spiraling up or down).
        
        Args:
            t: Time array
            center_pos: [x, y] center of the helix
            radius: Radius of the spiral
            start_altitude: Starting z-height
            climb_rate: Vertical velocity (m/s)
            angular_velocity: Rotation speed (rad/s)
        """
        n = len(t)
        pos_traj = np.zeros((n, 3))
        vel_traj = np.zeros((n, 3))
        acc_traj = np.zeros((n, 3))
        yaw_traj = np.zeros(n)

        for i in range(n):
            theta = angular_velocity * t[i]
            
            # --- Position ---
            # x = xc + R cos(theta)
            # y = yc + R sin(theta)
            # z = z0 + vz * t
            pos_traj[i, 0] = center_pos[0] + radius * np.cos(theta)
            pos_traj[i, 1] = center_pos[1] + radius * np.sin(theta)
            pos_traj[i, 2] = start_altitude + climb_rate * t[i]

            # --- Velocity ---
            # vx = -R w sin(theta)
            # vy =  R w cos(theta)
            # vz = climb_rate
            vel_traj[i, 0] = -radius * angular_velocity * np.sin(theta)
            vel_traj[i, 1] = radius * angular_velocity * np.cos(theta)
            vel_traj[i, 2] = climb_rate

            # --- Acceleration ---
            # ax = -R w^2 cos(theta)
            # ay = -R w^2 sin(theta)
            # az = 0
            acc_traj[i, 0] = -radius * (angular_velocity**2) * np.cos(theta)
            acc_traj[i, 1] = -radius * (angular_velocity**2) * np.sin(theta)
            acc_traj[i, 2] = 0.0

            # --- Yaw ---
            # Face forward (tangent to the circle)
            yaw_traj[i] = theta + np.pi / 2.0

        return pos_traj, vel_traj, acc_traj, yaw_traj
    
    def load_2d_trajectory_from_file(self,t, filename = None, altitude = 0.5):
        """Loads a 2D trajectory from a mat file.
        Args:
            filename: Path to the .mat file. Defaults to the repo ground truth
                data/optimal_trajectory_7obst.mat (CasADi/IPOPT NF solver, v=2).
            altitude: The constant z-height to place the trajectory at (default 0.5m).
        """
        if filename is None:
            import os
            filename = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "..", "data", "optimal_trajectory_7obst.mat")
        data = scipy.io.loadmat(filename)
        pos_2d = data['pos_opt']  # shape (N, 2)
        vel_2d = data['vel_opt']  # shape (N, 2)
        acc_2d = data['acc_opt']  # shape (N, 2)
        t_2d = data['t'].flatten()  # shape (N,)
        
        # Use cubic for position, linear for velocity, and previous (zero-order hold) for bang-bang acceleration
        f_pos = interp1d(t_2d, pos_2d, axis=0, kind='cubic', fill_value=(pos_2d[0], pos_2d[-1]),bounds_error=False)
        f_vel = interp1d(t_2d, vel_2d, axis=0, kind='linear', fill_value=(vel_2d[0], vel_2d[-1]),bounds_error=False)
        f_acc = interp1d(t_2d, acc_2d, axis=0, kind='previous', fill_value=(acc_2d[0], acc_2d[-1]),bounds_error=False)

        pos_interp = f_pos(t)
        vel_interp = f_vel(t)
        acc_interp = f_acc(t)

        n_out = len(t)
        pos_traj = np.zeros((n_out, 3))
        vel_traj = np.zeros((n_out, 3))
        acc_traj = np.zeros((n_out, 3))
        yaw_traj = np.zeros(n_out)

        pos_traj[:, 0:2] = pos_interp
        vel_traj[:, 0:2] = vel_interp
        acc_traj[:, 0:2] = acc_interp

        pos_traj[:, 2] = altitude  # use dynamic altitude parameter
        vel_traj[:, 2] = 0.0
        acc_traj[:, 2] = 0.0

        for i in range(n_out):
            speed = np.linalg.norm(vel_traj[i, 0:2])
            if speed > 1e-2:
                yaw_traj[i] = np.arctan2(vel_traj[i, 1], vel_traj[i, 0])
            elif i > 0:
                yaw_traj[i] = yaw_traj[i-1]

        return pos_traj, vel_traj, acc_traj, yaw_traj