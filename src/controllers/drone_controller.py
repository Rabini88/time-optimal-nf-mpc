import numpy as np
from src.dynamics import drone_params as params
from src.dynamics import drone_dynamics as dynamics
from src.navigation import navigations_functions_utils as nfu

def vectorize_wedge(V):
    """Convert a skew-symmetric matrix to a 3D vector."""
    return np.array([V[2,1], V[0,2], V[1,0]])

class DroneController:
    """Geometric controller for a quadrotor drone.
    based on Lee 2010 paper.
    """
    def __init__(self, k_x = 16.0*np.array([1,1,1]),
                 k_v= 5.6*np.array([1,1,1]),
                 k_R= 8.81*np.array([1,1,1]),
                 k_w= 2.54*np.array([1,1,1])):
        
        # Outer Loop (Position Control) Eq (12) & (15)
        # These correspond to k_x and k_v in the paper
        self.k_x = k_x # position gain
        self.k_v = k_v # velocity gain

        # Inner Loop (Attitude Control) Eq (16)
        # These correspond to k_R and k_Omega in the paper
        self.k_R = k_R # attitude gain
        self.k_w = k_w # angular velocity gain

    def compute_control(self,state,target_acc,target_yaw = 0.0,
                        target_vel = np.zeros(3),
                        target_pos = np.zeros(3)):
        """
        Compute control u = [T,tau_x,tau_y,tau_z]
        Based on Lee, Leok, McClamroch (2010).
        
        Args:
            state:      Current state [p(3), v(3), R(9), w(3)]
            target_pos: Desired position x_d [x, y, z]
            target_vel: Desired velocity v_d [vx, vy, vz]
            target_acc: Desired acceleration a_d [ax, ay, az]
            target_yaw: Desired heading direction b1_d (radians)
        """

        # unpack state
        p = state[0:3]  # position
        v = state[3:6]  # velocity
        R = state[6:15].reshape((3,3))  # rotation matrix
        w = state[15:18]  # angular velocity

        # outer loop - position control
        e_x = p - target_pos
        e_v = v - target_vel

        m = params.m
        g = params.g
        e3 = np.array([0,0,1])

        # compute desired force vector - eq (12)
        # g direction is negative in z
        F_des = -self.k_x*e_x - self.k_v*e_v + m*g*e3 + m*target_acc
        
        # Thrust
        b3_c = R @ e3  # current b3 axis
        T = F_des @ b3_c  # total thrust

        # inner loop - attitude control
        F_des_norm = np.linalg.norm(F_des)
        if F_des_norm < 1e-6:
            b3_d = b3_c  # avoid division by zero
        else:
            b3_d = F_des / F_des_norm  # desired b3 axis
        
        b1_c = np.array([np.cos(target_yaw), np.sin(target_yaw), 0])

        b2_d = np.cross(b3_d, b1_c)

        if np.linalg.norm(b2_d) < 1e-6:
            b2_d = R @ np.array([0,1,0])  # avoid division by zero
        else:
            b2_d /= np.linalg.norm(b2_d)

        b1_d = np.cross(b2_d, b3_d)
        R_d = np.column_stack((b1_d, b2_d, b3_d))  # desired rotation matrix
        R_d = dynamics.normalize_rotation_matrix(R_d)

        # attitude error - eq (10)
        e_R_matrix = 0.5 * (R_d.T @ R - R.T @ R_d)
        e_R = vectorize_wedge(e_R_matrix)

        # angular velocity error - eq (11)
        # Assumption: We assume w_d (desired angular velocity) is 0 for now.
        e_w = w
        # compute gyroscopic term
        gyro_comp = np.cross(w, params.J @ w)

        tau = -self.k_R*e_R - self.k_w*e_w + gyro_comp
        u = np.zeros(4)
        u[0] = T
        u[1:4] = tau
        return u


class DroneAccelerationController:
    """Geometric controller for a quadrotor drone with a point acceleration refrence."""
    def __init__(self, k_R=1.0 * np.array([1, 1, 1]),
                 k_w=0.1 * np.array([1, 1, 1])):
        self.k_R = k_R
        self.k_w = k_w

    
    def compute_control(self,state,target_acc,target_yaw = 0.0):
        """
        Compute control u = [T,tau_x,tau_y,tau_z]
        Based on Lee, Leok, McClamroch (2010).
        
        Args:
            state:      Current state [p(3), v(3), R(9), w(3)]
            target_acc: Desired acceleration a_d [ax, ay, az]
            target_yaw: Desired heading direction b1_d (radians)
        """

        # unpack state
        p = state[0:3]  # position
        v = state[3:6]  # velocity
        R = state[6:15].reshape((3,3))  # rotation matrix
        w = state[15:18]  # angular velocity

        m = params.m
        g = params.g
        e3 = np.array([0,0,1])

        # compute desired force vector - eq (12)
        # g direction is negative in z
        F_des = m*g*e3 + m*target_acc
        
        # Thrust
        b3_c = R @ e3  # current b3 axis
        T = F_des @ b3_c  # total thrust

        # inner loop - attitude control
        F_des_norm = np.linalg.norm(F_des)
        if F_des_norm < 1e-6:
            b3_d = b3_c  # avoid division by zero
        else:
            b3_d = F_des / F_des_norm  # desired b3 axis
        
        b1_c = np.array([np.cos(target_yaw), np.sin(target_yaw), 0])

        b2_d = np.cross(b3_d, b1_c)

        if np.linalg.norm(b2_d) < 1e-6:
            b2_d = R @ np.array([0,1,0])  # avoid division by zero
        else:
            b2_d /= np.linalg.norm(b2_d)

        b1_d = np.cross(b2_d, b3_d)
        R_d = np.column_stack((b1_d, b2_d, b3_d))  # desired rotation matrix
        R_d = dynamics.normalize_rotation_matrix(R_d)

        # attitude error - eq (10)
        e_R_matrix = 0.5 * (R_d.T @ R - R.T @ R_d)
        e_R = vectorize_wedge(e_R_matrix)

        # angular velocity error - eq (11)
        # Assumption: We assume w_d (desired angular velocity) is 0 for now.
        e_w = w
        # compute gyroscopic term
        gyro_comp = np.cross(w, params.J @ w)

        tau = -self.k_R*e_R - self.k_w*e_w + gyro_comp
        u = np.zeros(4)
        u[0] = T
        u[1:4] = tau
        return u

class DroneController_NF:
    """NF Geometric controller for a quadrotor drone."""
    def __init__(self,Obst, k_nf=3.0, c_nf=0.1,
                 k_z = 1.0,k_v = 1.0,
                 k_R = 1.0*np.array([1,1,1]),
                 k_w = 0.1*np.array([1,1,1])):
        self.Obst = Obst
        self.k_nf = k_nf
        self.c_nf = c_nf
        self.k_z = k_z
        self.k_v = k_v
        self.k_R = k_R
        self.k_w = k_w

    def compute_control(self,state,target):
        """
        Compute control u = [T,tau_x,tau_y,tau_z]
        """
        # unpack state
        p = state[0:3]  # position
        v = state[3:6]  # velocity
        R = state[6:15].reshape((3,3))  # rotation matrix
        w = state[15:18]  # angular velocity

        m = params.m
        g = params.g

        grad,_ = nfu.grad_phi_k(p[0:2],target[0:2],self.Obst,self.k_nf)

        #navigation function law
        acc_cmd_xy = (-grad-self.c_nf*v[0:2])
        acc_cmd_z = -self.k_z*(p[2]-target[2]) - self.k_v*v[2] + g
        acc_cmd = np.array([acc_cmd_xy[0],acc_cmd_xy[1],acc_cmd_z])
        norm_acc = np.linalg.norm(acc_cmd)
        if norm_acc < 1e-6:
            b3_d = R @ np.array([0,0,1])  # avoid division by zero
        else:
            b3_d = acc_cmd / norm_acc  # desired b3 axis

        d = p[0:2] - target[0:2]
        if np.linalg.norm(d) < 1e-4:
            yaw_des = 0.0
        else:
            yaw_des = np.arctan2(d[1], d[0])
        
        b1_c = np.array([np.cos(yaw_des), np.sin(yaw_des), 0])

        b2_d = np.cross(b3_d, b1_c)
        if np.linalg.norm(b2_d) < 1e-6:
            b2_d = R @ np.array([0,1,0])  # avoid division by zero
        else:
            b2_d /= np.linalg.norm(b2_d)
        
        b1_d = np.cross(b2_d, b3_d)
        R_d = np.column_stack((b1_d, b2_d, b3_d))  # desired rotation matrix
        R_d = dynamics.normalize_rotation_matrix(R_d)

        #thrust
        T = m * (acc_cmd @ (R @ np.array([0,0,1])))

        #attitude error 
        e_R_matrix = 0.5 * (R_d.T @ R - R.T @ R_d)
        e_R = vectorize_wedge(e_R_matrix)
        e_w = w  # desired angular velocity is zero
        # compute gyroscopic term
        gyro_comp = np.cross(w, params.J @ w)

        tau = -self.k_R*e_R - self.k_w*e_w + gyro_comp

        u = np.zeros(4)
        u[0] = T
        u[1:4] = tau
        return u

        