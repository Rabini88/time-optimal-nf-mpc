import numpy as np
from src.dynamics import drone_params as params

def wedgify_v(v):
    """Convert a 3D vector to a skew-symmetric matrix."""
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])

def drone_dynamic_eqs(t,x,u):
    """
    t: time
    state vector x: [px,py,pz,vx,vy,vz
                     R (3x3 rotation matrix, flattened),
                     wx,wy,wz]
    control input u: [T,tau_x,tau_y,tau_z] 
    dx/dt = [v
            -g*e3 + (T/m)*R*e3
            R*wedgify(w)
            J_inv*(tau - wedgify(w)*J*w)]
    """
    # unpack state vector
    p = x[0:3]  # position
    v = x[3:6]  # velocity
    R = x[6:15].reshape((3,3))  # rotation matrix
    w = x[15:18]  # angular velocity

    # unpack control input
    T = u[0]  # total thrust
    tau = u[1:4]  # torques

    # unit vector in z direction
    e3 = np.array([0,0,1])

    #translational dynamics
    dpdt = v
    dvdt = -params.g*e3 + (T/params.m)*R @ e3

    #rotational dynamics
    dRdt = R @ wedgify_v(w)
    dwdt = params.J_inv @ (tau - np.cross(w, params.J @ w))

    dxdt = np.zeros(18)
    dxdt[0:3] = dpdt
    dxdt[3:6] = dvdt
    dxdt[6:15] = dRdt.flatten()
    dxdt[15:18] = dwdt

    return dxdt

def normalize_rotation_matrix(R):
    """Ensure R is a valid rotation matrix using SVD."""
    U, S, Vt = np.linalg.svd(R)
    R_normalized = U @ Vt

    # Ensure determinant is +1 (not -1, which would be a reflection)
    if np.linalg.det(R_normalized) < 0:
        U[:, 2] *= -1
        R_normalized = U @ Vt
        
    return R_normalized


def rk4_step(dynamics_function, t, state, u, dt):
    """Performs a single RK4 integration step.

    Args:
        dynamics_function: Function that computes dx/dt given (t, state, u)
        t: Current time
        state: Current state vector
        u: Control input
        dt: Time step

    Returns:
        state_next: State vector after time step dt
    """
    k1 = dynamics_function(t, state, u)
    k2 = dynamics_function(t + dt/2, state + dt/2 * k1, u)
    k3 = dynamics_function(t + dt/2, state + dt/2 * k2, u)
    k4 = dynamics_function(t + dt, state + dt * k3, u)

    state_next = state + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
    return state_next