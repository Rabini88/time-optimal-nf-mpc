import numpy as np

#dt = 0.001  # time step for simulation

# crazieflie parameters (update later for brusghless version)
m = 0.027  # kg
arm_length = 0.046  # m
g = 9.81  # m/s^2

# inertia matrix # from Landry 2015 Thesis
I_xx = 2.3951e-5  # kg*m^2
I_yy = 2.3951e-5  # kg*m^2
I_zz = 3.2347e-5  # kg*m^2 

J = np.diag([I_xx, I_yy, I_zz])  # inertia matrix
J_inv = np.linalg.inv(J)  # inverse of inertia matrix

# motor constants
k_m = 1.8580e-5 # motor moment constant N*m/(rad/s)^2
k_f = 0.005022 # motor force constant N/(rad/s)^2

