import numpy as np
import casadi as ca
from acados_template import AcadosOcp

class DoubleIntegratorMPC(acados_template):
    def __init__(self,Q,R,dt = 0.1, N=10, max_acc = 1.0, max_vel = 1.0):
        self.dt = dt
        self.N = N
        self.max_acc = max_acc
        self.max_vel = max_vel

