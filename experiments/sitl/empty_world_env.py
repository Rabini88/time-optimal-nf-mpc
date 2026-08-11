import numpy as np
import pybullet as p
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics

class EmptyWorldEnv(CtrlAviary):
    """
    An empty custom environment for the Crazyflie in a 3D space with constant height.
    This environment spawns no obstacles, allowing for baseline testing of the MPC.
    """
    
    def __init__(self,
                 drone_model=DroneModel.CF2X,
                 num_drones=1,
                 neighbourhood_radius=np.inf,
                 initial_xyzs=None,
                 initial_rpys=None,
                 physics=Physics.PYB,
                 pyb_freq=240,
                 ctrl_freq=240,
                 gui=True,
                 record=False,
                 obstacles=False,
                 user_debug_gui=True):
        
        self.Z_HOVER = 0.5  # Constant height for the experiment

        super().__init__(drone_model=drone_model,
                         num_drones=num_drones,
                         neighbourhood_radius=neighbourhood_radius,
                         initial_xyzs=initial_xyzs,
                         initial_rpys=initial_rpys,
                         physics=physics,
                         pyb_freq=pyb_freq,
                         ctrl_freq=ctrl_freq,
                         gui=gui,
                         record=record,
                         obstacles=obstacles,
                         user_debug_gui=user_debug_gui)

    def _addObstacles(self):
        """
        Empty environment, no obstacles added.
        """
        pass
            
    def get_constant_height(self):
        return self.Z_HOVER
