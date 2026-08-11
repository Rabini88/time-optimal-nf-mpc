import numpy as np
import pybullet as p
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics

class ThreeObstacleWorldEnv(CtrlAviary):
    """
    A custom environment for the Crazyflie in a 3D space with constant height.
    This environment spawns 3 cylindrical obstacles.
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
                 obstacles=True,
                 user_debug_gui=True):
        
        self.OBSTACLE_HEIGHT = 2.0
        self.Z_HOVER = 0.5  # Constant height for the experiment

        # Call the base class constructor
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
        Adds 3 cylindrical obstacles to the PyBullet environment.
        """
        obstacles = [
            (-1.5, 2.0, 0.8),
            (1.5, 2.0, 0.8),
            (0.0, -2.0, 0.8)
        ]
        
        self.obstacle_ids = []
        for x, y, r in obstacles:
            cylinder_col_id = p.createCollisionShape(p.GEOM_CYLINDER, 
                                                     radius=r, 
                                                     height=self.OBSTACLE_HEIGHT)
            cylinder_vis_id = p.createVisualShape(p.GEOM_CYLINDER, 
                                                  radius=r, 
                                                  length=self.OBSTACLE_HEIGHT, 
                                                  rgbaColor=[0.8, 0.1, 0.1, 1])
            
            # Place the cylinder so its base is on the ground
            z = self.OBSTACLE_HEIGHT / 2.0 
            obs_id = p.createMultiBody(baseMass=0, # 0 mass makes it static
                                       baseCollisionShapeIndex=cylinder_col_id,
                                       baseVisualShapeIndex=cylinder_vis_id,
                                       basePosition=[x, y, z])
            self.obstacle_ids.append(obs_id)
            
    def get_constant_height(self):
        return self.Z_HOVER
