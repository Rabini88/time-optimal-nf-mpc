import numpy as np
import pybullet as p
import pybullet_data
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics

class DiscWorldEnv(CtrlAviary):
    """
    A custom environment for the Crazyflie in a 3D space with constant height.
    This environment spawns 7 cylindrical obstacles matching the 2D disc world
    used in the paper's theoretical model.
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
                 user_debug_gui=True,
                 obstacle_array=None,
                 boundary_radius=5.5):

        self.OBSTACLE_HEIGHT = 2.0
        self.Z_HOVER = 0.5  # Constant height for the experiment

        # SINGLE SOURCE OF TRUTH: the physical obstacles are built from the world the
        # planner/GT/collision-check actually use -- never hardcoded here. `obstacle_array`
        # is the INNER obstacles as rows [x, y, r]; the outer boundary (radius
        # `boundary_radius`) is drawn separately. If None, default to the canonical
        # CONFIGS["D"] inner set (imported lazily) so the sim matches the planner by
        # default instead of stale MATLAB values. These MUST be set before super().__init__
        # because the base constructor calls self._addObstacles().
        if obstacle_array is None:
            from experiments.ground_truth.generate_section5_figures import CONFIGS
            full = np.asarray(CONFIGS["D"]["Obst"], dtype=float)
            obstacle_array = full[1:, :]
            boundary_radius = float(full[0, 2])
        self.obstacle_array = np.asarray(obstacle_array, dtype=float).reshape(-1, 3)
        self.boundary_radius = float(boundary_radius)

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
        """Build the inner obstacle cylinders from self.obstacle_array (rows [x, y, r])
        and draw the outer boundary at self.boundary_radius. Obstacles come from the
        scenario/world -- never hardcoded here -- so the physical sim matches exactly
        what the planner / GT / collision-check use."""
        self.obstacle_ids = []
        z = self.OBSTACLE_HEIGHT / 2.0  # base on the ground
        for x, y, r in self.obstacle_array:
            r = float(r)
            cylinder_col_id = p.createCollisionShape(p.GEOM_CYLINDER,
                                                     radius=r,
                                                     height=self.OBSTACLE_HEIGHT)
            cylinder_vis_id = p.createVisualShape(p.GEOM_CYLINDER,
                                                  radius=r,
                                                  length=self.OBSTACLE_HEIGHT,
                                                  rgbaColor=[0.8, 0.1, 0.1, 1])
            obs_id = p.createMultiBody(baseMass=0,  # 0 mass makes it static
                                       baseCollisionShapeIndex=cylinder_col_id,
                                       baseVisualShapeIndex=cylinder_vis_id,
                                       basePosition=[float(x), float(y), z])
            self.obstacle_ids.append(obs_id)

        # Draw outer boundary visually as a ring of overlapping cylinders.
        num_boundary_segs = 180
        for i in range(num_boundary_segs):
            angle = 2.0 * np.pi * i / num_boundary_segs
            bx = self.boundary_radius * np.cos(angle)
            by = self.boundary_radius * np.sin(angle)
            cyl_vis_id = p.createVisualShape(p.GEOM_CYLINDER,
                                             radius=0.1,
                                             length=self.OBSTACLE_HEIGHT,
                                             rgbaColor=[0.6, 0.6, 0.6, 0.7])
            p.createMultiBody(baseMass=0,
                              baseVisualShapeIndex=cyl_vis_id,
                              basePosition=[bx, by, z],
                              physicsClientId=self.CLIENT)
            
    def get_constant_height(self):
        return self.Z_HOVER
