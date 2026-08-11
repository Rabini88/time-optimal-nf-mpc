"""
A*+MPC baseline as an S2-harness ``Method`` (M5.6 / S4).

Wraps the decoupled baseline so it drops straight into ``run_closed_loop``:
  - pre-flight: A* path on the inflated canonical field -> D9 time-optimal speed
    profile -> x_ref(t)  (all obstacle information lives here, in the planner);
  - per tick: sample the reference over the horizon and track it with the
    obstacle-BLIND LQR MPC (D4). No obstacle/NF terms in the controller.

A* planning is pre-flight and untimed; ``t_solve_last`` reports the tracker solve
only (consistent with the NF-MPC method, which excludes its A* warm-start re-plan).
"""
import time

import numpy as np

from src.navigation.astar_planner import astar_path
from src.controllers.AStarMPCBaseline import (
    smooth_path, time_optimal_speed_profile, ReferenceTrajectory,
    ObstacleBlindLQRTracker,
)

Z = 0.5
DT_MPC = 0.2


class AStarMPCMethod:
    """Decoupled A*+MPC baseline. Obstacle avoidance is the planner's job only."""

    name = "AStarMPC"

    def __init__(self, N: int, world: dict):
        self.N = int(N)
        self.world = world
        self.Obst = world["Obst"]
        self.u_max = float(world["u_max"])
        self.nu_max = float(world["v_max"])
        start_xy = np.array([world["start"][0], world["start"][1]], float)
        target_xy = np.array([world["target"][0], world["target"][1]], float)

        # --- planner (obstacle-aware) : A* path -> collision-safe smooth path ---
        path = astar_path(start_xy, target_xy, self.Obst, drone_radius=0.1, res=0.1)
        if path is None or len(path) < 2:
            raise RuntimeError("A* found no path on the canonical inflated field")
        self.astar_path = path
        self.smooth_xy = smooth_path(path, self.Obst, drone_radius=0.1)

        # --- D9 : time-optimal speed profile along the FIXED path -> x_ref(t) ---
        self.profile = time_optimal_speed_profile(self.smooth_xy, self.u_max, self.nu_max)
        self.ref = ReferenceTrajectory(self.profile, z=Z, target_xy=target_xy)
        self.t_path = self.profile["total_time"]

        # --- D4 : obstacle-blind tracking MPC ---
        self.tracker = ObstacleBlindLQRTracker(N=self.N, dt=DT_MPC,
                                               u_max=self.u_max, nu_max=self.nu_max)

        self.last_u = np.zeros(3)
        self.n_solve_fail = 0
        self.t_solve_last = np.nan

    # ---- diagnostics for the G5a deliverable -----------------------------
    def profile_bounds(self):
        """Realized (max ||u||, max ||v||) of the D9 reference for bound checks."""
        return self.profile["max_u"], self.profile["max_v"]

    def warmup(self) -> None:
        try:
            ref0 = self.ref.horizon(0.0, self.N, DT_MPC)
            self.tracker.solve(self.ref.state(0.0), ref0)
        except Exception:
            pass

    def command(self, mpc_state: np.ndarray, t: float, step: int) -> np.ndarray:
        ref_traj = self.ref.horizon(t, self.N, DT_MPC)
        t0 = time.perf_counter()
        u0, _x, _ts, ok = self.tracker.solve(mpc_state, ref_traj)
        self.t_solve_last = time.perf_counter() - t0
        if ok and np.all(np.isfinite(u0)):
            self.last_u = np.asarray(u0, float)
            return self.last_u
        self.n_solve_fail += 1
        return self.last_u
