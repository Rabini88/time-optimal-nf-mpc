"""
SST*+MPC baseline as an S2-harness ``Method`` (M5.6 / S5).

Decoupled, exactly like A*+MPC (S4): a kinodynamic SST* plan supplies the
reference x_ref(t) AND the control feedforward u_ff(t) (planned offline by
`plan_sst_ompl.py`, loaded as a fixed .npz). The plan is regulated by the SAME
obstacle-blind D4 tracker as S4 (`ObstacleBlindLQRTracker`) — reused, not
re-invented — with u_ff wired into its feedforward term. All obstacle information
lives in the (offline) planner; the controller stays obstacle-blind.
"""
import time

import numpy as np

from src.controllers.AStarMPCBaseline import ObstacleBlindLQRTracker
from src.controllers.sst_planner import SSTPlan

Z = 0.5
DT_MPC = 0.2


class SSTMPCMethod:
    """SST*+MPC: fixed SST* plan (x_ref, u_ff) + the shared obstacle-blind D4 tracker."""

    def __init__(self, N: int, world: dict, plan_path: str, label: str = "best"):
        self.N = int(N)
        self.world = world
        self.label = label
        self.name = f"SSTMPC-{label}"
        self.u_max = float(world["u_max"])
        self.nu_max = float(world["v_max"])

        self.plan = SSTPlan.load(plan_path)
        self.t_path = self.plan.T
        self.plan_cost = self.plan.cost

        # SAME obstacle-blind tracker class as S4 (reuse, do not re-invent).
        self.tracker = ObstacleBlindLQRTracker(N=self.N, dt=DT_MPC,
                                               u_max=self.u_max, nu_max=self.nu_max)
        assert isinstance(self.tracker, ObstacleBlindLQRTracker)

        self.last_u = np.zeros(3)
        self.n_solve_fail = 0
        self.t_solve_last = np.nan

    def warmup(self) -> None:
        try:
            ref0, uff0 = self.plan.horizon(0.0, self.N, DT_MPC)
            self.tracker.solve(self.plan.state(0.0), ref0, u_ff=uff0)
        except Exception:
            pass

    def command(self, mpc_state: np.ndarray, t: float, step: int) -> np.ndarray:
        ref_traj, u_ff = self.plan.horizon(t, self.N, DT_MPC)
        t0 = time.perf_counter()
        u0, _x, _ts, ok = self.tracker.solve(mpc_state, ref_traj, u_ff=u_ff)
        self.t_solve_last = time.perf_counter() - t0
        if ok and np.all(np.isfinite(u0)):
            self.last_u = np.asarray(u0, float)
            return self.last_u
        self.n_solve_fail += 1
        return self.last_u


def make_sst_method(plan_path: str, label: str = "best"):
    """Return a harness method_factory(N, world) bound to a fixed SST* plan."""
    def factory(N, world):
        return SSTMPCMethod(N, world, plan_path=plan_path, label=label)
    return factory
