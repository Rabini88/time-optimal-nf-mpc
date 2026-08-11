"""
SST*-plan container for the SST*+MPC baseline (M5.6 / S5).

Planning itself is done OFFLINE by `experiments/sitl/plan_sst_ompl.py` using the
real OMPL SST* (the user's source build, OMPL 1.7.0, on system Python — the venv's
pip `ompl` wheel ships a broken SST constructor). The plans are saved as fixed
`.npz` artifacts (best + median by traversal time, D6) and loaded here by the
harness, which runs in the venv. This split keeps the venv free of the OMPL ABI
and matches the D6 requirement that the plan set be fixed, not re-sampled per run.

A plan is a dynamically feasible (x_ref(t), u_ff(t)) for the SAME ZOH double
integrator the D4 tracker assumes (||u||<=u_max, ||nu||<=nu_max), so u_ff (ZOH,
piecewise constant) maps onto the tracker's control model without resampling.
"""
import numpy as np


class SSTPlan:
    """A fixed SST* plan as a time-parameterized reference + control feedforward.

    Holds the target at rest (u_ff = 0) for t >= T so the tracker converges.
    """

    def __init__(self, t, pos, vel, uff, z=0.5, target_xy=None, cost=None):
        self.t = np.asarray(t, float)
        self.pos = np.asarray(pos, float)      # (n,2)
        self.vel = np.asarray(vel, float)      # (n,2)
        self.uff = np.asarray(uff, float)      # (n,2) piecewise-constant ZOH
        self.z = float(z)
        self.T = float(self.t[-1])
        self.cost = float(cost) if cost is not None else self.T
        self.target_xy = np.asarray(self.pos[-1] if target_xy is None else target_xy, float)

    # ---- io -----------------------------------------------------------------
    def save(self, path):
        np.savez(path, t=self.t, pos=self.pos, vel=self.vel, uff=self.uff,
                 z=self.z, cost=self.cost, target_xy=self.target_xy)

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        return cls(d["t"], d["pos"], d["vel"], d["uff"], z=float(d["z"]),
                   target_xy=d["target_xy"], cost=float(d["cost"]))

    # ---- queries ------------------------------------------------------------
    def state(self, tq):
        """6-vector [x,y,z,vx,vy,vz] at plan time tq (target at rest after T)."""
        if tq >= self.T:
            return np.array([self.target_xy[0], self.target_xy[1], self.z, 0.0, 0.0, 0.0])
        px = np.interp(tq, self.t, self.pos[:, 0])
        py = np.interp(tq, self.t, self.pos[:, 1])
        vx = np.interp(tq, self.t, self.vel[:, 0])
        vy = np.interp(tq, self.t, self.vel[:, 1])
        return np.array([px, py, self.z, vx, vy, 0.0])

    def control(self, tq):
        """3-vector control feedforward u_ff at plan time tq (ZOH; 0 after T)."""
        if tq >= self.T:
            return np.zeros(3)
        idx = int(np.searchsorted(self.t, tq, side="right") - 1)
        idx = max(0, min(idx, len(self.uff) - 1))
        return np.array([self.uff[idx, 0], self.uff[idx, 1], 0.0])

    def horizon(self, t0, N, dt):
        """(ref (6,N+1), u_ff (3,N)) over the MPC horizon from plan time t0."""
        ref = np.stack([self.state(t0 + k * dt) for k in range(N + 1)], axis=1)
        uff = np.stack([self.control(t0 + k * dt)[:3] for k in range(N)], axis=1)
        return ref, uff
