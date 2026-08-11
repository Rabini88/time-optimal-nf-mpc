"""
M4.6 realistic state-feedback: simulated motion-capture sensor + onboard estimator.

Two components route PyBullet ground truth into the MPC the way a real
Crazyflie + external-positioning (Vicon/OptiTrack) rig works:

  MocapSensor      -- noisy POSITION ONLY, at the mocap frame rate, with a few
                      control-cycles of latency and configurable dropout/occlusion
                      windows. No orientation or velocity is ever exported.

  ConstantAccelKF  -- the onboard state estimator. The firmware EKF
                      (estimator_kalman) is NOT compiled into this repo's
                      pycffirmware build (commented out in pycffirmware.i /
                      setup.py; only the `estimate_t` struct is exposed, no
                      runnable kalmanCore). Per the M4.6 spec's documented
                      fallback, we use a lightweight constant-acceleration
                      Kalman filter on the noisy mocap position. It fuses the
                      delayed mocap measurements and supplies VELOCITY (and a
                      smoothed position) to the MPC. During a mocap dropout it
                      receives no measurement and COASTS on its prediction.

The MPC consumes ONLY the estimator output -- never PyBullet ground truth.
"""

import numpy as np


class MocapSensor:
    """Noisy-position-only motion-capture model with rate, latency, dropout."""

    def __init__(self, sigma=0.001, rate_hz=120.0, latency_steps=2,
                 sim_freq=240.0, dropout_windows=None, seed=0):
        """
        sigma           : 1-sigma Gaussian position noise per axis [m] (Vicon/OptiTrack-class ~1 mm).
        rate_hz         : mocap frame rate [Hz] (e.g. 100-240).
        latency_steps   : measurement latency in *control cycles* (sim steps @ sim_freq).
        sim_freq        : inner-loop / control frequency [Hz].
        dropout_windows : list of (t_start, t_end) seconds with NO position updates (occlusion).
        seed            : RNG seed -> runs are genuinely independent.
        """
        self.sigma = float(sigma)
        self.rate_hz = float(rate_hz)
        self.latency_steps = int(latency_steps)
        self.sim_freq = float(sim_freq)
        self.frame_interval = max(1, int(round(self.sim_freq / self.rate_hz)))
        self.dropout_windows = list(dropout_windows) if dropout_windows else []
        self.rng = np.random.default_rng(seed)
        self._pending = []          # list of (deliver_step, meas_xyz)

    def in_dropout(self, step):
        t = step / self.sim_freq
        return any(t0 <= t < t1 for (t0, t1) in self.dropout_windows)

    def sample(self, step, true_pos):
        """
        Call once per sim step with the current TRUE position.

        Captures a noisy frame when due (unless occluded), schedules it with
        latency, and returns any measurement that becomes available *now*.

        Returns (meas_xyz | None, dropout_flag). dropout_flag is True when this
        step falls inside an occlusion window (the estimator must coast).
        """
        dropout = self.in_dropout(step)
        # Capture a new frame at the mocap rate, unless occluded.
        if (step % self.frame_interval) == 0 and not dropout:
            noisy = np.asarray(true_pos, dtype=float) + self.rng.normal(0.0, self.sigma, size=3)
            self._pending.append((step + self.latency_steps, noisy))
        # Deliver any measurement whose latency has elapsed.
        meas = None
        still = []
        for deliver_step, m in self._pending:
            if deliver_step <= step:
                meas = m  # keep the most recent due measurement
            else:
                still.append((deliver_step, m))
        self._pending = still
        return meas, dropout


class ConstantAccelKF:
    """
    9-state constant-acceleration Kalman filter (fallback onboard estimator).

    State x = [px,py,pz, vx,vy,vz, ax,ay,az]. Per-axis decoupled CA model driven
    by white jerk (process noise). Measurement = position only (the mocap).
    `predict` runs every control step; `update` only when a mocap frame arrives.
    During dropout we call predict without update -> the estimate coasts.
    """

    def __init__(self, dt, sigma_meas=0.001, sigma_jerk=8.0, p0_pos=None,
                 v_clamp=3.0, a_clamp=2.0):
        self.dt = float(dt)
        # Physical bounds of the known platform (max_vel=2, max_acc=1 in the MPC).
        # The estimator must never report a state outside these (plus margin):
        # during a mocap dropout a CA model extrapolates acceleration, which can
        # otherwise let the coasted velocity run away and hand the MPC an
        # infeasible x0 (NaN in the NF warm-start -> solver hang).
        self.v_clamp = float(v_clamp)
        self.a_clamp = float(a_clamp)
        n = 9
        self.x = np.zeros(n)
        if p0_pos is not None:
            self.x[0:3] = np.asarray(p0_pos, dtype=float)
        # Initial covariance: confident on position (seeded from start), loose on vel/acc.
        self.P = np.diag([1e-4, 1e-4, 1e-4, 1.0, 1.0, 1.0, 4.0, 4.0, 4.0]).astype(float)

        dt = self.dt
        # Per-axis CA transition [p,v,a]
        Fa = np.array([[1, dt, 0.5 * dt * dt],
                       [0, 1, dt],
                       [0, 0, 1]])
        self.F = np.zeros((n, n))
        for i in range(3):
            idx = [i, i + 3, i + 6]
            self.F[np.ix_(idx, idx)] = Fa

        # Continuous white-jerk process noise discretised per axis.
        q = float(sigma_jerk) ** 2
        Qa = q * np.array([
            [dt**5 / 20.0, dt**4 / 8.0, dt**3 / 6.0],
            [dt**4 / 8.0,  dt**3 / 3.0, dt**2 / 2.0],
            [dt**3 / 6.0,  dt**2 / 2.0, dt],
        ])
        self.Q = np.zeros((n, n))
        for i in range(3):
            idx = [i, i + 3, i + 6]
            self.Q[np.ix_(idx, idx)] = Qa

        # Position measurement model.
        self.H = np.zeros((3, n))
        self.H[0, 0] = self.H[1, 1] = self.H[2, 2] = 1.0
        self.R = (float(sigma_meas) ** 2) * np.eye(3)
        self._I = np.eye(n)

    def _clamp(self):
        self.x[3:6] = np.clip(self.x[3:6], -self.v_clamp, self.v_clamp)
        self.x[6:9] = np.clip(self.x[6:9], -self.a_clamp, self.a_clamp)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self._clamp()

    def update(self, z):
        z = np.asarray(z, dtype=float)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (self._I - K @ self.H) @ self.P
        self._clamp()

    @property
    def pos(self):
        return self.x[0:3].copy()

    @property
    def vel(self):
        return self.x[3:6].copy()

    def state6(self):
        """[x,y,z,vx,vy,vz] -- exactly what the MPC consumes."""
        return np.concatenate([self.x[0:3], self.x[3:6]])
