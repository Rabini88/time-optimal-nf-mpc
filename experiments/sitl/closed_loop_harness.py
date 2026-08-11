import sys
import os
import time
import json
import concurrent.futures
from pathlib import Path
from typing import Protocol, Callable, Optional, Dict, Any

import numpy as np

# PyBullet offscreen frames guard
import PIL.Image
_orig_fromarray = PIL.Image.fromarray
def _safe_fromarray(obj, mode=None):
    if isinstance(obj, np.ndarray) and obj.dtype == np.int64:
        obj = obj.astype(np.uint8)
    return _orig_fromarray(obj, mode)
PIL.Image.fromarray = _safe_fromarray

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gym_pybullet_drones.utils.enums import Physics
from experiments.sitl.disc_world_env import DiscWorldEnv
from experiments.sitl.mocap_estimator import MocapSensor, ConstantAccelKF
from src.controllers.pycffirmware_wrapper import PycffirmwareWrapper

from experiments.ground_truth.generate_section5_figures import CONFIGS
from experiments.ground_truth.python_time_opt_ground_truth import TimeOptimalNFGroundTruth

Z = 0.5
SIM_FREQ = 240.0
MPC_EVERY = 5
DT_MPC = 0.2

# --- Canonical world selection (env PAPER_WORLD) ------------------------------
# "D" (default) -> original CONFIGS["D"] seven-obstacle world (global T_opt 7.4004).
# "S<id>"        -> ensemble scenario <id> from results/nstudy/scenarios.json used as
#                   the canonical world (same construction the A2 N-study uses), e.g.
#                   "S8" makes scenario 8 the canonical §7/§8 world.
WORLD_KEY = (os.environ.get("PAPER_WORLD", "D").strip() or "D")
if WORLD_KEY == "D":
    WORLD = CONFIGS["D"]
    T_OPT_LOCKED = 7.4004   # canonical global optimum (homotopy-diverse GT); 7.7012 was local
    # Drift guard
    assert np.allclose(WORLD["Obst"], CONFIGS["D"]["Obst"]), "World Obst does not match CONFIGS['D']"
    assert WORLD["k_nav"] == 4.0, "World k_nav must be 4.0"
else:
    # Inlined scenario->world (mirrors run_multi_scenario_nstudy.scenario_world); NOT
    # imported from there because that module imports this one (circular import).
    _sid = int(WORLD_KEY.lstrip("Ss"))
    _scen = json.loads((Path(__file__).resolve().parents[2]
                        / "results/nstudy/scenarios.json").read_text())["scenarios"]
    _s = next(s for s in _scen if int(s["id"]) == _sid)
    WORLD = dict(Obst=np.asarray(_s["Obst"], dtype=float),
                 start=[float(_s["start"][0]), float(_s["start"][1])],
                 target=[float(_s["target"][0]), float(_s["target"][1])],
                 k_nav=float(_s.get("k_nav", 4.0)),
                 u_max=1.0, v_max=2.0)
    T_OPT_LOCKED = float(_s["T_opt"])
    print(f"[closed_loop_harness] canonical world = scenario {_sid} "
          f"(k={WORLD['k_nav']}, T_opt={T_OPT_LOCKED})", flush=True)

class Method(Protocol):
    name: str
    def warmup(self) -> None:
        ...
    def command(self, mpc_state: np.ndarray, t: float, step: int) -> np.ndarray:
        ...

# NFMPCMethod implementation
from src.controllers.NavigationFunctionFatropMPC import NavFuncPredictor, TimeOptimalExecutor
from src.navigation.astar_planner import astar_warmstart, shift_warmstart

class NFMPCMethod:
    name = "NFMPC"
    
    def __init__(self, N: int, world: dict, drone_radius: float = 0.1):
        self.N = N
        self.world = world
        self.Obst = world["Obst"]
        self.k_nav = world["k_nav"]
        self.drone_radius = float(drone_radius)  # default 0.1 (locked); S6 probes 0.05 (= GT margin)
        # Speed and control bounds are MPC parameters read from the world (defaults match
        # the canonical D world, so §7/§8 behaviour is unchanged).
        self.v_max = float(world.get("v_max", 2.0))
        self.u_max = float(world.get("u_max", 1.0))
        self.target = np.array([world["target"][0], world["target"][1], Z, 0.0, 0.0, 0.0])

        self.predictor = NavFuncPredictor(N=N, dt=DT_MPC, Obst=self.Obst, alpha=0.9, k_nav=self.k_nav,
                                     drone_radius=self.drone_radius, max_vel=self.v_max, use_fatrop=True)
        self.executor = TimeOptimalExecutor(N=N, Obst=self.Obst, max_acc=self.u_max, drone_radius=self.drone_radius,
                                       max_vel=self.v_max, use_fatrop=True)
        self.terminal_controller = TimeOptimalExecutor(N=20, Obst=self.Obst, max_acc=self.u_max,
                                                  drone_radius=self.drone_radius, max_vel=self.v_max,
                                                  use_fatrop=True, terminal_stop=True)
        self.r_switch = 2.5

        start_state = np.array([world["start"][0], world["start"][1], Z, 0.0, 0.0, 0.0])
        self.exec_warmstart = astar_warmstart(start_state, self.target, self.Obst, N, drone_radius=self.drone_radius, max_vel=self.v_max)
        self.last_u_seq = None
        self.steps_since_success = 0
        self.n_solve_fail = 0
        self.solve_timeout = float(os.environ.get("MPC_SOLVE_TIMEOUT", "0.1"))
        self.t_solve_last = np.nan

    def warmup(self) -> None:
        start_state = np.array([self.world["start"][0], self.world["start"][1], Z, 0.0, 0.0, 0.0])
        near_goal = self.target.copy(); near_goal[1] -= 0.3
        try:
            rp = self.predictor.solve(start_state, self.target)
            ref = rp['x_ref'] if rp.get('success') else self.target
            self.executor.solve(start_state, ref, ref_traj=self.exec_warmstart)
            self.terminal_controller.solve(near_goal, self.target)
        except Exception as e:
            pass

    def command(self, mpc_state: np.ndarray, t: float, step: int) -> np.ndarray:
        dist_to_goal = np.linalg.norm(mpc_state[0:3] - self.target[0:3])
        new_u = None
        
        t0 = time.perf_counter()
        
        if dist_to_goal < self.r_switch:
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            try:
                future_term = pool.submit(self.terminal_controller.solve, mpc_state, self.target)
                re = future_term.result(timeout=self.solve_timeout)
                if re.get('success'):
                    new_u = np.asarray(re['u_opt']).flatten()
                    self.last_u_seq = np.asarray(re['u_seq'])
                    self.steps_since_success = 0
            except Exception:
                pass
            finally:
                pool.shutdown(wait=False)
        else:
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            try:
                future_pred = pool.submit(self.predictor.solve, mpc_state, self.target)
                res_pred = future_pred.result(timeout=self.solve_timeout)
                if res_pred.get('success'):
                    ref = res_pred['x_ref']
                    future_exec = pool.submit(self.executor.solve, mpc_state, ref, self.exec_warmstart)
                    re = future_exec.result(timeout=self.solve_timeout)
                    if re.get('success'):
                        new_u = np.asarray(re['u_opt']).flatten()
                        self.last_u_seq = np.asarray(re['u_seq'])
                        self.steps_since_success = 0
                        self.exec_warmstart = shift_warmstart(re['traj'])
            except Exception:
                pass
            finally:
                pool.shutdown(wait=False)
                
        self.t_solve_last = time.perf_counter() - t0
        
        if new_u is not None and np.all(np.isfinite(new_u)):
            acc_cmd = np.asarray(new_u, dtype=float)
        else:
            # Solver failed (NaN / timeout). BRAKE-AND-HOLD: decelerate opposing the
            # current velocity at full control authority, then hold. This keeps the
            # drone inside the constraint set during a failure. We deliberately do NOT
            # replay the last open-loop control sequence -- those controls are
            # unconstrained and can drive the drone out of the safe set (workspace
            # boundary / obstacles), the constraint-blind-fallback bug. Warm-start is
            # refreshed so the solver can recover on the next tick.
            self.n_solve_fail += 1
            _as = astar_warmstart(mpc_state, self.target, self.Obst, self.N, drone_radius=self.drone_radius, max_vel=self.v_max)
            if _as is not None:
                self.exec_warmstart = _as
            u_max = float(self.world["u_max"])
            v = np.asarray(mpc_state[3:6], dtype=float)
            speed = float(np.linalg.norm(v))
            if speed > 1e-3:
                acc_cmd = -(v / speed) * u_max
            else:
                acc_cmd = np.zeros(3)
        return acc_cmd


class CleanNFMPCMethod:
    name = "CleanNFMPC"
    
    def __init__(self, N: int, world: dict):
        self.N = N
        self.world = world
        self.Obst = world["Obst"]
        self.k_nav = world["k_nav"]
        self.target = np.array([world["target"][0], world["target"][1], Z, 0.0, 0.0, 0.0])
        
        self.predictor = NavFuncPredictor(N=N, dt=DT_MPC, Obst=self.Obst, alpha=1.0, k_nav=self.k_nav,
                                     drone_radius=0.1, max_vel=2.0, use_fatrop=True, faithful=True)
        self.terminal_controller = TimeOptimalExecutor(N=20, Obst=self.Obst, max_acc=1.0,
                                                  drone_radius=0.1, max_vel=2.0,
                                                  use_fatrop=True, terminal_stop=True)
        self.r_switch = 2.5
        
        self.last_u_seq = None
        self.steps_since_success = 0
        self.n_solve_fail = 0
        self.solve_timeout = float(os.environ.get("MPC_SOLVE_TIMEOUT", "0.1"))
        self.t_solve_last = np.nan

    def warmup(self) -> None:
        start_state = np.array([self.world["start"][0], self.world["start"][1], Z, 0.0, 0.0, 0.0])
        near_goal = self.target.copy(); near_goal[1] -= 0.3
        try:
            self.predictor.solve(start_state, self.target)
            self.terminal_controller.solve(near_goal, self.target)
        except Exception as e:
            pass

    def command(self, mpc_state: np.ndarray, t: float, step: int) -> np.ndarray:
        dist_to_goal = np.linalg.norm(mpc_state[0:3] - self.target[0:3])
        new_u = None
        
        t0 = time.perf_counter()
        
        if dist_to_goal < self.r_switch:
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            try:
                future_term = pool.submit(self.terminal_controller.solve, mpc_state, self.target)
                re = future_term.result(timeout=self.solve_timeout)
                if re.get('success'):
                    new_u = np.asarray(re['u_opt']).flatten()
                    self.last_u_seq = np.asarray(re['u_seq'])
                    self.steps_since_success = 0
            except Exception:
                pass
            finally:
                pool.shutdown(wait=False)
        else:
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            try:
                future_pred = pool.submit(self.predictor.solve, mpc_state, self.target)
                res_pred = future_pred.result(timeout=self.solve_timeout)
                if res_pred.get('success'):
                    new_u = res_pred['u_opt']
                    self.last_u_seq = np.asarray(res_pred['u_seq'])
                    self.steps_since_success = 0
            except Exception:
                pass
            finally:
                pool.shutdown(wait=False)
                
        self.t_solve_last = time.perf_counter() - t0
        
        if new_u is not None and np.all(np.isfinite(new_u)):
            acc_cmd = np.asarray(new_u, dtype=float)
        else:
            self.n_solve_fail += 1
            if self.last_u_seq is not None:
                self.steps_since_success += 1
                idx = min(self.steps_since_success, len(self.last_u_seq) - 1)
                acc_cmd = self.last_u_seq[idx]
            else:
                acc_cmd = np.zeros(3)
        return acc_cmd


def is_in_obstacle(p_xy: np.ndarray, Obst: np.ndarray) -> bool:
    d0 = np.linalg.norm(p_xy - Obst[0, 0:2])
    if d0 >= Obst[0, 2]:
        return True
    for i in range(1, Obst.shape[0]):
        di = np.linalg.norm(p_xy - Obst[i, 0:2])
        if di <= Obst[i, 2]:
            return True
    return False

def _sanitize_mpc_state(est_state, last_good, Obst, margin=0.005, max_vel=2.0, drone_radius=0.1):
    x = np.array(est_state, dtype=float)
    if not np.all(np.isfinite(x)):
        return last_good.copy(), False
    p = x[0:2]
    # Keep inside the outer boundary.
    d0 = np.linalg.norm(p - Obst[0, 0:2])
    if d0 > Obst[0, 2] - drone_radius - margin:
        p = Obst[0, 0:2] + (p - Obst[0, 0:2]) * (Obst[0, 2] - drone_radius - margin) / max(d0, 1e-9)
    # Push outside each inner obstacle.
    for i in range(1, Obst.shape[0]):
        c, r = Obst[i, 0:2], Obst[i, 2] + drone_radius
        d = np.linalg.norm(p - c)
        if d < r + margin:
            direction = (p - c) / max(d, 1e-9)
            p = c + direction * (r + margin)
    x[0:2] = p
    x[3:6] = np.clip(x[3:6], -max_vel, max_vel)
    return x, True

# ---------------------------------------------------------------------------
# Hi-fi (higher physics-fidelity) noise injection. ADDITIVE: with all sigmas 0
# and physics=Physics.PYB these are never called, so the base rigid-body path is
# byte-for-byte unchanged. Three effects, gated purely by cfg (see run_paper's
# hi-fi path). The TRUE PyBullet state (obs[0]) is never altered -- only the copy
# handed to the firmware inner loop (IMU noise) and the commanded RPMs (motor
# noise) are perturbed; logging / mocap / phi / collision all read ground truth.
# ---------------------------------------------------------------------------
def _perturb_imu_state(state_arr, rng, att_sigma_deg, gyro_sigma_dps, pos_sigma):
    """Perturb the 20-element PyBullet state fed to the firmware inner loop with
    IMU-grade noise. The acceleration-tracking inner loop (DroneAccelerationController
    + DSL attitude PID) consumes ONLY attitude (quat 3:7) and body rates (ang_vel
    13:16); position (0:3) is perturbed for faithfulness but is inert on this path
    (outer-loop position sensing is the separate mocap+KF channel). Drawn every
    firmware step (i.e. every sim step) in fixed order for determinism."""
    s = np.array(state_arr, dtype=float).copy()
    if pos_sigma > 0.0:
        s[0:3] = s[0:3] + rng.normal(0.0, pos_sigma, size=3)
    if att_sigma_deg > 0.0:
        from scipy.spatial.transform import Rotation
        dtheta = rng.normal(0.0, np.deg2rad(att_sigma_deg), size=3)   # small-angle rot vector
        q_noisy = (Rotation.from_rotvec(dtheta) * Rotation.from_quat(s[3:7])).as_quat()
        s[3:7] = q_noisy
    if gyro_sigma_dps > 0.0:
        s[13:16] = s[13:16] + rng.normal(0.0, np.deg2rad(gyro_sigma_dps), size=3)
    return s


def _perturb_motor_rpm(rpm_cmd, rng, frac, max_rpm):
    """Per-motor, per-tick i.i.d. multiplicative Gaussian noise on the commanded
    RPMs (models brushed-motor/ESC RPM repeatability). Clipped to [0, MAX_RPM].
    Force ~ RPM^2, so frac=0.02 gives ~4% thrust ripple per motor."""
    r = np.asarray(rpm_cmd, dtype=float)
    r = r * (1.0 + rng.normal(0.0, frac, size=r.shape))
    return np.clip(r, 0.0, max_rpm)


def run_closed_loop(method_factory: Callable[[int, dict], Method], channel: str, N: int, seed: int,
                    world: dict = WORLD, cfg: dict = None, record: bool = False, gui: bool = False,
                    verbose: bool = False) -> dict:
    assert channel in ["ideal", "sitl"]
    if channel == "ideal":
        cfg = cfg or {}
    else:
        DEFAULT_CFG = dict(sigma=0.001, rate_hz=120.0, latency_steps=2, sigma_jerk=8.0, dropout_windows=[])
        cfg = {**DEFAULT_CFG, **(cfg or {})}

    # --- Hi-fi additions (default to the base rigid-body PYB behaviour) --------
    # physics: Physics.PYB (default) or Physics.PYB_DRAG for the aero plant.
    # noise sigmas default 0 -> no perturbation, RNG never created.
    hifi_physics = cfg.get("physics", Physics.PYB)
    motor_noise_frac = float(cfg.get("motor_noise_frac", 0.0))
    imu_att_sigma_deg = float(cfg.get("imu_att_sigma_deg", 0.0))
    imu_gyro_sigma_dps = float(cfg.get("imu_gyro_sigma_dps", 0.0))
    imu_pos_sigma = float(cfg.get("imu_pos_sigma", 0.0))
    _imu_on = (imu_att_sigma_deg > 0.0 or imu_gyro_sigma_dps > 0.0 or imu_pos_sigma > 0.0)
    _motor_on = (motor_noise_frac > 0.0)
    # Dedicated per-flight RNG, distinct from mocap (seed) and dropout (seed+1000).
    hifi_rng = np.random.default_rng(seed + 5000) if (_imu_on or _motor_on) else None

    start_pos = np.array([world["start"][0], world["start"][1], Z])
    start_rpy = np.zeros(3)
    target_pos = np.array([world["target"][0], world["target"][1], Z, 0.0, 0.0, 0.0])
    
    # SINGLE SOURCE OF TRUTH: the PyBullet env is built from the SAME obstacle set the
    # planner / GT / collision-check use (world["Obst"]: row 0 = outer boundary, rows 1: =
    # inner cylinders). No hardcoded obstacles -> sim and planner always agree, for the
    # canonical world and for random worlds alike.
    _obst = np.asarray(world["Obst"], dtype=float)
    env = DiscWorldEnv(gui=gui, pyb_freq=int(SIM_FREQ), ctrl_freq=int(SIM_FREQ),
                       initial_xyzs=start_pos.reshape(1, 3),
                       initial_rpys=start_rpy.reshape(1, 3),
                       obstacles=True, record=record, physics=hifi_physics,
                       obstacle_array=_obst[1:, :], boundary_radius=float(_obst[0, 2]))

    # For recording
    if record and not gui:
        import pybullet as p
        _orig_step = env.step
        def _tracking_step(action):
            if hasattr(env, 'pos') and env.RECORD and not env.GUI:
                env.CAM_VIEW = p.computeViewMatrixFromYawPitchRoll(
                    distance=8.0, yaw=0, pitch=-90, roll=0,
                    cameraTargetPosition=[0.0, 0.0, 0.5], upAxisIndex=2,
                    physicsClientId=env.CLIENT)
            return _orig_step(action)
        env.step = _tracking_step

    obs, info = env.reset(seed=seed)
    fw_wrapper = PycffirmwareWrapper(dt=1.0 / SIM_FREQ)

    method = method_factory(N, world)
    method.warmup()

    mocap = None
    kf = None
    if channel == "sitl":
        mocap = MocapSensor(sigma=cfg['sigma'], rate_hz=cfg['rate_hz'],
                            latency_steps=cfg['latency_steps'], sim_freq=SIM_FREQ,
                            dropout_windows=cfg['dropout_windows'], seed=seed)
        kf = ConstantAccelKF(dt=1.0 / SIM_FREQ, sigma_meas=cfg['sigma'],
                             sigma_jerk=cfg['sigma_jerk'], p0_pos=start_pos)

    gt_solver = TimeOptimalNFGroundTruth(world["start"], world["target"], world["Obst"],
                                  u_max=1.0, v_max=2.0, k_nav=float(world.get("k_nav", 4.0)))

    sim_steps = int(cfg.get("sim_steps", 3000))  # optional override; default unchanged
    mpc_every = int(cfg.get("mpc_every", MPC_EVERY))  # 5->48Hz, 6->40Hz, 8->30Hz (240/n)
    L = {k: [] for k in ('t', 'true_pos', 'true_vel', 'mocap_pos', 'est_pos',
                         'est_vel', 'u_cmd', 'dropout', 't_solve',
                         'meas_avail', 'mpc_tick', 'phi', 'in_collision')}

    acc_cmd = np.zeros(3)
    success = False
    last_good_mpc_state = np.concatenate([start_pos, np.zeros(3)])
    
    for step in range(sim_steps):
        state_arr = obs[0]
        true_state = np.concatenate([state_arr[0:3], state_arr[10:13]])
        true_pos, true_vel = true_state[0:3], true_state[3:6]
        
        dropout = False
        meas_avail = False
        meas = None
        
        if channel == "ideal":
            mpc_state = true_state.copy()
            est_pos, est_vel = true_pos.copy(), true_vel.copy()
        else:
            meas, dropout = mocap.sample(step, true_pos)
            kf.predict()
            meas_avail = meas is not None
            if meas_avail:
                kf.update(meas)
            est_state_raw = kf.state6()
            mpc_state, ok = _sanitize_mpc_state(est_state_raw, last_good_mpc_state, world["Obst"])
            if ok:
                last_good_mpc_state = mpc_state.copy()
            est_pos, est_vel = est_state_raw[0:3], est_state_raw[3:6]

        dist_to_goal = np.linalg.norm(mpc_state[0:3] - target_pos[0:3])
        vel_norm = np.linalg.norm(mpc_state[3:6])

        is_tick = (step % mpc_every == 0)
        if is_tick and dist_to_goal < 0.15 and vel_norm < 0.1:
            success = True
            break
            
        t_solve = np.nan
        if is_tick:
            acc_cmd = method.command(mpc_state, step / SIM_FREQ, step)
            t_solve = getattr(method, 't_solve_last', np.nan)

        # Inner-loop IMU noise: perturb ONLY the state copy handed to the firmware
        # (true state above is untouched). Motor noise: perturb the commanded RPMs.
        fw_input = state_arr
        if _imu_on:
            fw_input = _perturb_imu_state(state_arr, hifi_rng, imu_att_sigma_deg,
                                          imu_gyro_sigma_dps, imu_pos_sigma)
        rpm_cmd = fw_wrapper.compute_rpms_from_acc(fw_input, acc_cmd)
        if _motor_on:
            rpm_cmd = _perturb_motor_rpm(rpm_cmd, hifi_rng, motor_noise_frac, env.MAX_RPM)
        obs, *_ = env.step(rpm_cmd)

        phi_val = gt_solver.phi_expr(true_pos[0:2])
        coll_val = is_in_obstacle(true_pos[0:2], world["Obst"])

        L['t'].append(step / SIM_FREQ)
        L['true_pos'].append(true_pos.copy())
        L['true_vel'].append(true_vel.copy())
        L['mocap_pos'].append(meas.copy() if meas_avail else np.full(3, np.nan))
        L['est_pos'].append(est_pos.copy())
        L['est_vel'].append(est_vel.copy())
        L['u_cmd'].append(acc_cmd.copy())
        L['dropout'].append(bool(dropout))
        L['t_solve'].append(t_solve)
        L['meas_avail'].append(bool(meas_avail))
        L['mpc_tick'].append(bool(is_tick))
        L['phi'].append(float(phi_val))
        L['in_collision'].append(bool(coll_val))

        if verbose and step % 250 == 0:
            print(f"step {step:4d} t={step/SIM_FREQ:5.2f}s | true {true_pos[:2]} "
                  f"est {est_pos[:2]} | dist {dist_to_goal:.2f} phi {phi_val:.3f} "
                  f"{'DROPOUT' if dropout else ''}")

    recording_dir = env.IMG_PATH if hasattr(env, 'IMG_PATH') else None
    env.close()
    
    out = {k: (np.array(v) if k not in ('recording_dir',) else v) for k, v in L.items()}
    final_true_dist = float(np.linalg.norm(out['true_pos'][-1] - target_pos[0:3]))
    n_solve_fail = getattr(method, 'n_solve_fail', 0)
    
    max_phi = float(np.max(out['phi']))
    phi_violation = max_phi > 1.0 + 1e-3
    collision = bool(np.any(out['in_collision']))
    nav_time = float(out['t'][-1]) if success else np.nan
    gap_vs_topt = (nav_time - T_OPT_LOCKED) / T_OPT_LOCKED if success else np.nan
    
    ts = out['t_solve']
    ts = ts[~np.isnan(ts)] * 1000.0
    
    out.update(dict(
        method=method.name,
        channel=channel,
        N=N, seed=seed, success=success, recording_dir=recording_dir,
        Obst=world["Obst"], target=target_pos, start=start_pos,
        nav_time=nav_time,
        final_true_dist=final_true_dist,
        n_solve_fail=int(n_solve_fail), cfg=cfg,
        collision=collision,
        max_phi=max_phi,
        phi_violation=phi_violation,
        gap_vs_topt=gap_vs_topt,
        t_solve_median_ms=float(np.median(ts)) if len(ts) else np.nan,
        t_solve_p99_ms=float(np.percentile(ts, 99)) if len(ts) else np.nan,
        t_solve_max_ms=float(np.max(ts)) if len(ts) else np.nan,
        pct_over_20p8ms=float(100.0 * np.mean(ts > 20.8)) if len(ts) else np.nan,
    ))
    return out


def run_closed_loop_pointmass(method_factory, N, seed, world=WORLD, cfg=None, verbose=False):
    """Point-mass ablation. Same NF-MPC and same MULTI-RATE structure as the quadrotor sweep
    (plant integrated at 240 Hz, MPC re-solved every `mpc_every` steps -> 48/40/30 Hz), but
    the PLANT is the EXACT constant-acceleration double integrator the MPC plans on
    (p += v*dt + 1/2*u*dt^2 ; v += u*dt), u held between re-solves, |u|<=u_max. No PyBullet,
    no firmware -> fast, zero plant/model mismatch. Idealized sensing (true state to the MPC).
    cfg['mpc_every']: 5->48Hz, 6->40Hz, 8->30Hz. Solve-time stats reported vs the rate's budget.
    """
    cfg = cfg or {}
    dt = 1.0 / SIM_FREQ
    u_max = 1.0
    mpc_every = int(cfg.get("mpc_every", MPC_EVERY))
    sim_steps = int(cfg.get("sim_steps", 3000))

    start_pos = np.array([world["start"][0], world["start"][1], Z])
    target_pos = np.array([world["target"][0], world["target"][1], Z, 0.0, 0.0, 0.0])

    method = method_factory(N, world)
    method.warmup()
    gt_solver = TimeOptimalNFGroundTruth(world["start"], world["target"], world["Obst"],
                                  u_max=1.0, v_max=2.0, k_nav=float(world.get("k_nav", 4.0)))

    p, v = start_pos.copy(), np.zeros(3)
    acc_cmd = np.zeros(3)
    success = False
    L = {k: [] for k in ('t', 'true_pos', 'true_vel', 'u_cmd', 't_solve',
                         'mpc_tick', 'phi', 'in_collision')}

    for step in range(sim_steps):
        true_pos, true_vel = p.copy(), v.copy()
        mpc_state = np.concatenate([true_pos, true_vel])       # ideal sensing
        dist_to_goal = np.linalg.norm(true_pos - target_pos[0:3])
        vel_norm = np.linalg.norm(true_vel)

        is_tick = (step % mpc_every == 0)
        if is_tick and dist_to_goal < 0.15 and vel_norm < 0.1:
            success = True
            break
        t_solve = np.nan
        if is_tick:
            acc_cmd = method.command(mpc_state, step / SIM_FREQ, step)
            t_solve = getattr(method, 't_solve_last', np.nan)

        acc = np.asarray(acc_cmd, dtype=float)
        an = np.linalg.norm(acc)
        if an > u_max:                                          # actuator saturation
            acc = acc * (u_max / an)
        p = p + v * dt + 0.5 * acc * dt * dt                    # exact constant-accel step
        v = v + acc * dt

        L['t'].append(step / SIM_FREQ)
        L['true_pos'].append(true_pos.copy()); L['true_vel'].append(true_vel.copy())
        L['u_cmd'].append(acc_cmd.copy()); L['t_solve'].append(t_solve)
        L['mpc_tick'].append(bool(is_tick))
        L['phi'].append(float(gt_solver.phi_expr(true_pos[0:2])))
        L['in_collision'].append(bool(is_in_obstacle(true_pos[0:2], world["Obst"])))

    out = {k: np.array(val) for k, val in L.items()}
    max_phi = float(np.max(out['phi']))
    nav_time = float(out['t'][-1]) if success else np.nan
    budget_ms = 1000.0 * mpc_every / SIM_FREQ                   # 5->20.83, 6->25, 8->33.3
    ts = out['t_solve']; ts = ts[~np.isnan(ts)] * 1000.0
    out.update(dict(
        method=method.name, channel="pointmass", N=N, seed=seed, success=success,
        Obst=world["Obst"], target=target_pos, start=start_pos,
        nav_time=nav_time, n_solve_fail=int(getattr(method, 'n_solve_fail', 0)),
        cfg=cfg, mpc_every=mpc_every, mpc_hz=SIM_FREQ / mpc_every, budget_ms=budget_ms,
        collision=bool(np.any(out['in_collision'])), max_phi=max_phi,
        phi_violation=max_phi > 1.0 + 1e-3,
        t_solve_median_ms=float(np.median(ts)) if len(ts) else np.nan,
        t_solve_p99_ms=float(np.percentile(ts, 99)) if len(ts) else np.nan,
        t_solve_max_ms=float(np.max(ts)) if len(ts) else np.nan,
        pct_over_budget=float(100.0 * np.mean(ts > budget_ms)) if len(ts) else np.nan,
    ))
    return out
