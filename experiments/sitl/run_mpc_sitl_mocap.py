"""
M4.6 Phase A -- Realistic SITL flight with mocap-based state feedback.

Pipeline (per State-feedback model in docs/execution/03c_M4p6_realistic_sitl.md):

    PyBullet true position
        -> MocapSensor (noisy position only, rate, latency, dropout)
        -> ConstantAccelKF (fallback onboard estimator; firmware EKF not built)
        -> MPC reads the ESTIMATOR state (pos + KF velocity), NEVER ground truth

The inner-loop attitude controller still uses the firmware's own IMU/attitude
state (that is the onboard-gyro domain and is unchanged). Only the OUTER MPC
state feedback is routed through mocap+estimator, which is exactly what the
mocap rig changes on a real Crazyflie.

Produces a logged .npz (consumed by plot_m4p6_figures.py) and, when --record is
set, a rendered GIF of the flight. Run with --bench for an UNLOADED solve-time
measurement (no rendering).
"""

import sys
import os
import json
import time
import argparse
import concurrent.futures
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.stdout.reconfigure(line_buffering=True)

import numpy as np

# int64 image guard (PyBullet offscreen frames), mirrors the avoidance script.
import PIL.Image
_orig_fromarray = PIL.Image.fromarray
def _safe_fromarray(obj, mode=None):
    if isinstance(obj, np.ndarray) and obj.dtype == np.int64:
        obj = obj.astype(np.uint8)
    return _orig_fromarray(obj, mode)
PIL.Image.fromarray = _safe_fromarray

from experiments.sitl.disc_world_env import DiscWorldEnv
from experiments.sitl.mocap_estimator import MocapSensor, ConstantAccelKF
from src.controllers.NavigationFunctionFatropMPC import NavFuncPredictor, TimeOptimalExecutor
from src.controllers.pycffirmware_wrapper import PycffirmwareWrapper
from src.navigation.navigations_functions_utils import phi_k
from src.navigation.astar_planner import astar_warmstart, shift_warmstart

# --- Fixed problem definition (matches run_experiments_suite.py / ground truth) ---
OBST = np.array([
    [0.0, 0.0, 5.5],   # outer boundary R_n
    [-2.5, 2.5, 0.84],
    [2.5, 2.5, 0.98],
    [-1.0, 1.0, 0.7],
    [-1.0, -3.0, 0.7],
    [1.0, -2.0, 0.7],
    [-1.0, -1.0, 0.7],
    [1.0, 0.0, 0.7],
])
START_POS = np.array([-1.0, -4.5, 0.5])
FINAL_TARGET = np.array([0.0, 3.0, 0.5, 0.0, 0.0, 0.0])
K_NAV = 6.0
SIM_FREQ = 240.0
MPC_EVERY = 5                      # outer MPC at 48 Hz
DT_MPC = 0.2
# Per-solve hard timeout [s] (catches Fatrop hangs). Override via env for non-JIT
# / debug runs where interpreted solves are slower than the 0.1 s real-time bound.
SOLVE_TIMEOUT = float(os.environ.get("MPC_SOLVE_TIMEOUT", "0.1"))

# Default realistic-sensing config (Vicon/OptiTrack-class). Configurable knobs.
DEFAULT_CFG = dict(
    sigma=0.001,                  # 1 mm 1-sigma per axis
    rate_hz=120.0,                # mocap frame rate
    latency_steps=2,              # ~8 ms latency (2 control cycles @ 240 Hz)
    sigma_jerk=8.0,               # KF process-noise jerk PSD
    dropout_windows=[(2.0, 2.35), (3.8, 4.05)],  # two brief occlusions [s]
)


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
    
    # Clamp velocity
    x[3:6] = np.clip(x[3:6], -max_vel, max_vel)
    
    return x, True


def run_realistic_flight(N=24, seed=0, cfg=None, record=False, gui=False,
                         verbose=True, warmup=True):
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    start_rpy = np.zeros(3)

    env = DiscWorldEnv(gui=gui, pyb_freq=int(SIM_FREQ), ctrl_freq=int(SIM_FREQ),
                       initial_xyzs=START_POS.reshape(1, 3),
                       initial_rpys=start_rpy.reshape(1, 3),
                       obstacles=True, record=record)

    if record and not gui:
        # Fixed top-down tracking camera for the rendered frames.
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

    predictor = NavFuncPredictor(N=N, dt=DT_MPC, Obst=OBST, alpha=0.9, k_nav=K_NAV,
                                 drone_radius=0.1, max_vel=2.0, use_fatrop=True)
    executor = TimeOptimalExecutor(N=N, Obst=OBST, max_acc=1.0, drone_radius=0.1,
                                   max_vel=2.0, use_fatrop=True)
    terminal_controller = TimeOptimalExecutor(N=20, Obst=OBST, max_acc=1.0,
                                              drone_radius=0.1, max_vel=2.0,
                                              use_fatrop=True, terminal_stop=True)

    r_switch = (2.0 ** 2) / (2.0 * 1.0) + 0.5  # 2.5 m

    # Executor warm-start: A* (homotopy-correct short path) on the first tick /
    # after a failure; the previous solution (shifted) on subsequent ticks. This
    # replaces seeding the executor with the predictor's NF traj, which committed
    # it to routing around obstacle clusters (N=28 long-path bug, docs/HANDOFF.md).
    s0 = np.concatenate([START_POS, np.zeros(3)])
    exec_warmstart = astar_warmstart(s0, FINAL_TARGET, OBST, N, drone_radius=0.1, max_vel=2.0)

    # --- JIT warm-up (excluded from solve-time stats) ---
    # The Fatrop solvers codegen + gcc-compile on their first call (one-off
    # ~20-30 s spike). Trigger that here, OUTSIDE the timed loop, so the reported
    # per-step distribution reflects steady-state solve cost (M4.5 precedent:
    # the JIT-compile spike must not contaminate the numbers).
    if warmup:
        t_warm = time.perf_counter()
        s0 = np.concatenate([START_POS, np.zeros(3)])
        near_goal = FINAL_TARGET.copy(); near_goal[1] -= 0.3
        try:
            print("Warmup: Predictor solving...", flush=True)
            rp = predictor.solve(s0, FINAL_TARGET)
            print(f"Warmup: Predictor done. Success: {rp.get('success')}", flush=True)
            ref = rp['x_ref'] if rp.get('success') else FINAL_TARGET
            print("Warmup: Executor solving...", flush=True)
            executor.solve(s0, ref, ref_traj=exec_warmstart)
            print("Warmup: Executor done.", flush=True)
            print("Warmup: Terminal controller solving...", flush=True)
            terminal_controller.solve(near_goal, FINAL_TARGET)
            print("Warmup: Terminal controller done.", flush=True)
        except Exception as e:
            print("warm-up solve raised (non-fatal):", e)
        if verbose:
            print(f"[warmup] solvers JIT-compiled in {time.perf_counter()-t_warm:.1f}s")

    # --- Realistic sensing pipeline ---
    mocap = MocapSensor(sigma=cfg['sigma'], rate_hz=cfg['rate_hz'],
                        latency_steps=cfg['latency_steps'], sim_freq=SIM_FREQ,
                        dropout_windows=cfg['dropout_windows'], seed=seed)
    kf = ConstantAccelKF(dt=1.0 / SIM_FREQ, sigma_meas=cfg['sigma'],
                         sigma_jerk=cfg['sigma_jerk'], p0_pos=START_POS)

    sim_steps = 3000
    L = {k: [] for k in ('t', 'true_pos', 'true_vel', 'mocap_pos', 'est_pos',
                         'est_vel', 'u_cmd', 'phi', 'dropout', 't_solve',
                         'meas_avail', 'mpc_tick')}

    acc_cmd = np.zeros(3)
    success = False
    last_good_mpc_state = np.concatenate([START_POS, np.zeros(3)])
    n_solve_fail = 0
    
    last_u_seq = None
    steps_since_success = 0

    for step in range(sim_steps):
        state_arr = obs[0]
        true_state = np.concatenate([state_arr[0:3], state_arr[10:13]])
        true_pos, true_vel = true_state[0:3], true_state[3:6]

        # 1) Mocap frame (noisy position only, with latency + dropout)
        meas, dropout = mocap.sample(step, true_pos)
        # 2) Estimator: predict every control step; update only when a frame is available
        kf.predict()
        meas_avail = meas is not None
        if meas_avail:
            kf.update(meas)
        est_state_raw = kf.state6()      # raw estimator output (logged as-is)
        # Sanitize ONLY the copy handed to the MPC (feasible x0; never NaN).
        mpc_state, ok = _sanitize_mpc_state(est_state_raw, last_good_mpc_state, OBST)
        if ok:
            last_good_mpc_state = mpc_state.copy()
        est_pos, est_vel = est_state_raw[0:3], est_state_raw[3:6]

        # Termination / switching use the ESTIMATOR state (controller's view).
        dist_to_goal = np.linalg.norm(mpc_state[0:3] - FINAL_TARGET[0:3])
        vel_norm = np.linalg.norm(mpc_state[3:6])

        is_tick = (step % MPC_EVERY == 0)
        if is_tick and dist_to_goal < 0.15 and vel_norm < 0.1:
            success = True
            break

        t_solve = np.nan
        if is_tick:
            t0 = time.perf_counter()
            if dist_to_goal < r_switch:
                # Switch to terminal controller
                pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                try:
                    future_term = pool.submit(terminal_controller.solve, mpc_state, FINAL_TARGET)
                    re = future_term.result(timeout=SOLVE_TIMEOUT)
                    if re.get('success'):
                        new_u = np.asarray(re['u_opt']).flatten()
                        last_u_seq = np.asarray(re['u_seq'])
                        steps_since_success = 0
                    else:
                        new_u = None
                except concurrent.futures.TimeoutError:
                    print(f"Step {step}: Terminal Solver TIMEOUT (hang caught). Triggering fallback.")
                    new_u = None
                except Exception as e:
                    print(f"Step {step}: Terminal Solver Exception: {e}")
                    new_u = None
                finally:
                    pool.shutdown(wait=False)
            else:
                # Use a thread pool to enforce a strict timeout, catching C++ Fatrop hangs
                pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                try:
                    # 0.1s timeout for Predictor
                    future_pred = pool.submit(predictor.solve, mpc_state, FINAL_TARGET)
                    res_pred = future_pred.result(timeout=SOLVE_TIMEOUT)
                    
                    if res_pred.get('success'):
                        ref = res_pred['x_ref']
                        # 0.1s timeout for Executor. Warm-start = A* (first
                        # tick / after a failure) or the previous solution.
                        future_exec = pool.submit(executor.solve, mpc_state, ref, exec_warmstart)
                        re = future_exec.result(timeout=SOLVE_TIMEOUT)

                        if re.get('success'):
                            new_u = np.asarray(re['u_opt']).flatten()
                            last_u_seq = np.asarray(re['u_seq'])
                            steps_since_success = 0
                            # Receding-horizon: next tick warm-starts from this solution.
                            exec_warmstart = shift_warmstart(re['traj'])
                        else:
                            new_u = None
                    else:
                        new_u = None
                except concurrent.futures.TimeoutError:
                    print(f"Step {step}: Solver TIMEOUT (hang caught). Triggering fallback.")
                    new_u = None
                except Exception as e:
                    print(f"Step {step}: Solver Exception: {e}")
                    new_u = None
                finally:
                    pool.shutdown(wait=False)
            
            # Stop the solve-time clock here: the fallback / A* re-plan below
            # prepares the NEXT tick's warm-start and must not inflate this tick's
            # t_solve (the first-tick A* is computed pre-flight, also untimed).
            t_solve = time.perf_counter() - t0

            if new_u is not None and np.all(np.isfinite(new_u)):
                acc_cmd = np.asarray(new_u, dtype=float)
            else:
                n_solve_fail += 1
                # Solve failed/timed out: drop the (possibly stale) previous-solution
                # seed and re-plan A* from the current state for the next tick.
                _as = astar_warmstart(mpc_state, FINAL_TARGET, OBST, N, drone_radius=0.1, max_vel=2.0)
                if _as is not None:
                    exec_warmstart = _as
                if last_u_seq is not None:
                    steps_since_success += 1
                    idx = min(steps_since_success, len(last_u_seq) - 1)
                    acc_cmd = last_u_seq[idx]

        # Inner-loop attitude control uses the firmware/IMU true attitude domain.
        rpm_cmd = fw_wrapper.compute_rpms_from_acc(state_arr, acc_cmd)
        obs, *_ = env.step(rpm_cmd)

        # Log every control step (fine detail for coasting / mocap noise).
        L['t'].append(step / SIM_FREQ)
        L['true_pos'].append(true_pos.copy())
        L['true_vel'].append(true_vel.copy())
        L['mocap_pos'].append(meas.copy() if meas_avail else np.full(3, np.nan))
        L['est_pos'].append(est_pos.copy())
        L['est_vel'].append(est_vel.copy())
        L['u_cmd'].append(acc_cmd.copy())
        L['phi'].append(phi_k(true_pos[0:2], FINAL_TARGET[0:2], OBST, K_NAV))
        L['dropout'].append(bool(dropout))
        L['t_solve'].append(t_solve)
        L['meas_avail'].append(bool(meas_avail))
        L['mpc_tick'].append(bool(is_tick))

        if verbose and step % 250 == 0:
            print(f"step {step:4d} t={step/SIM_FREQ:5.2f}s | true {true_pos[:2]} "
                  f"est {est_pos[:2]} | dist {dist_to_goal:.2f} phi {L['phi'][-1]:.3f} "
                  f"{'DROPOUT' if dropout else ''}")

    recording_dir = env.IMG_PATH if hasattr(env, 'IMG_PATH') else None
    env.close()

    out = {k: (np.array(v) if k not in ('recording_dir',) else v) for k, v in L.items()}
    final_true_dist = float(np.linalg.norm(out['true_pos'][-1] - FINAL_TARGET[0:3]))
    out.update(dict(
        N=N, seed=seed, success=success, recording_dir=recording_dir,
        Obst=OBST, target=FINAL_TARGET, start=START_POS,
        nav_time=float(out['t'][-1]), final_true_dist=final_true_dist,
        n_solve_fail=int(n_solve_fail), cfg=cfg,
    ))
    return out


def _build_gif(recording_dir, gif_path, fps=24):
    import glob
    import shutil
    from PIL import Image
    frames = sorted(glob.glob(os.path.join(recording_dir, "frame_*.png")),
                    key=lambda f: int(Path(f).stem.split('_')[1]))
    if not frames:
        print("No frames captured; skipping GIF.")
        return None
    images = [Image.open(f) for f in frames]
    images[0].save(gif_path, save_all=True, append_images=images[1:],
                   duration=int(1000 / fps), loop=0)
    shutil.rmtree(recording_dir, ignore_errors=True)
    print(f"Saved GIF ({len(frames)} frames) -> {gif_path}")
    return gif_path


def main():
    ap = argparse.ArgumentParser(description="M4.6 Phase A realistic mocap SITL flight")
    ap.add_argument('--N', type=int, default=24)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out-dir', default='results/m4p6_bench/wsl')
    ap.add_argument('--record', action='store_true', help='render frames -> GIF')
    ap.add_argument('--gui', action='store_true')
    ap.add_argument('--bench', action='store_true',
                    help='unloaded run for solve-time only (no logging file write)')
    ap.add_argument('--tag', default='', help='filename tag (e.g. CPU model)')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = ('_' + args.tag) if args.tag else ''

    res = run_realistic_flight(N=args.N, seed=args.seed, record=args.record,
                               gui=args.gui)

    print(f"\nFlight done: success={res['success']} nav_time={res['nav_time']:.2f}s "
          f"final_true_dist={res['final_true_dist']:.3f}m solve_fails={res['n_solve_fail']} "
          f"max_phi={float(np.nanmax(res['phi'])):.4f}")

    if args.record and res['recording_dir']:
        _build_gif(res['recording_dir'], str(out_dir / f"flight_N{args.N}{tag}.gif"))

    if not args.bench:
        npz_path = out_dir / f"flight_log_N{args.N}{tag}.npz"
        save = {k: v for k, v in res.items() if k not in ('recording_dir', 'cfg')}
        save['cfg_json'] = json.dumps(res['cfg'])
        np.savez_compressed(npz_path, **save)
        print(f"Saved log -> {npz_path}")

    # Solve-time distribution (drop NaNs / non-tick steps).
    ts = res['t_solve']
    ts = ts[~np.isnan(ts)] * 1000.0  # ms
    stats = dict(
        n_solves=int(ts.size), mean_ms=float(np.mean(ts)),
        median_ms=float(np.median(ts)), p99_ms=float(np.percentile(ts, 99)),
        max_ms=float(np.max(ts)), pct_over_20p8ms=float(100.0 * np.mean(ts > 20.8)),
    )
    print("Solve-time (ms):", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
