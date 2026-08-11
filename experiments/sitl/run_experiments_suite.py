import sys
import os
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Ensure stdout is unbuffered so prints flush immediately to logs
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd
from experiments.sitl.disc_world_env import DiscWorldEnv
from src.controllers.NavigationFunctionFatropMPC import NavFuncPredictor, TimeOptimalExecutor
from src.controllers.pycffirmware_wrapper import PycffirmwareWrapper


def compute_obstacle_free_radius(target_xy, Obst, drone_radius=0.0):
    """
    Compute the radius of the largest obstacle-free ball centered at the target.
    This is the switching radius for the terminal controller: within this ball,
    direct point-to-point MPC is guaranteed collision-free without NF guidance.
    
    Args:
        target_xy: 2D target position [x, y]
        Obst: Obstacle array (N_obs x 3). Row 0 = outer boundary, rows 1+ = inner.
        drone_radius: Drone collision radius to subtract from clearances.
    
    Returns:
        r_free: Radius of the largest obstacle-free ball around the target.
    """
    # Distance to outer boundary wall (stay inside)
    dist_to_wall = Obst[0, 2] - np.linalg.norm(target_xy - Obst[0, :2]) - drone_radius
    r_free = dist_to_wall
    
    # Distance to each inner obstacle (stay outside)
    for i in range(1, Obst.shape[0]):
        clearance = np.linalg.norm(target_xy - Obst[i, :2]) - Obst[i, 2] - drone_radius
        r_free = min(r_free, clearance)
    
    return max(r_free, 0.1)  # Floor at 10cm to avoid degenerate case

def run_single_experiment(N, seed, Obst_n, start_pos, final_target):
    """
    Runs a single simulation episode for a given MPC prediction horizon (N) and seed.
    Returns logged data dictionary.
    """
    start_rpy = np.array([0.0, 0.0, 0.0])
    env = DiscWorldEnv(gui=False, 
                       pyb_freq=240, 
                       ctrl_freq=240,
                       initial_xyzs=start_pos.reshape(1,3), 
                       initial_rpys=start_rpy.reshape(1,3),
                       obstacles=True)
    
    obs, info = env.reset(seed=seed)
    fw_wrapper = PycffirmwareWrapper(dt=1.0/240.0)
    
    # Initialize Controllers
    predictor = NavFuncPredictor(N=N, dt=0.2, Obst=Obst_n, alpha=0.9, k_nav=6.0, drone_radius=0.1, max_vel=2.0, use_fatrop=True)
    executor = TimeOptimalExecutor(N=N, Obst=Obst_n, max_acc=1.0, drone_radius=0.1, max_vel=2.0, use_fatrop=True)
    # Terminal goal-stop controller: the SAME time-optimal executor, with a
    # full-state terminal constraint (arrive at rest at the goal). Replaces the
    # duplicate TimeOptimalDoubleIntegratorFatropMPC (B1 unification).
    terminal_controller = TimeOptimalExecutor(
        N=20, Obst=Obst_n, max_acc=1.0, drone_radius=0.1, max_vel=2.0,
        use_fatrop=True, terminal_stop=True
    )

    # Terminal switching radius from the KINEMATIC braking distance: the drone
    # must have room to decelerate from max_vel to rest before the goal. The
    # minimum feasible distance is v_max^2/(2 a_max); we add a margin. The
    # terminal controller is itself obstacle-aware, so collision safety does NOT
    # constrain this radius — only stopping physics does. (The obstacle-free ball
    # ~1.44 m is smaller than the 2.0 m braking distance, which is exactly what
    # caused the earlier overshoot/non-monotonic regression.)
    MAX_VEL, MAX_ACC = 2.0, 1.0
    r_brake = MAX_VEL**2 / (2.0 * MAX_ACC)   # 2.0 m for v=2, a=1
    r_switch = r_brake + 0.5                  # 2.5 m
    
    # Dummy solve to trigger JIT compilation before timing starts
    dummy_state = np.concatenate([start_pos, np.zeros(3)])
    predictor.solve(dummy_state, final_target)
    executor.solve(dummy_state, final_target)
    terminal_controller.solve(dummy_state, final_target)
    
    sim_steps = 3000
    
    log_time = []
    log_pos = []
    log_u = []
    log_solver_times = []
    log_target_ref = []
    
    success = False
    
    acc_cmd = np.zeros(3)
    target_ref = np.zeros(6)  # Will be set properly on first MPC tick
    
    for step in range(sim_steps):
        state_arr = obs[0]
        current_state = np.concatenate([state_arr[0:3], state_arr[10:13]])
        
        dist_to_goal = np.linalg.norm(current_state[0:3] - final_target[0:3])
        vel_norm = np.linalg.norm(current_state[3:6])
        
        # Check termination condition (checked at MPC rate)
        if step % 5 == 0 and dist_to_goal < 0.15 and vel_norm < 0.1:
            success = True
            break
            
        t_solve = 0.0
        # Outer Loop MPC: Runs at 48 Hz (every 5 steps of the 240 Hz loop)
        if step % 5 == 0:
            t0 = time.time()
            if dist_to_goal < r_switch:
                # Switch to direct terminal MPC for goal convergence and deceleration
                res_mpc = terminal_controller.solve(current_state, final_target)
                target_ref = final_target.copy()
                if res_mpc['success']:
                    acc_cmd = res_mpc['u_opt']
                else:
                    acc_cmd = np.zeros(3)
            else:
                res_pred = predictor.solve(current_state, final_target)
                if res_pred['success']:
                    target_ref = res_pred['x_ref'].copy()
                else:
                    target_ref = current_state.copy()
                
                # Keep height constant
                target_ref[2] = final_target[2]
                target_ref[5] = 0.0
            
                res_exec = executor.solve(current_state, target_ref)
                if res_exec['success']:
                    acc_cmd = res_exec['u_opt']
                else:
                    acc_cmd = np.zeros(3)
            t_solve = time.time() - t0
        
        # Inner Loop Attitude Control: Runs at 240 Hz (every step)
        rpm_cmd = fw_wrapper.compute_rpms_from_acc(state_arr, acc_cmd)
        
        # Step simulation (240 Hz)
        obs, reward, terminated, truncated, info = env.step(rpm_cmd)
        
        # Log data at 48 Hz (every 5 steps) to maintain consistent dataset size
        if step % 5 == 0:
            log_time.append(step * (1.0 / 240.0))
            log_pos.append(current_state[0:3].copy())
            log_u.append(acc_cmd.copy())
            log_solver_times.append(t_solve)
            log_target_ref.append(target_ref[0:3].copy())
            
    env.close()
    
    # Safety fallback in case logs are empty
    if not log_time:
        log_time.append(0.0)
        log_pos.append(start_pos.copy())
        log_u.append(np.zeros(3))
        log_solver_times.append(0.0)
        log_target_ref.append(start_pos.copy())
        
    return {
        "N": N,
        "seed": seed,
        "success": success,
        "time": log_time,
        "pos": np.array(log_pos),
        "u": np.array(log_u),
        "solver_times": np.array(log_solver_times),
        "target_ref": np.array(log_target_ref)
    }

def main():
    print("Starting Experiment Suite (M3)...")
    
    # Obstacles matching MATLAB simulation / paper
    Obst_n = np.array([
        [0.0, 0.0, 5.5],  # Outer boundary (R_n=5.5)
        [-2.5, 2.5, 0.84],
        [2.5, 2.5, 0.98],
        [-1.0, 1.0, 0.7],
        [-1.0, -3.0, 0.7],
        [1.0, -2.0, 0.7],
        [-1.0, -1.0, 0.7],
        [1.0, 0.0, 0.7]
    ])
    
    start_pos = np.array([-1.0, -4.5, 0.5])
    final_target = np.array([0.0, 3.0, 0.5, 0, 0, 0])
    
    horizons = [12, 16, 20, 24, 28]
    seeds = [0]  # Only 1 deterministic run per config
    
    results_dir = Path(__file__).resolve().parents[2] / "results" / "experiment_data"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    summary_data = []
    
    for N in horizons:
        for seed in seeds:
            print(f"Running N={N}, seed={seed}...")
            res = run_single_experiment(N, seed, Obst_n, start_pos, final_target)
            
            # Save raw trajectory data
            df = pd.DataFrame({
                "time": res["time"],
                "px": res["pos"][:, 0], "py": res["pos"][:, 1], "pz": res["pos"][:, 2],
                "ref_x": res["target_ref"][:, 0], "ref_y": res["target_ref"][:, 1], "ref_z": res["target_ref"][:, 2],
                "ux": res["u"][:, 0], "uy": res["u"][:, 1], "uz": res["u"][:, 2],
                "t_solve": res["solver_times"]
            })
            csv_path = results_dir / f"traj_N{N}_seed{seed}.csv"
            df.to_csv(csv_path, index=False)
            
            # Record summary metrics
            summary_data.append({
                "N": N,
                "seed": seed,
                "success": res["success"],
                "nav_time": res["time"][-1] if res["success"] else np.nan,
                "avg_t_solve": np.mean(res["solver_times"]),
                "max_t_solve": np.max(res["solver_times"])
            })
            
    # Save overall summary table
    summary_df = pd.DataFrame(summary_data)
    summary_csv = results_dir / "experiment_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"All experiments completed. Data saved to {results_dir}")

if __name__ == "__main__":
    main()
