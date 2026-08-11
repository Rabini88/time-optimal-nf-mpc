import sys
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import multiprocessing

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.stdout.reconfigure(line_buffering=True)

import os
os.environ["MPC_SOLVE_TIMEOUT"] = "5.0"

from experiments.sitl.run_mpc_sitl_mocap import run_realistic_flight




def generate_random_dropouts(seed, rng):
    # E.g., 2 dropouts per flight, duration 0.1 to 0.2 seconds each. Flight is ~7-10s.
    n_dropouts = rng.integers(1, 4)
    windows = []
    t_curr = 1.0
    for _ in range(n_dropouts):
        t_start = t_curr + rng.uniform(0.5, 2.0)
        t_end = t_start + rng.uniform(0.1, 0.2)
        windows.append((t_start, t_end))
        t_curr = t_end
    return windows

def main():
    print('Starting Realistic Mocap Experiment Suite (M4.6 Phase B)...')
    
    horizons = [12, 16, 20, 24, 28]
    seeds = list(range(10))
    
    results_dir = Path(__file__).resolve().parents[2] / 'results' / 'experiment_data_mocap'
    results_dir.mkdir(parents=True, exist_ok=True)
    
    summary_data = []
    
    for N in horizons:
        for seed in seeds + ['ideal']:
            print(f'\nRunning N={N}, seed={seed}...')
            
            if seed == 'ideal':
                cfg = {
                    'dropout_windows': [],
                    'sigma': 0.0,
                    'rate_hz': 120.0,
                    'latency_steps': 0,
                    'sigma_jerk': 0.0
                }
                actual_seed = 0
            else:
                rng = np.random.default_rng(seed + 1000)
                cfg = {
                    'dropout_windows': generate_random_dropouts(seed, rng),
                    'sigma': 0.001,
                    'rate_hz': 120.0,
                    'latency_steps': 2,
                    'sigma_jerk': 8.0
                }
                actual_seed = seed
            
            try:
                res = run_realistic_flight(N=N, seed=actual_seed, cfg=cfg, record=False, gui=False, verbose=False)
            except Exception as e:
                print(f"Error for N={N}, seed={seed}: {e}")
                res = {'success': False, 'nav_time': np.nan, 't_solve': np.array([np.nan]), 'phi': np.array([np.nan])}
            
            if 't' in res:
                npz_path = results_dir / f'flight_log_N{N}_seed{seed}.npz' 
                save = {k: v for k, v in res.items() if k not in ('recording_dir', 'cfg')}
                save['cfg_json'] = json.dumps(res['cfg'])
                np.savez_compressed(npz_path, **save)
            
            # Summary metrics
            t_solve = res['t_solve']
            t_solve_valid = t_solve[~np.isnan(t_solve)]
            
            summary_data.append({
                'N': N,
                'seed': seed,
                'success': res['success'],
                'nav_time': res['nav_time'] if res['success'] else np.nan,
                'avg_t_solve': float(np.mean(t_solve_valid)) if len(t_solve_valid) else np.nan,
                'max_t_solve': float(np.max(t_solve_valid)) if len(t_solve_valid) else np.nan,
                'max_phi': float(np.nanmax(res['phi']))
            })
            print(f"Done N={N}, seed={seed}: success={res['success']} nav={res['nav_time']:.2f}s max_phi={summary_data[-1]['max_phi']:.3f}")
            
    summary_df = pd.DataFrame(summary_data)
    summary_csv = results_dir / 'experiment_summary.csv'
    summary_df.to_csv(summary_csv, index=False)
    
    # Write README provenance
    readme = results_dir / 'README.md'
    with open(readme, 'w') as f:
        f.write('# Realistic Mocap SITL Dataset (M4.6 Phase B)\n')
        f.write('Generated with ImuFusedConstantAccelKF\n')
        f.write('- Mocap rate: 120Hz, noise sigma: 1mm, latency: 2 ticks\n')
        f.write('- IMU: 240Hz, BMI088 noise\n')
        f.write('- Dropouts: random per seed (1-3 dropouts of 0.1-0.4s each)\n')
        f.write('- CPU: i9-13900HX (WSL)\n')
        
    print(f'All experiments completed. Data saved to {results_dir}')

if __name__ == '__main__':
    main()
