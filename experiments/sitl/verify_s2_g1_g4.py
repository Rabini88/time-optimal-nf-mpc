import sys
from pathlib import Path
import numpy as np
import scipy.io
import csv
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.sitl.closed_loop_harness import run_closed_loop, NFMPCMethod, WORLD, T_OPT_LOCKED, is_in_obstacle
from experiments.ground_truth.python_time_opt_ground_truth import TimeOptimalNFGroundTruth

def run_g1():
    print("Running G1: idealized NF-MPC on canonical world")
    
    results_dir = Path(__file__).resolve().parents[2] / 'results' / 's2_g1_g4'
    results_dir.mkdir(parents=True, exist_ok=True)
    
    summary_data = []
    horizons = [12, 16, 20, 24, 28]
    seed = 0
    
    for N in horizons:
        print(f"Running N={N}")
        res = run_closed_loop(NFMPCMethod, channel="ideal", N=N, seed=seed)
        
        true_pos = res['true_pos']
        max_abs_x = np.max(np.abs(true_pos[:, 0]))
        threads_corridor = max_abs_x < 4.5  # start is at x=-4.0, target is at x=3.5
        
        summary_data.append({
            'method': res['method'],
            'channel': res['channel'],
            'N': res['N'],
            'seed': res['seed'],
            'success': res['success'],
            'collision': res['collision'],
            'nav_time': res['nav_time'],
            'max_phi': res['max_phi'],
            'phi_violation': res['phi_violation'],
            'gap_vs_topt': res['gap_vs_topt'],
            'max_abs_x': max_abs_x,
            'threads_corridor': threads_corridor,
            't_solve_median_ms': res['t_solve_median_ms'],
            't_solve_p99_ms': res['t_solve_p99_ms'],
            't_solve_max_ms': res['t_solve_max_ms'],
            'pct_over_20p8ms': res['pct_over_20p8ms'],
            'n_solve_fail': res['n_solve_fail']
        })
        
        gap_pct = (res['gap_vs_topt'] * 100) if not np.isnan(res['gap_vs_topt']) else np.nan
        print(f"  success={res['success']}, collision={res['collision']}, nav_time={res['nav_time']:.2f}s, max_phi={res['max_phi']:.4f}, gap={gap_pct:.1f}%, threads={threads_corridor}")
        
        npz_path = results_dir / f"g1_ideal_N{N}.npz"
        save = {k: v for k, v in res.items() if k not in ('recording_dir', 'cfg')}
        save['cfg_json'] = json.dumps(res.get('cfg', {}))
        np.savez_compressed(npz_path, **save)
        
    if summary_data:
        keys = summary_data[0].keys()
        with open(results_dir / 'g1_summary.csv', 'w', newline='') as f:
            dict_writer = csv.DictWriter(f, fieldnames=keys)
            dict_writer.writeheader()
            dict_writer.writerows(summary_data)
    
    with open(results_dir / 'README.md', 'w') as f:
        f.write("# S2 (G1 + G4) Verification Results\n\n")
        f.write("Canonical world (`CONFIGS[\"D\"]`), k=4.\n")
        f.write(f"T_opt locked: {T_OPT_LOCKED} s.\n")
        
    print("G1 checks complete.")

def run_g4():
    print("Running G4: safe/unsafe phi_k verification")
    
    gt_solver = TimeOptimalNFGroundTruth(WORLD["start"], WORLD["target"], WORLD["Obst"],
                                  u_max=1.0, v_max=2.0, k_nav=4.0)
    
    mat_path = Path(__file__).resolve().parents[2] / 'data' / 'optimal_trajectory_7obst_canonical.mat'
    if mat_path.exists():
        data = scipy.io.loadmat(str(mat_path))
        pos_opt = data['pos_opt'].T  # shape (2, T)
        
        phi = gt_solver.phi_along(pos_opt)
        max_phi = np.max(phi)
        print(f"G4-safe max_phi = {max_phi:.4f} (expected ~0.9875)")
        assert max_phi < 1.0 + 1e-3, f"Safe trajectory flagged as unsafe! {max_phi}"
    else:
        print(f"Could not find S1 optimum at {mat_path}. Skipping G4-safe optimum load.")
        
    # G4-unsafe
    # O2 is at (2.0, 2.0) with r=1.4
    start = WORLD["start"]
    # line from start to O2 center
    t = np.linspace(0, 1, 100)
    p_x = start[0] + t * (2.0 - start[0])
    p_y = start[1] + t * (2.0 - start[1])
    P = np.vstack((p_x, p_y))
    
    phi_unsafe = gt_solver.phi_along(P)
    max_phi_unsafe = np.max(phi_unsafe)
    
    # Check collision
    coll = [is_in_obstacle(P[:, i], WORLD["Obst"]) for i in range(P.shape[1])]
    
    print(f"G4-unsafe max_phi = {max_phi_unsafe:.4f} (expected > 1)")
    print(f"G4-unsafe collision = {any(coll)}")
    assert max_phi_unsafe > 1.0 + 1e-3, f"Unsafe trajectory not flagged! {max_phi_unsafe}"
    assert any(coll), "Collision not detected!"

if __name__ == '__main__':
    run_g4()
    run_g1()
