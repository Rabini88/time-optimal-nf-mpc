import sys
import numpy as np
import time

sys.stdout.reconfigure(line_buffering=True)
from experiments.sitl.run_experiments_suite import run_single_experiment

Obst_n = np.array([
    [0.0, 0.0, 5.5],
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

print('Running N=24, seed=0...')
res = run_single_experiment(24, 0, Obst_n, start_pos, final_target)

print('Success:', res['success'])
print('Mean t_solve:', np.mean(res['solver_times']))
print('Max t_solve:', np.max(res['solver_times']))
print('Nav time:', res['time'][-1] if len(res['time']) > 0 else -1)

np.save('traj_baseline.npy', res['pos'])
print('Baseline trajectory saved.')
