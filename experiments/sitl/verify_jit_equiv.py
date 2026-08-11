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

print('Running N=24, seed=0 with JIT...')
res = run_single_experiment(24, 0, Obst_n, start_pos, final_target)

print('Success:', res['success'])
print('Mean t_solve:', np.mean(res['solver_times']))
print('Max t_solve:', np.max(res['solver_times']))
print('Nav time:', res['time'][-1] if len(res['time']) > 0 else -1)

pos_jit = res['pos']
pos_baseline = np.load('traj_baseline.npy')

if pos_jit.shape != pos_baseline.shape:
    print('Shape mismatch!', pos_jit.shape, pos_baseline.shape)
else:
    diff = np.max(np.abs(pos_jit - pos_baseline))
    print(f'Max absolute difference in trajectories: {diff}')
    if diff < 1e-6:
        print('Equivalence check PASSED.')
    else:
        print('Equivalence check FAILED.')
