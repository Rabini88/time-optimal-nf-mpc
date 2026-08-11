"""
gen_clfcbf_traj.py -- generate and cache the CLF-CBF-QP point-mass trajectory for the
A1 seven-obstacle world, so make_paper_figures.py can draw it in A1_trajectories_clfcbf.pdf
from a committed .npz (no re-run needed at figure time).

Why a standalone loop instead of closed_loop_harness.run_closed_loop_pointmass:
the CLF-CBF-QP competitor (clf_cbf_qp_method.CLFCBFQPMethod) needs cvxpy, which lives in
the light figure venv, whereas the harness module imports the full PyBullet/firmware stack
that the point-mass path never uses. This reproduces run_closed_loop_pointmass' integration
exactly -- constant-acceleration double integrator at 240 Hz, control held between 30 Hz
re-solves (mpc_every=8), |u|<=u_max saturation, ideal sensing -- on the same A1 config
(world D, N=20, seed=0, sim_steps=9000). Deterministic: re-running reproduces the trajectory.

Run once (venv with cvxpy):
    .venv/Scripts/python.exe experiments/sitl/gen_clfcbf_traj.py
"""
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.ground_truth.generate_section5_figures import CONFIGS
from experiments.ground_truth.python_time_opt_ground_truth import TimeOptimalNFGroundTruth
from experiments.sitl.clf_cbf_qp_method import CLFCBFQPMethod

# constants mirrored from closed_loop_harness / run_paper (A1 point-mass matrix)
Z = 0.5
SIM_FREQ = 240.0
MPC_EVERY = 8          # 30 Hz re-solve (240/8), matches run_paper
SIM_STEPS = 9000
N, SEED = 20, 0        # baselines run at REP_N=20, seed 0; CLF-CBF-QP is reactive (N ignored)
U_MAX = 1.0

WORLD = CONFIGS["D"]
OUT = REPO / "results/paper_30hz/A1_matrix/traj/CLFCBF_N20.npz"


def run_pointmass(method, world):
    """Gym-free copy of closed_loop_harness.run_closed_loop_pointmass' integration path."""
    dt = 1.0 / SIM_FREQ
    start_pos = np.array([world["start"][0], world["start"][1], Z])
    target_pos = np.array([world["target"][0], world["target"][1], Z, 0.0, 0.0, 0.0])
    gt = TimeOptimalNFGroundTruth(world["start"], world["target"], world["Obst"],
                                  u_max=1.0, v_max=2.0, k_nav=float(world.get("k_nav", 4.0)))
    method.warmup()
    p, v = start_pos.copy(), np.zeros(3)
    acc_cmd = np.zeros(3)
    success = False
    L = {k: [] for k in ("t", "true_pos", "u_cmd", "t_solve", "phi")}
    for step in range(SIM_STEPS):
        true_pos, true_vel = p.copy(), v.copy()
        mpc_state = np.concatenate([true_pos, true_vel])
        dist = np.linalg.norm(true_pos - target_pos[0:3]); vn = np.linalg.norm(true_vel)
        is_tick = (step % MPC_EVERY == 0)
        if is_tick and dist < 0.15 and vn < 0.1:
            success = True
            break
        t_solve = np.nan
        if is_tick:
            acc_cmd = method.command(mpc_state, step / SIM_FREQ, step)
            t_solve = getattr(method, "t_solve_last", np.nan)
        acc = np.asarray(acc_cmd, float); an = np.linalg.norm(acc)
        if an > U_MAX:
            acc = acc * (U_MAX / an)
        p = p + v * dt + 0.5 * acc * dt * dt
        v = v + acc * dt
        L["t"].append(step / SIM_FREQ); L["true_pos"].append(true_pos.copy())
        L["u_cmd"].append(np.asarray(acc_cmd, float).copy()); L["t_solve"].append(t_solve)
        L["phi"].append(float(gt.phi_expr(true_pos[0:2])))
    out = {k: np.array(val) for k, val in L.items()}
    out["success"] = success
    out["nav_time"] = float(out["t"][-1]) if success else np.nan
    out["max_phi"] = float(np.max(out["phi"]))
    out["start"] = start_pos
    out["target"] = target_pos
    out["Obst"] = np.asarray(world["Obst"])
    return out


def main():
    method = CLFCBFQPMethod(N, WORLD)
    out = run_pointmass(method, WORLD)
    print(f"CLF-CBF-QP: success={out['success']} nav_time={out['nav_time']} "
          f"traj={out['true_pos'].shape} max_phi={out['max_phi']:.4f} "
          f"n_solve_fail={getattr(method, 'n_solve_fail', 0)}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, true_pos=out["true_pos"], u_cmd=out["u_cmd"], phi=out["phi"],
                        t=out["t"], t_solve=out["t_solve"], Obst=out["Obst"],
                        start=out["start"], target=out["target"], nav_time=out["nav_time"],
                        success=out["success"], max_phi=out["max_phi"])
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
