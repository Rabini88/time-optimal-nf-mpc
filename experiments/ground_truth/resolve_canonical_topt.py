"""
S1 (M5.6) -- Re-solve and LOCK the open-loop time-optimal time T_opt of the
canonical 7-obstacle world under the locked norm+speed ZOH model.

Canonical world = CONFIGS["D"] in generate_section5_figures.py (== spec 04c
section 2 obstacle table): outer r0=5.5, 7 internal discs (O2 enlarged to
r=1.4), start (-4,-3), target (3.5,3.5), u_max=1, v_max=2, k=4.

This driver:
  * re-solves with the multi-start homotopy in TimeOptimalNFGroundTruth,
  * runs an N-refinement (N = 100, 200, 400) to expose discretization
    sensitivity (the suspected 7.70 vs 7.95 source),
  * verifies max phi_k <= 1 and at-rest endpoints,
  * classifies primitives (reuses the section-5 classifier),
  * saves the locked N=200 trajectory to data/optimal_trajectory_7obst_canonical.mat,
  * prints a JSON summary the agent folds into the reconciliation note + log.
"""

import os
import sys
import json
import time
import platform
import subprocess

import numpy as np
import scipy.io

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, _HERE)

from python_time_opt_ground_truth import TimeOptimalNFGroundTruth  # noqa: E402
import generate_section5_figures as g5  # noqa: E402
import casadi as ca  # noqa: E402

CFG = g5.CONFIGS["D"]
N_LOCK = 200
N_SWEEP = [100, 200, 400]


def cpu_model():
    try:
        out = subprocess.check_output(["lscpu"], text=True)
        for line in out.splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def solve_at(N):
    solver = TimeOptimalNFGroundTruth(
        CFG["start"], CFG["target"], CFG["Obst"],
        u_max=CFG["u_max"], v_max=CFG["v_max"], k_nav=CFG["k_nav"], N=N,
    )
    t0 = time.time()
    res = solver.solve(verbose=False)
    wall = time.time() - t0

    P, V, U, t = res["P"], res["V"], res["U"], res["time_grid"]
    v0 = float(np.linalg.norm(V[:, 0]))
    vT = float(np.linalg.norm(V[:, -1]))
    labels, phi, speed = g5.classify(P, V, CFG["Obst"], CFG["k_nav"],
                                     CFG["u_max"], CFG["v_max"])
    counts = {p: int(np.sum(labels == p)) for p in g5.PRIM_COLORS}
    return solver, res, dict(
        N=N, T=float(res["T"]), phi_max=float(res["phi_max"]),
        v_start=v0, v_target=vT, success=bool(res["success"]),
        start_name=res["start_name"], wall_s=round(wall, 1), counts=counts,
    )


def main():
    print("=" * 64)
    print("S1: re-solving CANONICAL world (CONFIGS['D']) T_opt")
    print("=" * 64)
    rho = CFG["v_max"] ** 2 / CFG["u_max"]
    print(f"  start={CFG['start']} target={CFG['target']}")
    print(f"  u_max={CFG['u_max']} v_max={CFG['v_max']} k_nav={CFG['k_nav']} rho={rho}")
    print(f"  obstacles (incl. outer): {CFG['Obst'].shape[0]}")
    print(f"  T_expected annotation in code: {CFG['T_expected']}")

    sweep = []
    keep = {}
    for N in N_SWEEP:
        print(f"\n--- N = {N} ---")
        solver, res, row = solve_at(N)
        print(f"  T={row['T']:.4f}s  max_phi={row['phi_max']:.4f}  "
              f"v_start={row['v_start']:.2e}  v_target={row['v_target']:.2e}  "
              f"warm={row['start_name']}  wall={row['wall_s']}s")
        print(f"  primitive counts: {row['counts']}")
        sweep.append(row)
        if N == N_LOCK:
            keep = dict(solver=solver, res=res, row=row)

    # ---- save locked N=200 trajectory ----
    res = keep["res"]
    out = os.path.join(_ROOT, "data", "optimal_trajectory_7obst_canonical.mat")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    acc = np.vstack([res["U"].T, res["U"].T[-1]])
    scipy.io.savemat(out, {
        "pos_opt": res["P"].T, "vel_opt": res["V"].T, "acc_opt": acc,
        "t": res["time_grid"].reshape(-1, 1), "T_opt": res["T"],
        "Obst": CFG["Obst"], "k_nav": CFG["k_nav"],
        "v_max": CFG["v_max"], "u_max": CFG["u_max"],
        "N": N_LOCK, "margin": keep["solver"].margin,
        "start": np.asarray(CFG["start"], float),
        "target": np.asarray(CFG["target"], float),
        "phi_max": res["phi_max"], "phi": res["phi"].reshape(-1, 1),
    })
    print(f"\nSaved locked trajectory -> {out}")

    summary = dict(
        world="canonical_7obst (CONFIGS['D'] == spec 04c sec2)",
        locked_N=N_LOCK,
        T_opt_locked=round(sweep[N_SWEEP.index(N_LOCK)]["T"], 4),
        margin=keep["solver"].margin,
        sweep=sweep,
        casadi_version=ca.__version__,
        numpy_version=np.__version__,
        cpu=cpu_model(),
        platform=platform.platform(),
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        mat_path=os.path.relpath(out, _ROOT).replace("\\", "/"),
    )
    js = os.path.join(_HERE, "canonical_topt_summary.json")
    with open(js, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary -> {js}")
    print("\nJSON_SUMMARY_BEGIN")
    print(json.dumps(summary, indent=2))
    print("JSON_SUMMARY_END")


if __name__ == "__main__":
    main()
