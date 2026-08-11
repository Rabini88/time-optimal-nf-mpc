"""S5 / G5b diagnostic figure: SST*+MPC decoupled baseline on the canonical world.

Panels:
  (1) world + SST* best/median plans + executed ideal trajectories;
  (2) planned speed |nu|(t) for best & median (SST* plans are time-suboptimal);
  (3) control feedforward |u_ff|(t) for the best plan vs u_max (ZOH);
  (4) phi_k along the executed paths vs time (D8, reporting only) with phi=1.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from experiments.sitl.closed_loop_harness import WORLD, T_OPT_LOCKED
from src.controllers.sst_planner import SSTPlan

RES = REPO / "results" / "s5_g5b"
PLANS = RES / "plans"


def main():
    Obst = WORLD["Obst"]
    best = SSTPlan.load(str(PLANS / "sst_best.npz"))
    median = SSTPlan.load(str(PLANS / "sst_median.npz"))
    eb = np.load(RES / "sst_best_ideal_N20_seed0.npz", allow_pickle=True)
    em = np.load(RES / "sst_median_ideal_N20_seed0.npz", allow_pickle=True)

    fig, ax = plt.subplots(2, 2, figsize=(12, 10))

    # (1) world + plans + executed
    a = ax[0, 0]
    th = np.linspace(0, 2 * np.pi, 100)
    a.plot(Obst[0, 0] + Obst[0, 2] * np.cos(th), Obst[0, 1] + Obst[0, 2] * np.sin(th), "k-", lw=1.0)
    for i in range(1, Obst.shape[0]):
        a.add_patch(plt.Circle(Obst[i, :2], Obst[i, 2], color="0.6", alpha=0.7))
    a.plot(best.pos[:, 0], best.pos[:, 1], "--", color="tab:green", lw=1.5, label=f"SST* best plan (T={best.T:.1f}s)")
    a.plot(median.pos[:, 0], median.pos[:, 1], "--", color="tab:orange", lw=1.5, label=f"SST* median plan (T={median.T:.1f}s)")
    a.plot(eb["true_pos"][:, 0], eb["true_pos"][:, 1], "-", color="tab:blue", lw=1.2, label="executed best (ideal)")
    a.plot(em["true_pos"][:, 0], em["true_pos"][:, 1], "-", color="tab:red", lw=1.0, alpha=0.8, label="executed median (ideal)")
    a.plot(*WORLD["start"], "ks", ms=8); a.plot(*WORLD["target"], "k*", ms=14)
    a.set_aspect("equal"); a.set_xlabel("x [m]"); a.set_ylabel("y [m]")
    a.set_title("SST*+MPC: planner-provided safety (obstacle-blind tracker)"); a.legend(fontsize=8, loc="lower right")

    # (2) planned speed
    a = ax[0, 1]
    a.plot(best.t, np.linalg.norm(best.vel, axis=1), "-", color="tab:green", label="best plan |ν|")
    a.plot(median.t, np.linalg.norm(median.vel, axis=1), "-", color="tab:orange", label="median plan |ν|")
    a.axhline(WORLD["v_max"], color="tab:red", ls=":", label=r"$\nu_{max}$")
    a.set_xlabel("plan time [s]"); a.set_ylabel("speed [m/s]")
    a.set_title("SST* planned speed (time-suboptimal)"); a.legend(fontsize=8)

    # (3) control feedforward (best)
    a = ax[1, 0]
    a.plot(best.t, np.linalg.norm(best.uff, axis=1), "-", color="tab:purple", lw=1.0, label=r"best plan $\|u_{ff}\|$")
    a.axhline(WORLD["u_max"], color="tab:red", ls=":", label=r"$u_{max}$")
    a.set_xlabel("plan time [s]"); a.set_ylabel(r"$\|u_{ff}\|$ [m/s$^2$]")
    a.set_title("SST* control feedforward (ZOH, fed to the D4 tracker)"); a.legend(fontsize=8)

    # (4) phi_k executed
    a = ax[1, 1]
    a.plot(eb["t"], eb["phi"], "-", color="tab:blue", lw=1.2, label=f"best (max {float(eb['max_phi']):.3f})")
    a.plot(em["t"], em["phi"], "-", color="tab:red", lw=1.0, alpha=0.8, label=f"median (max {float(em['max_phi']):.3f})")
    a.axhline(1.0, color="k", ls="--", label=r"$\phi_k=1$ (boundary)")
    a.set_xlabel("time [s]"); a.set_ylabel(r"$\phi_k$ (executed, reporting only)")
    a.set_title("Safety log: φ_k < 1 (no collision)"); a.legend(fontsize=8)

    fig.suptitle(f"S5 / G5b — SST*+MPC decoupled baseline (CONFIGS[\"D\"], N=20, seed 0; T_opt={T_OPT_LOCKED:.2f}s)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out = RES / "s5_g5b_diagnostic.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
