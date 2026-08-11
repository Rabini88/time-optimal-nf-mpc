"""S4 / G5a diagnostic figure: A*+MPC decoupled baseline on the canonical world.

Panels:
  (1) world (obstacles + outer boundary), A* path, collision-safe smoothed
      reference, and the executed ideal + SITL trajectories;
  (2) D9 time-optimal speed profile v(s) with the curvature/speed ceiling;
  (3) realized ||u|| of the D9 reference vs u_max (feasibility);
  (4) phi_k along the executed paths vs time (D8, reporting only) with phi=1.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.sitl.closed_loop_harness import WORLD
from experiments.sitl.astar_mpc_method import AStarMPCMethod

RES = Path(__file__).resolve().parents[2] / "results" / "s4_g5a"


def main():
    m = AStarMPCMethod(N=20, world=WORLD)
    Obst = WORLD["Obst"]
    prof = m.profile
    s, v, vceil = prof["s"], prof["v"], prof["v_ceil"]
    dvds = np.gradient(v, s)
    u_mag = np.sqrt((v * dvds) ** 2 + (v * v * prof["kappa"]) ** 2)

    ideal = np.load(RES / "astar_ideal_N20_seed0.npz", allow_pickle=True)
    sitl = np.load(RES / "astar_sitl_N20_seed0.npz", allow_pickle=True)

    fig, ax = plt.subplots(2, 2, figsize=(12, 10))

    # (1) world + paths
    a = ax[0, 0]
    th = np.linspace(0, 2 * np.pi, 100)
    a.plot(Obst[0, 0] + Obst[0, 2] * np.cos(th), Obst[0, 1] + Obst[0, 2] * np.sin(th),
           "k-", lw=1.0, label="outer boundary")
    for i in range(1, Obst.shape[0]):
        a.add_patch(plt.Circle(Obst[i, :2], Obst[i, 2], color="0.6", alpha=0.7))
    a.plot(m.astar_path[:, 0], m.astar_path[:, 1], ":", color="tab:orange", lw=1.0, label="A* grid path")
    a.plot(m.smooth_xy[:, 0], m.smooth_xy[:, 1], "--", color="tab:green", lw=1.5, label="D9 reference (smoothed)")
    a.plot(ideal["true_pos"][:, 0], ideal["true_pos"][:, 1], "-", color="tab:blue", lw=1.5, label="executed (ideal)")
    a.plot(sitl["true_pos"][:, 0], sitl["true_pos"][:, 1], "-", color="tab:red", lw=1.0, alpha=0.8, label="executed (SITL)")
    a.plot(*WORLD["start"], "ks", ms=8); a.plot(*WORLD["target"], "k*", ms=14)
    a.set_aspect("equal"); a.set_title("A*+MPC: planner-provided safety (obstacle-blind tracker)")
    a.set_xlabel("x [m]"); a.set_ylabel("y [m]"); a.legend(fontsize=8, loc="lower right")

    # (2) speed profile
    a = ax[0, 1]
    a.plot(s, vceil, "--", color="0.5", label=r"ceiling $\min(\nu_{max},\sqrt{u_{max}/\kappa})$")
    a.plot(s, v, "-", color="tab:green", lw=1.5, label="D9 speed $v(s)$")
    a.axhline(WORLD["v_max"], color="tab:red", ls=":", label=r"$\nu_{max}$")
    a.set_xlabel("arc length s [m]"); a.set_ylabel("speed [m/s]")
    a.set_title(f"D9 time-optimal speed profile (T={prof['total_time']:.2f}s)"); a.legend(fontsize=8)

    # (3) realized control feasibility
    a = ax[1, 0]
    a.plot(s, u_mag, "-", color="tab:purple", lw=1.2, label=r"reference $\|u\|$")
    a.axhline(WORLD["u_max"], color="tab:red", ls=":", label=r"$u_{max}$")
    a.set_xlabel("arc length s [m]"); a.set_ylabel(r"$\|u\|$ [m/s$^2$]")
    a.set_title(f"D9 reference acceleration (max={u_mag.max():.3f} ≤ u_max)"); a.legend(fontsize=8)

    # (4) phi_k traces
    a = ax[1, 1]
    a.plot(ideal["t"], ideal["phi"], "-", color="tab:blue", lw=1.2, label="ideal")
    a.plot(sitl["t"], sitl["phi"], "-", color="tab:red", lw=1.0, alpha=0.8, label="SITL")
    a.axhline(1.0, color="k", ls="--", label=r"$\phi_k=1$ (boundary)")
    a.set_xlabel("time [s]"); a.set_ylabel(r"$\phi_k$ (executed, reporting only)")
    a.set_title(f"Safety log: max $\\phi_k$ ideal={float(ideal['max_phi']):.4f}, "
                f"SITL={float(sitl['max_phi']):.4f}"); a.legend(fontsize=8)

    fig.suptitle("S4 / G5a — A*+MPC decoupled baseline (CONFIGS[\"D\"], N=20, seed 0)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out = RES / "s4_g5a_diagnostic.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
