"""
M4.6 Phase A figure generation (consumes the .npz from run_mpc_sitl_mocap.py).

Produces, at paper quality (PNG + PDF):

INSPECTION GRAPHS (for the user's visual sign-off of the sensing model)
  inspect_trajectory      : true vs mocap vs estimator trajectory over obstacles
  inspect_mocap_vs_true   : noisy mocap position vs true position (per axis)
  inspect_ekf_vs_true_vel : estimator velocity vs true velocity (per axis)
  inspect_phi             : phi_k(true) trace with the phi=1 line, dropouts shaded
  inspect_u_xy            : commanded |u_xy| with the a_max line, dropouts shaded
  inspect_panel           : all of the above in one overview sheet

CANDIDATE SECTION 8 FIGURES (locks the design Phase B mass-produces)
  sec8_trajectory_overlay : realistic trace vs time-optimal optimum
  sec8_phi_safety         : phi_k safety margin
  sec8_control_primitives : control-input primitives u_x, u_y, |u|
"""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    "legend.framealpha": 0.9, "lines.linewidth": 1.8,
})

C_TRUE = "#1f77b4"
C_MOCAP = "#d62728"
C_EST = "#2ca02c"
C_OPT = "#7f3fbf"


def _save(fig, out_dir, name):
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.png/.pdf")


def _draw_obstacles(ax, Obst):
    ax.add_patch(Circle((Obst[0, 0], Obst[0, 1]), Obst[0, 2], color="k",
                        fill=False, lw=1.4))
    for i in range(1, Obst.shape[0]):
        ax.add_patch(Circle((Obst[i, 0], Obst[i, 1]), Obst[i, 2], edgecolor="k",
                            facecolor=(0.55, 0.55, 0.55), lw=1.2, zorder=3))


def _dropout_spans(t, dropout):
    """Yield (t_start, t_end) contiguous dropout intervals from a boolean array."""
    spans = []
    in_d = False
    for i, d in enumerate(dropout):
        if d and not in_d:
            t0 = t[i]; in_d = True
        elif not d and in_d:
            spans.append((t0, t[i])); in_d = False
    if in_d:
        spans.append((t0, t[-1]))
    return spans


def _shade_dropouts(ax, spans, label=True):
    for j, (a, b) in enumerate(spans):
        ax.axvspan(a, b, color="orange", alpha=0.18,
                   label=("mocap dropout" if (label and j == 0) else None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--opt-mat", default="data/optimal_trajectory_7obst.mat")
    ap.add_argument("--out-dir", default="results/m4p6_bench/wsl/figures")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = ("_" + args.tag) if args.tag else ""

    D = np.load(args.npz, allow_pickle=True)
    t = D["t"]
    true_pos, true_vel = D["true_pos"], D["true_vel"]
    mocap_pos, est_pos, est_vel = D["mocap_pos"], D["est_pos"], D["est_vel"]
    u_cmd, phi = D["u_cmd"], D["phi"]
    dropout = D["dropout"].astype(bool)
    Obst, target = D["Obst"], D["target"]
    cfg = json.loads(str(D["cfg_json"])) if "cfg_json" in D.files else {}
    spans = _dropout_spans(t, dropout)
    u_xy = np.linalg.norm(u_cmd[:, 0:2], axis=1)

    opt = scipy.io.loadmat(args.opt_mat)
    pos_opt = opt["pos_opt"]
    T_opt = float(np.ravel(opt["T_opt"])[0])

    axis_lbl = ["x", "y", "z"]

    # ---------------- INSPECTION GRAPHS ----------------
    print("Inspection graphs:")

    # 1) trajectory: true / mocap / estimator
    fig, ax = plt.subplots(figsize=(7, 7))
    _draw_obstacles(ax, Obst)
    mok = np.isfinite(mocap_pos[:, 0])
    ax.scatter(mocap_pos[mok, 0], mocap_pos[mok, 1], s=6, c=C_MOCAP, alpha=0.35,
               label="mocap (noisy)", zorder=4)
    ax.plot(est_pos[:, 0], est_pos[:, 1], "--", c=C_EST, label="estimator (MPC input)", zorder=6)
    ax.plot(true_pos[:, 0], true_pos[:, 1], "-", c=C_TRUE, label="true (PyBullet)", zorder=5)
    ax.scatter(*true_pos[0, :2], c="lime", marker="^", s=120, edgecolor="k", zorder=7, label="start")
    ax.scatter(target[0], target[1], c="magenta", marker="X", s=120, edgecolor="k", zorder=7, label="goal")
    ax.set_aspect("equal"); ax.set_xlim(-5.8, 5.8); ax.set_ylim(-5.8, 5.8)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title("Trajectory: true vs. mocap vs. estimator")
    ax.legend(loc="upper right", fontsize=8)
    _save(fig, out_dir, f"inspect_trajectory{tag}")

    # 2) mocap-noisy position vs true (per axis)
    fig, axs = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    for i in range(3):
        axs[i].plot(t, true_pos[:, i], c=C_TRUE, label="true")
        axs[i].scatter(t[mok], mocap_pos[mok, i], s=5, c=C_MOCAP, alpha=0.35, label="mocap")
        axs[i].plot(t, est_pos[:, i], "--", c=C_EST, lw=1.2, label="estimator")
        _shade_dropouts(axs[i], spans, label=(i == 0))
        axs[i].set_ylabel(f"{axis_lbl[i]} [m]")
    axs[0].legend(loc="upper right", ncol=4, fontsize=8)
    axs[-1].set_xlabel("time [s]")
    axs[0].set_title(f"Mocap-noisy position vs. true (sigma={cfg.get('sigma')} m, "
                     f"rate={cfg.get('rate_hz')} Hz, latency={cfg.get('latency_steps')} cyc)")
    _save(fig, out_dir, f"inspect_mocap_vs_true{tag}")

    # 3) EKF velocity vs true velocity (per axis)
    fig, axs = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    for i in range(3):
        axs[i].plot(t, true_vel[:, i], c=C_TRUE, label="true")
        axs[i].plot(t, est_vel[:, i], "--", c=C_EST, label="estimator (KF)")
        _shade_dropouts(axs[i], spans, label=(i == 0))
        axs[i].set_ylabel(f"v{axis_lbl[i]} [m/s]")
    axs[0].legend(loc="upper right", ncol=3, fontsize=8)
    axs[-1].set_xlabel("time [s]")
    axs[0].set_title("Estimator velocity vs. true velocity (KF supplies velocity to MPC)")
    _save(fig, out_dir, f"inspect_ekf_vs_true_vel{tag}")

    # 4) phi_k trace
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t, phi, c=C_TRUE, label=r"$\varphi_k$ (true position)")
    ax.axhline(1.0, color="r", ls="--", label=r"$\varphi_k=1$ (safety bound)")
    _shade_dropouts(ax, spans)
    ax.set_xlabel("time [s]"); ax.set_ylabel(r"$\varphi_k$")
    ax.set_ylim(0, max(1.05, float(np.nanmax(phi)) * 1.05))
    ax.set_title(rf"Navigation-function safety  (max $\varphi_k$={np.nanmax(phi):.3f})")
    ax.legend(loc="lower right", fontsize=9)
    _save(fig, out_dir, f"inspect_phi{tag}")

    # 5) |u_xy|
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t, u_xy, c=C_TRUE, label=r"$|u_{xy}|$")
    ax.axhline(1.0, color="purple", ls=":", label=r"$a_{max}=1$ m/s$^2$")
    _shade_dropouts(ax, spans)
    ax.set_xlabel("time [s]"); ax.set_ylabel(r"$|u_{xy}|$ [m/s$^2$]")
    ax.set_title("Commanded horizontal control magnitude")
    ax.legend(loc="upper right", fontsize=9)
    _save(fig, out_dir, f"inspect_u_xy{tag}")

    # 6) overview panel
    fig, axs = plt.subplots(2, 2, figsize=(15, 11))
    ax = axs[0, 0]
    _draw_obstacles(ax, Obst)
    ax.scatter(mocap_pos[mok, 0], mocap_pos[mok, 1], s=5, c=C_MOCAP, alpha=0.3, label="mocap")
    ax.plot(est_pos[:, 0], est_pos[:, 1], "--", c=C_EST, label="estimator")
    ax.plot(true_pos[:, 0], true_pos[:, 1], c=C_TRUE, label="true")
    ax.scatter(target[0], target[1], c="magenta", marker="X", s=90, edgecolor="k", zorder=7)
    ax.set_aspect("equal"); ax.set_xlim(-5.8, 5.8); ax.set_ylim(-5.8, 5.8)
    ax.set_title("Trajectory"); ax.legend(fontsize=8); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    ax = axs[0, 1]
    ax.plot(t, true_vel[:, 0], c=C_TRUE, label="true vx")
    ax.plot(t, est_vel[:, 0], "--", c=C_EST, label="est vx")
    ax.plot(t, true_vel[:, 1], c="#17becf", label="true vy")
    ax.plot(t, est_vel[:, 1], "--", c="#bcbd22", label="est vy")
    _shade_dropouts(ax, spans)
    ax.set_title("Estimator vs. true velocity"); ax.legend(fontsize=8, ncol=2)
    ax.set_xlabel("time [s]"); ax.set_ylabel("v [m/s]")

    ax = axs[1, 0]
    ax.plot(t, phi, c=C_TRUE, label=r"$\varphi_k$")
    ax.axhline(1.0, color="r", ls="--", label=r"$\varphi_k=1$")
    _shade_dropouts(ax, spans)
    ax.set_ylim(0, max(1.05, float(np.nanmax(phi)) * 1.05))
    ax.set_title(r"Safety $\varphi_k$"); ax.legend(fontsize=8)
    ax.set_xlabel("time [s]"); ax.set_ylabel(r"$\varphi_k$")

    ax = axs[1, 1]
    ax.plot(t, u_xy, c=C_TRUE, label=r"$|u_{xy}|$")
    ax.axhline(1.0, color="purple", ls=":", label=r"$a_{max}$")
    _shade_dropouts(ax, spans)
    ax.set_title("Control magnitude"); ax.legend(fontsize=8)
    ax.set_xlabel("time [s]"); ax.set_ylabel(r"$|u_{xy}|$ [m/s$^2$]")
    fig.suptitle(f"M4.6 realistic SITL inspection  (N={int(D['N'])}, seed={int(D['seed'])}, "
                 f"nav={float(D['nav_time']):.2f}s)", fontsize=13)
    _save(fig, out_dir, f"inspect_panel{tag}")

    # ---------------- CANDIDATE SECTION 8 FIGURES ----------------
    print("Candidate Section 8 figures:")

    # A) trajectory overlay vs optimum
    fig, ax = plt.subplots(figsize=(7, 7))
    _draw_obstacles(ax, Obst)
    ax.plot(pos_opt[:, 0], pos_opt[:, 1], "-", c=C_OPT, lw=2.4,
            label=f"time-optimal (T={T_opt:.2f} s)")
    ax.plot(true_pos[:, 0], true_pos[:, 1], "-", c=C_TRUE, lw=2.0,
            label=f"realistic SITL (nav={float(D['nav_time']):.2f} s)")
    ax.scatter(*true_pos[0, :2], c="lime", marker="^", s=130, edgecolor="k", zorder=7, label="start")
    ax.scatter(target[0], target[1], c="magenta", marker="X", s=130, edgecolor="k", zorder=7, label="goal")
    ax.set_aspect("equal"); ax.set_xlim(-5.8, 5.8); ax.set_ylim(-5.8, 5.8)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title("Realistic SITL trajectory vs. time-optimal ground truth")
    ax.legend(loc="upper right", fontsize=9)
    _save(fig, out_dir, f"sec8_trajectory_overlay{tag}")

    # B) phi_k safety
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, phi, c=C_TRUE, lw=2.0, label=r"$\varphi_k(x(t))$")
    ax.axhline(1.0, color="r", ls="--", lw=1.6, label=r"$\varphi_k = 1$")
    ax.fill_between(t, phi, 1.0, where=(phi <= 1.0), color=C_TRUE, alpha=0.08)
    ax.set_ylim(0, max(1.05, float(np.nanmax(phi)) * 1.05))
    ax.set_xlabel("time [s]"); ax.set_ylabel(r"$\varphi_k$")
    ax.set_title(rf"Navigation-function safety under realistic sensing (max $\varphi_k$={np.nanmax(phi):.3f})")
    ax.legend(loc="lower right", fontsize=9)
    _save(fig, out_dir, f"sec8_phi_safety{tag}")

    # C) control-input primitives
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, u_cmd[:, 0], c=C_TRUE, label=r"$u_x$")
    ax.plot(t, u_cmd[:, 1], c=C_MOCAP, label=r"$u_y$")
    ax.plot(t, u_xy, c="k", lw=1.0, alpha=0.7, label=r"$|u_{xy}|$")
    ax.axhline(1.0, color="purple", ls=":", lw=1.3)
    ax.axhline(-1.0, color="purple", ls=":", lw=1.3, label=r"$\pm a_{max}$")
    ax.set_ylim(-1.5, 1.5)
    ax.set_xlabel("Time [s]", fontsize=12)
    ax.set_ylabel(r"Control Acceleration [m/s$^2$]", fontsize=12)
    ax.set_title("Control-Input Primitives Approximating Optimal Bang-Bang", fontsize=13)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=10)
    _save(fig, out_dir, f"sec8_control_primitives{tag}")

    print(f"\nAll figures written to {out_dir}")
    print(f"max phi_k = {np.nanmax(phi):.4f} | nav_time = {float(D['nav_time']):.3f}s "
          f"| T_opt = {T_opt:.3f}s | success = {bool(D['success'])} "
          f"| final_true_dist = {float(D['final_true_dist']):.3f}m")


if __name__ == "__main__":
    main()
