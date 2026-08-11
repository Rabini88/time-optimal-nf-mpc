"""
make_sec8_figures.py -- Section 8 (SITL) publication figures, built to the same
standard as the Section 7 A1 figures in make_paper_figures.py.

Representative run = N=16, seed 4 (near-median flight, clean control, three
well-spread dropouts).
  sitl_traj       : mean of the 10 seeds (dots, on top) + seed 4 + optimum, over phi_k contours
  sitl_control    : seed 4 commanded u_x, u_y, |u| (Sec 7 palette) vs optimal, dropouts shaded
  sitl_phi        : seed 4 phi_k(t) with the phi_k=1 safety line and dropouts shaded
  sitl_state_pos  : seed 4 estimated vs true position (x, y), dropouts shaded   (needs *_LOGGED.npz)
  sitl_state_vel  : seed 4 estimated vs true velocity (nu_x, nu_y), dropouts shaded (needs *_LOGGED.npz)
"""
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

REPO = Path(__file__).resolve().parents[2]
# PAPER_HIFI=1 -> read the higher-fidelity trajectories so the Sec8_SITL figures
# reflect the hi-fi run. The GT optimum is world-identical (same world D, k, T_opt),
# so it is reused from the base results.
HIFI = os.environ.get("PAPER_HIFI", "").strip().lower() not in ("", "0", "false", "no")
_BASE = "results/paper_30hz_hifi" if HIFI else "results/paper_30hz"
TRAJ = REPO / _BASE / "B1_sitl/traj"
GO = REPO / "results/paper_30hz/gt_optima/canonical.npz"
FIGS = REPO / "docs/MPC_Paper_IEEE_Trans_Format/Figures/Sec8_SITL"
FIGS.mkdir(parents=True, exist_ok=True)
K_NAV = 4.0
SEEDS = list(range(10))
REP = 4
TRUE_C, EST_C = "#1f77b4", "#d62728"

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6, "lines.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5,
})
DROP = "#ffb066"


def gen_dropouts(seed):
    rng = np.random.default_rng(seed + 1000)
    wins = []
    for _ in range(int(rng.integers(1, 4))):
        t0 = float(rng.uniform(1.0, 8.0))
        wins.append([t0, t0 + float(rng.uniform(0.1, 0.2))])
    return sorted(wins)


def phi_k(pts, Obst, target, k):
    pts = np.asarray(pts, float); tgt = np.asarray(target, float)[:2]
    gamma = np.sum((pts - tgt) ** 2, axis=-1)
    beta = Obst[0, 2] ** 2 - np.sum((pts - Obst[0, :2]) ** 2, axis=-1)
    for i in range(1, len(Obst)):
        beta = beta * (np.sum((pts - Obst[i, :2]) ** 2, axis=-1) - Obst[i, 2] ** 2)
    return gamma / np.maximum(gamma ** k + beta, 1e-12) ** (1.0 / k)


def shade_dropouts(ax, wins, label=True, color=DROP, alpha=0.5):
    for j, (a, b) in enumerate(wins):
        ax.axvspan(a, b, color=color, alpha=alpha, lw=0, zorder=0,
                   label="measurement dropout" if (label and j == 0) else None)


def _load(seed):
    return np.load(TRAJ / f"NFMPC_N16_seed{seed}.npz", allow_pickle=True)


def _logged():
    p = TRAJ / "NFMPC_N16_seed4_LOGGED.npz"
    return np.load(p, allow_pickle=True) if p.exists() else None


def _resample(p, K=400):
    n = len(p); u = np.linspace(0, 1, n); ug = np.linspace(0, 1, K)
    return np.stack([np.interp(ug, u, p[:, 0]), np.interp(ug, u, p[:, 1])], axis=1)


def fig_traj():
    go = np.load(GO, allow_pickle=True)
    rep = _load(REP)
    Obst = np.asarray(rep["Obst"]); R = Obst[0, 2]
    start = np.asarray(rep["start"])[:2]; target = np.asarray(rep["target"])[:2]
    opt = np.asarray(go["P"])
    mean_path = np.mean([_resample(_load(s)["true_pos"][:, :2]) for s in SEEDS], axis=0)

    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    xr = np.linspace(-R - 0.5, R + 0.5, 200); X, Y = np.meshgrid(xr, xr)
    Z = phi_k(np.stack([X, Y], axis=-1), Obst, target, K_NAV)
    lv = np.concatenate([np.arange(0, 0.011, 0.001), [0.015], np.arange(0.02, 0.981, 0.01),
                         [0.985], np.arange(0.99, 1.001, 0.001)])
    ax.contour(X, Y, Z, levels=lv, cmap="jet", linewidths=0.35, linestyles=":")
    ax.contour(X, Y, Z, levels=[1 - 1e-4], colors="k", linestyles="--", linewidths=1.2)
    ax.add_patch(Circle(Obst[0, :2], R, color="k", fill=False, lw=1.2))
    for i in range(1, len(Obst)):
        ax.add_patch(Circle(Obst[i, :2], Obst[i, 2], ec="k", fc="#b0b0b0", lw=1.0, zorder=5))
        ax.text(Obst[i, 0], Obst[i, 1], rf"$O_{{{i}}}$", fontsize=7, ha="center", va="center", zorder=6)
    ax.plot(opt[0], opt[1], "--", color="k", lw=1.6, label="time-optimal", zorder=8)
    ax.plot(rep["true_pos"][:, 0], rep["true_pos"][:, 1], "-", color="#ff7f0e", lw=2.4,
            label="representative run", zorder=9)
    ax.plot(mean_path[:, 0], mean_path[:, 1], ".", color="#1f77b4", ms=5,
            markevery=10, label="mean (10 runs)", zorder=12)
    ax.plot(*start, "k*", ms=11, zorder=13, clip_on=False)
    ax.plot(*target, "*", color="#2ca02c", ms=11, zorder=13, clip_on=False)
    # Endpoint labels matching the paper's notation (x_S start, x_T target), hugging each
    # marker; light bbox keeps them legible over the contour field.
    _lb = dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7)
    ax.annotate(r"$\mathbf{x}_S$", start,  textcoords="offset points", xytext=(-6, 0),
                ha="right", va="center", fontsize=8, zorder=14, bbox=_lb)
    ax.annotate(r"$\mathbf{x}_T$", target, textcoords="offset points", xytext=(5, 4),
                ha="left", va="bottom", fontsize=8, zorder=14, bbox=_lb)
    ax.set_xlim(-R - 0.5, R + 0.5); ax.set_ylim(-R - 0.5, R + 0.5); ax.set_aspect("equal")
    ax.set_xlabel("$x$ [m]"); ax.set_ylabel("$y$ [m]")
    ax.legend(loc="lower right", framealpha=0.9, borderpad=0.4)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"sitl_traj.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_control():
    d = _load(REP); t = np.asarray(d["t"]); u = np.asarray(d["u_cmd"])
    go = np.load(GO, allow_pickle=True); U = np.asarray(go["U"]); T = float(go["T"])
    to = np.linspace(0.0, T, U.shape[1], endpoint=False)
    wins = gen_dropouts(REP); u_max = 1.0
    BLU, ORA = "#5aa0d6", "#ffab5e"
    DBLU, DORA = "#0d3b66", "#b35900"
    xmax = max(float(t[-1]), T)
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    shade_dropouts(ax, wins, color="0.75", alpha=0.6)
    ax.axhline(u_max, color="0.6", ls=":", lw=0.7); ax.axhline(-u_max, color="0.6", ls=":", lw=0.7)
    ax.text(xmax, u_max, r"$\pm u_{\max}$", ha="right", va="bottom", color="0.5", fontsize=6)
    ax.plot(t, u[:, 0], "-", color=BLU, lw=1.1, label=r"$u_x$", zorder=5)
    ax.plot(t, u[:, 1], "-", color=ORA, lw=1.1, label=r"$u_y$", zorder=5)
    ax.plot(t, np.linalg.norm(u[:, :2], axis=1), "k-", lw=1.0, label=r"$\|u\|$", zorder=7)
    ax.plot(to, U[0], "--", color=DBLU, lw=1.2, drawstyle="steps-post", label=r"$u_x^*$", zorder=6)
    ax.plot(to, U[1], "--", color=DORA, lw=1.2, drawstyle="steps-post", label=r"$u_y^*$", zorder=6)
    ax.set_xlabel("$t$ [s]"); ax.set_ylabel(r"control [m/s$^2$]")
    ax.set_xlim(0, xmax); ax.set_ylim(-1.25, 1.7)
    ax.legend(loc="upper center", ncol=3, framealpha=0.9, borderpad=0.3,
              columnspacing=1.0, handlelength=1.5)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"sitl_control.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_phi():
    d = _load(REP); t = np.asarray(d["t"]); phi = np.asarray(d["phi"])
    wins = gen_dropouts(REP)
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    shade_dropouts(ax, wins)
    ax.axhline(1.0, color="#d62728", ls="--", lw=1.0)
    ax.text(t[-1], 1.0, r"$\varphi_k=1$", ha="right", va="bottom", color="#d62728", fontsize=6)
    ax.plot(t, phi, "-", color="#1f77b4", lw=1.2, label=r"$\varphi_k$", zorder=5)
    ax.set_xlabel("$t$ [s]"); ax.set_ylabel(r"$\varphi_k$")
    ax.set_xlim(0, t[-1]); ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left", framealpha=0.9, borderpad=0.3)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"sitl_phi.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_state():
    d = _logged()
    if d is None:
        print("  [skip] sitl_state: needs NFMPC_N16_seed4_LOGGED.npz"); return
    t = np.asarray(d["t"])
    pos_t, pos_e = np.asarray(d["true_pos"]), np.asarray(d["est_pos"])
    vel_t, vel_e = np.asarray(d["true_vel"]), np.asarray(d["est_vel"])
    wins = [list(w) for w in np.asarray(d["dropout_windows"])]
    XT, XE = "#08519c", "#6baed6"   # x: true (dark), estimate (light)
    YT, YE = "#006d2c", "#74c476"   # y: true (dark), estimate (light)
    ME = 5
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 4.0), sharex=True)

    shade_dropouts(ax1, wins, label=True)
    ax1.plot(t, pos_t[:, 0], "-", color=XT, lw=1.2, label=r"$x$", zorder=5)
    ax1.plot(t, pos_e[:, 0], "--", color=XE, lw=1.0, label=r"$\hat{x}$", zorder=6)
    ax1.plot(t, pos_t[:, 1], "-", color=YT, lw=1.2, label=r"$y$", zorder=5)
    ax1.plot(t, pos_e[:, 1], "--", color=YE, lw=1.0, label=r"$\hat{y}$", zorder=6)
    ax1.set_ylabel("position [m]")
    ax1.legend(loc="upper left", ncol=3, framealpha=0.9, borderpad=0.3, columnspacing=1.0, handlelength=1.4)

    shade_dropouts(ax2, wins, label=False)
    ax2.plot(t, vel_t[:, 0], "-", color=XT, lw=1.2, label=r"$\nu_x$", zorder=5)
    ax2.plot(t, vel_e[:, 0], "--", color=XE, lw=1.0, label=r"$\hat{\nu}_x$", zorder=6)
    ax2.plot(t, vel_t[:, 1], "-", color=YT, lw=1.2, label=r"$\nu_y$", zorder=5)
    ax2.plot(t, vel_e[:, 1], "--", color=YE, lw=1.0, label=r"$\hat{\nu}_y$", zorder=6)
    ax2.set_ylabel("velocity [m/s]")
    ax2.legend(loc="upper right", ncol=2, framealpha=0.9, borderpad=0.3, columnspacing=1.0, handlelength=1.4)
    ax2.set_xlabel("$t$ [s]"); ax2.set_xlim(0, t[-1])

    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"sitl_state.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  built sitl_state")


if __name__ == "__main__":
    fig_traj(); fig_control(); fig_phi(); fig_state()
    print("Sec8 figures written to", FIGS)
