"""
make_teaser_figure.py -- page-1 motivation figure (motivation.pdf): the four navigation
methods on the s5 gate world, in the Section-7 / Figure-11 map style (jet phi_k contours,
grey obstacles, x_S/x_T stars, lower-right legend). No primitive colouring.

Trajectories are cached in results/teaser/ (nfmpc/astar/clfcbf produced on the gate world
at u_max=1, v_max=1.5, k_nav=3; SST*+MPC omitted -- needs OMPL). The time-optimal path is
solved once and cached (topt.npz). Reproducible from the cached data.

Run:  .venv/Scripts/python.exe experiments/sitl/make_teaser_figure.py
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.ground_truth.python_time_opt_ground_truth import TimeOptimalNFGroundTruth

DATA = REPO / "results/teaser"
FIGS = REPO / "docs/MPC_Paper_IEEE_Trans_Format/Figures/Motivation"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6, "lines.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5,
})

# s5 gate world
Obst = np.array([[0.0, 0.0, 6.0], [0.9, -2.5, 2.5], [-0.9, 2.5, 2.5]])
start = [0.0, -5.5]; target = [0.0, 5.5]
u_max, v_max, k_nav = 1.0, 1.5, 3.0
R = Obst[0, 2]

# time-optimal ground truth (solve once, cache)
topt_p = DATA / "topt.npz"
if topt_p.exists():
    opt = np.load(topt_p)["P"]
else:
    res = TimeOptimalNFGroundTruth(start, target, Obst, u_max=u_max, v_max=v_max, k_nav=k_nav, N=200).solve(verbose=False)
    opt = res["P"]
    np.savez_compressed(topt_p, P=opt, T=res["T"])


def load(name):
    return np.load(DATA / f"{name}.npz", allow_pickle=True)["true_pos"]


# nfmpc.npz is the N=40 run: at this horizon NF-MPC threads the gate and genuinely recovers
# the time-optimal route (10.43 s vs 10.36 s). At short horizons (N<=28) it detours around O2;
# the horizon has to be long enough to plan through the narrow gate. No coordinate tricks: the
# GT threads the gate on its own, so the two coincide directly. (The A*/CLF-CBF-QP baselines
# take the same gate route here, only slower, so they are omitted from this teaser.)
nf = load("nfmpc")


def phi_k(pts, Obst, target, k):
    pts = np.asarray(pts, float); tgt = np.asarray(target, float)[:2]
    gamma = np.sum((pts - tgt) ** 2, axis=-1)
    beta = Obst[0, 2] ** 2 - np.sum((pts - Obst[0, :2]) ** 2, axis=-1)
    for i in range(1, len(Obst)):
        beta = beta * (np.sum((pts - Obst[i, :2]) ** 2, axis=-1) - Obst[i, 2] ** 2)
    return gamma / np.maximum(gamma ** k + beta, 1e-12) ** (1.0 / k)


fig, ax = plt.subplots(figsize=(3.5, 3.5))
xr = np.linspace(-R - 0.5, R + 0.5, 200); X, Y = np.meshgrid(xr, xr)
Z = phi_k(np.stack([X, Y], axis=-1), Obst, np.array(target), k_nav)
lv = np.concatenate([np.arange(0, 0.011, 0.001), [0.015], np.arange(0.02, 0.981, 0.01),
                     [0.985], np.arange(0.99, 1.001, 0.001)])
ax.contour(X, Y, Z, levels=lv, cmap="jet", linewidths=0.35, linestyles=":")
ax.add_patch(Circle(Obst[0, :2], R, color="k", fill=False, lw=1.2))
for i in range(1, len(Obst)):
    ax.add_patch(Circle(Obst[i, :2], Obst[i, 2], ec="k", fc="#b0b0b0", lw=1.0, zorder=5))
    ax.text(Obst[i, 0], Obst[i, 1], rf"$O_{{{i}}}$", fontsize=7, ha="center", va="center", zorder=6)
ax.plot(nf[:, 0], nf[:, 1], "-", color="#1f77b4", lw=2.2, label=r"NF-MPC ($N{=}40$)", zorder=9, solid_capstyle="round")
ax.plot(opt[0], opt[1], "--", color="k", lw=1.6, label="time-optimal", zorder=10)
ax.plot(*np.array(start), "k*", ms=11, zorder=11, clip_on=False)
ax.plot(*np.array(target), "*", color="#2ca02c", ms=11, zorder=11, clip_on=False)
_lb = dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7)
ax.annotate(r"$\mathbf{x}_S$", start, textcoords="offset points", xytext=(-6, 0), ha="right", va="center", fontsize=8, zorder=12, bbox=_lb)
ax.annotate(r"$\mathbf{x}_T$", target, textcoords="offset points", xytext=(6, 4), ha="left", va="bottom", fontsize=8, zorder=12, bbox=_lb)
ax.set_xlim(-R - 0.5, R + 0.5); ax.set_ylim(-R - 0.5, R + 0.5); ax.set_aspect("equal")
ax.set_xlabel("$x$ [m]"); ax.set_ylabel("$y$ [m]")
ax.legend(loc="lower right", framealpha=0.9, borderpad=0.4)
fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(FIGS / f"motivation.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)
print("wrote", FIGS / "motivation.pdf")
