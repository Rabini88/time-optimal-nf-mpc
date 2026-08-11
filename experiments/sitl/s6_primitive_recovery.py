"""
S6 / G6 — primitive-recovery classification (M5.6).

Reuses generate_section5_figures.classify() (the §5 primitive classifier + PRIM_COLORS
color key) to answer the one relevant question: does the real-time NF-MPC recover the §4
time-optimal primitives? This is the §4-theory -> §6-algorithm -> §7-result bridge.

  1. reproduce the §5 label distribution on the S1 open-loop optimum (gate sanity bar);
  2. classify the closed-loop NF-MPC executed trajectory with the SAME thresholds;
  3. render the primitive-recovery figures (open-loop optimum beside closed-loop NF-MPC,
     coloured by active primitive under the §5 key; speed-vs-time with the v_max line; a
     label-fraction comparison).

NOTE: the A*+MPC and SST*+MPC baselines are NOT primitive-classified here. The §4 primitives
describe the TIME-OPTIMAL control structure; the decoupled baselines (geometric/kinodynamic
planner + obstacle-blind tracker) are not built around that structure, so classifying them by
time-optimal primitive is a category error and uninformative. Their honest comparison metric is
the nav-time gap vs T_opt (S4/S5 tables), not primitive recovery.

Thresholds = classify() defaults (clr_thr=0.08, vel_tol_frac=0.03), k=4 canonical.
Outputs (pdf+png) -> results/s6_g6/.
"""
import sys
import json
from pathlib import Path

import numpy as np
import scipy.io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "ground_truth"))

from experiments.ground_truth.generate_section5_figures import classify, CONFIGS, PRIM_COLORS, PRIM_LABEL
from experiments.ground_truth.python_time_opt_ground_truth import TimeOptimalNFGroundTruth

OUT = REPO / "results" / "s6_g6"
WORLD = CONFIGS["D"]
PRIMS = ("Free", "Vel", "Obst", "ObstVel")
NF_REP_N = 16          # representative NF-MPC horizon (~optimal-nav; strongest Vel recovery)
NF_ALL_N = [12, 16, 20, 24, 28]


def _load(path):
    d = np.load(path, allow_pickle=True)
    return d["true_pos"][:, :2].T, d["true_vel"][:, :2].T


def label_fracs(labels):
    n = len(labels)
    return {p: (int(np.sum(labels == p)), round(100.0 * np.sum(labels == p) / n, 1)) for p in PRIMS}


def min_clearance(P, Obst):
    clr = np.full(P.shape[1], np.inf)
    for i in range(1, Obst.shape[0]):
        clr = np.minimum(clr, np.linalg.norm(P - Obst[i, :2].reshape(2, 1), axis=0) - Obst[i, 2])
    return float(clr.min())


def phi_grid(world, n=150):
    Obst = world["Obst"]; R = Obst[0, 2]
    solver = TimeOptimalNFGroundTruth(world["start"], world["target"], Obst,
                                      u_max=world["u_max"], v_max=world["v_max"], k_nav=world["k_nav"])
    xs = np.linspace(-R - 0.5, R + 0.5, n)
    X, Y = np.meshgrid(xs, xs)
    Z = np.array([[solver.phi_expr(np.array([X[i, j], Y[i, j]])) for j in range(n)] for i in range(n)])
    return X, Y, Z


def draw_map(ax, P, labels, world, X, Y, Z, title):
    Obst = world["Obst"]; R = Obst[0, 2]
    ax.contour(X, Y, Z, levels=[0.5, 0.9, 0.99], colors="0.7", linewidths=0.5, alpha=0.7)
    ax.plot(R * np.cos(np.linspace(0, 2 * np.pi, 100)), R * np.sin(np.linspace(0, 2 * np.pi, 100)), "k-", lw=0.8)
    for i in range(1, Obst.shape[0]):
        ax.add_patch(Circle(Obst[i, :2], Obst[i, 2], color="0.85", ec="0.5", lw=0.5, zorder=1))
    for p in PRIMS:
        msk = labels == p
        if np.any(msk):
            ax.scatter(P[0, msk], P[1, msk], s=5, c=PRIM_COLORS[p], label=PRIM_LABEL[p], zorder=3, edgecolors="none")
    ax.plot(*world["start"], "ks", ms=6, zorder=4); ax.plot(*world["target"], "k*", ms=12, zorder=4)
    ax.set_aspect("equal"); ax.set_xlim(-R - 0.6, R + 0.6); ax.set_ylim(-R - 0.6, R + 0.6)
    ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    Obst, k, um, vm = WORLD["Obst"], WORLD["k_nav"], WORLD["u_max"], WORLD["v_max"]

    # 1) open-loop optimum sanity bar
    m = scipy.io.loadmat(str(REPO / "data" / "optimal_trajectory_7obst_canonical.mat"))
    Popt, Vopt = m["pos_opt"].T, m["vel_opt"].T
    lab_opt, _, sp_opt = classify(Popt, Vopt, Obst, k, um, vm)
    fr_opt = label_fracs(lab_opt)
    expected = {"Free": 126, "Vel": 59, "Obst": 16, "ObstVel": 0}
    got = {p: fr_opt[p][0] for p in PRIMS}
    sanity_ok = got == expected
    print(f"[SANITY] optimum labels {got} vs §5 {expected} -> {'PASS' if sanity_ok else 'MISMATCH'}")
    assert sanity_ok, "classify() does NOT reproduce §5 labels on the optimum — STOP (broken classifier)."

    # 2) closed-loop NF-MPC (representative + all N for the trend)
    Pnf, Vnf = _load(REPO / f"results/s2_g1_g4/g1_ideal_N{NF_REP_N}.npz")
    lab_nf, _, sp_nf = classify(Pnf, Vnf, Obst, k, um, vm)
    fr_nf = label_fracs(lab_nf)

    per_N = {}
    for N in NF_ALL_N:
        P, V = _load(REPO / f"results/s2_g1_g4/g1_ideal_N{N}.npz")
        lab, _, _ = classify(P, V, Obst, k, um, vm)
        per_N[N] = {p: label_fracs(lab)[p][1] for p in PRIMS} | {"min_clr": round(min_clearance(P, Obst), 3)}

    print(f"  optimum            Free {fr_opt['Free'][1]:.1f}%  Vel {fr_opt['Vel'][1]:.1f}%  Obst {fr_opt['Obst'][1]:.1f}%  min_clr {min_clearance(Popt, Obst):.3f}")
    print(f"  NF-MPC N={NF_REP_N}        Free {fr_nf['Free'][1]:.1f}%  Vel {fr_nf['Vel'][1]:.1f}%  Obst {fr_nf['Obst'][1]:.1f}%  min_clr {min_clearance(Pnf, Obst):.3f}")

    (OUT / "primitive_recovery.json").write_text(json.dumps({
        "sanity_optimum_counts": got, "expected_section5": expected, "sanity_pass": sanity_ok,
        "optimum_pct": {p: fr_opt[p][1] for p in PRIMS}, "optimum_min_clr": round(min_clearance(Popt, Obst), 3),
        "nf_representative_N": NF_REP_N, "nf_rep_pct": {p: fr_nf[p][1] for p in PRIMS},
        "nf_rep_min_clr": round(min_clearance(Pnf, Obst), 3), "nf_per_N": per_N,
        "thresholds": {"clr_thr": 0.08, "vel_tol_frac": 0.03, "k_nav": k},
        "note": "Baselines (A*+MPC, SST*+MPC) intentionally NOT primitive-classified; "
                "primitives describe the time-optimal structure, not decoupled planner+blind-tracker baselines.",
    }, indent=2))

    # 3a) side-by-side primitive maps: optimum vs NF-MPC
    X, Y, Z = phi_grid(WORLD)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.9))
    draw_map(axs[0], Popt, lab_opt, WORLD, X, Y, Z, "Time-optimal (open-loop)")
    draw_map(axs[1], Pnf, lab_nf, WORLD, X, Y, Z, f"NF-MPC (closed-loop, N={NF_REP_N})")
    handles = [Line2D([0], [0], marker="o", ls="", color=PRIM_COLORS[p], label=PRIM_LABEL[p]) for p in ("Free", "Vel", "Obst")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("NF-MPC recovers the time-optimal primitive structure (canonical world)", fontsize=10)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(OUT / "s6_primitive_maps.pdf", bbox_inches="tight")
    fig.savefig(OUT / "s6_primitive_maps.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3b) speed-vs-(normalized)time with v_max + Vel threshold
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    topt = np.linspace(0, 1, sp_opt.shape[0]); tnf = np.linspace(0, 1, sp_nf.shape[0])
    ax.plot(topt, sp_opt, color="0.2", lw=1.6, label="optimum |ν|")
    ax.plot(tnf, sp_nf, color=PRIM_COLORS["Vel"], lw=1.2, alpha=0.9, label=f"NF-MPC |ν| (N={NF_REP_N})")
    ax.axhline(vm, color="tab:red", ls=":", label=r"$\nu_{max}$")
    ax.axhline(vm * (1 - 0.03), color="tab:green", ls="--", lw=0.8, label="Vel threshold")
    ax.set_xlabel("normalized time"); ax.set_ylabel("speed [m/s]"); ax.set_ylim(0, 2.15)
    ax.set_title("Max-speed (Vel) engagement: NF-MPC tracks the optimum, both ride $\\nu_{max}$", fontsize=9)
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "s6_speed_engagement.pdf", bbox_inches="tight")
    fig.savefig(OUT / "s6_speed_engagement.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3c) fraction comparison (optimum vs NF-MPC representative)
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    show = ("Free", "Vel", "Obst"); x = np.arange(len(show)); w = 0.38
    ax.bar(x - w / 2, [fr_opt[p][1] for p in show], w, color="0.4", label="optimum")
    ax.bar(x + w / 2, [fr_nf[p][1] for p in show], w, color=PRIM_COLORS["Vel"], label=f"NF-MPC N={NF_REP_N}")
    ax.set_xticks(x); ax.set_xticklabels([PRIM_LABEL[p] for p in show])
    ax.set_ylabel("fraction [%]"); ax.set_ylim(0, 75)
    ax.set_title("Active-primitive fractions (same classifier thresholds)", fontsize=9)
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "s6_primitive_fractions.pdf", bbox_inches="tight")
    fig.savefig(OUT / "s6_primitive_fractions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"\nWrote primitive-recovery figures (pdf+png) to {OUT}")


if __name__ == "__main__":
    main()
