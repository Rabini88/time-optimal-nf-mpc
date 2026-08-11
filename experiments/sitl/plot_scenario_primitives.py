"""
M5.6/S7b — plot each random-world scenario's TIME-OPTIMAL trajectory colored by the
Section-5 motion primitives (Free / Vel / Obst / ObstVel), paper style.

Reuses the paper's exact classifier + colors (generate_section5_figures.classify,
PRIM_COLORS, PRIM_LABEL). For each scenario: solve the GT optimum (P, V), classify each
sample, draw the path as primitive-colored segments over the obstacle field. Saves a
3x5 grid + per-scenario PNGs to results/nstudy/primitives/.

Run (Windows venv; casadi + matplotlib):
  ./.venv/Scripts/python.exe experiments/sitl/plot_scenario_primitives.py
"""
import sys
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from experiments.ground_truth.python_time_opt_ground_truth import TimeOptimalNFGroundTruth
from experiments.ground_truth.generate_section5_figures import classify, PRIM_COLORS, PRIM_LABEL

SCEN = REPO / "results/nstudy/scenarios.json"
OUTDIR = REPO / "results/nstudy/primitives"


def solve_and_classify(s):
    Obst = np.asarray(s["Obst"], dtype=float)
    solver = TimeOptimalNFGroundTruth(list(s["start"]), list(s["target"]), Obst,
                                      u_max=float(s["u_max"]), v_max=float(s["v_max"]),
                                      k_nav=float(s["k_nav"]))
    r = solver.solve()
    P, V = np.asarray(r["P"]), np.asarray(r["V"])
    labels, phi, speed = classify(P, V, Obst, s["k_nav"], s["u_max"], s["v_max"])
    return Obst, P, labels, r["T"]


def draw(ax, Obst, P, labels, title):
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(Obst[0, 2] * np.cos(th), Obst[0, 2] * np.sin(th), "--", color="0.6", lw=1)
    for c in Obst[1:]:
        ax.add_patch(plt.Circle((c[0], c[1]), c[2], color="0.82", zorder=1))
    # primitive-colored segments
    for i in range(P.shape[1] - 1):
        ax.plot(P[0, i:i + 2], P[1, i:i + 2], "-",
                color=PRIM_COLORS[labels[i]], lw=2.4, solid_capstyle="round", zorder=3)
    ax.plot(P[0, 0], P[1, 0], "o", color="lime", mec="k", ms=8, zorder=5)
    ax.plot(P[0, -1], P[1, -1], "*", color="red", mec="k", ms=14, zorder=5)
    ax.set_aspect("equal"); ax.set_xlim(-6, 6); ax.set_ylim(-6, 6)
    ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])


def legend_handles(present):
    order = ["Free", "Vel", "Obst", "ObstVel"]
    return [plt.Line2D([0], [0], color=PRIM_COLORS[k], lw=3, label=PRIM_LABEL[k])
            for k in order if k in present]


def main():
    scen = json.loads(SCEN.read_text())["scenarios"]
    OUTDIR.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(3, 5, figsize=(16, 10))
    all_present = set()
    for s, ax in zip(scen, axs.flat):
        Obst, P, labels, T = solve_and_classify(s)
        frac = {k: round(100 * np.mean(labels == k), 0) for k in set(labels)}
        all_present |= set(labels)
        draw(ax, Obst, P, labels, f"scen {s['id']}: T={T:.1f}s")
        # per-scenario figure
        f1, a1 = plt.subplots(figsize=(5.2, 5.2))
        draw(a1, Obst, P, labels, f"Scenario {s['id']}  T_opt={T:.2f}s")
        a1.legend(handles=legend_handles(set(labels)), fontsize=8, loc="upper left")
        f1.tight_layout(); f1.savefig(OUTDIR / f"scenario_{s['id']:02d}.png", dpi=130)
        plt.close(f1)
        print(f"  scen {s['id']:2d}: T={T:.2f}s primitives={frac}")
    fig.legend(handles=legend_handles(all_present), fontsize=11, loc="lower center",
               ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Random-world time-optimal trajectories, colored by Section-5 primitive",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(OUTDIR / "primitives_overview.png", dpi=110)
    print(f"saved {OUTDIR}/primitives_overview.png")


if __name__ == "__main__":
    main()
