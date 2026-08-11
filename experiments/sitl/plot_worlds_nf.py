"""
M5.6/S7b — plot all worlds with NF phi_k CONTOURS (paper Section-5 format), for MANUAL
per-world k tuning.

How to tune:
  1. Edit the K dict below (scenario id -> k).
  2. ./.venv/Scripts/python.exe experiments/sitl/plot_worlds_nf.py
  3. Open results/nstudy/nf_worlds/overview.png. Read each world's contours:
       * VALID / well-conditioned : contours form ONE bowl descending to the target (green
         star); level sets wrap smoothly around obstacles; no closed low-level "island"
         away from the target.
       * k TOO SMALL : a spurious minimum -> a closed nest of contours around a non-target
         point (an extra low-phi bowl).
       * k TOO LARGE : far-field SATURATION -> contours bunch near phi=1 and the interior is
         nearly level-free (weak gradient). Pick the smallest k that stays valid.
  4. Repeat until happy, then bake the k's into scenarios.json:
       ./.venv/Scripts/python.exe experiments/sitl/plot_worlds_nf.py --write

Format matches experiments/ground_truth/generate_section5_figures.py::plot_map
(jet dotted contours, phi_k=1 black dashed, gray obstacles with O_i labels, x/y in metres).
"""
import sys
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.sitl.compute_minimal_k import _phi_vec, _in_obstacle

SCEN = REPO / "results/nstudy/scenarios.json"
OUTDIR = REPO / "results/nstudy/nf_worlds"

# paper level set (dense near 0 and near 1)
LEVELS = np.concatenate([
    np.arange(0, 0.011, 0.001), [0.015],
    np.arange(0.02, 0.981, 0.01), [0.985],
    np.arange(0.99, 1.001, 0.001),
])

# ======================= EDIT THESE (per-world NF k) =======================
K = {
    0: 7.8, 1: 4.0, 2: 6.1, 3: 4.5, 4: 7.75, 5: 6.0, 6: 4.0, 7: 6.5,
    8: 4.0, 9: 8.25, 10: 5.5, 11: 5.8, 12: 5.4, 13: 6.0, 14: 6.25,
    15: 1.0,   # ObstVel single-disc world (Example-E-like) wants small k
}
# ===========================================================================


def draw(ax, s, k, labels=True):
    Obst = np.asarray(s["Obst"], float)
    R = Obst[0, 2]
    g = np.linspace(-R - 0.5, R + 0.5, 200)
    X, Y = np.meshgrid(g, g)
    P = np.stack([X.ravel(), Y.ravel()], axis=1)
    free = (np.linalg.norm(P, axis=1) < R) & (~_in_obstacle(P, Obst))
    Z = np.full(len(P), np.nan)
    Z[free] = _phi_vec(P[free], np.asarray(s["target"], float), Obst, k)
    Z = Z.reshape(X.shape)

    ax.contour(X, Y, Z, levels=LEVELS, cmap="jet", linewidths=0.8, linestyles=":")
    ax.contour(X, Y, Z, levels=[1.0 - 1e-4], colors="k", linestyles="--", linewidths=1.3)

    ax.add_patch(Circle((Obst[0, 0], Obst[0, 1]), R, color="k", fill=False, linewidth=1.2))
    for i in range(1, len(Obst)):
        ax.add_patch(Circle((Obst[i, 0], Obst[i, 1]), Obst[i, 2],
                            edgecolor="k", facecolor="#aaaaaa", linewidth=1.0, zorder=5))
    ax.plot(*s["start"], "k*", ms=10, zorder=10)
    ax.plot(*s["target"], "*", color="#2ca02c", ms=11, zorder=10)

    ax.set_xlim(-R - 0.5, R + 0.5); ax.set_ylim(-R - 0.5, R + 0.5)
    ax.set_aspect("equal")
    if labels:
        ax.set_xlabel("$x$ [m]"); ax.set_ylabel("$y$ [m]")
    ax.set_title(f"scen {s['id']}: $k={k:g}$  ($n_{{obs}}={s['n_obs']}$)", fontsize=9)


def main():
    data = json.loads(SCEN.read_text())
    scen = data["scenarios"]
    OUTDIR.mkdir(parents=True, exist_ok=True)

    fig, axs = plt.subplots(4, 4, figsize=(16, 16))
    for s, ax in zip(scen, axs.flat):
        k = float(K.get(s["id"], s.get("k_nav", 4.0)))
        draw(ax, s, k, labels=False)
        ax.set_xticks([]); ax.set_yticks([])
        f1, a1 = plt.subplots(figsize=(4.6, 4.6))
        draw(a1, s, k, labels=True)
        f1.tight_layout(pad=0.4); f1.savefig(OUTDIR / f"scenario_{s['id']:02d}.png", dpi=130)
        plt.close(f1)
    fig.suptitle(r"NF $\varphi_k$ contours (edit K, re-run to tune)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.99])
    fig.savefig(OUTDIR / "overview.png", dpi=95)
    plt.close(fig)
    print("current K =", {s["id"]: float(K.get(s["id"], s.get("k_nav", 4.0))) for s in scen})
    print(f"saved {OUTDIR}/overview.png (+ per-scenario PNGs)")

    if "--write" in sys.argv:
        for s in scen:
            s["k_nav"] = float(K.get(s["id"], s.get("k_nav", 4.0)))
        data.setdefault("meta", {})["k_note"] = "k_nav = manually tuned per world (plot_worlds_nf.py)."
        SCEN.write_text(json.dumps(data, indent=2))
        print("WROTE tuned k_nav into scenarios.json")


if __name__ == "__main__":
    main()
