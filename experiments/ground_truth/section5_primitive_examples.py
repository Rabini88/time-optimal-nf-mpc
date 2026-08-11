"""
Section 5 illustrative examples: open-loop time-optimal trajectories that exhibit
the four norm+speed primitives of Section 4.

    Free        : ||u||<u_max and ||v||<v_max          (no constraint active)
    Obst        : phi_k ~ 1  (on an obstacle boundary), ||v||<v_max
    Vel         : ||v|| ~ v_max,  phi_k < 1
    Obst+Vel    : phi_k ~ 1  and  ||v|| ~ v_max         (max-speed hug)

Tier-1 figures only (primal + active-set classification; no costates):
  (1) map with the path coloured by active primitive,
  (2) control (u_x,u_y) and ||u|| vs t,
  (3) speed ||v|| vs t with the v_max line,
  (4) phi_k vs t with the =1 line.

Run with the project venv:
    .venv/Scripts/python.exe experiments/ground_truth/section5_primitive_examples.py --example A
"""

import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from python_time_opt_ground_truth import TimeOptimalNFGroundTruth, plot_obstacles  # noqa: E402

K_NAV = 6.0  # navigation-function tuning (matches Section 7 / code default)

# primitive -> colour
PRIM_COLORS = {
    "Free":     "#1f77b4",   # blue
    "Obst":     "#d62728",   # red
    "Vel":      "#2ca02c",   # green
    "ObstVel":  "#9467bd",   # purple
}
PRIM_LABEL = {
    "Free":    r"Free  $u^*_{Free}$",
    "Obst":    r"Obstacle  $u^*_{Obst}$",
    "Vel":     r"Bounded speed  $u^*_{Vel}$",
    "ObstVel": r"Both  $u^*_{Obst,Vel}$",
}


def example_config(name):
    """Return dict(Obst, start, target, u_max, v_max) for the requested example."""
    if name == "A":
        # Free + Vel + Obst at CANONICAL params (u_max=1, v_max=2 => rho=4).
        # A cluttered slalom: open launch (Free), a straight stretch that saturates
        # speed (Vel), and a tight pass that forces a sub-max-speed boundary ride (Obst).
        Obst = np.array([
            [0.0, 0.0, 5.5],      # outer boundary
            [-1.2, 0.6, 0.85],
            [1.1, -0.4, 0.85],
            [-0.2, 2.4, 0.7],
            [0.6, -2.6, 0.7],
        ])
        return dict(Obst=Obst, start=[-3.9, -4.0], target=[3.4, 4.2],
                    u_max=1.0, v_max=2.0)
    if name == "B":
        # Both active at ILLUSTRATIVE params (u_max=1, v_max=1.5 => rho=2.25).
        # Obstacle r=2.5 > rho, so the robot rides the boundary AT max speed
        # (v_max^2/r = 0.9 <= u_max) -> u*_{Obst,Vel}. Large wrap forces the hug.
        Obst = np.array([
            [0.0, 0.0, 5.5],      # outer boundary
            [0.0, 0.0, 2.5],      # obstacle: rho < r so max-speed hug is feasible
        ])
        return dict(Obst=Obst, start=[1.3, -4.4], target=[-0.9, 4.4],
                    u_max=1.0, v_max=1.5)
    if name == "C":
        # 7-obstacle benchmark (the Section 7 map) -- probe for pure-Obst arcs.
        Obst = np.array([
            [0.0, 0.0, 5.5],
            [-2.5, 2.5, 0.84], [2.5, 2.5, 0.98], [-1.0, 1.0, 0.7],
            [-1.0, -3.0, 0.7], [1.0, -2.0, 0.7], [-1.0, -1.0, 0.7], [1.0, 0.0, 0.7],
        ])
        return dict(Obst=Obst, start=[-1.0, -4.5], target=[0.0, 3.0],
                    u_max=1.0, v_max=2.0)
    if name == "D":
        # Evolved from 7-obstacle benchmark (D4_var6) to force a LONG pure-Obst arc.
        # Start/target and O_2 modified so the path cuts through O_2 and wraps it.
        Obst = np.array([
            [0.0, 0.0, 5.5],
            [-2.5, 2.5, 0.84], 
            [2.0, 2.0, 1.4],     # O_2 evolved (shifted to not intersect, larger radius)
            [-1.0, 1.0, 0.7],
            [-1.0, -3.0, 0.7], 
            [1.0, -2.0, 0.7], 
            [-1.0, -1.0, 0.7], 
            [1.0, 0.0, 0.7],
        ])
        return dict(Obst=Obst, start=[-4.0, -3.0], target=[3.5, 3.5],
                    u_max=1.0, v_max=2.0)
    raise ValueError(name)


def classify(P, V, Obst, k_nav, u_max, v_max):
    """Per-sample primitive label from primal data + active set."""
    solver = TimeOptimalNFGroundTruth(P[:, 0], P[:, -1], Obst,
                                      u_max=u_max, v_max=v_max, k_nav=k_nav)
    phi = solver.phi_along(P)
    speed = np.linalg.norm(V, axis=0)
    # distance from each sample to the nearest *internal* obstacle boundary
    clr = np.full(P.shape[1], np.inf)
    for i in range(1, Obst.shape[0]):
        d = np.linalg.norm(P - Obst[i, 0:2].reshape(2, 1), axis=0) - Obst[i, 2]
        clr = np.minimum(clr, d)
    obst_active = clr < 0.08                       # ~ margin (0.05) + tol
    vel_active = speed > (v_max - 0.03 * v_max)
    labels = []
    for oa, va in zip(obst_active, vel_active):
        if oa and va:
            labels.append("ObstVel")
        elif oa:
            labels.append("Obst")
        elif va:
            labels.append("Vel")
        else:
            labels.append("Free")
    return np.array(labels), phi, speed


def make_figures(name, res, Obst, k_nav, u_max, v_max, outdir):
    P, V, U = res["P"], res["V"], res["U"]
    t = res["time_grid"]
    labels, phi, speed = classify(P, V, Obst, k_nav, u_max, v_max)
    present = [p for p in ("Free", "Obst", "Vel", "ObstVel") if np.any(labels == p)]
    counts = {p: int(np.sum(labels == p)) for p in PRIM_COLORS}
    print(f"  primitive sample counts: {counts}")

    os.makedirs(outdir, exist_ok=True)

    # (1) MAP, coloured by primitive
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    plot_obstacles(ax, Obst)
    for j in range(P.shape[1] - 1):
        ax.plot(P[0, j:j + 2], P[1, j:j + 2], '-', lw=2.6,
                color=PRIM_COLORS[labels[j]], solid_capstyle='round')
    ax.plot(*P[:, 0], 'k*', ms=14)
    ax.plot(*P[:, -1], '*', color='green', ms=14)
    R = Obst[0, 2]
    ax.set_xlim(-R - 0.5, R + 0.5); ax.set_ylim(-R - 0.5, R + 0.5)
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
    handles = [Line2D([0], [0], color=PRIM_COLORS[p], lw=3, label=PRIM_LABEL[p])
               for p in present]
    ax.legend(handles=handles, loc='best', fontsize=8)
    ax.set_title(f"Example {name}: T = {res['T']:.3f} s")
    fig.savefig(os.path.join(outdir, f"ex{name}_map.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # (2) control
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    tc = t[:U.shape[1]]
    ax.plot(tc, U[0], label=r'$u_x$')
    ax.plot(tc, U[1], label=r'$u_y$')
    ax.plot(tc, np.linalg.norm(U, axis=0), 'k--', lw=1, label=r'$\|u\|$')
    ax.axhline(u_max, color='gray', ls=':', lw=1)
    ax.set_xlabel('t [s]'); ax.set_ylabel('control'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.savefig(os.path.join(outdir, f"ex{name}_control.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # (3) speed
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.plot(t, speed, 'b-', label=r'$\|\nu\|$')
    ax.axhline(v_max, color='r', ls='--', lw=1, label=r'$\nu_{max}$')
    ax.set_xlabel('t [s]'); ax.set_ylabel('speed'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.savefig(os.path.join(outdir, f"ex{name}_speed.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # (4) phi_k
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.plot(t, phi, 'm-', label=r'$\varphi_k$')
    ax.axhline(1.0, color='k', ls='--', lw=1, label=r'$\varphi_k=1$ (boundary)')
    ax.set_xlabel('t [s]'); ax.set_ylabel(r'$\varphi_k$'); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.savefig(os.path.join(outdir, f"ex{name}_phi.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)

    return present, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--example", choices=["A", "B", "C", "D"], default="A")
    ap.add_argument("--N", type=int, default=120)
    args = ap.parse_args()

    cfg = example_config(args.example)
    Obst, start, target = cfg["Obst"], cfg["start"], cfg["target"]
    u_max, v_max = cfg["u_max"], cfg["v_max"]
    print(f"Example {args.example}: start={start} target={target} "
          f"u_max={u_max} v_max={v_max} k={K_NAV}  (rho={v_max**2/u_max:.2f})")
    solver = TimeOptimalNFGroundTruth(start, target, Obst,
                                      u_max=u_max, v_max=v_max, k_nav=K_NAV, N=args.N)
    res = solver.solve(verbose=False)
    print(f"  -> T = {res['T']:.4f} s,  max phi = {res['phi_max']:.4f},  ok = {res['success']}")

    outdir = os.path.join(_HERE, "section5_out")
    present, counts = make_figures(args.example, res, Obst, K_NAV, u_max, v_max, outdir)
    print(f"  primitives present: {present}")
    print(f"  figures -> {outdir}")


if __name__ == "__main__":
    main()
