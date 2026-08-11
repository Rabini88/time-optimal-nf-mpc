"""
resolve_global_topt.py — re-solve the time-optimal GROUND TRUTH with a HOMOTOPY-DIVERSE
multi-start, to escape the local optima the 2-seed solver fell into (canonical: 7.703 s
local vs 7.400 s global). Seeds: the built-in straight + nf-flow, PLUS bent seeds that route
via a perpendicular offset at the midpoint (both sides, several magnitudes), PLUS (if given) a
closed-loop trajectory seed. Solve from all; take the min-T feasible (phi_max <= 1).

Usage (Windows venv, offline / casadi only):
  ./.venv/Scripts/python.exe experiments/ground_truth/resolve_global_topt.py canonical
  ./.venv/Scripts/python.exe experiments/ground_truth/resolve_global_topt.py ensemble --write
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
from experiments.ground_truth.generate_section5_figures import CONFIGS

OFFSETS = (-4.5, -3.5, -2.5, -1.5, 1.5, 2.5, 3.5, 4.5)
OPTDIR = REPO / "results/paper_30hz/gt_optima"


def plot_optimum(name, start, target, Obst, best, T_old=None):
    """Save + plot a NEW optimal trajectory so it can be visually verified as a legit route."""
    Obst = np.asarray(Obst); P = best["P"]
    OPTDIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(Obst[0, 2] * np.cos(th), Obst[0, 2] * np.sin(th), "--", color="0.6", lw=1)
    for c in Obst[1:]:
        ax.add_patch(plt.Circle((c[0], c[1]), c[2], color="0.8", zorder=1))
    ax.plot(P[0], P[1], "C0-", lw=2.2, zorder=3)
    ax.plot(*np.asarray(start)[:2], "ko", ms=8, zorder=5)
    ax.plot(*np.asarray(target)[:2], "r*", ms=15, zorder=5)
    ax.set_aspect("equal"); ax.set_xlim(-6, 6); ax.set_ylim(-6, 6)
    ax.set_xticks([]); ax.set_yticks([])
    ttl = f"{name}: T_opt={best['T']:.3f}s (seed={best['seed']})"
    if T_old is not None:
        ttl += f"\nwas {T_old:.3f}s" + ("  [IMPROVED]" if best["T"] < T_old - 1e-3 else "  [same]")
    ax.set_title(ttl, fontsize=9)
    fig.tight_layout(); fig.savefig(OPTDIR / f"{name}.png", dpi=130); plt.close(fig)
    np.savez_compressed(OPTDIR / f"{name}.npz", P=P, Obst=Obst,
                        start=np.asarray(start), target=np.asarray(target),
                        T=best["T"], T_old=(T_old if T_old is not None else -1),
                        U=best["U"], V=best["V"])


def _resample(pts, N):
    pts = np.asarray(pts, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.linspace(0, d[-1], N + 1)
    return np.vstack([np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])]), float(d[-1])


def solve_global(start, target, Obst, k_nav, u_max=1.0, v_max=2.0, seed_traj=None, verbose=False):
    s = TimeOptimalNFGroundTruth(list(start), list(target), Obst, u_max=u_max, v_max=v_max, k_nav=k_nav)
    N = s.N
    a, b = np.asarray(start, float), np.asarray(target, float)
    d = b - a; u = d / np.linalg.norm(d); perp = np.array([-u[1], u[0]])
    seeds = [("straight",) + s._straight_path(), ("nf_flow",) + s._nf_gradient_path()]
    for off in OFFSETS:
        mid = 0.5 * (a + b) + off * perp
        P0, plen = _resample(np.array([a, mid, b]), N)
        seeds.append((f"bent{off:+.1f}", P0, plen))
    if seed_traj is not None and len(seed_traj) > 3:
        P0, plen = _resample(np.asarray(seed_traj)[:, :2], N)
        seeds.append(("closed_loop", P0, plen))

    best = None
    for name, P0, plen in seeds:
        try:
            r = s._solve_from(P0, plen, verbose=False)
        except Exception:
            continue
        ok = r["success"] and r["phi_max"] <= 1.0 + 1e-3
        if verbose:
            print(f"    seed {name:12s}: T={r['T']:.3f} phi={r['phi_max']:.3f} ok={ok}")
        if ok and (best is None or r["T"] < best["T"]):
            best = dict(T=float(r["T"]), phi=float(r["phi_max"]), seed=name,
                        P=np.asarray(r["P"]), U=np.asarray(r["U"]), V=np.asarray(r["V"]))
    return best


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "canonical"
    write = "--write" in sys.argv

    if mode in ("canonical", "all"):
        c = CONFIGS["D"]
        print("=== canonical world (CONFIGS['D']) ===")
        # optional closed-loop seed from the saved A1 upper route
        seed = None
        p = REPO / "results/paper_30hz/A1_matrix/traj/NFMPC_N16.npz"
        if p.exists():
            seed = np.load(p)["true_pos"]
        best = solve_global(c["start"], c["target"], np.asarray(c["Obst"]), c["k_nav"], seed_traj=seed, verbose=True)
        print(f"  GLOBAL T_opt = {best['T']:.4f} s  (was locked 7.7012; seed='{best['seed']}')")
        plot_optimum("canonical", c["start"], c["target"], c["Obst"], best, T_old=7.7012)

    if mode in ("ensemble", "all"):
        sp = REPO / "results/nstudy/scenarios.json"
        data = json.loads(sp.read_text())
        print(f"\n=== {len(data['scenarios'])} ensemble worlds ===")
        worlds = []
        for sc in data["scenarios"]:
            seed = None
            pz = REPO / f"results/paper_30hz/A2_nstudy/traj/scenario_{sc['id']:02d}.npz"
            if pz.exists():
                z = np.load(pz)
                if "N16" in z:
                    seed = z["N16"]
            best = solve_global(sc["start"], sc["target"], np.asarray(sc["Obst"]), sc["k_nav"], seed_traj=seed)
            old = sc.get("T_opt")
            sc["T_opt_old"] = old
            sc["T_opt"] = round(best["T"], 4)
            plot_optimum(f"scenario_{sc['id']:02d}", sc["start"], sc["target"], sc["Obst"], best, T_old=old)
            worlds.append((dict(sc), best))
            tag = " (improved)" if best["T"] < old - 1e-3 else ""
            print(f"  scen {sc['id']:2d}: T_opt {old:.3f} -> {best['T']:.3f}  seed={best['seed']}{tag}", flush=True)
        # grid overview of every new optimum
        fig, axs = plt.subplots(4, 4, figsize=(16, 16))
        for (sc, best), ax in zip(worlds, axs.flat):
            Ob = np.asarray(sc["Obst"]); P = best["P"]; th = np.linspace(0, 2 * np.pi, 150)
            ax.plot(Ob[0, 2] * np.cos(th), Ob[0, 2] * np.sin(th), "--", color="0.6", lw=0.8)
            for cc in Ob[1:]:
                ax.add_patch(plt.Circle((cc[0], cc[1]), cc[2], color="0.8"))
            ax.plot(P[0], P[1], "C0-", lw=1.8); ax.plot(*sc["start"], "ko", ms=6); ax.plot(*sc["target"], "r*", ms=12)
            impr = " IMPR" if best["T"] < sc["T_opt_old"] - 1e-3 else ""
            ax.set_title("scen %d: %.2fs (was %.2f)%s" % (sc["id"], best["T"], sc["T_opt_old"], impr), fontsize=9)
            ax.set_aspect("equal"); ax.set_xlim(-6, 6); ax.set_ylim(-6, 6); ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle("Re-solved global optima (homotopy-diverse GT)", fontsize=14)
        fig.tight_layout(); fig.savefig(OPTDIR / "ensemble_overview.png", dpi=100); plt.close(fig)
        print(f"  optima plots -> {OPTDIR}", flush=True)
        if write:
            data.setdefault("meta", {})["topt_note"] = "T_opt re-solved with homotopy-diverse multi-start (global)."
            sp.write_text(json.dumps(data, indent=2))
            print(f"\nWROTE global T_opt into {sp}")
        else:
            print("\n(dry run; pass --write to update scenarios.json)")


if __name__ == "__main__":
    main()
