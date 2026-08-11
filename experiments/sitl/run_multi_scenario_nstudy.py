"""
M5.6 followup — multi-scenario N-study: RUNNER.

For each frozen scenario (results/nstudy/scenarios.json) x each N, runs NF-MPC
closed-loop, IDEAL channel, DETERMINISTIC (MPC_SOLVE_TIMEOUT high => full solves =>
reproducible nav-times; same regime as the option-(c) deterministic S7 re-run).

Records raw nav_time + success + max_phi + path length; normalization
(|T - T_opt|/T_opt) is done in aggregate_nstudy.py against each scenario's frozen
GT T_opt. The harness's own gap_vs_topt uses the CANONICAL locked T_opt and is
therefore ignored here.

Run (WSL):
  MPC_SOLVE_TIMEOUT=5.0 /home/leeorr/venv_linux/bin/python3 \
      experiments/sitl/run_multi_scenario_nstudy.py
"""
import os
import sys
import csv
import json
from pathlib import Path

os.environ.setdefault("MPC_SOLVE_TIMEOUT", "5.0")  # deterministic full solves

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from experiments.sitl.closed_loop_harness import run_closed_loop, NFMPCMethod, WORLD
from experiments.ground_truth.python_time_opt_ground_truth import TimeOptimalNFGroundTruth

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NS = [12, 16, 20, 24, 28]
SEED = 0
SIM_STEPS = 9000  # 37.5 s window @ 240 Hz; ample for the varied queries
SCEN = REPO / "results/nstudy/scenarios.json"
OUT = REPO / "results/nstudy/nstudy_raw.csv"
TRAJ_DIR = REPO / "results/nstudy/traj"


def path_length(true_pos):
    d = np.diff(true_pos[:, 0:2], axis=0)
    return float(np.sum(np.linalg.norm(d, axis=1)))


def gt_path(w):
    """Recompute the GT optimal xy path for overlay (None if it doesn't converge)."""
    try:
        s = TimeOptimalNFGroundTruth(list(w["start"]), list(w["target"]),
                                     np.asarray(w["Obst"], dtype=float),
                                     u_max=1.0, v_max=2.0, k_nav=4.0)
        r = s.solve()
        return np.asarray(r["P"]) if r["success"] else None
    except Exception:
        return None


def plot_scenario(sid, w, T_opt, trajs, gp):
    """Overlay: obstacle field + GT optimal + NF-MPC path per N."""
    obst = np.asarray(w["Obst"], dtype=float)
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    th = np.linspace(0, 2 * np.pi, 240)
    ax.plot(obst[0, 2] * np.cos(th), obst[0, 2] * np.sin(th), "--", color="0.6", lw=1)
    for c in obst[1:]:
        ax.add_patch(plt.Circle((c[0], c[1]), c[2], color="0.78", zorder=1))
    if gp is not None:
        ax.plot(gp[0], gp[1], "k--", lw=1.8, label="GT optimal", zorder=3)
    cols = plt.cm.viridis(np.linspace(0, 1, len(trajs)))
    for (N, tp, info), col in zip(trajs, cols):
        lbl = f"N={N} ({info['nav']:.2f}s)" if info["succ"] else f"N={N} (fail)"
        ax.plot(tp[:, 0], tp[:, 1], "-", color=col, lw=1.4, label=lbl, zorder=4)
        if info["coll"]:
            ax.plot(tp[-1, 0], tp[-1, 1], "rx", ms=11, mew=2, zorder=6)
    ax.plot(w["start"][0], w["start"][1], "o", color="lime", mec="k", ms=10, zorder=5)
    ax.plot(w["target"][0], w["target"][1], "*", color="red", mec="k", ms=16, zorder=5)
    ax.set_aspect("equal"); ax.set_xlim(-6, 6); ax.set_ylim(-6, 6)
    ax.set_title(f"Scenario {sid}   T_opt={T_opt:.2f}s")
    ax.legend(fontsize=7, loc="upper left", framealpha=0.9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(TRAJ_DIR / f"scenario_{sid:02d}.png", dpi=130)
    plt.close(fig)


def scenario_world(s):
    """Build a per-scenario world dict from the scenario's OWN random obstacle field."""
    return dict(Obst=np.asarray(s["Obst"], dtype=float),
                start=[float(s["start"][0]), float(s["start"][1])],
                target=[float(s["target"][0]), float(s["target"][1])],
                k_nav=float(s.get("k_nav", 4.0)),
                u_max=float(s.get("u_max", 1.0)),
                v_max=float(s.get("v_max", 2.0)))


def main():
    data = json.loads(SCEN.read_text())
    scenarios = data["scenarios"]
    print(f"MPC_SOLVE_TIMEOUT={os.environ['MPC_SOLVE_TIMEOUT']}s  "
          f"{len(scenarios)} scenarios x {len(NS)} N = {len(scenarios) * len(NS)} flights")

    rows = []
    TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    for s in scenarios:
        w = scenario_world(s)
        straight = float(np.linalg.norm(np.array(w["target"]) - np.array(w["start"])))
        trajs, npz = [], {}
        for N in NS:
            r = run_closed_loop(lambda n, wo: NFMPCMethod(n, wo),
                                channel="ideal", N=N, seed=SEED, world=w,
                                cfg={"sim_steps": SIM_STEPS})
            plen = path_length(r["true_pos"]) if r["success"] else np.nan
            rows.append([s["id"], N, s["T_opt"],
                         round(r["nav_time"], 3) if r["success"] else "",
                         int(r["success"]), int(r["collision"]),
                         round(r["max_phi"], 4),
                         round(plen, 3) if r["success"] else "",
                         round(plen / straight, 4) if r["success"] else "",
                         round(r["t_solve_median_ms"], 2), int(r["n_solve_fail"])])
            tp = np.asarray(r["true_pos"])[:, 0:2]
            trajs.append((N, tp, dict(nav=r["nav_time"], succ=r["success"],
                                      coll=(r["collision"] or r["max_phi"] > 1.0 + 1e-3))))
            npz[f"N{N}"] = tp
            tag = f"nav={r['nav_time']:.3f}s" if r["success"] else "FAIL"
            print(f"  scen {s['id']:2d} N={N:2d}: {tag:14s} "
                  f"T_opt={s['T_opt']:.3f} maxphi={r['max_phi']:.3f} coll={r['collision']} "
                  f"nsolvefail={r['n_solve_fail']}")
        gp = gt_path(w)
        npz.update(start=np.array(w["start"]), target=np.array(w["target"]),
                   T_opt=s["T_opt"], gt=gp if gp is not None else np.zeros((2, 0)))
        np.savez(TRAJ_DIR / f"scenario_{s['id']:02d}.npz", **npz)
        plot_scenario(s["id"], w, s["T_opt"], trajs, gp)
        print(f"  -> saved traj plot results/nstudy/traj/scenario_{s['id']:02d}.png")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["scenario", "N", "T_opt", "nav_time", "success", "collision",
                     "max_phi", "path_len", "path_ratio", "t_solve_median_ms", "n_solve_fail"])
        wr.writerows(rows)
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
