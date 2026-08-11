"""
M5.6 followup — multi-scenario N-study: AGGREGATE + FIGURE.

Metric (user decision 2026-07-01): per-scenario relative error to the optimum
    err(scenario, N) = |nav_time - T_opt| / T_opt
then MEAN and STD of err across scenarios, per N. Reports success rate and how
many scenarios spike (err above SPIKE_THR) at each N. Writes a tidy summary CSV +
a mean+-std vs N figure with faint per-scenario lines.

Run (Windows venv fine; needs numpy/matplotlib only):
  ./.venv/Scripts/python.exe experiments/sitl/aggregate_nstudy.py
"""
import sys
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "results/nstudy/nstudy_raw.csv"
SCEN = REPO / "results/nstudy/scenarios.json"
OUT_CSV = REPO / "results/nstudy/nstudy_summary.csv"
OUT_FIG = REPO / "results/nstudy/nstudy_err_vs_N.png"
SPIKE_THR = 0.30  # err > 30% flagged as a spike (the canonical N=24 was +53.6%)


def load():
    rows = []
    with open(RAW) as f:
        for d in csv.DictReader(f):
            rows.append(d)
    return rows


def main():
    rows = load()
    NS = sorted({int(r["N"]) for r in rows})
    scen_ids = sorted({int(r["scenario"]) for r in rows})

    # A run is CLEAN iff it reaches the goal AND stays safe (no collision, phi_k<=1).
    # err (nav-time error) is computed over CLEAN runs only; safety is tallied
    # separately because some runs reach the goal yet violate safety (e.g. a wide
    # detour grazing the workspace boundary -> success=True but collision/phi>1).
    def is_collision(r):
        return int(r["collision"]) == 1 or float(r["max_phi"]) > 1.0 + 1e-3

    err = {sid: {} for sid in scen_ids}
    for r in rows:
        if int(r["success"]) == 1 and r["nav_time"] != "" and not is_collision(r):
            nav, topt = float(r["nav_time"]), float(r["T_opt"])
            err[int(r["scenario"])][int(r["N"])] = abs(nav - topt) / topt

    print(f"{'N':>4} {'clean':>7} {'reach':>6} {'coll':>5} "
          f"{'med%':>8} {'mean_err%':>10} {'std_err%':>9} {'max%':>7} {'#spike>30%':>11}")
    summary = []
    for N in NS:
        rowsN = [r for r in rows if int(r["N"]) == N]
        n_total = len(rowsN)
        n_reach = sum(1 for r in rowsN if int(r["success"]) == 1)
        n_coll = sum(1 for r in rowsN if is_collision(r))
        vals = np.array([err[s][N] for s in scen_ids if N in err[s]])
        n_clean = len(vals)
        if n_clean:
            med = float(np.median(vals))
            mean, std = float(np.mean(vals)), float(np.std(vals))
            mn, mx = float(np.min(vals)), float(np.max(vals))
            n_spike = int(np.sum(vals > SPIKE_THR))
        else:
            med = mean = std = mn = mx = float("nan"); n_spike = 0
        summary.append(dict(N=N, n_total=n_total, n_reach=n_reach, n_collision=n_coll,
                            n_clean=n_clean, median_err=med, mean_err=mean, std_err=std,
                            min_err=mn, max_err=mx, n_spike=n_spike))
        print(f"{N:>4} {n_clean:>3}/{n_total:<3} {n_reach:>5} {n_coll:>5} "
              f"{100*med:>8.2f} {100*mean:>9.2f} {100*std:>8.2f} {100*mx:>6.2f} {n_spike:>10}")

    with open(OUT_CSV, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        wr.writeheader()
        wr.writerows(summary)
    print(f"saved {OUT_CSV}")

    # ---- figure ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for sid in scen_ids:  # faint per-scenario lines
        xs = [N for N in NS if N in err[sid]]
        ys = [100 * err[sid][N] for N in xs]
        if xs:
            ax.plot(xs, ys, color="0.75", lw=0.8, alpha=0.6, zorder=1)
    means = np.array([100 * s["mean_err"] for s in summary])
    stds = np.array([100 * s["std_err"] for s in summary])
    meds = np.array([100 * s["median_err"] for s in summary])
    ax.errorbar(NS, means, yerr=stds, marker="o", color="C0", lw=2.2, capsize=4,
                zorder=3, label=r"mean $\pm$ std across scenarios")
    ax.plot(NS, meds, marker="s", color="C3", lw=2.2, zorder=4, label="median across scenarios")
    ax.set_xlabel("Prediction horizon $N$")
    ax.set_ylabel(r"Relative error $|T-T_{opt}|/T_{opt}$  [%]")
    ax.set_title("NF-MPC nav-time error vs horizon (16 challenging scenarios, deterministic)")
    ax.set_xticks(NS)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=150)
    fig.savefig(OUT_FIG.with_suffix(".pdf"))
    print(f"saved {OUT_FIG}")


if __name__ == "__main__":
    main()
