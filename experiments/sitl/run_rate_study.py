"""
M5.6/S7b — MPC-RATE study on the point-mass plant.

Runs the 16-world ensemble x N on the EXACT double-integrator plant (run_closed_loop_pointmass)
at a chosen MPC re-solve rate, logging full solve-time stats vs that rate's budget. Answers:
can the NF-MPC run fast enough, and does closed-loop quality hold, at 48 / 40 / 30 Hz?

A throwaway warmup flight is run first so the JIT compile does not contaminate the timings.

Usage (WSL):
  NSTUDY_MPC_EVERY=8 MPC_SOLVE_TIMEOUT=5.0 <wsl-py> experiments/sitl/run_rate_study.py   # 30 Hz
  NSTUDY_MPC_EVERY=6 ...                                                                  # 40 Hz
  NSTUDY_MPC_EVERY=5 ...                                                                  # 48 Hz
"""
import os
import sys
import csv
import json
from pathlib import Path

os.environ.setdefault("MPC_SOLVE_TIMEOUT", "5.0")

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from experiments.sitl.closed_loop_harness import run_closed_loop_pointmass, NFMPCMethod, SIM_FREQ
from experiments.sitl.run_multi_scenario_nstudy import scenario_world, NS, SEED, SIM_STEPS

MPC_EVERY = int(os.environ.get("NSTUDY_MPC_EVERY", "5"))
HZ = SIM_FREQ / MPC_EVERY
BUDGET_MS = 1000.0 * MPC_EVERY / SIM_FREQ
SCEN = REPO / "results/nstudy/scenarios.json"
OUT = REPO / f"results/nstudy/rate_pointmass_{int(round(HZ))}hz.csv"


def flight(w, N):
    return run_closed_loop_pointmass(lambda n, wo: NFMPCMethod(n, wo), N=N, seed=SEED,
                                     world=w, cfg={"sim_steps": SIM_STEPS, "mpc_every": MPC_EVERY})


def main():
    scen = json.loads(SCEN.read_text())["scenarios"]
    print(f"RATE STUDY point-mass @ {HZ:.0f} Hz (mpc_every={MPC_EVERY}, budget={BUDGET_MS:.2f} ms), "
          f"{len(scen)}x{len(NS)} flights", flush=True)

    # warmup so JIT compile does not pollute the recorded solve times
    flight(scenario_world(scen[0]), NS[0])
    print("  (warmup done)", flush=True)

    rows = []
    for s in scen:
        w = scenario_world(s)
        for N in NS:
            r = flight(w, N)
            rows.append([s["id"], N, s["T_opt"],
                         round(r["nav_time"], 3) if r["success"] else "",
                         int(r["success"]), int(r["collision"]), round(r["max_phi"], 4),
                         round(r["t_solve_median_ms"], 2), round(r["t_solve_p99_ms"], 2),
                         round(r["t_solve_max_ms"], 2), round(r["pct_over_budget"], 1),
                         int(r["n_solve_fail"])])
            print(f"  scen {s['id']:2d} N={N:2d}: succ={r['success']} coll={r['collision']} "
                  f"nav={('%.2f' % r['nav_time']) if r['success'] else 'FAIL':>6} | "
                  f"solve med={r['t_solve_median_ms']:.1f} p99={r['t_solve_p99_ms']:.1f} "
                  f"max={r['t_solve_max_ms']:.1f}ms over={r['pct_over_budget']:.0f}%", flush=True)

    with open(OUT, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["scenario", "N", "T_opt", "nav_time", "success", "collision", "max_phi",
                     "t_solve_median_ms", "t_solve_p99_ms", "t_solve_max_ms",
                     "pct_over_budget", "n_solve_fail"])
        wr.writerows(rows)
    print(f"saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
