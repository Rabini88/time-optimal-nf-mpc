"""
S7 §7 fix — re-run NF-MPC idealized DETERMINISTICALLY (user decision: option (c)).

Runs the §7 NF-MPC N-sweep with the real-time solve timeout removed
(MPC_SOLVE_TIMEOUT high => every solve completes => no timing-driven fallbacks =>
reproducible nav-times). §8 keeps the real-time timeout + noise (variance shown via
seeds). Writes results/s7_g7/s7_section7_nf_deterministic.csv.

Run:  MPC_SOLVE_TIMEOUT=5.0 python experiments/sitl/rerun_s7_nf_deterministic.py
"""
import os
import sys
import csv
from pathlib import Path

os.environ.setdefault("MPC_SOLVE_TIMEOUT", "5.0")  # deterministic: full solves

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from experiments.sitl.closed_loop_harness import run_closed_loop, NFMPCMethod

NS = [12, 16, 20, 24, 28]


def run(N):
    return run_closed_loop(lambda n, w: NFMPCMethod(n, w), channel="ideal", N=N, seed=0,
                           cfg={"sim_steps": 9000})


def main():
    print(f"MPC_SOLVE_TIMEOUT = {os.environ['MPC_SOLVE_TIMEOUT']} s (deterministic full solves)")
    rows = []
    for N in NS:
        r = run(N)
        gap = r["gap_vs_topt"] * 100
        rows.append(["NF-MPC", N, round(r["nav_time"], 3), round(gap, 2),
                     round(r["max_phi"], 4), r["success"],
                     round(r["t_solve_median_ms"], 2), round(r["t_solve_p99_ms"], 2)])
        print(f"  NF-MPC N={N}: nav={r['nav_time']:.3f}s gap={gap:+.1f}% "
              f"maxphi={r['max_phi']:.4f} succ={r['success']} tmed={r['t_solve_median_ms']:.1f}ms")

    # determinism check on the previously-variant N=24
    n24 = [round(run(24)["nav_time"], 3) for _ in range(2)]
    print(f"  determinism N=24 x2: {n24} -> identical: {n24[0] == n24[1]}")

    out = REPO / "results/s7_g7/s7_section7_nf_deterministic.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "N", "nav_time", "gap_pct", "max_phi", "success",
                    "t_solve_median_ms", "t_solve_p99_ms"])
        w.writerows(rows)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
