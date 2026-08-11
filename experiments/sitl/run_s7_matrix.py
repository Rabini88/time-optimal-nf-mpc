"""
S7 / G7 — full comparison matrix + §7/§8 artifacts (M5.6).

Methods (all vs the LOCKED S1 T_opt = 7.7012 s):
  NF-MPC (blended, locked)  — the proposed method
  A*+MPC (S4)               — decoupled geometric planner + obstacle-blind tracker
  SST*+MPC best/median (S5) — decoupled kinodynamic planner + obstacle-blind tracker
  Bounded-NF floor (S7)     — bounded potential-field feedback law (MED 2024 style)

§7 = idealized channel (true state -> MPC). §8 = realistic SITL channel
(mocap noise + occlusion dropouts -> constant-accel KF -> MPC), multiple seeds, with
the honest safety verdict (D7): φ_k<1 / collisions logged, baselines NOT re-tuned.

Outputs -> results/s7_g7/.
Usage: python run_s7_matrix.py [ideal|sitl|all]
"""
import sys
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from experiments.sitl.closed_loop_harness import run_closed_loop, NFMPCMethod, T_OPT_LOCKED
from experiments.sitl.astar_mpc_method import AStarMPCMethod
from experiments.sitl.sst_mpc_method import make_sst_method
from experiments.sitl.bounded_nf_method import BoundedNFControlMethod

OUT = REPO / "results" / "s7_g7"
SST_BEST = REPO / "results/s5_g5b/plans/sst_best.npz"
SST_MEDIAN = REPO / "results/s5_g5b/plans/sst_median.npz"

# Representative horizons: NF-MPC swept; baselines are N-independent (rep N).
NF_NS = [12, 16, 20, 24, 28]
REP_N = 20
SEEDS = [0, 1, 2]
SIM_STEPS = 9000                       # 37.5 s cap (covers the 16 s bounded floor)
DROPOUTS = [[2.0, 2.25], [4.0, 4.25]]  # fixed occlusion windows (comparable across methods)


def _factories():
    return [
        ("NF-MPC", lambda N, w: NFMPCMethod(N, w), REP_N),
        ("A*+MPC", lambda N, w: AStarMPCMethod(N, w), REP_N),
        ("SST*+MPC (best)", make_sst_method(str(SST_BEST), "best"), REP_N),
        ("SST*+MPC (median)", make_sst_method(str(SST_MEDIAN), "median"), REP_N),
        ("Bounded-NF floor", lambda N, w: BoundedNFControlMethod(N, w), REP_N),
    ]


def _row(label, res):
    nav = res["nav_time"]
    gap = res["gap_vs_topt"]
    return dict(
        method=label, channel=res["channel"], N=res["N"], seed=res["seed"],
        success=bool(res["success"]), collision=bool(res["collision"]),
        nav_time=(None if np.isnan(nav) else round(float(nav), 3)),
        gap_pct=(None if np.isnan(gap) else round(float(gap) * 100, 2)),
        max_phi=round(float(res["max_phi"]), 4),
        phi_violation=bool(res["phi_violation"]),
        final_dist=round(float(res["final_true_dist"]), 3),
        t_solve_median_ms=round(float(res["t_solve_median_ms"]), 2) if not np.isnan(res["t_solve_median_ms"]) else None,
        t_solve_p99_ms=round(float(res["t_solve_p99_ms"]), 2) if not np.isnan(res["t_solve_p99_ms"]) else None,
        n_solve_fail=int(res["n_solve_fail"]),
    )


def run_ideal():
    """§7: NF-MPC swept + baselines (rep N), ideal channel. Returns rows."""
    rows = []
    OUT.mkdir(parents=True, exist_ok=True)
    # NF-MPC across N
    for N in NF_NS:
        res = run_closed_loop(lambda n, w: NFMPCMethod(n, w), channel="ideal", N=N, seed=0,
                              cfg={"sim_steps": SIM_STEPS})
        rows.append(_row("NF-MPC", res))
        print(f"  [§7] NF-MPC N={N}: {rows[-1]['nav_time']}s gap={rows[-1]['gap_pct']}% maxphi={rows[-1]['max_phi']} succ={rows[-1]['success']}")
    # baselines at rep N
    for label, fac, N in _factories()[1:]:
        res = run_closed_loop(fac, channel="ideal", N=N, seed=0, cfg={"sim_steps": SIM_STEPS})
        rows.append(_row(label, res))
        print(f"  [§7] {label} N={N}: {rows[-1]['nav_time']}s gap={rows[-1]['gap_pct']}% maxphi={rows[-1]['max_phi']} succ={rows[-1]['success']} coll={rows[-1]['collision']}")
    _write_csv(OUT / "s7_section7_ideal.csv", rows)
    return rows


def run_sitl():
    """§8: all methods x seeds, realistic mocap+dropout channel. Returns rows."""
    rows = []
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = dict(sigma=0.001, rate_hz=120.0, latency_steps=2, sigma_jerk=8.0,
               dropout_windows=DROPOUTS, sim_steps=SIM_STEPS)
    nf_rep = ("NF-MPC", lambda N, w: NFMPCMethod(N, w), 16)  # NF rep N=16 (≈optimal)
    methods = [nf_rep] + _factories()[1:]
    for label, fac, N in methods:
        for seed in SEEDS:
            res = run_closed_loop(fac, channel="sitl", N=N, seed=seed, cfg=cfg)
            rows.append(_row(label, res))
            r = rows[-1]
            print(f"  [§8] {label:18s} seed={seed}: nav={r['nav_time']}s succ={r['success']} "
                  f"coll={r['collision']} maxphi={r['max_phi']} phi>1={r['phi_violation']}")
    _write_csv(OUT / "s7_section8_sitl.csv", rows)
    return rows


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    OUT.mkdir(parents=True, exist_ok=True)
    if mode in ("ideal", "all"):
        print("=== §7 idealized matrix ===")
        run_ideal()
    if mode in ("sitl", "all"):
        print("=== §8 realistic SITL matrix (mocap+dropout, seeds) ===")
        run_sitl()
    print("done")


if __name__ == "__main__":
    main()
