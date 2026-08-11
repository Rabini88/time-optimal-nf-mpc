"""
S5 / G5b verification: SST*+MPC decoupled baseline, end-to-end in the S2 harness.

Consumes the fixed OMPL SST* plans (best + median, planned offline by
`plan_sst_ompl.py`), regulates each with the SAME obstacle-blind D4 tracker as S4
(feeding the plan's u_ff as feedforward), runs both channels (ideal + SITL) on the
canonical world, logs phi_k for reporting (D8), and asserts tracker reuse +
obstacle-blindness. Writes results to results/s5_g5b/ and appends SST*+MPC rows to
the consolidated comparison table.

D6: the plan set is FIXED (best + median); we do NOT multiply plan-randomness by
seed-randomness — one representative horizon (N=20, seed 0) per (plan, channel).

Usage:
  python verify_s5_g5b.py          # full: ensure plans, run best+median x ideal+sitl
  python verify_s5_g5b.py smoke    # one ideal best-plan flight
"""
import sys
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from experiments.sitl.closed_loop_harness import run_closed_loop, WORLD, T_OPT_LOCKED
from experiments.sitl.sst_mpc_method import make_sst_method, SSTMPCMethod
from experiments.sitl.verify_s4_g5a import assert_obstacle_blind
from src.controllers.AStarMPCBaseline import ObstacleBlindLQRTracker
from src.controllers.sst_planner import SSTPlan

RESULTS = REPO / "results" / "s5_g5b"
PLANS = RESULTS / "plans"
TABLE_CSV = REPO / "results" / "m5p6_results.csv"
TABLE_MD = REPO / "results" / "m5p6_results_table.md"
SYS_PY = "/usr/bin/python3"
REP_N = 20  # representative horizon (SST*+MPC quality is N-independent, like A*+MPC)


def ensure_plans(n_plans=11, time_limit=15.0):
    best, median = PLANS / "sst_best.npz", PLANS / "sst_median.npz"
    if best.exists() and median.exists():
        return
    print("SST* plans missing -> planning with system-python OMPL ...")
    subprocess.run([SYS_PY, str(REPO / "experiments/sitl/plan_sst_ompl.py"),
                    str(n_plans), str(time_limit)], cwd=str(REPO), check=True)


def assert_tracker_reuse():
    """G5b: SST*+MPC must reuse the SAME obstacle-blind D4 tracker, not a new one."""
    m = SSTMPCMethod(N=10, world=WORLD, plan_path=str(PLANS / "sst_best.npz"))
    assert isinstance(m.tracker, ObstacleBlindLQRTracker), "SST*+MPC tracker is not the S4 D4 tracker"
    assert_obstacle_blind()  # same code-token / signature / attribute scan as S4
    print("[TRACKER REUSE] PASS — SST*+MPC uses the shared obstacle-blind ObstacleBlindLQRTracker.")


def report_plans():
    info = {}
    for label in ("best", "median"):
        p = SSTPlan.load(str(PLANS / f"sst_{label}.npz"))
        maxv = float(np.max(np.linalg.norm(p.vel, axis=1)))
        maxu = float(np.max(np.linalg.norm(p.uff, axis=1)))
        plen = float(np.sum(np.linalg.norm(np.diff(p.pos, axis=0), axis=1)))
        info[label] = dict(T=p.T, cost=p.cost, path_len=plen, max_u=maxu, max_v=maxv,
                           u_feasible=bool(maxu <= 1.0 + 1e-2), v_feasible=bool(maxv <= 2.0 + 1e-2))
    print("[SST* PLANS] " + json.dumps(info, indent=2))
    (RESULTS / "plan_summary.json").write_text(json.dumps(info, indent=2))
    for label, d in info.items():
        assert d["u_feasible"] and d["v_feasible"], f"{label} plan violates u/nu bounds"
    return info


def run_one(label, channel, N=REP_N, seed=0):
    factory = make_sst_method(str(PLANS / f"sst_{label}.npz"), label=label)
    # SST* plans are slow (best ~12.5 s, median ~19 s); extend the sim window past
    # the default 12.5 s so the (honest, slow) plan can actually finish.
    res = run_closed_loop(factory, channel=channel, N=N, seed=seed, cfg={"sim_steps": 7200})
    true_pos = res["true_pos"]
    row = dict(
        method=res["method"], plan=label, channel=res["channel"], N=res["N"], seed=res["seed"],
        success=res["success"], collision=res["collision"], nav_time=res["nav_time"],
        max_phi=res["max_phi"], phi_violation=res["phi_violation"], gap_vs_topt=res["gap_vs_topt"],
        max_abs_x=float(np.max(np.abs(true_pos[:, 0]))), final_true_dist=res["final_true_dist"],
        n_solve_fail=res["n_solve_fail"], t_solve_median_ms=res["t_solve_median_ms"],
        t_solve_p99_ms=res["t_solve_p99_ms"], t_solve_max_ms=res["t_solve_max_ms"],
        pct_over_20p8ms=res["pct_over_20p8ms"],
    )
    gap = res["gap_vs_topt"] * 100 if not np.isnan(res["gap_vs_topt"]) else np.nan
    nav = res["nav_time"] if not np.isnan(res["nav_time"]) else float("nan")
    print(f"[SST*-{label:6s} {channel:5s} N={N}] success={res['success']} collision={res['collision']} "
          f"nav={nav:.2f}s gap={gap:.1f}% max_phi={res['max_phi']:.4f} phi>1={res['phi_violation']} "
          f"t_solve_med={res['t_solve_median_ms']:.1f}ms n_fail={res['n_solve_fail']}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    save = {k: v for k, v in res.items() if k not in ("recording_dir", "cfg")}
    save["cfg_json"] = json.dumps(res.get("cfg", {}))
    np.savez_compressed(RESULTS / f"sst_{label}_{channel}_N{N}_seed{seed}.npz", **save)
    return row


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    RESULTS.mkdir(parents=True, exist_ok=True)
    ensure_plans()
    assert_tracker_reuse()
    report_plans()

    if mode == "smoke":
        run_one("best", "ideal")
        return

    rows = []
    for label in ("best", "median"):
        for channel in ("ideal", "sitl"):
            rows.append(run_one(label, channel))

    keys = list(rows[0].keys())
    with open(RESULTS / "s5_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    _append_table(rows)
    print(f"\nWrote {RESULTS/'s5_summary.csv'} and appended SST*+MPC rows to the comparison table.")


def _append_table(rows):
    csv_rows, md_rows = [], []
    for r in rows:
        method = f"SST*+MPC ({r['plan']})"
        gap = "" if np.isnan(r["gap_vs_topt"]) else f"{r['gap_vs_topt']*100:.2f}"
        nav = "" if (r["nav_time"] is None or np.isnan(r["nav_time"])) else f"{r['nav_time']:.3f}"
        csv_rows.append([method, r["channel"], r["N"], nav, gap, f"{r['max_phi']:.4f}",
                         r["success"], r["collision"], f"{r['t_solve_median_ms']:.2f}",
                         f"{r['t_solve_p99_ms']:.2f}"])
        gmd = "—" if np.isnan(r["gap_vs_topt"]) else f"{r['gap_vs_topt']*100:.2f}%"
        nmd = "—" if (r["nav_time"] is None or np.isnan(r["nav_time"])) else f"{r['nav_time']:.2f}"
        md_rows.append(f"| {method} | {r['channel']} | {r['N']} | {nmd} | {gmd} | "
                       f"{r['max_phi']:.4f} | {r['success']} | {r['collision']} | "
                       f"{r['t_solve_median_ms']:.2f} | {r['t_solve_p99_ms']:.2f} |")
    if TABLE_CSV.exists():
        with open(TABLE_CSV, "a", newline="") as f:
            csv.writer(f).writerows(csv_rows)
    if TABLE_MD.exists():
        md = TABLE_MD.read_text(encoding="utf-8").splitlines()
        last = max(i for i, l in enumerate(md)
                   if l.strip().startswith("| NF-MPC") or l.strip().startswith("| A*+MPC")
                   or l.strip().startswith("| SST*+MPC"))
        md = md[:last + 1] + md_rows + md[last + 1:]
        TABLE_MD.write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
