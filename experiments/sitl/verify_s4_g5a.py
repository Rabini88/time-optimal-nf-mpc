"""
S4 / G5a verification: A*+MPC decoupled baseline, end-to-end in the S2 harness.

Runs the A*+MPC method on the canonical world (CONFIGS["D"]) over both channels
(idealized + SITL), logs phi_k along the executed path (D8, reporting only), and
asserts the tracker is genuinely obstacle-blind (D4). Writes results to
results/s4_g5a/ and appends A*+MPC rows to the consolidated m5p6 comparison table.

Usage:
  python verify_s4_g5a.py smoke   # one ideal N=20 flight + obstacle-blind + D9 checks
  python verify_s4_g5a.py         # full sweep, ideal + sitl, seed 0
"""
import sys
import io
import csv
import json
import inspect
import tokenize
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.sitl.closed_loop_harness import run_closed_loop, WORLD, T_OPT_LOCKED
from experiments.sitl.astar_mpc_method import AStarMPCMethod
from src.controllers.AStarMPCBaseline import ObstacleBlindLQRTracker

RESULTS = Path(__file__).resolve().parents[2] / "results" / "s4_g5a"
TABLE_CSV = Path(__file__).resolve().parents[2] / "results" / "m5p6_results.csv"
TABLE_MD = Path(__file__).resolve().parents[2] / "results" / "m5p6_results_table.md"


def _code_only(src):
    """Lower-cased executable tokens of `src`, with comments and string literals
    (incl. docstrings) stripped — so the obstacle-blind scan inspects code, not prose."""
    toks = tokenize.generate_tokens(io.StringIO(src).readline)
    return " ".join(t.string for t in toks
                    if t.type not in (tokenize.COMMENT, tokenize.STRING)).lower()


def assert_obstacle_blind():
    """D4 check: the tracker carries NO obstacle / NF terms anywhere (in code)."""
    low = _code_only(inspect.getsource(ObstacleBlindLQRTracker))
    low = low.replace(ObstacleBlindLQRTracker.__name__.lower(), "")  # ignore the class name itself
    for banned in ("obst", "phi", "beta", "navigation", "drone_radius"):
        assert banned not in low, f"tracker code references '{banned}' — not obstacle-blind"
    sig = inspect.signature(ObstacleBlindLQRTracker.__init__)
    assert "Obst" not in sig.parameters and "obstacles" not in sig.parameters, \
        "tracker __init__ takes an obstacle argument — not obstacle-blind"
    trk = ObstacleBlindLQRTracker(N=10, dt=0.2, u_max=1.0, nu_max=2.0)
    attrs = [a for a in dir(trk) if "obst" in a.lower() or "phi" in a.lower()]
    assert not attrs, f"tracker instance exposes obstacle/phi attributes: {attrs}"
    print("[OBSTACLE-BLIND] PASS — tracker has no obstacle/NF terms (params, source, attrs).")


def report_d9_profile():
    """D9 check: the time-optimal reference respects ||u||<=u_max and ||nu||<=nu_max."""
    m = AStarMPCMethod(N=20, world=WORLD)
    max_u, max_v = m.profile_bounds()
    path_len = float(m.profile["s"][-1])
    info = dict(
        astar_path_pts=int(len(m.astar_path)),
        astar_path_len=float(np.sum(np.linalg.norm(np.diff(m.astar_path, axis=0), axis=1))),
        smooth_path_len=path_len,
        d9_total_time=float(m.t_path),
        d9_mean_speed=path_len / m.t_path,
        d9_max_u=max_u, u_max=m.u_max, u_feasible=bool(max_u <= m.u_max + 1e-2),
        d9_max_v=max_v, nu_max=m.nu_max, v_feasible=bool(max_v <= m.nu_max + 1e-2),
        grid_res=0.1, inflation_drone_radius=0.1,
    )
    print("[D9 PROFILE] " + json.dumps(info, indent=2))
    assert info["u_feasible"], f"D9 demands ||u||={max_u:.3f} > u_max={m.u_max}"
    assert info["v_feasible"], f"D9 demands ||nu||={max_v:.3f} > nu_max={m.nu_max}"
    return info


def run_one(channel, N, seed=0):
    res = run_closed_loop(AStarMPCMethod, channel=channel, N=N, seed=seed)
    true_pos = res["true_pos"]
    max_abs_x = float(np.max(np.abs(true_pos[:, 0])))
    row = dict(
        method=res["method"], channel=res["channel"], N=res["N"], seed=res["seed"],
        success=res["success"], collision=res["collision"], nav_time=res["nav_time"],
        max_phi=res["max_phi"], phi_violation=res["phi_violation"],
        gap_vs_topt=res["gap_vs_topt"], max_abs_x=max_abs_x,
        final_true_dist=res["final_true_dist"], n_solve_fail=res["n_solve_fail"],
        t_solve_median_ms=res["t_solve_median_ms"], t_solve_p99_ms=res["t_solve_p99_ms"],
        t_solve_max_ms=res["t_solve_max_ms"], pct_over_20p8ms=res["pct_over_20p8ms"],
    )
    gap = res["gap_vs_topt"] * 100 if not np.isnan(res["gap_vs_topt"]) else np.nan
    nav = res["nav_time"] if not np.isnan(res["nav_time"]) else float("nan")
    print(f"[{channel:5s} N={N:2d}] success={res['success']} collision={res['collision']} "
          f"nav={nav:.2f}s gap={gap:.1f}% max_phi={res['max_phi']:.4f} "
          f"phi>1={res['phi_violation']} t_solve_med={res['t_solve_median_ms']:.1f}ms "
          f"n_fail={res['n_solve_fail']}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    save = {k: v for k, v in res.items() if k not in ("recording_dir", "cfg")}
    save["cfg_json"] = json.dumps(res.get("cfg", {}))
    np.savez_compressed(RESULTS / f"astar_{channel}_N{N}_seed{seed}.npz", **save)
    return row


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    RESULTS.mkdir(parents=True, exist_ok=True)

    assert_obstacle_blind()
    d9 = report_d9_profile()
    with open(RESULTS / "d9_profile.json", "w") as f:
        json.dump(d9, f, indent=2)

    if mode == "smoke":
        run_one("ideal", 20)
        return

    rows = []
    horizons = [12, 16, 20, 24, 28]
    for N in horizons:
        rows.append(run_one("ideal", N))
    for N in horizons:
        rows.append(run_one("sitl", N))

    # S4 summary
    keys = list(rows[0].keys())
    with open(RESULTS / "s4_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # Append A*+MPC rows to the consolidated comparison table (additive).
    _append_table(rows)

    print(f"\nWrote {RESULTS/'s4_summary.csv'} and appended A*+MPC rows to the comparison table.")


def _append_table(rows):
    new_csv = []
    for r in rows:
        gap = "" if np.isnan(r["gap_vs_topt"]) else f"{r['gap_vs_topt']*100:.2f}"
        nav = "" if (r["nav_time"] is None or np.isnan(r["nav_time"])) else f"{r['nav_time']:.3f}"
        new_csv.append([
            "A*+MPC", r["channel"], r["N"], nav, gap, f"{r['max_phi']:.4f}",
            r["success"], r["collision"],
            f"{r['t_solve_median_ms']:.2f}", f"{r['t_solve_p99_ms']:.2f}",
        ])
    # CSV
    if TABLE_CSV.exists():
        with open(TABLE_CSV, "a", newline="") as f:
            csv.writer(f).writerows(new_csv)
    # Markdown table
    if TABLE_MD.exists():
        md = TABLE_MD.read_text(encoding="utf-8").splitlines()
        new_md = []
        for r in rows:
            gap = "—" if np.isnan(r["gap_vs_topt"]) else f"{r['gap_vs_topt']*100:.2f}%"
            nav = "—" if (r["nav_time"] is None or np.isnan(r["nav_time"])) else f"{r['nav_time']:.2f}"
            new_md.append(f"| A*+MPC | {r['channel']} | {r['N']} | {nav} | {gap} | "
                          f"{r['max_phi']:.4f} | {r['success']} | {r['collision']} | "
                          f"{r['t_solve_median_ms']:.2f} | {r['t_solve_p99_ms']:.2f} |")
        # insert after the last existing table row (last line starting with '| ' that is not header/sep)
        last_row_idx = max(i for i, l in enumerate(md) if l.strip().startswith("| NF-MPC")
                           or l.strip().startswith("| A*+MPC"))
        md = md[:last_row_idx + 1] + new_md + md[last_row_idx + 1:]
        TABLE_MD.write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
