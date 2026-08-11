"""
S7 / G7 — assemble the consolidated §7/§8 comparison tables + figure + safety verdict.

§7 (ideal): NF-MPC rows come from the S2-G1-SIGNED-OFF g1_summary.csv (the locked
reference); baselines (A*+MPC, SST*+MPC best/median, Bounded-NF floor) from the S7
ideal run. §8 (realistic SITL): aggregated mean±std over seeds from the S7 SITL run.
All gaps vs the LOCKED S1 T_opt = 7.7012 s.

Outputs -> results/s7_g7/ : s7_section7_table.md, s7_section8_table.md, comparison.csv,
s7_comparison.png, safety_verdict.json.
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
OUT = REPO / "results" / "s7_g7"
T_OPT = 7.7012

METHOD_ORDER = ["NF-MPC", "A*+MPC", "SST*+MPC (best)", "SST*+MPC (median)", "Bounded-NF floor"]


def _read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def build_section7():
    """NF from the DETERMINISTIC re-run (option c); baselines from S7 ideal run.

    §7 idealized = NF-MPC with the real-time solve timeout removed (full solves =>
    reproducible nav-times). §8 keeps the real-time timeout + noise (variance via
    seeds). NF numbers therefore differ from the G1-locked (timeout=0.1) values.
    """
    nfdet = _read_csv(OUT / "s7_section7_nf_deterministic.csv")
    s7i = _read_csv(OUT / "s7_section7_ideal.csv")
    rows = []
    for r in nfdet:  # NF-MPC swept, deterministic full solves
        nav = float(r["nav_time"])
        rows.append(("NF-MPC", int(r["N"]), nav, float(r["gap_pct"]),
                     float(r["max_phi"]), r["success"] == "True", False,
                     float(r["t_solve_median_ms"]), float(r["t_solve_p99_ms"])))
    for r in s7i:  # baselines only (drop the timing-variant fresh NF rows)
        if r["method"] == "NF-MPC":
            continue
        nav = float(r["nav_time"])
        rows.append((r["method"], int(r["N"]), nav, float(r["gap_pct"]), float(r["max_phi"]),
                     r["success"] == "True", r["collision"] == "True",
                     float(r["t_solve_median_ms"]), float(r["t_solve_p99_ms"])))
    lines = ["| Method | N | nav_time (s) | gap vs T_opt | max φ_k | success | collision | t_solve med (ms) | t_solve p99 (ms) |",
             "|--------|---|--------------|--------------|---------|---------|-----------|------------------|------------------|"]
    for m, N, nav, gap, mphi, succ, coll, tm, tp in rows:
        gs = "≈0%" if abs(gap) < 0.5 else f"{gap:+.1f}%"
        lines.append(f"| {m} | {N} | {nav:.2f} | {gs} | {mphi:.4f} | {succ} | {coll} | {tm:.1f} | {tp:.1f} |")
    return "\n".join(lines), rows


def build_section8():
    """Aggregate mean±std over seeds per method. Returns md + agg dict."""
    s8 = _read_csv(OUT / "s7_section8_sitl.csv")
    by = {}
    for r in s8:
        by.setdefault(r["method"], []).append(r)
    lines = ["| Method | N | nav_time mean±std (s) | gap vs T_opt | success | collisions | max φ_k (worst) | φ_k<1 all seeds |",
             "|--------|---|----------------------|--------------|---------|------------|-----------------|-----------------|"]
    agg = {}
    for m in METHOD_ORDER:
        rs = by.get(m, [])
        if not rs:
            continue
        navs = np.array([float(r["nav_time"]) for r in rs])
        gaps = np.array([float(r["gap_pct"]) for r in rs])
        succ = sum(r["success"] == "True" for r in rs)
        colls = sum(r["collision"] == "True" for r in rs)
        maxphi = max(float(r["max_phi"]) for r in rs)
        viol = any(r["phi_violation"] == "True" for r in rs)
        N = rs[0]["N"]
        agg[m] = dict(nav_mean=float(navs.mean()), nav_std=float(navs.std()), gap_mean=float(gaps.mean()),
                      n_seeds=len(rs), success=succ, collisions=colls, max_phi=maxphi, phi_ok=not viol)
        gs = "≈0%" if abs(gaps.mean()) < 0.5 else f"{gaps.mean():+.1f}%"
        lines.append(f"| {m} | {N} | {navs.mean():.2f} ± {navs.std():.2f} | {gs} | {succ}/{len(rs)} | "
                     f"{colls} | {maxphi:.4f} | {'✅' if not viol else '❌'} |")
    return "\n".join(lines), agg


def make_figure(rows7, agg8):
    # §7 gap per method (baselines rep-N; NF = best across N for the headline bar)
    nf7 = [r for r in rows7 if r[0] == "NF-MPC"]
    nf_best = min(nf7, key=lambda r: abs(r[3]))  # ≈optimal N
    ideal_gap = {"NF-MPC": nf_best[3]}
    for r in rows7:
        if r[0] != "NF-MPC":
            ideal_gap[r[0]] = r[3]
    labels = METHOD_ORDER
    ig = [max(ideal_gap.get(m, np.nan), 0) for m in labels]
    sg = [max(agg8.get(m, {}).get("gap_mean", np.nan), 0) for m in labels]
    x = np.arange(len(labels)); w = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(x - w / 2, ig, w, color="tab:blue", label="§7 idealized")
    ax.bar(x + w / 2, sg, w, color="tab:orange", label="§8 realistic SITL")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8, rotation=12)
    ax.set_ylabel("nav-time gap over T_opt = 7.70 s  [%]")
    ax.set_title("Comparison matrix: NF-MPC vs decoupled baselines vs bounded-control floor")
    for xi, g in zip(x - w / 2, ig):
        if not np.isnan(g): ax.text(xi, g + 2, f"{g:.0f}%", ha="center", fontsize=7)
    for xi, g in zip(x + w / 2, sg):
        if not np.isnan(g): ax.text(xi, g + 2, f"{g:.0f}%", ha="center", fontsize=7)
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "s7_comparison.png", dpi=170, bbox_inches="tight")
    fig.savefig(OUT / "s7_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    md7, rows7 = build_section7()
    md8, agg8 = build_section8()
    (OUT / "s7_section7_table.md").write_text("# §7 — Idealized comparison (vs T_opt = 7.7012 s)\n\n" + md7 + "\n", encoding="utf-8")
    (OUT / "s7_section8_table.md").write_text("# §8 — Realistic SITL comparison (mocap+dropout, seeds 0-2)\n\n" + md8 + "\n", encoding="utf-8")

    all_safe = all(a["phi_ok"] and a["collisions"] == 0 for a in agg8.values())
    verdict = dict(
        T_opt_locked=T_OPT,
        section8_all_success=all(a["success"] == a["n_seeds"] for a in agg8.values()),
        section8_zero_collisions=all(a["collisions"] == 0 for a in agg8.values()),
        section8_phi_k_below_1_all=all(a["phi_ok"] for a in agg8.values()),
        section8_all_safe=all_safe,
        section8_max_phi_by_method={m: round(a["max_phi"], 4) for m, a in agg8.items()},
        section8_gap_by_method={m: round(a["gap_mean"], 1) for m, a in agg8.items()},
        noise_level="mocap sigma=1mm + two 0.25s occlusion dropouts (comparable across methods)",
        d7_note=("At this noise level the obstacle-blind baselines (A*/SST) did NOT violate safety "
                 "(φ_k<1, 0 collisions). Honest D7 outcome: baselines are safe here; separation is nav-time, "
                 "not safety. Harsher/ sustained occlusion would be needed to force a safety separation."),
    )
    (OUT / "safety_verdict.json").write_text(json.dumps(verdict, indent=2))
    print("§7 TABLE\n" + md7 + "\n\n§8 TABLE\n" + md8)
    print("\nSAFETY VERDICT:", json.dumps(verdict, indent=2))
    make_figure(rows7, agg8)
    print(f"\nWrote §7/§8 tables + figure + safety_verdict.json to {OUT}")


if __name__ == "__main__":
    main()
