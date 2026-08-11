"""
aggregate_a2_sweep.py -- summarize the extended A2 sweep into a gap-vs-N table.

Re-runnable at ANY time as the sweep grows (run_a2_sweep.py appends live). Reads
results/paper_30hz/A2_sweep/A2_sweep_raw.csv; per world the gap = |nav_time - T_opt|/T_opt*100
over CLEAN runs only (success, no collision, phi_k <= 1). Safety (reach/collision) is reported
separately from nav-time, per the A2 design. Median is the headline metric (robust to the
scattered homotopy traps); mean +/- std is shown but is outlier-sensitive.

Run: ./.venv/Scripts/python.exe experiments/sitl/aggregate_a2_sweep.py
"""
import csv
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SWEEP = REPO / "results/paper_30hz/A2_sweep"
OUT = SWEEP / "A2_sweep_summary.md"
NS = [12, 16, 20, 24, 28, 32, 36, 40]


def _load_rows():
    """All flights: the reused committed 0-15 CSV plus every parallel worker CSV."""
    rows = []
    files = [SWEEP / "A2_committed_0_15.csv"] + sorted(SWEEP.glob("A2_sweep_raw_w*.csv"))
    for fp in files:
        if fp.exists():
            rows.extend(csv.DictReader(open(fp)))
    return rows


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    rows = _load_rows()
    gaps = {N: [] for N in NS}
    reach = {N: 0 for N in NS}
    coll = {N: 0 for N in NS}
    tot = {N: 0 for N in NS}
    worlds = set()
    for r in rows:
        N = int(r["N"])
        if N not in gaps:
            continue
        worlds.add(int(r["scenario"]))
        tot[N] += 1
        succ = r["success"] == "1"
        bad = (r["collision"] == "1") or ((_f(r["max_phi"]) or 0.0) > 1.001)
        if succ:
            reach[N] += 1
        if bad:
            coll[N] += 1
        nav, T = _f(r["nav_time"]), _f(r["T_opt"])
        if succ and not bad and nav and T:
            gaps[N].append(abs(nav - T) / T * 100.0)

    lines = ["| $N$ | worlds | reach | unsafe | median gap % | mean$\\pm$std % | $\\le$5% | $\\le$10% |",
             "|---|---|---|---|---|---|---|---|"]
    for N in NS:
        v = gaps[N]
        if not v:
            lines.append(f"| {N} | 0 | {reach[N]}/{tot[N]} | {coll[N]} | -- | -- | -- | -- |")
            continue
        med = st.median(v)
        mean = st.mean(v)
        sd = st.pstdev(v) if len(v) > 1 else 0.0
        p5 = 100.0 * sum(x <= 5 for x in v) / len(v)
        p10 = 100.0 * sum(x <= 10 for x in v) / len(v)
        lines.append(f"| {N} | {len(v)} | {reach[N]}/{tot[N]} | {coll[N]} | "
                     f"{med:.2f} | {mean:.1f}$\\pm${sd:.1f} | {p5:.0f}% | {p10:.0f}% |")

    n_worlds = len(worlds)
    n_flights = len(rows)
    hdr = (f"# A2 extended sweep -- NF-MPC gap vs prediction horizon $N$\n\n"
           f"Point-mass ensemble, {n_worlds} random worlds, {n_flights} flights so far. "
           f"Gap $=|t_f-T_{{opt}}|/T_{{opt}}$ over clean runs (success, no collision, "
           f"$\\varphi_k\\le1$). Median is the headline; mean is outlier-sensitive.\n\n")
    table = "\n".join(lines)
    OUT.write_text(hdr + table + "\n")
    print(hdr + table)
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
