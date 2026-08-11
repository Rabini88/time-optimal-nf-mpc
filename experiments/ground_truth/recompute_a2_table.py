"""
recompute_a2_table.py — regenerate the Section VII-A ensemble table (tab:nstudy) and the
balanced-panel (R21) numbers from the committed A2 sweep CSVs and the GLOBAL optima in
results/paper_30hz/A2_sweep/global_topt.csv (produced by resolve_a2_global.py).

Gap = |t_f - t_f*| / t_f*, t_f* = that world's global open-loop optimum. Safe run =
reached the target, no collision, max phi_k <= 1. The balanced panel is the set of worlds
with a safe run at every horizon.

Usage:  ./.venv/Scripts/python.exe experiments/ground_truth/recompute_a2_table.py
"""
import csv, glob, statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SW = REPO / "results/paper_30hz/A2_sweep"
NS = [12, 16, 20, 24, 28, 32, 36, 40]

rows = {}
for f in [SW / "A2_committed_0_15.csv"] + sorted(SW.glob("A2_sweep_raw_w*.csv")):
    for r in csv.DictReader(open(f)):
        rows[(int(r["scenario"]), int(r["N"]))] = r

topt = {int(r["world"]): float(r["T_opt_new"]) for r in csv.DictReader(open(SW / "global_topt.csv"))
        if r["T_opt_new"] not in ("", "FAIL")}

scens = sorted({s for (s, _) in rows})
def safe(r): return int(float(r["success"])) == 1 and int(float(r["collision"])) == 0 and float(r["max_phi"]) <= 1.0
def gap(r, s): t, o = float(r["nav_time"]), topt[s]; return abs(t - o) / o * 100
def w5(g): return 100.0 * sum(1 for x in g if x <= 5.0) / len(g)

panel = [s for s in scens if all((s, N) in rows and safe(rows[(s, N)]) for N in NS)]
print(f"{len(scens)} worlds, {len(topt)} global optima, balanced panel = {len(panel)}\n")

print("tab:nstudy (full panel):  N | n | median | mean+/-std | within-5%")
for N in NS:
    ss = [s for s in scens if (s, N) in rows and safe(rows[(s, N)]) and s in topt]
    g = [gap(rows[(s, N)], s) for s in ss]
    print(f"  {N:>2} | {len(g):>2} | {st.median(g):>4.2f} | {st.mean(g):>4.1f}+/-{st.pstdev(g):>4.1f} | {w5(g):>3.0f}%")

print("\nR21 (balanced panel):  N | median | within-5%")
for N in (12, 40):
    g = [gap(rows[(s, N)], s) for s in panel]
    print(f"  {N:>2} | {st.median(g):>4.2f} | {w5(g):>3.0f}%")
