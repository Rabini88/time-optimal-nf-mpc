"""
M5.6/S7b — run ONE scenario (by id) x all N and splice it into nstudy_raw.csv,
replacing any existing rows for that id. Used after replace_scenario.py to patch
the swapped scenario 5 into the sweep results without re-running all 75 flights.

Run (WSL, AFTER the main sweep has written nstudy_raw.csv):
  MPC_SOLVE_TIMEOUT=5.0 /home/leeorr/venv_linux/bin/python3 \
      experiments/sitl/run_one_scenario.py 5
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

from experiments.sitl.closed_loop_harness import run_closed_loop, NFMPCMethod
from experiments.sitl.run_multi_scenario_nstudy import (
    NS, SEED, SIM_STEPS, path_length, OUT, SCEN, scenario_world)


def main():
    rid = int(sys.argv[1])
    data = json.loads(SCEN.read_text())
    s = next(x for x in data["scenarios"] if x["id"] == rid)
    w = scenario_world(s)  # per-scenario random obstacle field
    straight = float(np.linalg.norm(np.array(w["target"]) - np.array(w["start"])))

    new_rows = []
    for N in NS:
        r = run_closed_loop(lambda n, wo: NFMPCMethod(n, wo), channel="ideal",
                            N=N, seed=SEED, world=w, cfg={"sim_steps": SIM_STEPS})
        plen = path_length(r["true_pos"]) if r["success"] else np.nan
        new_rows.append([rid, N, s["T_opt"],
                         round(r["nav_time"], 3) if r["success"] else "",
                         int(r["success"]), int(r["collision"]), round(r["max_phi"], 4),
                         round(plen, 3) if r["success"] else "",
                         round(plen / straight, 4) if r["success"] else "",
                         round(r["t_solve_median_ms"], 2), int(r["n_solve_fail"])])
        tag = f"nav={r['nav_time']:.3f}s" if r["success"] else "FAIL"
        print(f"  scen {rid} N={N:2d}: {tag:14s} T_opt={s['T_opt']:.3f} "
              f"maxphi={r['max_phi']:.3f} coll={r['collision']}")

    # splice: keep all rows whose scenario != rid, then append the fresh ones
    header, kept = None, []
    with open(OUT) as f:
        rd = csv.reader(f)
        header = next(rd)
        for row in rd:
            if int(row[0]) != rid:
                kept.append(row)
    with open(OUT, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        wr.writerows(kept)
        wr.writerows(new_rows)
    print(f"spliced scenario {rid} ({len(new_rows)} rows) into {OUT}")


if __name__ == "__main__":
    main()
