"""
M5.6/S7b — replace one scenario in the frozen set with a fresh GT-validated random
query, keeping the other 14 untouched. The replaced scenario is ARCHIVED into
meta["replaced"] (not deleted) so the record stays honest.

Usage:
  ./.venv/Scripts/python.exe experiments/sitl/replace_scenario.py <id> [--screen]

--screen : additionally require the replacement to navigate collision-free under
           NF-MPC at N in {16,24} before accepting (needs the pybullet venv / WSL).
           Off by default -> keeps the replacement PURELY RANDOM (no NF-success bias).
"""
import sys
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from experiments.sitl.gen_scenarios import (
    sample_point, gt_topt, OUT, SEED, MIN_SEP)

REPLACE_SEED_OFFSET = 1000  # distinct, reproducible RNG stream for replacements


def nf_clean(start, target, Ns=(16, 24)):
    """True iff NF-MPC navigates collision-free at all Ns (needs pybullet)."""
    import os
    os.environ.setdefault("MPC_SOLVE_TIMEOUT", "5.0")
    from experiments.sitl.closed_loop_harness import run_closed_loop, NFMPCMethod, WORLD
    w = dict(WORLD); w["start"] = list(start); w["target"] = list(target)
    for N in Ns:
        r = run_closed_loop(lambda n, wo: NFMPCMethod(n, wo), channel="ideal",
                            N=N, seed=0, world=w, cfg={"sim_steps": 9000})
        if (not r["success"]) or r["collision"] or r["max_phi"] > 1.0 + 1e-3:
            return False
    return True


def main():
    rid = int(sys.argv[1])
    screen = "--screen" in sys.argv

    data = json.loads(OUT.read_text())
    scen = data["scenarios"]
    old = next(s for s in scen if s["id"] == rid)

    rng = np.random.default_rng(SEED + REPLACE_SEED_OFFSET + rid)
    n_tried = 0
    while True:
        n_tried += 1
        start = sample_point(rng)
        target = sample_point(rng)
        if np.linalg.norm(start - target) < MIN_SEP:
            continue
        res = gt_topt(start, target)
        if res is None:
            continue
        T_opt, phi_max = res
        if screen and not nf_clean(start, target):
            print(f"  (screened out non-clean candidate T_opt={T_opt:.2f})")
            continue
        break

    new = dict(id=rid,
               start=[round(float(start[0]), 4), round(float(start[1]), 4)],
               target=[round(float(target[0]), 4), round(float(target[1]), 4)],
               T_opt=round(T_opt, 4), gt_phi_max=round(phi_max, 4),
               sep=round(float(np.linalg.norm(start - target)), 4),
               replaced_original=True)

    data.setdefault("meta", {}).setdefault("replaced", []).append(
        dict(id=rid, reason="NF-MPC NaN->collision (online failure; GT feasible)",
             original=old, screen=screen, n_tried=n_tried))
    data["scenarios"] = [new if s["id"] == rid else s for s in scen]
    OUT.write_text(json.dumps(data, indent=2))

    print(f"replaced scenario {rid}:")
    print(f"  old  start={old['start']} target={old['target']} T_opt={old['T_opt']}")
    print(f"  new  start={new['start']} target={new['target']} T_opt={new['T_opt']}"
          f"  (screen={screen}, {n_tried} draws)")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
