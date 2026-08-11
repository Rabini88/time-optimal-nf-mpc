"""
run_a2_sweep.py -- extended, RESUMABLE, PARALLEL, auto-extending A2 point-mass ensemble N-study.

Establishes the *typical* NF-MPC nav-time-vs-horizon relationship over a LARGE ensemble of
random worlds (the single canonical world is non-monotone; the median over many worlds trends
down). Point-mass exact double integrator, 30 Hz control, per-world minimal-valid k.

PARALLEL BY SHARDING: launch K copies with `--worker w --nworkers K` (w = 0..K-1). Worker w
owns every world id with `id % K == w`, writes ONLY its own CSV (A2_sweep_raw_w{w}.csv) and its
own per-world npz/json, so there are NO write races and no locking. A2 nav-time does not need
clean solve-timing (that is B1's job), so parallel execution is sound.

Worlds: ids 0-15 are the committed 16 (results/nstudy/scenarios.json), already flown in
A2_committed_0_15.csv (reused, skipped). ids >= 16 are generated DETERMINISTICALLY per id
(rng = SEED_GEN + id), cached to A2_sweep/worlds/world_<id>.json, so any worker reproduces any
world and a resume is exact. Generation: sample field/query -> per-world minimal valid k;
discard k-failures (NF invalid even at k*) -> GT time-optimal feasible at that k. No primitive
gate (any valid navigation task).

Horizons: {12,16,20,24,28} + {32,36,40}. Every (world,N) cell is APPENDED the instant it
finishes; a worker reads all CSVs on startup to skip done cells (crash-safe + resumable).

Runs each worker forever (auto-extends one world at a time in its shard) until a STOP file
appears (results/paper_30hz/A2_sweep/STOP) or the process is killed.

Run one worker:  MPC_SOLVE_TIMEOUT=5.0 <wsl-venv-py> experiments/sitl/run_a2_sweep.py --worker 0 --nworkers 6
Aggregate:       ./.venv/Scripts/python.exe experiments/sitl/aggregate_a2_sweep.py
"""
import os
import sys
import csv
import json
import time
import argparse
from pathlib import Path

os.environ.setdefault("MPC_SOLVE_TIMEOUT", "5.0")
# keep each worker single-threaded so K workers map cleanly onto K cores (no oversubscription)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from experiments.sitl.closed_loop_harness import run_closed_loop_pointmass, NFMPCMethod
from experiments.sitl.run_multi_scenario_nstudy import scenario_world, path_length
from experiments.sitl.gen_scenarios import (
    sample_field, sample_query, N_OBS_RANGE, R_BOUNDARY, U_MAX, V_MAX)
from experiments.ground_truth.python_time_opt_ground_truth import TimeOptimalNFGroundTruth
from experiments.sitl.compute_minimal_k import minimal_valid_k, count_spurious_minima

NS = [12, 16, 20, 24, 28, 32, 36, 40]
MPC_EVERY = 8            # 240/8 = 30 Hz control (the working config)
SIM_STEPS = 9000
SEED_GEN = 20260703      # base seed; world id gets rng = SEED_GEN + id (deterministic per id)

OUT = REPO / "results/paper_30hz/A2_sweep"
(OUT / "traj").mkdir(parents=True, exist_ok=True)
(OUT / "worlds").mkdir(parents=True, exist_ok=True)
COMMITTED = REPO / "results/nstudy/scenarios.json"          # world DEFS for ids 0-15
COMMITTED_CSV = OUT / "A2_committed_0_15.csv"               # reused flights for ids 0-15
STOP = OUT / "STOP"

HDR = ["scenario", "N", "k_nav", "T_opt", "nav_time", "success", "collision", "max_phi",
       "path_ratio", "t_solve_median_ms", "t_solve_p99_ms", "t_solve_max_ms", "n_solve_fail"]


def gt_solve_k(start, target, obst_full, k):
    """GT time-optimal solve at NF parameter k. (T, phi_max, plen) or None if infeasible."""
    s = TimeOptimalNFGroundTruth(list(start), list(target), obst_full,
                                 u_max=U_MAX, v_max=V_MAX, k_nav=k)
    r = s.solve()
    if not (r["success"] and r["phi_max"] <= 1.0 + 1e-3):
        return None
    P = np.asarray(r["P"])
    plen = float(np.sum(np.linalg.norm(np.diff(P, axis=1), axis=0)))
    return float(r["T"]), float(r["phi_max"]), plen


def make_world(rng, wid):
    """Sample one random *valid* world (obstacles + directed query, valid minimal-k NF, GT
    feasible). k-failures discarded. Deterministic for a given rng."""
    while True:
        if STOP.exists():
            return None
        inner = sample_field(rng)
        if len(inner) < N_OBS_RANGE[0]:
            continue
        q = sample_query(rng, inner)
        if q is None:
            continue
        start, target = q
        obst_full = np.vstack([[0.0, 0.0, R_BOUNDARY], inner])
        k, _ = minimal_valid_k(obst_full, target)
        if count_spurious_minima(obst_full, target, k) > 0:
            continue                                        # k-failure: NF invalid even at k*
        res = gt_solve_k(start, target, obst_full, k)
        if res is None:
            continue
        T_opt, phi_max, plen = res
        straight = float(np.linalg.norm(start - target))
        return dict(
            id=wid,
            Obst=[[round(float(v), 4) for v in row] for row in obst_full],
            start=[round(float(start[0]), 4), round(float(start[1]), 4)],
            target=[round(float(target[0]), 4), round(float(target[1]), 4)],
            k_nav=float(k), u_max=U_MAX, v_max=V_MAX, n_obs=int(len(inner)),
            T_opt=round(float(T_opt), 4), gt_phi_max=round(float(phi_max), 4),
            sep=round(straight, 4), detour=round(plen / straight, 3))


def get_world(wid, committed):
    """World def for id `wid`: committed (0-15), cached json, or freshly generated (id>=16).
    Generation is deterministic (rng = SEED_GEN + wid) and cached atomically."""
    if wid < len(committed):
        return committed[wid]
    wf = OUT / "worlds" / f"world_{wid:03d}.json"
    if wf.exists():
        return json.loads(wf.read_text())
    w = make_world(np.random.default_rng(SEED_GEN + wid), wid)
    if w is None:
        return None
    tmp = wf.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(w, indent=2))
    tmp.replace(wf)                                          # atomic publish
    return w


def done_cells():
    """(scenario,N) cells already flown, across the committed CSV and all worker CSVs."""
    cells = set()
    files = [COMMITTED_CSV] + sorted(OUT.glob("A2_sweep_raw_w*.csv"))
    for fp in files:
        if fp.exists():
            with open(fp) as f:
                for row in csv.DictReader(f):
                    cells.add((int(row["scenario"]), int(row["N"])))
    return cells


def append_row(csv_path, row):
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(HDR)
        w.writerow(row)


def run_cell(world, N, csv_path):
    w = scenario_world(world)
    r = run_closed_loop_pointmass(lambda n, wo: NFMPCMethod(n, wo), N=N, seed=0, world=w,
                                  cfg={"sim_steps": SIM_STEPS, "mpc_every": MPC_EVERY})
    straight = float(np.linalg.norm(np.array(w["target"]) - np.array(w["start"])))
    plen = path_length(r["true_pos"]) if r["success"] else np.nan
    row = [world["id"], N, world["k_nav"], world["T_opt"],
           round(r["nav_time"], 3) if r["success"] else "",
           int(r["success"]), int(r["collision"]), round(r["max_phi"], 4),
           round(plen / straight, 4) if r["success"] else "",
           round(r["t_solve_median_ms"], 2), round(r["t_solve_p99_ms"], 2),
           round(r["t_solve_max_ms"], 2), int(r["n_solve_fail"])]
    np.savez_compressed(
        OUT / "traj" / f"world_{world['id']:03d}_N{N}.npz",
        true_pos=np.asarray(r["true_pos"]), u_cmd=np.asarray(r["u_cmd"]),
        phi=np.asarray(r["phi"]), t=np.asarray(r["t"]), t_solve=np.asarray(r["t_solve"]),
        Obst=np.asarray(r["Obst"]), start=np.asarray(r["start"]), target=np.asarray(r["target"]),
        nav_time=r["nav_time"], success=r["success"], max_phi=r["max_phi"],
        k_nav=world["k_nav"], T_opt=world["T_opt"])
    append_row(csv_path, row)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    args = ap.parse_args()
    W, K = args.worker, args.nworkers
    assert 0 <= W < K, "need 0 <= worker < nworkers"

    committed = json.loads(COMMITTED.read_text())["scenarios"]
    my_csv = OUT / f"A2_sweep_raw_w{W}.csv"
    done = done_cells()
    tag = f"[a2-sweep w{W}/{K}]"
    print(f"{tag} committed={len(committed)} worlds, {len(done)} cells done, NS={NS}", flush=True)

    wi = 0
    while True:
        if STOP.exists():
            print(f"{tag} STOP -> clean exit", flush=True)
            return
        if wi % K != W:                    # not this worker's shard
            wi += 1
            continue
        world = get_world(wi, committed)
        if world is None:                  # STOP hit during generation
            print(f"{tag} STOP during generation -> clean exit", flush=True)
            return
        if wi >= len(committed):
            print(f"{tag} world {wi}: k={world['k_nav']} n_obs={world['n_obs']} "
                  f"T_opt={world['T_opt']} detour={world['detour']}", flush=True)
        for N in NS:
            if STOP.exists():
                print(f"{tag} STOP -> clean exit", flush=True)
                return
            if (wi, N) in done:
                continue
            t0 = time.time()
            try:
                r = run_cell(world, N, my_csv)
                nav = ("%.2f" % r["nav_time"]) if r["success"] else "FAIL"
                print(f"{tag} world {wi:3d} N={N:2d}: succ={r['success']} coll={r['collision']} "
                      f"nav={nav} ({time.time()-t0:.0f}s)", flush=True)
            except Exception as e:
                print(f"{tag} world {wi} N={N} ERROR: {e}", flush=True)
                append_row(my_csv, [wi, N, world["k_nav"], world["T_opt"], "", 0, 0, "", "", "", "", "", 0])
            done.add((wi, N))
        wi += 1


if __name__ == "__main__":
    main()
