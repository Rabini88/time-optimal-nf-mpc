"""
run_paper.py — master driver for the 30 Hz paper simulation suite (M5.6/S7b).

Part A (point-mass, exact MPC model = theory confirmation) + Part B (full CF2X quadrotor +
Crazyflie firmware SITL = experiment). ALL at physics/integration 240 Hz, MPC re-solve 30 Hz
(mpc_every=8), full solves measured vs the 33.3 ms budget. Canonical world for the matrix and
SITL; ensemble (16 random worlds, per-world minimal-k) for the N-study.

Saves raw per-flight data (npz: true_pos/u_cmd/phi/t/t_solve) + summary CSV per part into
results/paper_30hz/<part>/, so all figures are reproducible WITHOUT re-running sims
(see make_figures.py).

Run sequentially/solo for clean solve-time numbers:
  MPC_SOLVE_TIMEOUT=5.0 <wsl-py> experiments/sitl/run_paper.py all
  ... experiments/sitl/run_paper.py A1 A2 B1 B2      # or a subset
"""
import os
import sys
import csv
import json
import time
import subprocess
from pathlib import Path

os.environ.setdefault("MPC_SOLVE_TIMEOUT", "5.0")

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from gym_pybullet_drones.utils.enums import Physics
from experiments.sitl.closed_loop_harness import (
    run_closed_loop, run_closed_loop_pointmass, NFMPCMethod, T_OPT_LOCKED, SIM_FREQ, WORLD_KEY)
from experiments.sitl.astar_mpc_method import AStarMPCMethod
from experiments.sitl.sst_mpc_method import make_sst_method
from experiments.sitl.bounded_nf_method import BoundedNFControlMethod
from experiments.sitl.run_multi_scenario_nstudy import scenario_world, path_length

# --- Hi-fi switch (env PAPER_HIFI=1) --------------------------------------------
# Off (default): base rigid-body suite -> results/paper_30hz/ (unchanged).
# On: higher-fidelity plant/firmware -> results/paper_30hz_hifi/. Adds exactly
# three effects (see closed_loop_harness): aerodynamic drag (Physics.PYB_DRAG),
# multiplicative motor-RPM noise, and inner-loop IMU (attitude+gyro) noise.
# Everything else (world D, k=4, T_opt, 240/30 Hz, N set, seeds, B1/B2 structure,
# outer mocap+KF channel) is identical.
HIFI = os.environ.get("PAPER_HIFI", "").strip().lower() not in ("", "0", "false", "no")
HIFI_PARAMS = dict(
    physics=Physics.PYB_DRAG,     # translational drag (downwash inert @1 drone; gnd-eff dropped: no z-loop)
    motor_noise_frac=0.02,        # 2% per-motor per-tick multiplicative RPM noise (~4% thrust ripple)
    imu_att_sigma_deg=0.3,        # attitude 1-sigma per axis (BMI088 accel+gyro fused residual)
    imu_gyro_sigma_dps=0.2,       # body-rate 1-sigma per axis (BMI088 gyro noise density x BW)
    imu_pos_sigma=0.005,          # 5 mm; inert on the accel-tracking inner loop, kept for faithfulness
)

OUT = REPO / ("results/paper_30hz_hifi" if HIFI else "results/paper_30hz")
MPC_EVERY = 8
HZ = SIM_FREQ / MPC_EVERY                 # 30 Hz
BUDGET_MS = 1000.0 * MPC_EVERY / SIM_FREQ # 33.3 ms
NS = [12, 16, 20, 24, 28]
REP_N = 20                                # baselines are N-independent
SIM_STEPS = 9000
SEEDS_SITL = list(range(10))
_PLANS = REPO / "results/s5_g5b" / ("plans" if WORLD_KEY == "D" else f"plans_{WORLD_KEY}")
SST_BEST = str(_PLANS / "sst_best.npz")       # world-specific SST* plans (replanned per canonical world)
SST_MEDIAN = str(_PLANS / "sst_median.npz")
SCEN = REPO / "results/nstudy/scenarios.json"

MATRIX_HDR = ["method", "N", "nav_time", "gap_pct", "success", "collision", "max_phi",
              "t_solve_median_ms", "t_solve_p99_ms", "t_solve_max_ms", "pct_over_budget",
              "n_solve_fail"]
NSTUDY_HDR = ["scenario", "N", "T_opt", "nav_time", "success", "collision", "max_phi",
              "path_ratio", "t_solve_median_ms", "t_solve_p99_ms", "t_solve_max_ms",
              "pct_over_budget", "n_solve_fail"]


def _safe(s):
    return s.replace("*", "star").replace("+", "").replace(" ", "").replace("(", "").replace(")", "")


def _pct_over(r):
    """% of solves exceeding the 30 Hz budget (33.3 ms), computed from the raw per-tick array
    so it is correct for both channels (the quadrotor path only stores %-over-20.8 ms)."""
    ts = np.asarray(r["t_solve"], dtype=float)
    ts = ts[~np.isnan(ts)] * 1000.0
    return float(100.0 * np.mean(ts > BUDGET_MS)) if len(ts) else np.nan


def _save_flight(r, path):
    """Persist the per-step arrays needed to regenerate every figure."""
    np.savez_compressed(
        path,
        true_pos=np.asarray(r["true_pos"]), u_cmd=np.asarray(r["u_cmd"]),
        phi=np.asarray(r["phi"]), t=np.asarray(r["t"]), t_solve=np.asarray(r["t_solve"]),
        Obst=np.asarray(r["Obst"]), start=np.asarray(r["start"]), target=np.asarray(r["target"]),
        nav_time=r["nav_time"], success=r["success"], max_phi=r["max_phi"])


def _write(path, hdr, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)


def _gap(nav):
    return "" if not np.isfinite(nav) else round(100.0 * (nav - T_OPT_LOCKED) / T_OPT_LOCKED, 2)


def _matrix_row(label, N, r):
    nav = r["nav_time"]
    return [label, N, round(nav, 3) if r["success"] else "", _gap(nav) if r["success"] else "",
            int(r["success"]), int(r["collision"]), round(r["max_phi"], 4),
            round(r["t_solve_median_ms"], 2), round(r["t_solve_p99_ms"], 2),
            round(r["t_solve_max_ms"], 2), round(_pct_over(r), 1), int(r["n_solve_fail"])]


def _pm(fac, N, world=None, seed=0):
    kw = dict(N=N, seed=seed, cfg={"sim_steps": SIM_STEPS, "mpc_every": MPC_EVERY})
    if world is not None:
        kw["world"] = world
    return run_closed_loop_pointmass(fac, **kw)


def gen_dropouts(seed):
    rng = np.random.default_rng(seed + 1000)
    wins = []
    for _ in range(int(rng.integers(1, 4))):
        t0 = float(rng.uniform(1.0, 8.0)); wins.append([t0, t0 + float(rng.uniform(0.1, 0.2))])
    return sorted(wins)


BASELINES = [
    ("A*+MPC", lambda n, w: AStarMPCMethod(n, w)),
    ("SST*+MPC (best)", make_sst_method(SST_BEST, "best")),
    ("SST*+MPC (median)", make_sst_method(SST_MEDIAN, "median")),
    ("Bounded-NF floor", lambda n, w: BoundedNFControlMethod(n, w)),
]


# ------------------------------------------------------------------ Part A
def A1():
    """Point-mass canonical comparison matrix: NF-MPC swept + baselines @ REP_N."""
    od = OUT / "A1_matrix"; (od / "traj").mkdir(parents=True, exist_ok=True)
    rows = []
    for N in NS:
        r = _pm(lambda n, w: NFMPCMethod(n, w), N)
        rows.append(_matrix_row("NF-MPC", N, r)); _save_flight(r, od / "traj" / f"NFMPC_N{N}.npz")
        print(f"  A1 NF-MPC N={N}: {rows[-1][2]}s gap={rows[-1][3]}% coll={r['collision']} "
              f"solve_med={r['t_solve_median_ms']:.1f}ms", flush=True)
    for label, fac in BASELINES:
        r = _pm(fac, REP_N)
        rows.append(_matrix_row(label, REP_N, r)); _save_flight(r, od / "traj" / f"{_safe(label)}_N{REP_N}.npz")
        print(f"  A1 {label} N={REP_N}: {rows[-1][2]}s gap={rows[-1][3]}% coll={r['collision']}", flush=True)
    _write(od / "A1_matrix.csv", MATRIX_HDR, rows)
    print(f"  -> {od/'A1_matrix.csv'}", flush=True)


def A2():
    """Point-mass ensemble N-study: NF-MPC, 16 worlds x N, per-world minimal-k."""
    od = OUT / "A2_nstudy"; (od / "traj").mkdir(parents=True, exist_ok=True)
    scen = json.loads(SCEN.read_text())["scenarios"]
    rows = []
    for s in scen:
        w = scenario_world(s)
        straight = float(np.linalg.norm(np.array(w["target"]) - np.array(w["start"])))
        npz = {}
        for N in NS:
            r = _pm(lambda n, wo: NFMPCMethod(n, wo), N, world=w)
            plen = path_length(r["true_pos"]) if r["success"] else np.nan
            rows.append([s["id"], N, s["T_opt"], round(r["nav_time"], 3) if r["success"] else "",
                         int(r["success"]), int(r["collision"]), round(r["max_phi"], 4),
                         round(plen / straight, 4) if r["success"] else "",
                         round(r["t_solve_median_ms"], 2), round(r["t_solve_p99_ms"], 2),
                         round(r["t_solve_max_ms"], 2), round(_pct_over(r), 1), int(r["n_solve_fail"])])
            npz[f"N{N}"] = np.asarray(r["true_pos"])[:, 0:2]
            _save_flight(r, od / "traj" / f"scenario_{s['id']:02d}_N{N}.npz")   # full data incl. u_cmd
            print(f"  A2 scen{s['id']:2d} N={N}: succ={r['success']} coll={r['collision']} "
                  f"nav={('%.2f' % r['nav_time']) if r['success'] else 'FAIL'}", flush=True)
        npz.update(start=np.array(w["start"]), target=np.array(w["target"]),
                   Obst=np.asarray(w["Obst"]), T_opt=s["T_opt"], k_nav=w["k_nav"])
        np.savez_compressed(od / "traj" / f"scenario_{s['id']:02d}.npz", **npz)
    _write(od / "A2_nstudy_raw.csv", NSTUDY_HDR, rows)
    print(f"  -> {od/'A2_nstudy_raw.csv'}", flush=True)


# ------------------------------------------------------------------ Part B
def _sitl_cfg(seed, fixed=False):
    cfg = dict(sigma=0.001, rate_hz=120.0, latency_steps=2, sigma_jerk=8.0,
               dropout_windows=[[2.0, 2.25], [4.0, 4.25]] if fixed else gen_dropouts(seed),
               sim_steps=SIM_STEPS, mpc_every=MPC_EVERY)
    if HIFI:
        cfg.update(HIFI_PARAMS)   # aero + motor + IMU noise on the noisy SITL flights
    return cfg


def _ideal_cfg():
    # B1 ideal reference: aero plant but NO motor/IMU noise and true-state-to-MPC
    # (clean best-case on the real plant). Base fidelity: plain PYB, no aero.
    cfg = {"sim_steps": SIM_STEPS, "mpc_every": MPC_EVERY}
    if HIFI:
        cfg["physics"] = HIFI_PARAMS["physics"]
    return cfg


def B1():
    """SITL quadrotor: NF-MPC x N x 10 seeds + ideal (mocap + dropouts + KF)."""
    od = OUT / "B1_sitl"; (od / "traj").mkdir(parents=True, exist_ok=True)
    rows = []
    for N in NS:
        for seed in SEEDS_SITL + ["ideal"]:
            if seed == "ideal":
                r = run_closed_loop(lambda n, w: NFMPCMethod(n, w), channel="ideal", N=N, seed=0,
                                    cfg=_ideal_cfg())
            else:
                r = run_closed_loop(lambda n, w: NFMPCMethod(n, w), channel="sitl", N=N, seed=seed,
                                    cfg=_sitl_cfg(seed))
            rows.append(["NF-MPC", N, seed, round(r["nav_time"], 3) if r["success"] else "",
                         _gap(r["nav_time"]) if r["success"] else "", int(r["success"]),
                         int(r["collision"]), round(r["max_phi"], 4),
                         round(r["t_solve_median_ms"], 2), round(r["t_solve_p99_ms"], 2),
                         round(r["t_solve_max_ms"], 2), round(_pct_over(r), 1), int(r["n_solve_fail"])])
            _save_flight(r, od / "traj" / f"NFMPC_N{N}_seed{seed}.npz")
            print(f"  B1 NF-MPC N={N} seed={seed}: succ={r['success']} coll={r['collision']} "
                  f"maxphi={r['max_phi']:.3f} nav={('%.2f' % r['nav_time']) if r['success'] else 'FAIL'} "
                  f"solve_med={r['t_solve_median_ms']:.1f}ms", flush=True)
    _write(od / "B1_sitl_sweep.csv",
           ["method", "N", "seed", "nav_time", "gap_pct", "success", "collision", "max_phi",
            "t_solve_median_ms", "t_solve_p99_ms", "t_solve_max_ms", "pct_over_budget", "n_solve_fail"],
           rows)
    print(f"  -> {od/'B1_sitl_sweep.csv'}", flush=True)


def B2():
    """SITL quadrotor baselines: A*+MPC, SST*(best/median) @ REP_N x 3 seeds (fixed dropouts)."""
    od = OUT / "B2_baselines"; (od / "traj").mkdir(parents=True, exist_ok=True)
    rows = []
    for label, fac in BASELINES[:3]:                       # A*, SST*best, SST*median (no floor)
        for seed in [0, 1, 2]:
            r = run_closed_loop(fac, channel="sitl", N=REP_N, seed=seed, cfg=_sitl_cfg(seed, fixed=True))
            rows.append([label, REP_N, seed, round(r["nav_time"], 3) if r["success"] else "",
                         _gap(r["nav_time"]) if r["success"] else "", int(r["success"]),
                         int(r["collision"]), round(r["max_phi"], 4),
                         round(r["t_solve_median_ms"], 2), round(r["t_solve_p99_ms"], 2),
                         round(r["t_solve_max_ms"], 2), round(_pct_over(r), 1), int(r["n_solve_fail"])])
            _save_flight(r, od / "traj" / f"{_safe(label)}_N{REP_N}_seed{seed}.npz")
            print(f"  B2 {label} seed={seed}: succ={r['success']} coll={r['collision']} "
                  f"maxphi={r['max_phi']:.3f} nav={('%.2f' % r['nav_time']) if r['success'] else 'FAIL'}", flush=True)
    _write(od / "B2_baselines.csv",
           ["method", "N", "seed", "nav_time", "gap_pct", "success", "collision", "max_phi",
            "t_solve_median_ms", "t_solve_p99_ms", "t_solve_max_ms", "pct_over_budget", "n_solve_fail"],
           rows)
    print(f"  -> {od/'B2_baselines.csv'}", flush=True)


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO)).decode().strip()
    except Exception:
        return "unknown"


def _write_manifest():
    """Full reproducibility record for the hi-fi suite: git hash, physics mode,
    every noise parameter, and the complete run config."""
    manifest = dict(
        git_commit=_git_commit(),
        physics_mode=str(HIFI_PARAMS["physics"]),           # Physics.PYB_DRAG
        noise=dict(
            motor_noise_frac=HIFI_PARAMS["motor_noise_frac"],
            motor_noise_model="per-motor per-tick i.i.d. multiplicative Gaussian on commanded RPM, "
                              "clipped to [0, MAX_RPM]; ~4% thrust ripple (F~RPM^2)",
            imu_att_sigma_deg=HIFI_PARAMS["imu_att_sigma_deg"],
            imu_att_model="small-angle rotation (per-axis Gaussian) composed onto the attitude quaternion "
                          "fed to the firmware inner loop",
            imu_gyro_sigma_dps=HIFI_PARAMS["imu_gyro_sigma_dps"],
            imu_gyro_model="additive Gaussian on the body angular rates fed to the firmware inner loop",
            imu_pos_sigma=HIFI_PARAMS["imu_pos_sigma"],
            imu_pos_note="perturbed for faithfulness but inert: the accel-tracking inner loop ignores "
                         "position; outer-loop position sensing is the separate mocap+KF channel",
            rng="np.random.default_rng(seed+5000) per flight; distinct from mocap (seed) and dropout (seed+1000)",
            applies_to="NF-MPC SITL seeds (B1) and baselines (B2); B1 ideal reference = aero plant only, "
                       "no motor/IMU noise, true-state-to-MPC",
        ),
        run_config=dict(
            sim_freq=SIM_FREQ, mpc_hz=HZ, mpc_every=MPC_EVERY, budget_ms=BUDGET_MS,
            Ns=NS, rep_N=REP_N, sitl_seeds=SEEDS_SITL, sim_steps=SIM_STEPS,
            world_key=WORLD_KEY, T_opt=T_OPT_LOCKED, k_nav=4.0, u_max=1.0, v_max=2.0,
            mocap=dict(sigma_m=0.001, rate_hz=120.0, latency_steps=2, sigma_jerk=8.0),
        ),
        note="Higher-fidelity re-run of the 30 Hz SITL suite. Base rigid-body suite is unchanged in "
             "results/paper_30hz/. Per-flight .npz are gitignored but regenerable from this manifest + runner.",
    )
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(f"  -> {OUT/'MANIFEST.json'}", flush=True)


PARTS = {"A1": A1, "A2": A2, "B1": B1, "B2": B2}


def main():
    args = sys.argv[1:] or ["all"]
    todo = list(PARTS) if args == ["all"] else [a for a in args if a in PARTS]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run_config.json").write_text(json.dumps(dict(
        mpc_hz=HZ, mpc_every=MPC_EVERY, sim_freq=SIM_FREQ, budget_ms=BUDGET_MS, Ns=NS,
        rep_N=REP_N, sitl_seeds=SEEDS_SITL, sim_steps=SIM_STEPS, T_opt_canonical=T_OPT_LOCKED,
        canonical_world=WORLD_KEY, hifi=HIFI,
        note="physics/integration 240 Hz, MPC 30 Hz; full solves measured"), indent=2))
    if HIFI:
        _write_manifest()
    for name in todo:
        t0 = time.time()
        print(f"\n=== {name} ===", flush=True)
        PARTS[name]()
        print(f"=== {name} done in {(time.time()-t0)/60:.1f} min ===", flush=True)
    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    main()
