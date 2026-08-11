"""
log_representative_flight.py -- re-run the ONE representative SITL flight
(N=16, seed 4) used for the Section 8 figures, saving the FULL per-step
signal set (true / mocap / estimate / dropout flags) that the B1 paper run
computed but did not persist.

Why this exists: run_paper.py's _save_flight() stores only true_pos, u_cmd,
phi, t. The state figure needs mocap_pos, est_pos, est_vel and the dropout
mask. run_closed_loop() already logs all of these; we simply re-run the SAME
flight with the SAME config and save everything. Adding logging does not touch
the RNG or the control, so the trajectory reproduces the committed B1 result
(expected nav_time = 7.862 s, max_phi = 0.802).

Run on the SITL machine (WSL, where gym-pybullet-drones + pycffirmware are built):
    python -m experiments.sitl.log_representative_flight

Output: results/paper_30hz/B1_sitl/traj/NFMPC_N16_seed4_LOGGED.npz
It does NOT overwrite any committed file.
"""
import os
from pathlib import Path
import numpy as np

from gym_pybullet_drones.utils.enums import Physics
from experiments.sitl.closed_loop_harness import run_closed_loop, NFMPCMethod

# --- exact B1 config from run_paper.py (kept in sync by hand; verify below) ---
MPC_EVERY = 8
SIM_STEPS = 9000
N = 16
SEED = 4

# Hi-fi switch mirrors run_paper.py: PAPER_HIFI=1 -> aero+motor+IMU plant, output
# under results/paper_30hz_hifi/. Keep HIFI_PARAMS identical to run_paper.HIFI_PARAMS.
HIFI = os.environ.get("PAPER_HIFI", "").strip().lower() not in ("", "0", "false", "no")
HIFI_PARAMS = dict(physics=Physics.PYB_DRAG, motor_noise_frac=0.02,
                   imu_att_sigma_deg=0.3, imu_gyro_sigma_dps=0.2, imu_pos_sigma=0.005)


def gen_dropouts(seed):
    # verbatim copy of run_paper.gen_dropouts
    rng = np.random.default_rng(seed + 1000)
    wins = []
    for _ in range(int(rng.integers(1, 4))):
        t0 = float(rng.uniform(1.0, 8.0))
        wins.append([t0, t0 + float(rng.uniform(0.1, 0.2))])
    return sorted(wins)


def sitl_cfg(seed):
    # verbatim copy of run_paper._sitl_cfg(seed, fixed=False)
    cfg = dict(sigma=0.001, rate_hz=120.0, latency_steps=2, sigma_jerk=8.0,
               dropout_windows=gen_dropouts(seed),
               sim_steps=SIM_STEPS, mpc_every=MPC_EVERY)
    if HIFI:
        cfg.update(HIFI_PARAMS)
    return cfg


def main():
    repo = Path(__file__).resolve().parents[2]
    base = "results/paper_30hz_hifi" if HIFI else "results/paper_30hz"
    out = repo / base / "B1_sitl/traj/NFMPC_N16_seed4_LOGGED.npz"
    out.parent.mkdir(parents=True, exist_ok=True)

    r = run_closed_loop(lambda n, w: NFMPCMethod(n, w),
                        channel="sitl", N=N, seed=SEED, cfg=sitl_cfg(SEED))

    def A(key):
        return np.asarray(r[key])

    np.savez_compressed(
        out,
        t=A("t"),
        true_pos=A("true_pos"), true_vel=A("true_vel"),
        mocap_pos=A("mocap_pos"),          # NaN on steps with no measurement
        est_pos=A("est_pos"), est_vel=A("est_vel"),
        u_cmd=A("u_cmd"), phi=A("phi"),
        dropout=A("dropout"), meas_avail=A("meas_avail"),
        mpc_tick=A("mpc_tick"), t_solve=A("t_solve"),
        Obst=np.asarray(r["Obst"]), start=np.asarray(r["start"]),
        target=np.asarray(r["target"]),
        nav_time=r["nav_time"], success=r["success"], max_phi=r["max_phi"],
        dropout_windows=np.asarray(gen_dropouts(SEED), dtype=float),
    )

    print(f"saved {out}")
    print(f"  mode     = {'HI-FI (aero+motor+IMU)' if HIFI else 'base rigid-body'}")
    print(f"  nav_time = {float(r['nav_time']):.3f} s" + ("" if HIFI else "   (expected 7.862)"))
    print(f"  max_phi  = {float(r['max_phi']):.3f}" + ("" if HIFI else "     (expected 0.802)"))
    print(f"  success  = {bool(r['success'])}   collision = {bool(r['collision'])}")
    print(f"  dropout windows [s] = {gen_dropouts(SEED)}")
    if not HIFI:
        ok = abs(float(r["nav_time"]) - 7.862) < 0.05
        print("  REPRODUCED committed flight." if ok else
              "  WARNING: nav_time differs from committed 7.862 s -- check config drift.")


if __name__ == "__main__":
    main()
