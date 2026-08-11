"""
resolve_a2_global.py — re-solve the 91-world A2 ensemble time-optimal optima with the
HOMOTOPY-DIVERSE multi-start (reuses resolve_global_topt.solve_global). The A2_sweep
references were computed by the 2-warm-start solver and are LOCAL on multi-homotopy
worlds (the closed-loop NF-MPC beats 53/91 of them). Each world is reconstructed from
its committed traj npz (Obst/start/target/k_nav), and the multi-start is seeded with the
FASTEST safe closed-loop route for that world so it can find the good homotopy class.

Writes results/paper_30hz/A2_sweep/global_topt.csv incrementally (resumable).

Usage (Windows venv, casadi only):
  ./.venv/Scripts/python.exe experiments/ground_truth/resolve_a2_global.py <world_id | all>
"""
import sys, glob, csv, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.ground_truth.resolve_global_topt import solve_global

TRAJ = REPO / "results/paper_30hz/A2_sweep/traj"
OUT = REPO / "results/paper_30hz/A2_sweep/global_topt.csv"


def world_from_npz(wid):
    """Reconstruct a world from its traj npz. Returns (meta, seed_route, min_nav)."""
    files = sorted(glob.glob(str(TRAJ / f"world_{wid:03d}_N*.npz")))
    if not files:
        return None, None, None
    meta, best = None, None
    for f in files:
        z = np.load(f, allow_pickle=True)
        if meta is None:
            meta = dict(Obst=np.asarray(z["Obst"]), start=np.asarray(z["start"])[:2],
                        target=np.asarray(z["target"])[:2], k_nav=float(z["k_nav"]),
                        T_opt_old=float(z["T_opt"]))
        safe = bool(z["success"]) and float(z["max_phi"]) <= 1.0
        nav = float(z["nav_time"])
        if safe and (best is None or nav < best[0]):
            best = (nav, np.asarray(z["true_pos"]))
    return meta, (best[1] if best else None), (best[0] if best else None)


def done_ids(path):
    if not path.exists():
        return set()
    return {int(r["world"]) for r in csv.DictReader(open(path))}


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    # optional round-robin split: --worker K --nworkers M -> per-worker output file
    worker = nworkers = None
    if "--worker" in sys.argv:
        worker = int(sys.argv[sys.argv.index("--worker") + 1])
        nworkers = int(sys.argv[sys.argv.index("--nworkers") + 1])
    out = OUT if worker is None else OUT.with_name(f"global_topt_w{worker}.csv")
    if arg == "all":
        ids = [i for i in range(91) if worker is None or i % nworkers == worker]
    else:
        ids = [int(arg)]
    already = done_ids(out)
    write_header = not out.exists()
    fh = open(out, "a", newline="")
    w = csv.writer(fh)
    if write_header:
        w.writerow(["world", "k_nav", "T_opt_old", "T_opt_new", "min_nav", "seed", "improved_pct"])
        fh.flush()
    for wid in ids:
        if wid in already:
            print(f"world {wid}: already done, skip", flush=True)
            continue
        t0 = time.time()
        meta, seed, min_nav = world_from_npz(wid)
        if meta is None:
            print(f"world {wid}: no npz", flush=True)
            continue
        best = solve_global(meta["start"], meta["target"], meta["Obst"], meta["k_nav"], seed_traj=seed)
        dt = time.time() - t0
        if best is None:
            print(f"world {wid}: SOLVE FAILED ({dt:.0f}s)", flush=True)
            w.writerow([wid, meta["k_nav"], round(meta["T_opt_old"], 4), "", min_nav, "FAIL", ""])
            fh.flush()
            continue
        Tn, To = best["T"], meta["T_opt_old"]
        impr = (To - Tn) / To * 100
        w.writerow([wid, meta["k_nav"], round(To, 4), round(Tn, 4),
                    round(min_nav, 4) if min_nav else "", best["seed"], round(impr, 2)])
        fh.flush()
        flag = " IMPROVED" if Tn < To - 1e-3 else ""
        warn = "  <<WARN new>min_nav" if (min_nav and Tn > min_nav + 1e-2) else ""
        print(f"world {wid:2d}: {To:.3f} -> {Tn:.3f}s  seed={best['seed']:11s} ({dt:.0f}s){flag}{warn}", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
