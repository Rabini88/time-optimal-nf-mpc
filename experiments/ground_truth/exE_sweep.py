"""
Sweep for a single Section-5 world (Example E) that exhibits ALL FOUR primitives
(Free / Vel / Obst / Both) in one converged time-optimal trajectory.

Geometry family (centered annulus + forced bump):
  - outer boundary R, big central disc r_big >= rho=v_max^2/u_max=4  -> enables the
    max-speed hug (Both) along the big disc at radius ~r_big.
  - start/target both biased to +x (wedge half-angle 'a') so the SHORT arc is taken
    through angle 0, where a small bump sits in the hug lane.
  - bump: small disc on the +x axis with inner edge at r_big+offset. The robot must
    round its outer side; the annulus (width R-r_big ~1.5) is far narrower than the
    max-speed turning radius (4), so a wide max-speed detour does not fit and the
    robot is FORCED to slow and hug -> a genuine sub-max u*_Obst arc.

Sweeps bump radius, gap-to-big-disc, wedge angle, big-disc radius. Solves each at a
reduced N for speed, classifies the active set, and ranks configs that show all four.

Run (background):
  .venv/Scripts/python.exe experiments/ground_truth/exE_sweep.py
"""

import os, sys, json, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from generate_section5_figures import TimeOptimalNFGroundTruth, classify  # noqa

U_MAX, V_MAX = 1.0, 2.0
RHO = V_MAX ** 2 / U_MAX          # = 4.0  (max-speed turning radius)
N_SWEEP = 120                     # reduced for speed; winner re-solved at 200 later

# ── search grid ──────────────────────────────────────────────────────────────
GRID = dict(
    R        = [5.5],
    r_big    = [4.0, 4.2],
    r_s      = [0.30, 0.45, 0.60],     # bump radius
    offset   = [0.10, 0.25, 0.40],     # gap from big-disc surface to bump inner edge
    half_ang = [45.0, 60.0, 75.0],     # wedge half-angle of start/target about +x
    rad_st   = [4.8],                  # start/target radius
    k_nav    = [4.0],
)

# all-four acceptance thresholds (samples out of ~N)
MIN_FREE, MIN_VEL, MIN_OBST, MIN_BOTH = 8, 5, 6, 6
T_MAX = 15.0


def build(R, r_big, r_s, offset, half_ang_deg, rad_st):
    bc = r_big + offset + r_s                     # bump center radius (inner edge = r_big+offset)
    Obst = np.array([
        [0.0, 0.0, R],
        [0.0, 0.0, r_big],
        [bc,  0.0, r_s],
    ])
    a = np.deg2rad(half_ang_deg)
    start  = [rad_st * np.cos(a), -rad_st * np.sin(a)]   # angle -a
    target = [rad_st * np.cos(a),  rad_st * np.sin(a)]   # angle +a
    return Obst, start, target, bc


def evaluate(cfg):
    Obst, start, target, bc = build(cfg['R'], cfg['r_big'], cfg['r_s'],
                                    cfg['offset'], cfg['half_ang'], cfg['rad_st'])
    solver = TimeOptimalNFGroundTruth(start, target, Obst,
                                      u_max=U_MAX, v_max=V_MAX,
                                      k_nav=cfg['k_nav'], N=N_SWEEP)
    res = solver.solve(verbose=False)
    ok = bool(res['success']) and res['phi_max'] <= 1.0 + 1e-3
    labels, _, _ = classify(res['P'], res['V'], Obst, cfg['k_nav'], U_MAX, V_MAX)
    counts = {p: int(np.sum(labels == p)) for p in ("Free", "Obst", "Vel", "ObstVel")}
    return res, ok, counts, bc


def is_all_four(counts):
    return (counts['Free'] >= MIN_FREE and counts['Vel'] >= MIN_VEL and
            counts['Obst'] >= MIN_OBST and counts['ObstVel'] >= MIN_BOTH)


def main():
    keys = list(GRID.keys())
    combos = []
    def rec(i, acc):
        if i == len(keys):
            combos.append(dict(acc)); return
        for v in GRID[keys[i]]:
            acc[keys[i]] = v; rec(i + 1, acc)
    rec(0, {})

    # geometry guard: bump must stay inside the annulus with clearance to the wall
    def valid(c):
        outer_edge = c['r_big'] + 2 * c['r_s'] + c['offset']
        return outer_edge <= c['R'] - 0.1
    combos = [c for c in combos if valid(c)]

    print(f"rho={RHO}  N_sweep={N_SWEEP}  configs={len(combos)}")
    results = []
    t0 = time.time()
    for idx, c in enumerate(combos):
        try:
            res, ok, counts, bc = evaluate(c)
            rec_ = dict(c, T=round(res['T'], 3), ok=ok, phi_max=round(res['phi_max'], 4),
                        bc=round(bc, 3), **{f"n_{k}": counts[k] for k in counts})
            rec_['all4'] = bool(ok and res['T'] < T_MAX and is_all_four(counts))
            rec_['score'] = min(counts['Obst'], counts['ObstVel']) if rec_['all4'] else -1
            results.append(rec_)
            flag = "  <== ALL FOUR" if rec_['all4'] else ""
            print(f"[{idx+1:>3}/{len(combos)}] r_big={c['r_big']} r_s={c['r_s']} "
                  f"off={c['offset']} ang={c['half_ang']:>4} | "
                  f"F{counts['Free']:>3} V{counts['Vel']:>3} O{counts['Obst']:>3} "
                  f"B{counts['ObstVel']:>3} | T={rec_['T']:>6} ok={ok}{flag}", flush=True)
        except Exception as e:
            print(f"[{idx+1:>3}/{len(combos)}] FAILED: {e}", flush=True)

    results.sort(key=lambda r: (r['all4'], r['score'], -r['T']), reverse=True)
    out = os.path.join(_HERE, "exE_sweep_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    all4 = [r for r in results if r['all4']]
    print(f"\n{'='*70}\nDONE in {time.time()-t0:.0f}s.  all-four configs: {len(all4)}")
    print("Top candidates:")
    for r in results[:8]:
        print(f"  r_big={r['r_big']} r_s={r['r_s']} off={r['offset']} ang={r['half_ang']} "
              f"k={r['k_nav']} | F{r['n_Free']} V{r['n_Vel']} O{r['n_Obst']} B{r['n_ObstVel']} "
              f"| T={r['T']} ok={r['ok']} all4={r['all4']}")
    print(f"\nresults -> {out}")


if __name__ == "__main__":
    main()
