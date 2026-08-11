"""
M5.6/S7b — per-scenario MINIMAL VALID k for the navigation function.

Rationale (Theorem 1 + its caveats, and user rule): k must be >= k* so phi_k is a valid NF
(no spurious interior minima -> part (i)); but k must not be larger than needed, because a
large k makes phi_k SATURATE far from the target (||grad phi_k|| -> 0 in the far field),
ill-conditioning the descent direction. The minimal valid k is both valid and least-saturated.

Validity test: from many free-space starts, integrate the UNIT-SPEED NF gradient flow
(x' = -grad phi_k/||grad phi_k||). For a valid NF every start reaches the target; a spurious
minimum stalls the flow. Minimal k over a grid where all starts reach = k*.

Run (Windows venv; numpy only):
  ./.venv/Scripts/python.exe experiments/sitl/compute_minimal_k.py            # sanity + report
  ./.venv/Scripts/python.exe experiments/sitl/compute_minimal_k.py --write    # + update scenarios.json
"""
import sys
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

K_GRID = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0)


def _in_obstacle(X, Obst):
    p0, r0 = Obst[0, :2], Obst[0, 2]
    bad = np.linalg.norm(X - p0, axis=1) >= r0            # outside boundary
    for i in range(1, len(Obst)):
        bad |= np.linalg.norm(X - Obst[i, :2], axis=1) <= Obst[i, 2]
    return bad


def _phi_vec(P, xt, Obst, k):
    """Vectorized phi_k over P (M,2). Same beta convention as the phi_k util."""
    d = P - xt
    gamma = np.einsum('ij,ij->i', d, d)
    p0, r0 = Obst[0, :2], Obst[0, 2]
    beta = r0 ** 2 - np.einsum('ij,ij->i', P - p0, P - p0)        # beta_0 (>0 inside)
    for i in range(1, len(Obst)):
        beta = beta * (np.einsum('ij,ij->i', P - Obst[i, :2], P - Obst[i, :2])
                       - Obst[i, 2] ** 2)                          # beta_i (>0 outside)
    with np.errstate(all='ignore'):
        return gamma / (gamma ** k + beta) ** (1.0 / k)


def _sample_free(Obst, n, rng):
    R = Obst[0, 2]
    pts = []
    while len(pts) < n:
        cand = (rng.random((n, 2)) * 2 - 1) * R
        keep = (np.linalg.norm(cand, axis=1) < R - 0.15) & (~_in_obstacle(cand, Obst))
        pts.extend(cand[keep].tolist())
    return np.array(pts[:n])


def _phi_pt(x, xt, Obst, k):
    """phi_k at a single point, with a large penalty (+ push-out) outside the free space so
    an unconstrained optimizer stays in the valid region."""
    x = np.asarray(x, float)
    d0 = np.linalg.norm(x - Obst[0, :2])
    if d0 >= Obst[0, 2]:
        return 1e6 + 10.0 * (d0 - Obst[0, 2])
    for i in range(1, len(Obst)):
        di = np.linalg.norm(x - Obst[i, :2])
        if di <= Obst[i, 2]:
            return 1e6 + 10.0 * (Obst[i, 2] - di)
    return float(_phi_vec(x[None, :], xt, Obst, k)[0])


def count_spurious_minima(Obst, target, k, n_starts=120, seed=0, cluster=0.4, tgt_rad=0.5):
    """A valid NF has exactly ONE minimum (the target). Run Nelder-Mead from many free-space
    starts; count DISTINCT local minima away from the target = spurious minima."""
    from scipy.optimize import minimize
    Obst = np.asarray(Obst, float)
    xt = np.asarray(target, float)
    rng = np.random.default_rng(seed)
    starts = _sample_free(Obst, n_starts, rng)
    uniq = []
    for s0 in starts:
        r = minimize(_phi_pt, s0, args=(xt, Obst, k), method="Nelder-Mead",
                     options=dict(xatol=1e-3, fatol=1e-8, maxiter=500))
        x = r.x
        if _phi_pt(x, xt, Obst, k) >= 1e5:          # ended in the penalty region
            continue
        if np.linalg.norm(x - xt) < tgt_rad:        # target basin
            continue
        if not any(np.linalg.norm(x - u) < cluster for u in uniq):
            uniq.append(x)
    return len(uniq)


def minimal_valid_k(Obst, target):
    Obst = np.asarray(Obst, float)
    prev = None
    for k in K_GRID:
        n = count_spurious_minima(Obst, target, k)
        if n == 0:
            return k, prev
        prev = n
    return K_GRID[-1], prev


def main():
    write = "--write" in sys.argv
    from experiments.ground_truth.generate_section5_figures import CONFIGS

    print("=== sanity vs known CONFIGS k (A=6, B=2, D=4, E=1) ===")
    for name in ["A", "B", "D", "E"]:
        c = CONFIGS[name]
        k, prev = minimal_valid_k(c["Obst"], c["target"])
        print(f"  {name}: k*={k:<4} (spurious minima just below k*: {prev})  vs hand-picked {c['k_nav']}")

    scen_path = REPO / "results/nstudy/scenarios.json"
    data = json.loads(scen_path.read_text())
    print(f"\n=== minimal valid k for the {len(data['scenarios'])} scenarios ===")
    for s in data["scenarios"]:
        k, prev = minimal_valid_k(s["Obst"], s["target"])
        s["k_nav_old"] = s.get("k_nav")
        s["k_nav"] = float(k)
        tag = " [ObstVel disc]" if s.get("special") else ""
        print(f"  scen {s['id']:2d}: k*={k:<4} (spurious below: {prev})  n_obs={s['n_obs']}{tag}")

    if write:
        data.setdefault("meta", {})["k_note"] = "k_nav set to per-scenario minimal valid k (k*)."
        scen_path.write_text(json.dumps(data, indent=2))
        print(f"\nWROTE per-scenario k* into {scen_path}")
    else:
        print("\n(dry run; pass --write to update scenarios.json)")


if __name__ == "__main__":
    main()
