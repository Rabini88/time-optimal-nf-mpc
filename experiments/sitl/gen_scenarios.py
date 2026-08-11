"""
M5.6/S7b — RANDOM-WORLD scenario generator, gated on PRIMITIVE RICHNESS.

Each scenario is a different world: randomly spawned inner obstacles + random start +
random target. A candidate is KEPT only if its GT time-optimal trajectory exhibits at
least MIN_PRIMS distinct Section-5 primitives (Free / Vel / Obst / ObstVel) -- otherwise
discarded -- until N_TARGET are collected. This guarantees every scenario is genuinely
challenging (the optimum must Free-accelerate, cruise at Vel, AND hug an obstacle).

Note: with small random discs (r <= ~1.3) ObstVel is impossible (it needs r >= rho = 4),
so MIN_PRIMS=3 means each kept world's optimum has Free + Vel + Obst.

Acceptance:
  * inner obstacles inside the boundary, non-overlapping,
  * start & target free (margin) and separated,
  * GT converges (success, max phi_k <= 1),
  * classify(optimum) has >= MIN_PRIMS distinct primitives.

Run (Windows venv fine; GT needs casadi/numpy):
  ./.venv/Scripts/python.exe experiments/sitl/gen_scenarios.py
"""
import sys
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from experiments.ground_truth.python_time_opt_ground_truth import TimeOptimalNFGroundTruth
from experiments.ground_truth.generate_section5_figures import classify, PRIM_COLORS, PRIM_LABEL

# ---- fixed workspace + NF params ----
R_BOUNDARY = 5.5
K_NAV = 4.0
U_MAX, V_MAX = 1.0, 2.0

# ---- random-field parameters ----
N_TARGET = 15
MIN_PRIMS = 3               # keep only optima with >= 3 distinct primitives
MIN_DETOUR = 1.1            # AND the optimum must be >= 10% longer than straight (real maneuver)
N_OBS_RANGE = (6, 9)        # denser fields -> tight gaps that force obstacle hugs
R_OBS_RANGE = (0.6, 1.3)
OBS_GAP = 0.25             # min gap between obstacle surfaces
EDGE_GAP = 0.3             # min gap from an obstacle surface to the boundary
MARGIN = 0.20              # start/target clearance
MIN_SEP = 6.0
SEED = 20260701
OUT = REPO / "results/nstudy/scenarios.json"
PRIMDIR = REPO / "results/nstudy/primitives"


def plot_primitive(sid, obst_full, P, labels, T):
    """Save a primitive-colored plot of scenario `sid` the moment it is accepted, so the
    PNGs populate live during generation (paper Section-5 colors)."""
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(obst_full[0, 2] * np.cos(th), obst_full[0, 2] * np.sin(th), "--", color="0.6", lw=1)
    for c in obst_full[1:]:
        ax.add_patch(plt.Circle((c[0], c[1]), c[2], color="0.82", zorder=1))
    for i in range(P.shape[1] - 1):
        ax.plot(P[0, i:i + 2], P[1, i:i + 2], "-", color=PRIM_COLORS[labels[i]],
                lw=2.4, solid_capstyle="round", zorder=3)
    ax.plot(P[0, 0], P[1, 0], "o", color="lime", mec="k", ms=8, zorder=5)
    ax.plot(P[0, -1], P[1, -1], "*", color="red", mec="k", ms=14, zorder=5)
    present = sorted(set(labels.tolist()))
    ax.legend(handles=[plt.Line2D([0], [0], color=PRIM_COLORS[k], lw=3, label=PRIM_LABEL[k])
                       for k in ["Free", "Vel", "Obst", "ObstVel"] if k in present],
              fontsize=8, loc="upper left")
    ax.set_aspect("equal"); ax.set_xlim(-6, 6); ax.set_ylim(-6, 6)
    ax.set_title(f"Scenario {sid}  T_opt={T:.2f}s")
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    PRIMDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PRIMDIR / f"scenario_{sid:02d}.png", dpi=130)
    plt.close(fig)


def sample_field(rng):
    n_obs = int(rng.integers(N_OBS_RANGE[0], N_OBS_RANGE[1] + 1))
    # Seed each field with one LARGE disc biased toward the centre; routing the query
    # through it forces a genuine detour + obstacle hug. Fill the rest with normal discs.
    big_r = float(rng.uniform(1.4, 1.8))
    big_rho = 0.6 * (R_BOUNDARY - big_r - EDGE_GAP) * np.sqrt(rng.random())
    big_th = 2 * np.pi * rng.random()
    obs = [np.array([big_rho * np.cos(big_th), big_rho * np.sin(big_th), big_r])]
    tries = 0
    while len(obs) < n_obs and tries < 600:
        tries += 1
        r = float(rng.uniform(*R_OBS_RANGE))
        rho = (R_BOUNDARY - r - EDGE_GAP) * np.sqrt(rng.random())
        th = 2 * np.pi * rng.random()
        c = np.array([rho * np.cos(th), rho * np.sin(th)])
        if all(np.linalg.norm(c - o[:2]) > r + o[2] + OBS_GAP for o in obs):
            obs.append(np.array([c[0], c[1], r]))
    return np.array(obs)


def is_free(p, inner):
    if np.linalg.norm(p) > R_BOUNDARY - MARGIN:
        return False
    return all(np.linalg.norm(p - o[:2]) > o[2] + MARGIN for o in inner)


def sample_free_point(rng, inner):
    while True:
        rho = (R_BOUNDARY - MARGIN) * np.sqrt(rng.random())
        th = 2 * np.pi * rng.random()
        p = np.array([rho * np.cos(th), rho * np.sin(th)])
        if is_free(p, inner):
            return p


def sample_query(rng, inner):
    """Directed placement: put start & target on OPPOSITE sides of a (preferentially large)
    obstacle, along a random line through its centre, so the straight path is deeply blocked
    and a genuine detour + obstacle-hug is forced. Returns (start, target) or None. This is
    far higher-yield than random points, whose straight line usually clears every disc."""
    idx = int(np.argmax(inner[:, 2]))  # route through the largest disc in the field
    c, r = inner[idx, :2], float(inner[idx, 2])
    for _ in range(60):
        th = 2 * np.pi * rng.random()
        u = np.array([np.cos(th), np.sin(th)])
        s = c - (r + rng.uniform(1.2, 3.3)) * u
        t = c + (r + rng.uniform(1.2, 3.3)) * u
        if (is_free(s, inner) and is_free(t, inner)
                and np.linalg.norm(s - t) >= MIN_SEP
                and np.linalg.norm(s) < R_BOUNDARY - MARGIN
                and np.linalg.norm(t) < R_BOUNDARY - MARGIN):
            return s, t
    return None


def gt_solve(start, target, obst_full):
    """GT solve + primitive classification. Returns (T, phi_max, plen, labels) or None."""
    solver = TimeOptimalNFGroundTruth(list(start), list(target), obst_full,
                                      u_max=U_MAX, v_max=V_MAX, k_nav=K_NAV)
    r = solver.solve()
    if not (r["success"] and r["phi_max"] <= 1.0 + 1e-3):
        return None
    P, V = np.asarray(r["P"]), np.asarray(r["V"])
    labels, _, _ = classify(P, V, obst_full, K_NAV, U_MAX, V_MAX)
    plen = float(np.sum(np.linalg.norm(np.diff(P, axis=1), axis=0)))
    return float(r["T"]), float(r["phi_max"]), plen, labels, P


def main():
    rng = np.random.default_rng(SEED)
    accepted = []
    n_tried = n_field = n_sep = n_clear = n_gt = n_prims = 0

    # clear stale primitive PNGs so the new set populates cleanly (watchable live)
    PRIMDIR.mkdir(parents=True, exist_ok=True)
    for old in PRIMDIR.glob("scenario_*.png"):
        old.unlink()

    while len(accepted) < N_TARGET:
        n_tried += 1
        inner = sample_field(rng)
        if len(inner) < N_OBS_RANGE[0]:
            n_field += 1
            continue
        q = sample_query(rng, inner)
        if q is None:
            n_clear += 1
            continue
        start, target = q
        straight = float(np.linalg.norm(start - target))
        obst_full = np.vstack([[0.0, 0.0, R_BOUNDARY], inner])
        res = gt_solve(start, target, obst_full)
        if res is None:
            n_gt += 1
            continue
        T_opt, phi_max, plen, labels, P = res
        prims = sorted(set(labels.tolist()))
        detour = plen / straight
        keep = len(prims) >= MIN_PRIMS and detour >= MIN_DETOUR
        print(f"  try {n_tried}: solved prims={prims} detour={detour:.2f} -> "
              f"{'ACCEPT' if keep else 'reject'} (have {len(accepted)}/{N_TARGET})", flush=True)
        if not keep:
            n_prims += 1
            continue
        frac = {k: round(float(np.mean(labels == k)), 3) for k in prims}
        sid = len(accepted)
        accepted.append(dict(
            id=sid,
            Obst=[[round(float(v), 4) for v in row] for row in obst_full],
            start=[round(float(start[0]), 4), round(float(start[1]), 4)],
            target=[round(float(target[0]), 4), round(float(target[1]), 4)],
            k_nav=K_NAV, u_max=U_MAX, v_max=V_MAX, n_obs=int(len(inner)),
            T_opt=round(T_opt, 4), gt_phi_max=round(phi_max, 4),
            sep=round(straight, 4), detour=round(plen / straight, 3),
            primitives=prims, prim_frac=frac))
        plot_primitive(sid, obst_full, P, labels, T_opt)
        print(f"  [{sid:2d}] n_obs={len(inner)} T_opt={T_opt:.2f}s "
              f"prims={prims} detour={plen / straight:.2f} -> plotted", flush=True)

    # ---- 16th scenario (hand-built): large centered disc (r = rho = 4) to exhibit
    # ObstVel / u_both, which small random discs cannot produce (needs r >= rho). The
    # optimum crosses open space at max speed (Vel) then hugs the big disc (ObstVel).
    O16 = np.array([[0.0, 0.0, R_BOUNDARY], [0.0, 0.0, 4.0]])
    s16, t16 = [3.5, -3.4], [-3.5, 3.4]
    res16 = gt_solve(s16, t16, O16)
    if res16 is not None:
        T16, phi16, plen16, lab16, P16 = res16
        prims16 = sorted(set(lab16.tolist()))
        frac16 = {k: round(float(np.mean(lab16 == k)), 3) for k in prims16}
        sep16 = float(np.linalg.norm(np.array(s16) - np.array(t16)))
        sid16 = len(accepted)
        accepted.append(dict(
            id=sid16,
            Obst=[[round(float(v), 4) for v in row] for row in O16],
            start=s16, target=t16, k_nav=K_NAV, u_max=U_MAX, v_max=V_MAX, n_obs=1,
            T_opt=round(T16, 4), gt_phi_max=round(phi16, 4),
            sep=round(sep16, 4), detour=round(plen16 / sep16, 3),
            primitives=prims16, prim_frac=frac16, special="big_centered_disc_ObstVel"))
        plot_primitive(sid16, O16, P16, lab16, T16)
        print(f"  [16th] centered r=4 disc: T_opt={T16:.2f}s prims={prims16} frac={frac16} -> plotted",
              flush=True)
    else:
        print("  [16th] WARNING: GT failed on the centered-disc scenario", flush=True)

    meta = dict(seed=SEED, n_target=N_TARGET, min_prims=MIN_PRIMS, boundary=R_BOUNDARY,
                k_nav=K_NAV, u_max=U_MAX, v_max=V_MAX, n_obs_range=N_OBS_RANGE,
                r_obs_range=R_OBS_RANGE, margin=MARGIN, min_sep=MIN_SEP,
                n_tried=n_tried, n_field_reject=n_field, n_sep_reject=n_sep,
                n_clear_reject=n_clear, n_gt_reject=n_gt, n_prims_reject=n_prims,
                note="Random worlds kept iff GT optimum has >= MIN_PRIMS distinct primitives.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(dict(meta=meta, scenarios=accepted), f, indent=2)

    ts = [s["T_opt"] for s in accepted]
    print(f"\nAccepted {len(accepted)} worlds in {n_tried} tries "
          f"(rej: {n_field} field, {n_sep} sep, {n_gt} GT, {n_prims} <{MIN_PRIMS}-prims).")
    print(f"T_opt {min(ts):.2f}..{max(ts):.2f}s")
    for s in accepted:
        print(f"  scen {s['id']:2d}: prims={s['primitives']} frac={s['prim_frac']}")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
