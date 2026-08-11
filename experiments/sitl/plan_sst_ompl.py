"""
OMPL SST* offline planner for the SST*+MPC baseline (M5.6 / S5).

RUN UNDER SYSTEM PYTHON: /usr/bin/python3 (the user's OMPL 1.7.0 source build has
a working control.SST; the venv pip wheel does not). Plans dynamically feasible
trajectories for the ZOH double integrator on the canonical world, then saves the
best + median plans (by traversal time, D6) as fixed .npz artifacts that the venv
harness consumes via src.controllers.sst_planner.SSTPlan.

  ZOH double integrator:  p+=v*dt+1/2 u dt^2,  v+=u dt
  bounds:  ||u|| <= u_max (disc),  ||nu|| <= nu_max (disc)
  obstacles: inflated by drone_radius — SAME convention as the S4 A* planner
             (src.navigation.astar_planner._is_free), so A*/SST* are comparable.

Usage:
  /usr/bin/python3 experiments/sitl/plan_sst_ompl.py [n_plans] [time_per_run_s]
"""
import os
import sys
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.navigation.astar_planner import _is_free  # shared inflation convention

from ompl import base as ob
from ompl import control as oc
from ompl import util as ou

# --- canonical world (env PAPER_WORLD): "D" (default) = CONFIGS["D"], inlined to avoid
#     venv-only imports; "S<id>" = ensemble scenario <id> from scenarios.json. Plans MUST be
#     regenerated per canonical world (start/target/obstacles differ). ------------
_PAPER_WORLD = (os.environ.get("PAPER_WORLD", "D").strip() or "D")
if _PAPER_WORLD == "D":
    OBST = np.array([
        [0.0, 0.0, 5.5],
        [-2.5, 2.5, 0.84],
        [2.0, 2.0, 1.4],
        [-1.0, 1.0, 0.7],
        [-1.0, -3.0, 0.7],
        [1.0, -2.0, 0.7],
        [-1.0, -1.0, 0.7],
        [1.0, 0.0, 0.7],
    ])
    START = np.array([-4.0, -3.0])
    TARGET = np.array([3.5, 3.5])
    OUT = REPO / "results" / "s5_g5b" / "plans"
else:
    _sid = int(_PAPER_WORLD.lstrip("Ss"))
    _s = next(s for s in json.loads((REPO / "results/nstudy/scenarios.json").read_text())["scenarios"]
              if int(s["id"]) == _sid)
    OBST = np.asarray(_s["Obst"], dtype=float)
    START = np.asarray(_s["start"], dtype=float)
    TARGET = np.asarray(_s["target"], dtype=float)
    OUT = REPO / "results" / "s5_g5b" / f"plans_{_PAPER_WORLD}"
    print(f"[plan_sst_ompl] canonical world = scenario {_sid}  start={START}  target={TARGET}")
U_MAX = 1.0
NU_MAX = 2.0
DRONE_RADIUS = 0.1
Z = 0.5

PROP_STEP = 0.05
GOAL_THRESH = 0.5


def _clip(ax, ay):
    n = (ax * ax + ay * ay) ** 0.5
    if n > U_MAX:
        ax *= U_MAX / n; ay *= U_MAX / n
    return ax, ay


def make_setup():
    space = ob.RealVectorStateSpace(4)
    b = ob.RealVectorBounds(4)
    for i in (0, 1):
        b.setLow(i, -OBST[0, 2]); b.setHigh(i, OBST[0, 2])
    for i in (2, 3):
        b.setLow(i, -NU_MAX); b.setHigh(i, NU_MAX)
    space.setBounds(b)

    cspace = oc.RealVectorControlSpace(space, 2)
    cb = ob.RealVectorBounds(2)
    cb.setLow(-U_MAX); cb.setHigh(U_MAX)
    cspace.setBounds(cb)

    ss = oc.SimpleSetup(cspace)
    si = ss.getSpaceInformation()

    def propagate(state, control, duration, result):
        ax, ay = _clip(control[0], control[1])
        result[0] = state[0] + state[2] * duration + 0.5 * ax * duration ** 2
        result[1] = state[1] + state[3] * duration + 0.5 * ay * duration ** 2
        result[2] = state[2] + ax * duration
        result[3] = state[3] + ay * duration

    ss.setStatePropagator(oc.StatePropagatorFn(propagate))

    def is_valid(state):
        if state[2] ** 2 + state[3] ** 2 > NU_MAX ** 2 + 1e-9:
            return False
        return bool(_is_free(np.array([state[0], state[1]]), OBST, DRONE_RADIUS))

    ss.setStateValidityChecker(ob.StateValidityCheckerFn(is_valid))
    si.setPropagationStepSize(PROP_STEP)
    si.setMinMaxControlDuration(1, 10)
    return ss, si, space


def extract(ss):
    """Dense (t,pos,vel,uff) by ZOH-rolling each control at PROP_STEP, clipped."""
    path = ss.getSolutionPath()
    nc = path.getControlCount()
    states = path.getStates()
    controls = path.getControls()
    durs = [path.getControlDuration(i) for i in range(nc)]

    x = np.array([states[0][0], states[0][1], states[0][2], states[0][3]], float)
    t, pos, vel, uff = [0.0], [x[:2].copy()], [x[2:].copy()], []
    cur = 0.0
    for i in range(nc):
        ax, ay = _clip(controls[i][0], controls[i][1])
        u = np.array([ax, ay])
        steps = max(1, int(round(durs[i] / PROP_STEP)))
        h = durs[i] / steps
        for _ in range(steps):
            p = x[:2] + x[2:] * h + 0.5 * u * h * h
            v = x[2:] + u * h
            x = np.concatenate([p, v])
            cur += h
            t.append(cur); pos.append(p.copy()); vel.append(v.copy()); uff.append(u.copy())
    uff.append(np.zeros(2))
    return np.array(t), np.array(pos), np.array(vel), np.array(uff), cur


def plan_once(seed, time_limit):
    # NOTE: OMPL's global RNG must be seeded ONCE before any sampling (done in
    # main()); re-seeding mid-process is a no-op + warns. Runs differ by RNG
    # advance, so a fresh process re-run of this script is deterministic.
    ss, si, space = make_setup()
    st = ob.State(space)
    st[0], st[1], st[2], st[3] = START[0], START[1], 0.0, 0.0
    gl = ob.State(space)
    gl[0], gl[1], gl[2], gl[3] = TARGET[0], TARGET[1], 0.0, 0.0
    ss.setStartAndGoalStates(st, gl, GOAL_THRESH)
    ss.setPlanner(oc.SST(si))
    ss.solve(time_limit)
    if not ss.haveExactSolutionPath():  # require reaching the goal region
        return None
    return extract(ss)


def main():
    ou.setLogLevel(ou.LogLevel.LOG_WARN)
    ou.RNG.setSeed(12345)  # seed ONCE before any OMPL sampling -> script reproducible
    n_plans = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    time_limit = float(sys.argv[2]) if len(sys.argv) > 2 else 12.0
    OUT.mkdir(parents=True, exist_ok=True)

    plans = []
    for j in range(n_plans):
        res = plan_once(100 + j, time_limit)
        if res is None:
            print(f"[run {j}] no exact solution")
            continue
        t, pos, vel, uff, T = res
        end = float(np.linalg.norm(pos[-1] - TARGET))
        vmax = float(np.max(np.linalg.norm(vel, axis=1)))
        umax = float(np.max(np.linalg.norm(uff, axis=1)))
        coll = int(sum(0 if _is_free(pos[i], OBST, DRONE_RADIUS) else 1 for i in range(len(pos))))
        print(f"[run {j}] T={T:.2f}s nodes={len(t)} end={end:.3f} maxv={vmax:.3f} maxu={umax:.3f} coll={coll}")
        plans.append(dict(seed=100 + j, t=t, pos=pos, vel=vel, uff=uff, T=T,
                          end=end, vmax=vmax, umax=umax, coll=coll))

    if not plans:
        print("FATAL: SST* found no exact solution in any run")
        sys.exit(2)

    plans.sort(key=lambda p: p["T"])
    chosen = {"best": plans[0], "median": plans[len(plans) // 2]}
    for label, p in chosen.items():
        np.savez(OUT / f"sst_{label}.npz", t=p["t"], pos=p["pos"], vel=p["vel"],
                 uff=p["uff"], z=Z, cost=p["T"], target_xy=TARGET)
        print(f"saved {label}: T={p['T']:.2f}s -> {OUT / f'sst_{label}.npz'}")

    prov = dict(n_runs=n_plans, time_limit_s=time_limit,
                ompl="1.7.0 (system python source build)",
                u_max=U_MAX, nu_max=NU_MAX, drone_radius=DRONE_RADIUS,
                prop_step=PROP_STEP, goal_threshold=GOAL_THRESH,
                plan_times=sorted(round(p["T"], 3) for p in plans),
                best_T=chosen["best"]["T"], median_T=chosen["median"]["T"],
                best_maxu=chosen["best"]["umax"], best_maxv=chosen["best"]["vmax"])
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=2))
    print("provenance:", json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()
