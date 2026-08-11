"""
Grid A* path planner used to seed the time-optimal executor's warm-start.

Why this exists: the executor is a non-convex min-time NLP. Its solved homotopy
is decided by its warm-start. Seeding it with the navigation-function gradient
flow commits it to routing *around* obstacle clusters (the N=28 "long path" bug,
diagnosed in docs/HANDOFF.md). A* gives a short, homotopy-correct seed instead;
subsequent MPC ticks then warm-start from the previous solution.

The obstacle convention matches the controllers / navigations_functions_utils:
Obst[0] = [cx, cy, R] outer boundary the drone must stay INSIDE; Obst[1:] =
inner cylindrical obstacles [cx, cy, r]. Radii are inflated by drone_radius.
"""
import heapq
import numpy as np


def _is_free(p, Obst, drone_radius):
    """True if point p (xy) is collision-free w.r.t. inflated obstacles."""
    if np.linalg.norm(p - Obst[0, :2]) > Obst[0, 2] - drone_radius:
        return False  # outside the (shrunk) outer boundary
    for i in range(1, Obst.shape[0]):
        if np.linalg.norm(p - Obst[i, :2]) < Obst[i, 2] + drone_radius:
            return False  # inside an (inflated) inner obstacle
    return True


def astar_path(start_xy, target_xy, Obst, drone_radius=0.1, res=0.1):
    """8-connected grid A* over the inflated obstacle field.

    Returns an (M, 2) array of xy waypoints start->target, or None if no path.
    """
    start_xy = np.asarray(start_xy, float)[:2]
    target_xy = np.asarray(target_xy, float)[:2]
    lo = -float(Obst[0, 2]) - res        # grid spans the outer disc
    to_c = lambda p: (int(round((p[0] - lo) / res)), int(round((p[1] - lo) / res)))
    to_p = lambda c: np.array([lo + c[0] * res, lo + c[1] * res])
    sc, tc = to_c(start_xy), to_c(target_xy)

    nbrs = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy)]
    openh = [(0.0, sc)]
    g = {sc: 0.0}
    came = {}
    found = (sc == tc)
    while openh:
        _, c = heapq.heappop(openh)
        if c == tc:
            found = True
            break
        for dx, dy in nbrs:
            n = (c[0] + dx, c[1] + dy)
            if not _is_free(to_p(n), Obst, drone_radius):
                continue
            ng = g[c] + np.hypot(dx, dy) * res
            if ng < g.get(n, np.inf):
                g[n] = ng
                came[n] = c
                h = np.hypot(n[0] - tc[0], n[1] - tc[1]) * res
                heapq.heappush(openh, (ng + h, n))
    if not found:
        return None
    path = [tc]
    while path[-1] != sc:
        path.append(came[path[-1]])
    return np.array([to_p(c) for c in reversed(path)])


def astar_warmstart(start_state, target_state, Obst, N, drone_radius=0.1,
                    max_vel=2.0, res=0.1, speed_frac=0.7):
    """Build an (N+1, 6) warm-start [x,y,z,vx,vy,vz] from an A* path.

    Positions are the A* path resampled to N+1 nodes; velocities point along the
    path tangent at speed_frac*max_vel; z is held at the start altitude.
    Returns None if A* finds no path (caller should fall back to a straight seed).
    """
    start_state = np.asarray(start_state, float)
    target_state = np.asarray(target_state, float)
    path = astar_path(start_state[:2], target_state[:2], Obst, drone_radius, res)
    if path is None or len(path) < 2:
        return None
    # arc-length resample to N+1 points
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    sq = np.linspace(0.0, s[-1], N + 1)
    xy = np.stack([np.interp(sq, s, path[:, 0]), np.interp(sq, s, path[:, 1])], axis=1)

    z = float(start_state[2])
    seed = np.zeros((N + 1, 6))
    for k in range(N + 1):
        nxt = xy[min(k + 1, N)]
        prv = xy[max(k - 1, 0)]
        t = nxt - prv
        nrm = np.linalg.norm(t)
        v = (t / nrm * max_vel * speed_frac) if nrm > 1e-9 else np.zeros(2)
        seed[k] = [xy[k, 0], xy[k, 1], z, v[0], v[1], 0.0]
    return seed


def shift_warmstart(prev_traj):
    """Receding-horizon shift: drop the first node, duplicate the last.

    prev_traj is (N+1, >=6); returns (N+1, 6).
    """
    p = np.asarray(prev_traj)[:, :6]
    return np.vstack([p[1:], p[-1:]])
