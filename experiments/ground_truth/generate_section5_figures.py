"""
Generate IEEE-quality PDF figures for Section 5 primitive examples (A and B).

Deliverables per example (into docs/.../Section5_Primitives/):
  ex{A,B}_map.pdf     -- trajectory coloured by active primitive
  ex{A,B}_control.pdf -- u_x(t), u_y(t), ||u||(t)
  ex{A,B}_speed.pdf   -- ||v||(t) with v_max line
  ex{A,B}_phi.pdf     -- phi_k(t) with phi_k=1 line
Also saves .png copies for visual self-verification.

Run:
  .venv/Scripts/python.exe experiments/ground_truth/generate_section5_figures.py
"""

import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, _HERE)
from python_time_opt_ground_truth import TimeOptimalNFGroundTruth, plot_obstacles  # noqa

# ── figure constants ─────────────────────────────────────────────────────────
IEEE_W   = 3.5   # single-column width in inches
IEEE_H_M = 3.5   # map height
IEEE_H_T = 2.0   # timeseries height
FONT_SZ  = 8
LW_TRAJ  = 2.2
LW_LINE  = 1.0
DPI_PNG  = 180   # for visual-check PNGs (not the PDF)

plt.rcParams.update({
    "font.family":      "serif",
    "mathtext.fontset": "cm",
    "font.size":        FONT_SZ,
    "axes.titlesize":   FONT_SZ,
    "axes.labelsize":   FONT_SZ,
    "xtick.labelsize":  FONT_SZ - 1,
    "ytick.labelsize":  FONT_SZ - 1,
    "legend.fontsize":  FONT_SZ - 1,
    "lines.linewidth":  LW_LINE,
    "pdf.fonttype":     42,   # Type 1/TrueType -- IEEE-compliant
    "ps.fonttype":      42,
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "grid.linewidth":   0.5,
})

# ── primitive colours ────────────────────────────────────────────────────────
# One hue per family (Section IV), one shade per member: the obstacle hug splits by
# the sign of the tangential control and the bounded-speed primitive splits by
# whether the control is at the bound (turn) or vanishes (singular straight line).
PRIM_COLORS = {
    "Free":    "#1f77b4",   # blue           F
    "Oacc":    "#f48fb1",   # light magenta  O^+
    "Ocon":    "#e6007e",   # magenta        O^dagger
    "Odec":    "#8c004b",   # dark magenta   O^-
    "Vel":     "#1a7a1a",   # green          V
    "Vsing":   "#7bc87b",   # light green    V^dagger
    "ObstVel": "#9467bd",   # purple         OV
}
PRIM_LABEL = {
    "Free":    r"$\mathcal{F}$",
    "Oacc":    r"$\mathcal{O}^{+}$",
    "Ocon":    r"$\mathcal{O}^{\dagger}$",
    "Odec":    r"$\mathcal{O}^{-}$",
    "Vel":     r"$\mathcal{V}$",
    "Vsing":   r"$\mathcal{V}^{\dagger}$",
    "ObstVel": r"$\mathcal{OV}$",
}
PRIM_ORDER = ("Free", "Oacc", "Ocon", "Odec", "Vel", "Vsing", "ObstVel")

# ── example configs (LOCKED) ─────────────────────────────────────────────────
CONFIGS = {
    "A": dict(
        Obst=np.array([
            [0.0,  0.0,  5.5],
            [-1.2,  0.6, 0.85],
            [ 1.1, -0.4, 0.85],
            [-0.2,  2.4, 0.70],
            [ 0.6, -2.6, 0.70],
        ]),
        start=[-3.9, -4.0], target=[3.4, 4.2],
        u_max=1.0, v_max=2.0, k_nav=6.0,
        T_expected=5.89,
        desc="Free + Vel + Obst  (canonical, rho=4)",
    ),
    "B": dict(
        Obst=np.array([
            [0.0,  0.0, 5.5],
            [0.0,  0.0, 2.5],
        ]),
        start=[1.3, -4.4], target=[-0.9, 4.4],
        u_max=1.0, v_max=1.5, k_nav=2.0,
        T_expected=8.39,
        desc="Both active / max-speed hug  (single r=2.5 disc, rho=2.25)",
    ),
    "D": dict(
        Obst=np.array([
            [0.0, 0.0, 5.5],
            [-2.5, 2.5, 0.84], 
            [2.0, 2.0, 1.4],
            [-1.0, 1.0, 0.7],
            [-1.0, -3.0, 0.7], 
            [1.0, -2.0, 0.7], 
            [-1.0, -1.0, 0.7], 
            [1.0, 0.0, 0.7],
        ]),
        start=[-4.0, -3.0], target=[3.5, 3.5],
        u_max=1.0, v_max=2.0, k_nav=4.0,
        T_expected=7.95,
        desc="Evolved from D4 (O2 shifted/enlarged) for long pure-Obst arc",
    ),
    "E": dict(
        # Example E: the maximum-speed obstacle hug (u*_Obst,Vel / Both). A single large
        # disc of radius r = rho = v_max^2/u_max = 4 is the smallest boundary the robot can
        # ride AT max speed (v_max^2/r = u_max). Placed off-center so the path crosses open
        # space at max speed (Vel) before hugging the big disc (Both). Shows Free / Vel / Both.
        Obst=np.array([
            [0.0,  0.0, 5.5],    # outer boundary
            [-0.6, 0.0, 4.0],    # big disc (r = rho = 4): hosts the max-speed hug
        ]),
        start=[3.5, -3.5], target=[1.5, 4.5],
        u_max=1.0, v_max=2.0, k_nav=1.0,   # minimal valid NF for the single-disc world;
                                           # trajectory/T are k-invariant (constraint set {phi_k<=1}
                                           # = free space for all k), so k only sets the map contours.
        T_expected=6.23,   # 6.2341 s; the old 6.13 predates moving the disc off-center
        desc="Max-speed hug: single big disc (r=rho) off-center -> Free/Vel/Both",
    ),
}


def _load_scenario_config(sid, desc):
    """Build a §5 example config from an ensemble scenario in scenarios.json, so the
    figure world is byte-identical to the canonical world the §7/§8 harness runs."""
    import json as _json
    with open(os.path.join(_ROOT, "results", "nstudy", "scenarios.json")) as _f:
        scen = _json.load(_f)["scenarios"]
    s = next(x for x in scen if int(x["id"]) == sid)
    return dict(
        Obst=np.asarray(s["Obst"], dtype=float),
        start=[float(s["start"][0]), float(s["start"][1])],
        target=[float(s["target"][0]), float(s["target"][1])],
        u_max=float(s.get("u_max", 1.0)), v_max=float(s.get("v_max", 2.0)),
        k_nav=float(s["k_nav"]), T_expected=float(s["T_opt"]), desc=desc,
    )


# Scenario 10 adopted as the §5/§7/§8 canonical (route unchanged by the global-GT
# re-solve, so its primitives are valid at the true optimum). Free/Obst/Vel.
try:
    CONFIGS["S10"] = _load_scenario_config(10, "Ensemble scenario 10 (canonical): Free/Obst/Vel")
except Exception as _e:  # keep import safe if scenarios.json is absent
    print(f"[generate_section5_figures] could not load scenario 10 config: {_e}")

N = 200   # locked (M5.5 §5 rewrite: D re-solved at N=200)

# ── primitive classifier (KKT multipliers, not geometric thresholds) ──────────
def _despeckle(labels, min_run=3):
    """Absorb runs shorter than `min_run` into the preceding run: on a discretized
    trajectory the level-2 tests flicker for a sample or two at a switch, which would
    otherwise paint slivers of the wrong primitive."""
    lab = list(labels)
    n = len(lab)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and lab[j + 1] == lab[i]:
            j += 1
        if j - i + 1 < min_run and (i > 0 or j + 1 < n):
            fill = lab[i - 1] if i > 0 else lab[j + 1]
            for k in range(i, j + 1):
                lab[k] = fill
        i = j + 1
    return np.array(lab)


def classify(mu_v, mu_obst, U=None, V=None, u_max=1.0, tol=1e-4,
             ut_tol=0.25, un_tol=0.05, force_obst=False):
    """Label each sample by the active constraint AND, within an active set, by the
    member of that family (Section IV).

    Level 1, the active set, is read from the solver's KKT multipliers (the rigorous
    indicator; phi and clearance thresholds are not): the speed-bound dual mu_v and the
    internal-disc avoidance dual mu_obst. `tol` cleanly separates active O(1e-3..1e-1)
    from the inactive barrier floor O(1e-7).

    Level 2 splits the families, using the tangential control u_t = u . nu/||nu|| =
    d||nu||/dt, which carries the sign of -lambda_{nu_t}:
      obstacle active  ->  O^+ (u_t > 0), O^- (u_t < 0), O^dagger (|u_t| ~ 0)
      speed active     ->  V (||u|| at the bound) or V^dagger (||u|| ~ 0, singular)
    Thresholds are relative to u_max and sit in a wide gap: on the exObst hug the
    curvature limited segment carries |u_t| <= 0.23 (discretization residual of an arc
    where u_t = 0 exactly) while the genuine accelerate/decelerate segments carry
    |u_t| >= 0.36. Without U/V the level-2 split is skipped and the
    families collapse to their generic members (O^dagger, V)."""
    va = np.asarray(mu_v, dtype=float) > tol
    oa = np.asarray(mu_obst, dtype=float) > tol
    n = len(va)
    if force_obst:
        # exObst rides the boundary by construction (start and target are on it), but the
        # clearance dual only spikes where the discretized path presses on the margin, so
        # the multiplier test alone would read most of the hug as free flight.
        oa = np.ones(n, dtype=bool)
        va = np.zeros(n, dtype=bool)

    ut = np.zeros(n)
    un = np.full(n, u_max)
    if U is not None and V is not None:
        U = np.asarray(U, dtype=float)
        V = np.asarray(V, dtype=float)
        speed = np.linalg.norm(V, axis=0)
        for i in range(n):
            k = min(i, U.shape[1] - 1)          # control is piecewise constant on intervals
            un[i] = float(np.linalg.norm(U[:, k]))
            if speed[i] > 1e-6:
                ut[i] = float(U[:, k] @ V[:, i]) / speed[i]
            elif i + 1 < n:                     # at rest the velocity gives no direction:
                ut[i] = np.nan                  # fall back to the next sample below

        for i in range(n):                      # propagate through the rest samples
            if np.isnan(ut[i]):
                nxt = next((j for j in range(i + 1, n) if not np.isnan(ut[j])), None)
                prv = next((j for j in range(i - 1, -1, -1) if not np.isnan(ut[j])), None)
                ut[i] = ut[nxt] if nxt is not None else (ut[prv] if prv is not None else 0.0)

    labels = []
    for i in range(n):
        if oa[i] and va[i]:
            labels.append("ObstVel")
        elif oa[i]:
            if ut[i] > ut_tol * u_max:
                labels.append("Oacc")
            elif ut[i] < -ut_tol * u_max:
                labels.append("Odec")
            else:
                labels.append("Ocon")
        elif va[i]:
            labels.append("Vsing" if un[i] < un_tol * u_max else "Vel")
        else:
            labels.append("Free")
    return _despeckle(labels)


# ── figure helpers ────────────────────────────────────────────────────────────
def save(fig, path_no_ext, dpi_png=DPI_PNG):
    fig.savefig(path_no_ext + ".pdf", format="pdf", bbox_inches="tight")
    fig.savefig(path_no_ext + ".png", format="png", dpi=dpi_png, bbox_inches="tight")
    plt.close(fig)
    print(f"    saved: {os.path.basename(path_no_ext)}.{{pdf,png}}")


SPAN_LABEL_SZ = FONT_SZ + 1   # primitive letters in the time plots (Elon: a bit bigger)


def add_primitive_spans(ax, t, labels, y_text=None, raise_obstvel=False):
    n = len(t) - 1

    def place(label, t0, t1):
        ax.axvspan(t0, t1, color=PRIM_COLORS[label], alpha=0.15, lw=0)
        if y_text is not None and t1 - t0 > 0.1:
            # black letter: the tinted span already keys the primitive, so a dark glyph
            # gives the most contrast on the pale background. In the control plot the OV
            # span sits where the curves dip to -u_max, so its label is lifted clear;
            # everywhere else the labels share one baseline.
            ly = y_text + 0.12 if (raise_obstvel and label == 'ObstVel') else y_text
            ax.text((t0 + t1) / 2, ly, PRIM_LABEL[label], transform=ax.get_xaxis_transform(),
                    ha='center', va='bottom', fontsize=SPAN_LABEL_SZ, color='k', zorder=20)

    start_idx = 0
    for i in range(1, n):
        if labels[i] != labels[i - 1]:
            place(labels[start_idx], t[start_idx], t[i])
            start_idx = i
    place(labels[start_idx], t[start_idx], t[n])


_ANA_DASH = (0, (4, 3))   # dashed style for the hand-solved analytical overlay


def label_segments_on_path(ax, P, labels, Obst, min_run=2, offset_pt=17.0, nudges=None):
    """Name each primitive next to the trajectory instead of in a legend (Section V).
    Every contiguous run of one primitive gets its symbol at the run midpoint, pushed
    radially away from the nearest internal disc so it never lands on the obstacle,
    with a thin leader line back to the path. `nudges` maps a run index (negatives count
    from the end) to an extra (dx, dy) offset in points, for the few labels the radial
    rule still drops onto the boundary."""
    nudges = nudges or {}
    n = P.shape[1]
    runs, start = [], 0
    for i in range(1, n):
        if labels[i] != labels[i - 1]:
            runs.append((start, i - 1, labels[start]))
            start = i
    runs.append((start, n - 1, labels[start]))
    nudges = {k % len(runs): v for k, v in nudges.items()}

    centers = Obst[1:, :2] if len(Obst) > 1 else np.zeros((1, 2))
    for ri, (i0, i1, lab) in enumerate(runs):
        if i1 - i0 + 1 < min_run:
            continue
        mid = (i0 + i1) // 2
        p = P[:, mid]
        d = np.linalg.norm(centers - p, axis=1)
        out = p - centers[int(np.argmin(d))]
        if np.linalg.norm(out) < 1e-9:                      # degenerate: use the path normal
            tang = P[:, min(mid + 1, n - 1)] - P[:, max(mid - 1, 0)]
            out = np.array([-tang[1], tang[0]])
        out = out / np.linalg.norm(out)
        ndx, ndy = nudges.get(ri, (0.0, 0.0))
        ax.annotate(PRIM_LABEL[lab], xy=p, xycoords='data',
                    xytext=(offset_pt * out[0] + ndx, offset_pt * out[1] + ndy),
                    textcoords='offset points', ha='center', va='center',
                    fontsize=FONT_SZ, color=PRIM_COLORS[lab], zorder=12,
                    bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.75),
                    arrowprops=dict(arrowstyle='-', color=PRIM_COLORS[lab], lw=0.6,
                                    shrinkA=1, shrinkB=1))


def plot_map(name, P, labels, cfg, T, outdir, overlay_P=None):
    Obst = cfg['Obst']
    present = [p for p in PRIM_ORDER if np.any(labels == p)]
    fig, ax = plt.subplots(figsize=(IEEE_W, IEEE_H_M))

    R_outer = Obst[0, 2]
    
    # Compute and plot contour
    solver = TimeOptimalNFGroundTruth(cfg['start'], cfg['target'], cfg['Obst'],
                                      u_max=cfg['u_max'], v_max=cfg['v_max'],
                                      k_nav=cfg['k_nav'])
    x_range = np.linspace(-R_outer - 0.5, R_outer + 0.5, 150)
    y_range = np.linspace(-R_outer - 0.5, R_outer + 0.5, 150)
    X, Y = np.meshgrid(x_range, y_range)
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] = solver.phi_expr(np.array([X[i, j], Y[i, j]]))
    
    levels = np.concatenate([
        np.arange(0, 0.011, 0.001),
        [0.015],
        np.arange(0.02, 0.981, 0.01),
        [0.985],
        np.arange(0.99, 1.001, 0.001)
    ])
    CS = ax.contour(X, Y, Z, levels=levels, cmap='jet', linewidths=0.5, linestyles=':', alpha=0.5)

    outer = Circle((Obst[0, 0], Obst[0, 1]), R_outer,
                   color='k', fill=False, linewidth=1.2)
    ax.add_patch(outer)
    for i in range(1, len(Obst)):
        circ = Circle((Obst[i, 0], Obst[i, 1]), Obst[i, 2],
                      edgecolor='k', facecolor='#aaaaaa', linewidth=1.0, zorder=5)
        ax.add_patch(circ)
        lbl_x = Obst[i, 0]
        lbl_y = Obst[i, 1]
        ax.text(lbl_x, lbl_y, rf'$O_{{{i}}}$', fontsize=FONT_SZ + 3,
                ha='center', va='center', zorder=6)

    for j in range(P.shape[1] - 1):
        ax.plot(P[0, j:j+2], P[1, j:j+2], '-', lw=LW_TRAJ,
                color=PRIM_COLORS[labels[j]], solid_capstyle='round', zorder=8)

    if overlay_P is not None:
        ax.plot(overlay_P[0], overlay_P[1], color='k', ls=_ANA_DASH, lw=1.0, zorder=9)

    ax.plot(*P[:, 0],  'k*', ms=10, zorder=10, clip_on=False)
    ax.plot(*P[:, -1], '*', color='#2ca02c', ms=10, zorder=10, clip_on=False)

    # Endpoint labels matching the paper's notation (x_S start, x_T target), placed tight
    # against each marker: the text corner (ha/va) faces the star with a few-point gap, on
    # the side away from the trajectory. A light bbox keeps them legible over the contours.
    # Each entry is (dx, dy, ha, va) in points.
    _s, _t = {
        'Obst': ((-6, 0, 'right', 'center'), (5, 4, 'left', 'bottom')),
        'E':    ((-6, 0, 'right', 'center'), (5, 4, 'left', 'bottom')),
    }.get(name, ((-6, 0, 'right', 'center'), (5, 4, 'left', 'bottom')))
    _lb = dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.7)
    ax.annotate(r'$\mathbf{x}_S$', P[:, 0],  textcoords='offset points', xytext=_s[:2],
                ha=_s[2], va=_s[3], fontsize=FONT_SZ, zorder=11, bbox=_lb)
    ax.annotate(r'$\mathbf{x}_T$', P[:, -1], textcoords='offset points', xytext=_t[:2],
                ha=_t[2], va=_t[3], fontsize=FONT_SZ, zorder=11, bbox=_lb)

    ax.set_xlim(-R_outer - 0.5, R_outer + 0.5)
    ax.set_ylim(-R_outer - 0.5, R_outer + 0.5)
    ax.set_aspect('equal')
    ax.set_xlabel('$x$ (m)')
    ax.set_ylabel('$y$ (m)')

    # Elon: name the primitives next to the trajectory instead of in a legend.
    # exE: the two F runs land on the big-disc boundary; lift the bottom one (first run)
    # and drop the top one (last run) a little so they clear the edge.
    map_nudges = {'E': {0: (0.0, 12.0), -1: (0.0, -12.0)}}.get(name)
    label_segments_on_path(ax, P, labels, Obst, nudges=map_nudges)
    if overlay_P is not None:
        ax.legend(handles=[Line2D([0], [0], color='k', ls=_ANA_DASH, lw=1.0,
                                  label='analytical')],
                  loc='upper left', framealpha=0.85, borderpad=0.5)
    fig.tight_layout(pad=0.4)
    save(fig, os.path.join(outdir, f"ex{name}_map"))


def plot_control(name, U, t, u_max, labels, outdir, overlay=None):
    tc = t[:U.shape[1]]
    fig, ax = plt.subplots(figsize=(IEEE_W, IEEE_H_T))

    # Overlay primitives as background spans with labels; lift OV clear of the curves
    add_primitive_spans(ax, t, labels, y_text=0.02, raise_obstvel=True)

    ax.plot(tc, U[0], color='#1f77b4', lw=LW_LINE, label=r'$u_x$')
    ax.plot(tc, U[1], color='#ff7f0e', lw=LW_LINE, label=r'$u_y$')
    u_norm = np.linalg.norm(U, axis=0)
    ax.plot(tc, u_norm, 'k-', lw=LW_LINE+0.4, label=r'$\|u\|$')
    if overlay is not None:
        to, Uo = overlay
        ax.plot(to[:Uo.shape[1]], np.linalg.norm(Uo, axis=0), color='k', ls=_ANA_DASH,
                lw=LW_LINE, label='analytical')
    ax.axhline(u_max, color='#555555', ls='--', lw=0.8)
    ax.text(t[-1], u_max - 0.05, r'$u_{\max}$', ha='right', va='top', color='#555555', fontsize=FONT_SZ-1)
    ax.set_xlabel('$t$ (s)')
    ax.set_ylabel('control (m/s$^2$)')
    leg = ax.legend(loc='upper left', ncol=1, framealpha=0.85)
    leg.set_zorder(1.5)   # behind the control curves (z=2), above the primitive spans (z=1)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
    fig.tight_layout(pad=0.4)
    save(fig, os.path.join(outdir, f"ex{name}_control"))


def plot_speed(name, speed, t, v_max, labels, outdir, overlay=None):
    fig, ax = plt.subplots(figsize=(IEEE_W, IEEE_H_T))
    add_primitive_spans(ax, t, labels, y_text=0.02)
    ax.plot(t, speed, color='#1f77b4', lw=LW_LINE, label=r'$\|\nu\|$')
    if overlay is not None:
        to, so = overlay
        ax.plot(to, so, color='k', ls=_ANA_DASH, lw=LW_LINE, label='analytical')
    ax.axhline(v_max, color='#d62728', ls='--', lw=0.8)
    ax.text(t[-1], v_max - 0.05, r'$\nu_{\max}$', ha='right', va='top', color='#d62728', fontsize=FONT_SZ-1)
    ax.set_xlabel('$t$ (s)')
    ax.set_ylabel('speed (m/s)')
    ax.set_ylim(bottom=0)
    leg = ax.legend(loc='upper left', framealpha=0.85)
    leg.set_zorder(1.5)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
    fig.tight_layout(pad=0.4)
    save(fig, os.path.join(outdir, f"ex{name}_speed"))


def nearest_clearance(P, Obst):
    """d_min(t) = min_i (||p - O_i|| - r_i) over the internal discs (the quantity the
    solver actually constrains: it pins at `margin` on an active obstacle/hug arc)."""
    clr = np.full(P.shape[1], np.inf)
    for i in range(1, Obst.shape[0]):
        d = np.linalg.norm(P - Obst[i, :2].reshape(2, 1), axis=0) - Obst[i, 2]
        clr = np.minimum(clr, d)
    return clr


def plot_clearance(name, clr, t, margin, labels, outdir, overlay=None):
    fig, ax = plt.subplots(figsize=(IEEE_W, IEEE_H_T))
    add_primitive_spans(ax, t, labels, y_text=0.02)
    ax.plot(t, clr, color='#d62728', lw=LW_LINE, label=r'$d_{\min}$')
    if overlay is not None:
        to, co = overlay
        ax.plot(to, co, color='k', ls=_ANA_DASH, lw=LW_LINE, label='analytical')
    ax.axhline(margin, color='k', ls='--', lw=0.8)
    ax.text(t[-1], margin + 0.02, r'$\delta$ (safety margin)', ha='right', va='bottom',
            color='k', fontsize=FONT_SZ-1)
    ax.set_xlabel('$t$ (s)')
    ax.set_ylabel(r'clearance $d_{\min}$ (m)')
    ax.set_ylim(bottom=0, top=min(float(np.max(clr)) * 1.05, 1.5))
    leg = ax.legend(loc='upper left', framealpha=0.85)
    leg.set_zorder(1.5)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
    fig.tight_layout(pad=0.4)
    save(fig, os.path.join(outdir, f"ex{name}_clearance"))


def plot_phi(name, phi, t, labels, outdir, overlay=None):
    fig, ax = plt.subplots(figsize=(IEEE_W, IEEE_H_T))
    add_primitive_spans(ax, t, labels, y_text=0.02)
    ax.plot(t, phi, color='#9467bd', lw=LW_LINE, label=r'$\varphi$')
    if overlay is not None:
        to, po = overlay
        ax.plot(to, po, color='k', ls=_ANA_DASH, lw=LW_LINE, label='analytical')
    ax.axhline(1.0, color='k', ls='--', lw=0.8)
    ax.text(t[-1], 1.0 - 0.005, r'$\varphi = 1$ (boundary)', ha='right', va='top', color='k', fontsize=FONT_SZ-1)
    ax.set_xlabel('$t$ (s)')
    ax.set_ylabel(r'$\varphi$')
    phi_max = float(np.max(phi))
    ax.set_ylim(top=min(phi_max * 1.05, 1.08))
    leg = ax.legend(loc='upper left', framealpha=0.85)
    leg.set_zorder(1.5)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
    fig.tight_layout(pad=0.4)
    save(fig, os.path.join(outdir, f"ex{name}_phi"))


# ── main runner ───────────────────────────────────────────────────────────────
def run_example(name, cfg, outdir):
    print(f"\n{'='*60}")
    print(f"Example {name}: {cfg['desc']}")
    rho = cfg['v_max']**2 / cfg['u_max']
    print(f"  u_max={cfg['u_max']} v_max={cfg['v_max']} k_nav={cfg['k_nav']} rho={rho:.4f}")

    solver = TimeOptimalNFGroundTruth(
        cfg['start'], cfg['target'], cfg['Obst'],
        u_max=cfg['u_max'], v_max=cfg['v_max'],
        k_nav=cfg['k_nav'], N=N
    )
    res = solver.solve(verbose=False)

    T_got = res['T']
    ok    = res['success'] and res['phi_max'] <= 1.0 + 1e-3

    print(f"\n  => T = {T_got:.4f} s  (expected ~{cfg['T_expected']:.2f} s)")
    print(f"     max phi_k = {res['phi_max']:.4f}  ok = {ok}")

    if not ok:
        print(f"  *** CONVERGENCE FAILURE -- stopping ***")
        return None

    P, V, U, t = res['P'], res['V'], res['U'], res['time_grid']

    labels = classify(res['mu_v'], res['mu_obst'], U, V, cfg['u_max'])
    phi = res['phi']
    speed = np.linalg.norm(V, axis=0)
    counts = {p: int(np.sum(labels == p)) for p in PRIM_COLORS}
    print(f"  primitive sample counts: {counts}")

    if name == 'A' and counts['ObstVel'] > 5:
        print(f"  WARNING: Example A has {counts['ObstVel']} ObstVel samples (expected ~0).")
    if name == 'A' and counts['Obst'] == 0:
        print(f"  WARNING: Example A has 0 Obst samples -- classifier may be too strict.")
    if name == 'B' and counts['ObstVel'] == 0:
        print(f"  WARNING: Example B has 0 ObstVel samples -- classifier may be too lenient.")

    os.makedirs(outdir, exist_ok=True)
    print(f"  Writing figures to: {outdir}")
    plot_map(name, P, labels, cfg, T_got, outdir)
    plot_control(name, U, t, cfg['u_max'], labels, outdir)
    plot_speed(name, speed, t, cfg['v_max'], labels, outdir)
    plot_phi(name, phi, t, labels, outdir)
    plot_clearance(name, nearest_clearance(P, cfg['Obst']), t, solver.margin, labels, outdir)

    return {
        "name":    name,
        "T":       T_got,
        "ok":      ok,
        "phi_max": res['phi_max'],
        "counts":  counts,
        "outdir":  outdir,
    }


def handsolve_obst(r_disc=3.5, margin=0.05, u_max=1.0, dt=1e-4):
    """Forward-integrate the pure u*_Obst primitive along the bottom semicircle of a disc
    of radius r_disc < rho: accelerate from rest with all control on the boundary
    (dv/dt = sqrt(u_max^2 - (v^2/R)^2)) to the arc midpoint, then symmetric decelerate.
    Returns time grid + position/speed/control arrays for the exact primitive."""
    R = r_disc + margin
    L = np.pi * R
    s = v = t = 0.0
    S, V, T, A = [0.0], [0.0], [0.0], [u_max]
    while s < L / 2:
        at = np.sqrt(max(u_max ** 2 - (v * v / R) ** 2, 0.0))
        v += at * dt; s += v * dt; t += dt
        S.append(s); V.append(v); T.append(t); A.append(at)
    t_mid = t
    for i in range(len(S) - 2, -1, -1):                 # mirror to decelerate to rest
        S.append(L - S[i]); V.append(V[i]); T.append(2 * t_mid - T[i]); A.append(-A[i])
    S, V, T, A = map(np.array, (S, V, T, A))
    theta = np.pi + S / R                                # start at (-R,0), bottom semicircle to (R,0)
    P = np.vstack([R * np.cos(theta), R * np.sin(theta)])
    that = np.vstack([-np.sin(theta), np.cos(theta)]); rhat = np.vstack([np.cos(theta), np.sin(theta)])
    U = A * that - (V * V / R) * rhat                    # ||U|| == u_max by construction
    return dict(t=T, P=P, V=V, U=U, T=float(T[-1]), R=R, r_disc=r_disc)


def run_obst_example(outdir, name="Obst"):
    """Pure u*_Obst example: single disc r<rho with start/target on the boundary, so the
    time-optimal path is a forced sub-max boundary hug. Emits exObst_* in the exE format
    (the hand-solve seeds the numerical solve; it is no longer plotted)."""
    print(f"\n{'='*60}\nExample {name}: pure u*_Obst (sub-max boundary hug, hand-solved + numerical)")
    u_max, v_max = 1.0, 2.0
    hs = handsolve_obst(r_disc=3.5, margin=0.05, u_max=u_max)
    R, r_disc, T_hand = hs['R'], hs['r_disc'], hs['T']
    cfg = dict(Obst=np.array([[0.0, 0.0, 5.5], [0.0, 0.0, r_disc]]),
               start=[-R - 0.01, 0.0], target=[R + 0.01, 0.0],
               u_max=u_max, v_max=v_max, k_nav=1.0)

    solver = TimeOptimalNFGroundTruth(cfg['start'], cfg['target'], cfg['Obst'],
                                      u_max=u_max, v_max=v_max, k_nav=cfg['k_nav'], N=N)
    tg = np.linspace(0.0, T_hand, N + 1)                 # resample hand curve to seed the solve
    Ph = np.vstack([np.interp(tg, hs['t'], hs['P'][0]), np.interp(tg, hs['t'], hs['P'][1])])

    res = solver._solve_from(Ph.copy(), np.pi * R, verbose=False)   # numerical, seeded on the hug
    Pn, Vn, Un, tn = res['P'], res['V'], res['U'], res['time_grid']
    T_num = res['T']
    print(f"  T_hand = {T_hand:.4f} s   T_num = {T_num:.4f} s   (dT = {abs(T_hand-T_num):.4f} s)"
          f"   phi_max(num) = {res['phi_max']:.4f}")

    # The arc is one obstacle hug, but not one primitive: it accelerates (O^+), holds the
    # curvature limited speed (O^dagger) and decelerates (O^-). Classify it like any other.
    labels = classify(res['mu_v'], res['mu_obst'], Un, Vn, u_max, force_obst=True)
    os.makedirs(outdir, exist_ok=True)
    print(f"  Writing figures to: {outdir}")
    plot_map(name, Pn, labels, cfg, T_num, outdir)
    plot_control(name, Un, tn, u_max, labels, outdir)
    plot_speed(name, np.linalg.norm(Vn, axis=0), tn, v_max, labels, outdir)
    plot_phi(name, res['phi'], tn, labels, outdir)
    plot_clearance(name, nearest_clearance(Pn, cfg['Obst']), tn, solver.margin, labels, outdir)
    return dict(name=name, T=T_num, ok=res['phi_max'] <= 1.001, phi_max=res['phi_max'],
                counts={'Obst': N + 1}, outdir=outdir)


def main():
    outdir = os.path.join(_ROOT, "docs", "MPC_Paper_IEEE_Trans_Format",
                          "Figures", "Section5_Primitives")

    reports = {}
    for name in ("S10", "E"):        # S10: cluttered nav (all primitives appear); E: max-speed hug
        r = run_example(name, CONFIGS[name], outdir)
        if r is None:
            print(f"\n*** ABORTING: Example {name} did not converge. ***")
            sys.exit(1)
        reports[name] = r
    reports["Obst"] = run_obst_example(outdir)          # pure u*_Obst (hand-solved + numerical)

    print(f"\n{'='*60}")
    print("SUMMARY")
    for name, r in reports.items():
        pdfs = [f"ex{name}_{s}.pdf" for s in ("map", "control", "speed", "phi")]
        print(f"\n  Example {name}:")
        print(f"    T = {r['T']:.4f} s   ok = {r['ok']}   max phi_k = {r['phi_max']:.4f}")
        print(f"    primitive counts: {r['counts']}")
        print(f"    PDFs: " + ", ".join(pdfs))


if __name__ == "__main__":
    main()
