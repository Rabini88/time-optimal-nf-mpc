"""
Regenerate the four Section IV hodograph figures in Python (matplotlib), to
replace the original MATLAB `PlotHodograph.m` outputs while remaining visually
identical to the Elon-approved MATLAB PDFs.

Outputs (vector PDF + a PNG self-check copy) for each case:
  Hodograph_regular_control.pdf           u*_Free   (unconstrained / regular)
  Hodograph_regular_obstacle_control.pdf  u*_Obst   (obstacle boundary active)
  Hodograph_regular_velocity_control.pdf  u*_Vel    (speed constraint active)
  Hodograph_both_active_control.pdf        u*_Obst,Vel (both active)

Geometry is a 1:1 transcription of PlotHodograph.m. Colours are the MATLAB
default `colororder` (blue costate, orange control, purple constraint lines),
matched so the figures are indistinguishable from the approved originals.

2026-07-23 parity passes (two multi-agent audits vs the MATLAB originals):
symmetric data window +-1.525 x +-1.203 (fig 2: -1.554..1.491), exact physical
scale 1.485 in per data unit (MATLAB 297 px/u at 200 dpi), left+bottom spines
with a 0-tick (box off), Latin Modern upright font, filled stealth annotation
heads, constraint lines and costate extension painted OVER the arrows (MATLAB
paint order), measured dash-dot pattern (matplotlib scales dashes by lw, so
coded values are on-page/1.5), sharp black 0.6pt legend frames, thin gray
origin cross, and every label/annotation coordinate measured off the MATLAB
rasters in a common origin/scale frame.

Run (Windows venv):
  .venv/Scripts/python.exe experiments/ground_truth/plot_hodographs.py [OUT_DIR]

Default OUT_DIR is the paper's Figures/Hodographs folder; pass a staging dir
while iterating so the approved PDFs are not overwritten.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
from matplotlib.patches import Circle, Polygon
from matplotlib.ticker import FixedLocator

# ── output location ───────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
_DEFAULT_OUT = os.path.join(
    _ROOT, "docs", "MPC_Paper_IEEE_Trans_Format", "Figures", "Hodographs"
)
OUT = sys.argv[1] if len(sys.argv) > 1 else _DEFAULT_OUT
os.makedirs(OUT, exist_ok=True)

# ── upright font: Latin Modern to match the CM math font (MATLAB look) ───────
# Best effort: register Latin Modern from the local MiKTeX tree if present;
# otherwise fall back through the font.serif list below.
_LM_DIRS = [
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\MiKTeX\fonts\opentype\public\lm"),
    r"C:\Program Files\MiKTeX\fonts\opentype\public\lm",
]
for _d in _LM_DIRS:
    if os.path.isdir(_d):
        for _f in os.listdir(_d):
            if _f.lower().startswith("lmroman10") and _f.lower().endswith(".otf"):
                _fm.fontManager.addfont(os.path.join(_d, _f))

# ── rcParams (match the paper's other Python figures) ─────────────────────────
plt.rcParams.update({
    "font.family":      "serif",
    "font.serif":       ["Latin Modern Roman", "CMU Serif", "cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "pdf.fonttype":     42,
    "ps.fonttype":      42,
    "axes.linewidth":   0.8,
})

# ── MATLAB default colororder ─────────────────────────────────────────────────
C1 = (0.0000, 0.4470, 0.7410)   # blue   -- costate lambda_nu
C2 = (0.8500, 0.3250, 0.0980)   # orange -- optimal control u*
C4 = (0.4940, 0.1840, 0.5560)   # purple -- constraint lines
BLACK = (0.0, 0.0, 0.0)
GRAYC = (0.26, 0.26, 0.26)      # MATLAB xline/yline gray
GRIDC = (0.15, 0.15, 0.15)

U = 1.0                         # u_max
c65, s65 = np.cos(np.deg2rad(65)), np.sin(np.deg2rad(65))
c45 = np.cos(np.deg2rad(45))    # = s45
c100, s100 = np.cos(np.deg2rad(100)), np.sin(np.deg2rad(100))

# tunables (composition), measured off the MATLAB originals -------------------
XLIM = (-1.525, 1.525)                   # symmetric MATLAB data window
YLIM = (-1.203, 1.203)
UIN = 1.485                              # inches per data unit (297 px/u at 200 dpi)
_AXW = (XLIM[1] - XLIM[0]) * UIN         # exact physical axes size
_AXH = (YLIM[1] - YLIM[0]) * UIN
_FIGW, _FIGH = _AXW + 2.4, _AXH + 1.8    # oversized canvas; tight bbox crops
_PT = 0.95 * 72.0                         # points per data unit (dash maths)
FS_BIG, FS_MED, FS_SML = 9, 8, 7         # IEEE single-column scale (Section V house style)
FS_TICK, FS_LEG, FS_AXIS = 7, 7.5, 9
FS_U2 = 9
HEAD_ALPHA, HEAD_BETA = 0.165, 0.085     # audited head length / width vs arrow length
HEAD_MAX = 22.0                          # plot_arrow.m cap (never binds at this scale)
DASH_BLUE = (0.036 * _PT, 0.039 * _PT)   # costate extension, ~1:1 on/off
# dash-dot: matplotlib scales dash tuples by lw (1.5), so on-page/1.5 values
DASH_DOTD = (0.040 * _PT, 0.0070 * _PT, 0.0213 * _PT, 0.0070 * _PT)


def arrow(ax, x0, y0, x1, y1, color, lw=1.5, ls="-", z=5):
    """Exact transcription of plot_arrow.m: a shaft line to the tip plus a
    filled isoceles triangle head. The head polygon is unstroked so the tip
    lands exactly on (x1, y1)."""
    ax.plot([x0, x1], [y0, y1], color=color, lw=lw, linestyle=ls,
            solid_capstyle="butt", zorder=z)
    dx, dy = x1 - x0, y1 - y0
    L = np.hypot(dx, dy)
    if L < 1e-9:
        return
    ux, uy = dx / L, dy / L              # shaft unit direction
    px, py = -uy, ux                     # unit perpendicular
    hl = min(L * HEAD_ALPHA, HEAD_MAX)   # head length
    hw = min(L * HEAD_BETA, HEAD_MAX)    # head base width
    bcx, bcy = x1 - ux * hl, y1 - uy * hl
    tri = [(x1, y1),
           (bcx + px * hw / 2, bcy + py * hw / 2),
           (bcx - px * hw / 2, bcy - py * hw / 2)]
    ax.add_patch(Polygon(tri, closed=True, facecolor=color, edgecolor="none",
                         lw=0, zorder=z + 0.1))


def ann(ax, xy, xytext):
    """Text-pointer arrow, MATLAB textarrow style: thin shaft, filled stealth
    head, tail starting at the text and tip touching the target."""
    ax.annotate("", xy=xy, xytext=xytext,
                arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=0.7,
                                mutation_scale=18, shrinkA=2, shrinkB=0))


def vec(ax, base, tip, lw=1.0, mscale=11):
    """Unit frame vector (n_hat, t_hat): thin shaft with a fixed point-size stealth
    head, so it stays slender at the Section V canvas scale (the data-unit filled
    triangle of arrow() reads blunt when the canvas shrinks)."""
    ax.annotate("", xy=tip, xytext=base,
                arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=lw,
                                mutation_scale=mscale, shrinkA=0, shrinkB=0))


def new_axes(xlim=XLIM):
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    ax.set_xlim(*xlim)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")

    # Section V house style: full box, integer ticks with labels, light grid
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.tick_params(which="major", direction="out", length=2.5, width=0.8,
                   labelsize=FS_TICK)
    ax.grid(True, color=GRIDC, alpha=0.30, linewidth=0.5, zorder=0)

    # unit circle ||u|| = u_max
    ax.add_patch(Circle((0, 0), U, fill=False, edgecolor=BLACK, lw=1.2, zorder=4))
    # faint origin cross (u = 0 is the hodograph reference)
    ax.axhline(0, color=GRAYC, lw=0.5, zorder=1)
    ax.axvline(0, color=GRAYC, lw=0.5, zorder=1)

    # costate lambda_nu (blue) + its dashed back-extension; MATLAB paints the
    # extension after (over) the arrows
    arrow(ax, 0, 0, 1.2 * U * c65, 1.2 * U * s65, C1, lw=1.5)
    ax.plot([0, -1.5 * U * c65], [0, -1.5 * U * s65], color=C1, lw=1.0,
            dashes=DASH_BLUE, zorder=6)

    return fig, ax


def axis_labels(ax):
    ax.set_xlabel(r"$u_1$", fontsize=FS_AXIS)
    ax.set_ylabel(r"$u_2$", fontsize=FS_AXIS)


def txt(ax, x, y, s, fs=FS_BIG, ha="left", va="center", **kw):
    ax.text(x, y, s, fontsize=fs, ha=ha, va=va, clip_on=False, **kw)


def label_lambda(ax):
    # left of the blue tip, overlapping the circle's top arc (MATLAB box x[0.10, 0.40])
    txt(ax, 0.40, 1.05, r"$\lambda_\nu$", fs=FS_BIG, ha="right")


def label_ubound(ax):
    # ||u||^2 <= u_max^2  with a long arrow onto the circle (lower-right arc)
    txt(ax, 0.86, -0.92, r"$||u||^2 \leq u_{max}^2$", fs=FS_MED, ha="center", va="top")
    ann(ax, xy=(0.76, -0.70), xytext=(0.875, -0.935))


def save(fig, name):
    pdf = os.path.join(OUT, name + ".pdf")
    png = os.path.join(OUT, name + ".png")
    fig.tight_layout(pad=0.3)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png, bbox_inches="tight", pad_inches=0.04, dpi=200)
    plt.close(fig)
    print("wrote", pdf)


def legend(ax, loc, anchor, handlelength, fontsize=FS_LEG, **kw):
    leg = ax.legend(loc=loc, bbox_to_anchor=anchor, fontsize=FS_LEG,
                    handlelength=handlelength, borderpad=kw.pop("borderpad", 0.3),
                    labelspacing=kw.pop("labelspacing", 0.3),
                    framealpha=1.0, fancybox=False, edgecolor="black", **kw)
    leg.get_frame().set_linewidth(0.6)   # MATLAB frame weight
    return leg


# ── Figure 1 : u*_Free ────────────────────────────────────────────────────────
def fig_free():
    fig, ax = new_axes()
    arrow(ax, 0, 0, -U * c65, -U * s65, C2, lw=1.5)          # u*_Free
    label_lambda(ax)
    label_ubound(ax)
    txt(ax, -0.10, -0.78, r"$u^*$", fs=FS_BIG, ha="center")
    axis_labels(ax)
    save(fig, "Hodograph_regular_control")


# ── Figure 2 : u*_Obst ────────────────────────────────────────────────────────
def fig_obst():
    fig, ax = new_axes(xlim=(-1.554, 1.491))                 # MATLAB fig-2 window
    arrow(ax, 0, 0, -0.15247, -0.9886, C2, lw=1.5)           # u*_Obst
    # C_phi_ddot = 0 constraint line (purple, solid) -- painted over the arrows
    ax.plot([-0.8, 0.5], [2, -4], color=C4, lw=1.5, zorder=6, label=r"$\ddot{C}_{\varphi} = 0$")
    # grad phi_k (black arrow, up-left)
    arrow(ax, -0.57227, 0.948938, -1.0609, 0.8431, BLACK, lw=1.0)
    txt(ax, -1.15, 0.995, r"$\nabla\varphi$", fs=FS_MED, ha="left")
    # active obstacle boundary constraint annotation (right-aligned in MATLAB)
    txt(ax, -0.93, -0.563, "active\nobstacle\nboundary\nconstraint", fs=FS_SML,
        ha="right", va="top", multialignment="right", linespacing=1.37)
    ann(ax, xy=(-0.38, -0.18), xytext=(-0.95, -0.63))
    label_lambda(ax)
    label_ubound(ax)
    txt(ax, 0.00, -0.80, r"$u^*$", fs=FS_BIG, ha="left", va="center")
    axis_labels(ax)
    legend(ax, "upper left", (0.672, 0.998), 1.75)
    save(fig, "Hodograph_regular_obstacle_control")


# ── Figure 3 : u*_Vel ─────────────────────────────────────────────────────────
def fig_vel():
    fig, ax = new_axes()
    arrow(ax, 0, 0, -U * c45, -U * c45, C2, lw=1.5)          # u*_Vel
    # C_nu_dot = 0 speed constraint line (purple, dash-dot) -- over the arrows
    ax.plot([-2, 4], [-2, 4], color=C4, lw=1.5, dashes=DASH_DOTD, zorder=6,
            label=r"$\dot{C}_{\nu} = 0$")
    # n_hat_nu (radial) and t_hat_nu (tangent) at the 45deg circle point
    p = (c45, c45)
    vec(ax, (p[0], p[1]), (1.5 * c45, 1.5 * c45))
    vec(ax, (p[0], p[1]), (c45 + 0.5 * c45, c45 - 0.5 * c45))
    txt(ax, 1.02, 0.885, r"$\hat{n}_\nu$", fs=FS_MED, ha="left")
    txt(ax, 1.02, 0.55, r"$\hat{t}_\nu$", fs=FS_MED, ha="left")
    # active speed constraint annotation: inside the circle, arrow onto the line
    txt(ax, 0.395, -0.155, "active\nspeed\nconstraint", fs=FS_SML,
        ha="center", va="top", linespacing=1.37)
    ann(ax, xy=(0.335, 0.28), xytext=(0.39, -0.13))
    label_lambda(ax)
    label_ubound(ax)
    txt(ax, -0.79, -0.36, r"$u^*$", fs=FS_BIG, ha="left")
    axis_labels(ax)
    legend(ax, "upper left", (0.01, 0.99), 1.8)
    save(fig, "Hodograph_regular_velocity_control")


# ── Figure 4 : u*_Obst,Vel ────────────────────────────────────────────────────
def fig_both():
    fig, ax = new_axes()
    q = (-0.627662, -0.627662)
    arrow(ax, 0, 0, q[0], q[1], C2, lw=1.5)                  # u*_Obst,Vel
    # speed constraint (dash-dot) then obstacle constraint (solid), purple,
    # both painted over the arrows: the orange shaft peeks through the gaps
    ax.plot([-2, 4], [-2, 4], color=C4, lw=1.5, dashes=DASH_DOTD, zorder=6,
            label=r"$\dot{C}_{\nu} = 0$")
    # On the both-active arc the velocity aligns with the obstacle tangent, so the
    # boundary normal is collinear with the velocity normal: the obstacle constraint
    # line is perpendicular to the speed constraint line, and q is their intersection
    # (the foot of the perpendicular from the origin).
    cq = q[0] + q[1]                       # line  y = -x + cq  (slope -1 through q)
    ax.plot([-2.0, 1.0], [2.0 + cq, -1.0 + cq], color=C4, lw=1.5, zorder=6,
            label=r"$\ddot{C}_{\varphi} = 0$")
    # frame vectors at 45deg circle point
    p = (c45, c45)
    vec(ax, (p[0], p[1]), (1.5 * c45, 1.5 * c45))
    vec(ax, (p[0], p[1]), (c45 + 0.5 * c45, c45 - 0.5 * c45))
    txt(ax, 1.02, 0.885, r"$\hat{n}_\nu$", fs=FS_MED, ha="left")
    txt(ax, 1.02, 0.55, r"$\hat{t}_\nu$", fs=FS_MED, ha="left")
    # annotations (obstacle block right-aligned in MATLAB)
    txt(ax, -0.966, -0.50, "active\nobstacle\nboundary\nconstraint", fs=FS_SML,
        ha="right", va="top", multialignment="right", linespacing=1.37)
    ann(ax, xy=(-1.36, 0.10), xytext=(-1.02, -0.46))
    txt(ax, 0.395, -0.155, "active\nspeed\nconstraint", fs=FS_SML,
        ha="center", va="top", linespacing=1.37)
    ann(ax, xy=(0.335, 0.28), xytext=(0.39, -0.13))
    label_lambda(ax)
    label_ubound(ax)
    # red dot at the intersection + u*_Obst,Vel label (textarrow), inside the circle
    ax.plot(q[0], q[1], "o", color="r", markerfacecolor="r", markersize=8, zorder=7)
    txt(ax, -0.26, -0.775, r"$u^*$", fs=FS_BIG, ha="left", va="top")
    ann(ax, xy=(-0.575, -0.675), xytext=(-0.25, -0.82))
    axis_labels(ax)
    legend(ax, "upper left", (0.0252, 0.9684), 1.6, fontsize=18,
           handletextpad=0.2, borderpad=0.2, labelspacing=0.1, borderaxespad=0)
    save(fig, "Hodograph_both_active_control")


if __name__ == "__main__":
    fig_free()
    fig_obst()
    fig_vel()
    fig_both()
    print("OUT =", OUT)
