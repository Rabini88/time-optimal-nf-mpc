"""
make_arch_diagram.py -- Section 8 hierarchical control-architecture block diagram
(sitl_arch.pdf). Matches the paper's serif/cm figure style. Reproducible, no data.

Block FILL colour encodes the SAMPLE RATE (legend, top-left):
  30 Hz  -- NF-MPC outer loop
  120 Hz -- motion capture
  240 Hz -- inner loop (firmware, plant, KF)

Forward path (top): x_T -> NF-MPC(predictor+executor) -> u*_i -> flight firmware
-> RPM -> CF2X plant (aero drag + motor noise disturbances). Inner loop: plant ->
IMU (attitude, rates) -> firmware. Outer loop: plant -> motion capture -> KF -> MPC.
Numeric noise values live in the figure caption, not on the diagram.

Run:  .venv/Scripts/python.exe experiments/sitl/make_arch_diagram.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO = Path(__file__).resolve().parents[2]
FIGS = REPO / "docs/MPC_Paper_IEEE_Trans_Format/Figures/Sec8_SITL"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 8,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

# fill colour encodes the sample rate
R30, R30S = "#cfe0f2", "#eef5fc"    # 30 Hz  -- outer MPC loop
R120      = "#fbe3cf"               # 120 Hz -- motion capture
R240      = "#d8ead0"               # 240 Hz -- inner loop (firmware, plant, KF)
EDGE = "#333333"
FWD, FB = 4.4, 1.1


def box(ax, x, y, w, h, text, fc, fs=8, lw=1.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
                                fc=fc, ec=EDGE, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=3)
    return dict(cx=x + w / 2, cy=y + h / 2, x=x, y=y, w=w, h=h,
                l=(x, y + h / 2), r=(x + w, y + h / 2), t=(x + w / 2, y + h), b=(x + w / 2, y))


def arrow(ax, p0, p1, label=None, loff=(0, 0.24), fs=7, lw=1.1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11,
                                 lw=lw, color=EDGE, zorder=1))
    if label:
        ax.text((p0[0] + p1[0]) / 2 + loff[0], (p0[1] + p1[1]) / 2 + loff[1],
                label, ha="center", va="center", fontsize=fs, color="#222", zorder=3)


fig, ax = plt.subplots(figsize=(7.16, 3.3))
ax.set_xlim(0, 14.4)
ax.set_ylim(0, 6.8)
ax.axis("off")

# --- sample-rate legend (top-left) ---
ax.text(0.35, 6.42, "Sample rate:", ha="left", va="center", fontsize=7, weight="bold", zorder=3)
lx = 2.25
for c, lab in [(R30, "30 Hz"), (R120, "120 Hz"), (R240, "240 Hz")]:
    ax.add_patch(FancyBboxPatch((lx, 6.29), 0.30, 0.26, boxstyle="round,pad=0.01,rounding_size=0.05",
                                fc=c, ec=EDGE, lw=0.8, zorder=3))
    ax.text(lx + 0.42, 6.42, lab, ha="left", va="center", fontsize=7, zorder=3)
    lx += 1.55

# --- forward path ---
xt = box(ax, 0.15, FWD - 0.5, 1.0, 1.0, r"$\mathbf{x}_T$", "#ffffff", fs=10)

mpc_x, mpc_w, mpc_y, mpc_h = 1.75, 4.7, 3.1, 2.6
ax.add_patch(FancyBboxPatch((mpc_x, mpc_y), mpc_w, mpc_h,
             boxstyle="round,pad=0.02,rounding_size=0.10", fc=R30, ec=EDGE, lw=1.3, zorder=2))
ax.text(mpc_x + mpc_w / 2, mpc_y + mpc_h - 0.32, "Navigation-function MPC  (30 Hz)",
        ha="center", va="center", fontsize=8, weight="bold", zorder=3)
pred = box(ax, mpc_x + 0.35, mpc_y + 0.4, 1.5, 1.35, "Predictor\nintermediate\ntarget", R30S, fs=7)
exe  = box(ax, mpc_x + 2.85, mpc_y + 0.4, 1.5, 1.35, "Time-optimal\nexecutor", R30S, fs=7)
ax.add_patch(FancyArrowPatch(pred["r"], exe["l"], arrowstyle="-|>", mutation_scale=11,
             lw=1.1, color=EDGE, zorder=3))
ax.text((pred["r"][0] + exe["l"][0]) / 2, pred["cy"] + 0.30, r"$\mathbf{x}_{T,i}$",
        ha="center", va="center", fontsize=7, zorder=3)

fw    = box(ax, 7.5, 3.5, 2.5, 1.8, "Flight firmware\n(240 Hz)\nMellinger + mixer", R240, fs=7.5)
plant = box(ax, 10.8, 3.5, 3.3, 1.8, "CF2X quadrotor\nplant\n(PyBullet, 6-DOF)", R240, fs=7.5)

kf    = box(ax, 6.4, 0.45, 2.5, 1.3, "Constant-accel.\nKalman filter", R240, fs=7.5)
mocap = box(ax, 10.8, 0.45, 3.3, 1.3, "Motion capture\n(noise, latency, dropouts)", R120, fs=7.5)

# --- forward arrows ---
arrow(ax, xt["r"], (mpc_x, FWD))
arrow(ax, (mpc_x + mpc_w, FWD), fw["l"], r"$u^*_i$", loff=(0, 0.30), fs=9)
arrow(ax, fw["r"], plant["l"], "RPM", loff=(0, 0.24), fs=7)

# --- plant disturbances (into the plant from above) ---
arrow(ax, (plant["cx"], 6.15), (plant["cx"], plant["y"] + plant["h"]))
ax.text(plant["cx"], 6.45, "aerodynamic drag,\nmotor noise", ha="center", va="center",
        fontsize=7, color="#222", zorder=3)

# --- inner IMU loop: plant -> firmware (rounded connector, matching the outer loop) ---
ax.add_patch(FancyArrowPatch((plant["x"] + 0.5, plant["y"]), (fw["x"] + 0.9, fw["y"]),
             arrowstyle="-|>", mutation_scale=11, lw=1.1, color=EDGE, zorder=1,
             connectionstyle="arc,angleA=-90,angleB=-90,armA=26,armB=26,rad=7"))
ax.text((plant["x"] + 0.5 + fw["x"] + 0.9) / 2, 2.88, "IMU (attitude, rates)",
        ha="center", va="center", fontsize=7, color="#222", zorder=3)

# --- outer feedback loop ---
arrow(ax, (plant["cx"] + 0.9, plant["y"]), (plant["cx"] + 0.9, mocap["t"][1]), "true state", loff=(0.95, 0), fs=7)
arrow(ax, mocap["l"], kf["r"], "measurements", loff=(0, 0.24), fs=7)
ax.add_patch(FancyArrowPatch(kf["l"], (mpc_x + mpc_w / 2, mpc_y), arrowstyle="-|>",
             mutation_scale=11, lw=1.1, color=EDGE, zorder=1,
             connectionstyle="angle,angleA=180,angleB=90,rad=6"))
ax.text(3.95, 2.0, r"estimate $\hat{\mathbf{x}},\,\hat{\boldsymbol{\nu}}$",
        ha="right", va="center", fontsize=7, color="#222", zorder=3)

fig.tight_layout(pad=0.2)
for ext in ("pdf", "png"):
    fig.savefig(FIGS / f"sitl_arch.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)
print("wrote", FIGS / "sitl_arch.pdf")
