"""
make_paper_figures.py — regenerate ALL paper figures + tables from the saved data in
results/paper_30hz/, WITHOUT re-running any simulation. Every figure reads only the
per-flight .npz and summary .csv files produced by run_paper.py.

Run:  ./.venv/Scripts/python.exe experiments/sitl/make_paper_figures.py   (Windows venv ok)
Outputs -> results/paper_30hz/figs/  and  results/paper_30hz/tables/
"""
import sys
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "results/paper_30hz"
FIGS = BASE / "figs"; TABS = BASE / "tables"
FIGS.mkdir(parents=True, exist_ok=True); TABS.mkdir(parents=True, exist_ok=True)

BUDGET = 33.33
NS = [12, 16, 20, 24, 28]


def _canon_topt():
    """Canonical global T_opt for gap recomputation; tracks whatever world run_paper.py
    last ran (written to run_config.json). Falls back to the D-world optimum."""
    p = BASE / "run_config.json"
    if p.exists():
        try:
            return float(json.loads(p.read_text())["T_opt_canonical"])
        except Exception:
            pass
    return 7.4004


CANON_TOPT = _canon_topt()   # e.g. 7.4004 (D world) or 6.7046 (scenario 8)


def _scen_topt():
    """Per-world GLOBAL T_opt from scenarios.json (re-solved) for the ensemble error."""
    p = REPO / "results/nstudy/scenarios.json"
    if not p.exists():
        return {}
    return {int(s["id"]): float(s["T_opt"]) for s in json.loads(p.read_text())["scenarios"]}


def _gap(nav, topt):
    return round(100.0 * (nav - topt) / topt, 2)


def _rows(p):
    p = Path(p)
    return list(csv.DictReader(open(p))) if p.exists() else []


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def _world(ax, Obst):
    Obst = np.asarray(Obst)
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(Obst[0, 2] * np.cos(th), Obst[0, 2] * np.sin(th), "--", color="0.6", lw=1)
    for c in Obst[1:]:
        ax.add_patch(plt.Circle((c[0], c[1]), c[2], color="0.8", zorder=1))
    ax.set_aspect("equal"); ax.set_xlim(-6, 6); ax.set_ylim(-6, 6)


# ---------------------------------------------------------------- IEEE paper style (matches Sec. 5)
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6, "lines.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5,
})


def _phi_k(pts, Obst, target, k):
    """Rimon--Koditschek navigation function at pts (...,2):
    gamma/(gamma^k + beta)^(1/k), gamma=|x-target|^2,
    beta = (R^2 - |x-c0|^2) * prod_i(|x-ci|^2 - ri^2)  (positive in free space)."""
    pts = np.asarray(pts, float); tgt = np.asarray(target, float)[:2]
    gamma = np.sum((pts - tgt) ** 2, axis=-1)
    beta = Obst[0, 2] ** 2 - np.sum((pts - Obst[0, :2]) ** 2, axis=-1)
    for i in range(1, len(Obst)):
        beta = beta * (np.sum((pts - Obst[i, :2]) ** 2, axis=-1) - Obst[i, 2] ** 2)
    return gamma / np.maximum(gamma ** k + beta, 1e-12) ** (1.0 / k)


def _a1_trajectory_figure(d, k_nav=4.0):
    """Sec. 7 publication figure: NF-MPC (N=16), A*+MPC, SST*+MPC (best) and the global
    time-optimal route, over the navigation-function contours. Fully reproducible from the
    saved per-flight npz and results/paper_30hz/gt_optima/canonical.npz (the global optimum)."""
    from matplotlib.patches import Circle
    traj = d / "traj"
    nf = np.load(traj / "NFMPC_N16.npz"); ast = np.load(traj / "AstarMPC_N20.npz")
    sst = np.load(traj / "SSTstarMPCbest_N20.npz")
    clf_path = traj / "CLFCBF_N20.npz"                          # CLF-CBF-QP baseline (gen_clfcbf_traj.py)
    clf = np.load(clf_path) if clf_path.exists() else None
    go = np.load(BASE / "gt_optima" / "canonical.npz")          # GLOBAL optimum (T=7.4004)
    Obst = np.asarray(nf["Obst"]); start = np.asarray(nf["start"])[:2]
    target = np.asarray(nf["target"])[:2]; opt = go["P"]; R = Obst[0, 2]
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    xr = np.linspace(-R - 0.5, R + 0.5, 200); X, Y = np.meshgrid(xr, xr)
    Z = _phi_k(np.stack([X, Y], axis=-1), Obst, target, k_nav)
    lv = np.concatenate([np.arange(0, 0.011, 0.001), [0.015], np.arange(0.02, 0.981, 0.01),
                         [0.985], np.arange(0.99, 1.001, 0.001)])
    ax.contour(X, Y, Z, levels=lv, cmap="jet", linewidths=0.35, linestyles=":")
    ax.contour(X, Y, Z, levels=[1 - 1e-4], colors="k", linestyles="--", linewidths=1.2)
    ax.add_patch(Circle(Obst[0, :2], R, color="k", fill=False, lw=1.2))
    for i in range(1, len(Obst)):
        ax.add_patch(Circle(Obst[i, :2], Obst[i, 2], ec="k", fc="#b0b0b0", lw=1.0, zorder=5))
        ax.text(Obst[i, 0], Obst[i, 1], rf"$O_{{{i}}}$", fontsize=7, ha="center", va="center", zorder=6)
    ax.plot(nf["true_pos"][:, 0], nf["true_pos"][:, 1], "-", color="#1f77b4", lw=2.2,
            label=r"NF-MPC ($N{=}16$)", zorder=9, solid_capstyle="round")
    ax.plot(ast["true_pos"][:, 0], ast["true_pos"][:, 1], "-", color="#ff7f0e", lw=1.6, label="A*+MPC", zorder=8)
    ax.plot(sst["true_pos"][:, 0], sst["true_pos"][:, 1], "-", color="#e377c2", lw=1.6, label="SST*+MPC (best)", zorder=8)
    if clf is not None:
        ax.plot(clf["true_pos"][:, 0], clf["true_pos"][:, 1], "-", color="#9467bd", lw=1.6,
                label="CLF-CBF-QP", zorder=8)
    ax.plot(opt[0], opt[1], "--", color="k", lw=1.6, label="time-optimal", zorder=10)
    ax.plot(*start, "k*", ms=11, zorder=11, clip_on=False)
    ax.plot(*target, "*", color="#2ca02c", ms=11, zorder=11, clip_on=False)
    # endpoint labels matching the paper notation (x_S start, x_T target), hugging each marker
    _lb = dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7)
    ax.annotate(r"$\mathbf{x}_S$", start,  textcoords="offset points", xytext=(-6, 0),
                ha="right", va="center", fontsize=8, zorder=12, bbox=_lb)
    ax.annotate(r"$\mathbf{x}_T$", target, textcoords="offset points", xytext=(5, 4),
                ha="left", va="bottom", fontsize=8, zorder=12, bbox=_lb)
    ax.set_xlim(-R - 0.5, R + 0.5); ax.set_ylim(-R - 0.5, R + 0.5); ax.set_aspect("equal")
    ax.set_xlabel("$x$ [m]"); ax.set_ylabel("$y$ [m]")
    ax.legend(loc="lower right", framealpha=0.9, borderpad=0.4)
    fig.tight_layout(pad=0.3)
    stem = "A1_trajectories_clfcbf" if clf is not None else "A1_trajectories"
    fig.savefig(FIGS / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{stem}.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def _a1_control_figure(d):
    """Sec. 7 publication figure (Section 5 format): closed-loop NF-MPC (N=16) control
    components and speed (solid) vs the global time-optimal (dashed), on a shared time axis,
    over the optimal primitive background. Reproducible from NFMPC_N16.npz (u_cmd, true_pos, t)
    and gt_optima/canonical.npz (U, V, T)."""
    nf = np.load(d / "traj" / "NFMPC_N16.npz")
    go = np.load(BASE / "gt_optima" / "canonical.npz")
    t = np.asarray(nf["t"]); u = np.asarray(nf["u_cmd"])          # (n,3): cols 0,1 = u_x,u_y
    pos = np.asarray(nf["true_pos"])[:, :2]
    spd_nf = np.linalg.norm(np.gradient(pos, t, axis=0), axis=1)  # closed-loop speed (FD of position)
    U = np.asarray(go["U"]); Vo = np.asarray(go["V"]); T = float(go["T"])
    to = np.linspace(0.0, T, U.shape[1], endpoint=False)          # step-left grid for the ZOH control
    tv = np.linspace(0.0, T, Vo.shape[1]); spd_opt = np.linalg.norm(Vo, axis=0)
    u_max, v_max = 1.0, 2.0
    BLU, ORA = "#5aa0d6", "#ffab5e"        # NF-MPC: lighter blue / orange
    DBLU, DORA = "#0d3b66", "#b35900"      # optimal: dark navy / burnt orange
    # primitive spans from the OPTIMAL speed: |V|=v_max <=> u*_Vel, else u*_Free
    lab = np.where(spd_opt >= v_max - 1e-2, "Vel", "Free")
    PC = {"Free": "#1f77b4", "Vel": "#2ca02c"}; PL = {"Free": r"$u^*_{Free}$", "Vel": r"$u^*_{Vel}$"}
    spans = []
    j = 0
    while j < lab.size:
        k2 = j
        while k2 + 1 < lab.size and lab[k2 + 1] == lab[j]:
            k2 += 1
        spans.append((tv[j], tv[min(k2 + 1, lab.size - 1)], lab[j])); j = k2 + 1

    def draw_spans(ax, y_text):
        for t0, t1, lb in spans:
            ax.axvspan(t0, t1, color=PC[lb], alpha=0.12, lw=0, zorder=0)
            if y_text is not None:
                ax.text((t0 + t1) / 2, y_text, PL[lb], transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=6, color=PC[lb], zorder=2)

    xmax = max(t[-1], T)
    # ---- control figure (PAPER) ----
    fig, axc = plt.subplots(figsize=(3.5, 2.5))
    draw_spans(axc, 0.03)
    axc.axhline(u_max, color="0.6", ls=":", lw=0.7); axc.axhline(-u_max, color="0.6", ls=":", lw=0.7)
    axc.text(xmax, u_max, r"$\pm u_{\max}$", ha="right", va="bottom", color="0.5", fontsize=6)
    axc.plot(t, u[:, 0], "-", color=BLU, lw=1.3, label=r"$u_x$ NF-MPC", zorder=5)
    axc.plot(t, u[:, 1], "-", color=ORA, lw=1.3, label=r"$u_y$ NF-MPC", zorder=5)
    axc.plot(t, np.linalg.norm(u[:, :2], axis=1), "k-", lw=1.0, label=r"$\|u\|$ NF-MPC", zorder=7)
    axc.plot(to, U[0], "--", color=DBLU, lw=1.3, drawstyle="steps-post", label=r"$u_x$ optimal", zorder=6)
    axc.plot(to, U[1], "--", color=DORA, lw=1.3, drawstyle="steps-post", label=r"$u_y$ optimal", zorder=6)
    axc.set_xlabel("$t$ [s]"); axc.set_ylabel(r"control [m/s$^2$]")
    axc.set_xlim(0, xmax); axc.set_ylim(-1.2, 2.05)
    axc.legend(loc="upper center", ncol=3, framealpha=0.9, borderpad=0.3, columnspacing=1.1, handlelength=1.7)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGS / "A1_controls.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "A1_controls.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # ---- speed figure (diagnostic, NOT in the paper) ----
    fig, axv = plt.subplots(figsize=(3.5, 2.0))
    draw_spans(axv, 0.04)
    axv.axhline(v_max, color="0.6", ls=":", lw=0.7)
    axv.text(xmax, v_max, r"$\nu_{\max}$", ha="right", va="bottom", color="0.5", fontsize=6)
    axv.plot(t, spd_nf, "-", color=BLU, lw=1.3, label=r"$\|\nu\|$ NF-MPC", zorder=5)
    axv.plot(tv, spd_opt, "--", color=DBLU, lw=1.3, label=r"$\|\nu\|$ optimal", zorder=6)
    axv.set_xlabel("$t$ [s]"); axv.set_ylabel("speed [m/s]")
    axv.set_xlim(0, xmax); axv.set_ylim(0, 2.35)
    axv.legend(loc="lower center", ncol=2, framealpha=0.9, borderpad=0.3, handlelength=1.7)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGS / "A1_speed.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "A1_speed.png", dpi=200, bbox_inches="tight"); plt.close(fig)


# --------------------------------------------------------------- A1 (point-mass matrix)
def A1():
    d = BASE / "A1_matrix"
    rows = _rows(d / "A1_matrix.csv")
    if not rows:
        return "A1: no data"
    for r in rows:                       # recompute gap vs the CORRECTED canonical optimum
        r["gap_pct"] = _gap(_f(r["nav_time"]), CANON_TOPT) if r["nav_time"] not in ("", None) else ""
    _a1_trajectory_figure(d)   # Sec. 7 publication figure (NF-MPC N16, A*, SST*, global optimum, phi_k contours)
    _a1_control_figure(d)      # Sec. 7 publication figure (NF-MPC N16 vs optimal control, Section 5 format)

    # gap bar (NF at rep N=16 + baselines)
    lbls, gaps = [], []
    for r in rows:
        if "Bounded" in r["method"]:          # Bounded-NF floor dropped from Sec. 7
            continue
        if r["method"] == "NF-MPC" and int(r["N"]) != 16:
            continue
        lbls.append(r["method"] + (f" N{r['N']}" if r["method"] == "NF-MPC" else ""))
        gaps.append(_f(r["gap_pct"]))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(range(len(lbls)), gaps, color="C0")
    ax.set_xticks(range(len(lbls))); ax.set_xticklabels(lbls, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("gap vs $T_{opt}$ [%]"); ax.axhline(0, color="k", lw=0.5)
    ax.set_title("A1 point-mass: nav-time gap by method (canonical)")
    fig.tight_layout(); fig.savefig(FIGS / "A1_gaps.png", dpi=140); plt.close(fig)
    _md_table(TABS / "A1_matrix.md", rows, ["method", "N", "nav_time", "gap_pct", "success",
              "collision", "max_phi", "t_solve_median_ms", "t_solve_p99_ms", "pct_over_budget"])
    return f"A1: {len(rows)} methods"


# --------------------------------------------------------------- A2 (ensemble N-study)
def A2():
    d = BASE / "A2_nstudy"
    rows = _rows(d / "A2_nstudy_raw.csv")
    if not rows:
        return "A2: no data"
    topt = _scen_topt()                  # re-solved global per-world T_opt
    err = defaultdict(list); reach = defaultdict(int); coll = defaultdict(int); tot = defaultdict(int)
    for r in rows:
        N = int(r["N"]); tot[N] += 1
        clean = r["success"] == "1" and r["collision"] == "0" and _f(r["max_phi"]) <= 1.001 and r["nav_time"]
        if r["success"] == "1":
            reach[N] += 1
        if r["collision"] == "1" or _f(r["max_phi"]) > 1.001:
            coll[N] += 1
        if clean:
            T = topt.get(int(r["scenario"]), _f(r["T_opt"]))
            err[N].append(abs(_f(r["nav_time"]) - T) / T * 100)
    summ = []
    for N in NS:
        v = err.get(N, [])
        summ.append(dict(N=N, n_clean=len(v), reach=reach[N], coll=coll[N], total=tot[N],
                         median=round(st.median(v), 2) if v else np.nan,
                         mean=round(st.mean(v), 2) if v else np.nan,
                         std=round(st.pstdev(v), 2) if len(v) > 1 else 0.0,
                         max=round(max(v), 2) if v else np.nan))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    meds = [s["median"] for s in summ]; means = [s["mean"] for s in summ]; stds = [s["std"] for s in summ]
    ax.errorbar(NS, means, yerr=stds, marker="o", lw=2, capsize=4, label="mean $\\pm$ std")
    ax.plot(NS, meds, "s-", color="C3", lw=2, label="median")
    ax.set_xlabel("Prediction horizon $N$"); ax.set_ylabel(r"$|T-T_{opt}|/T_{opt}$ [%]")
    ax.set_title("A2 point-mass ensemble: nav-time error vs N (16 worlds)")
    ax.set_xticks(NS); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(FIGS / "A2_error_vs_N.png", dpi=140); plt.close(fig)
    _md_table(TABS / "A2_summary.md",
              [{k: s[k] for k in s} for s in summ],
              ["N", "n_clean", "reach", "coll", "total", "median", "mean", "std", "max"])
    return f"A2: {len(rows)} runs, {tot} per N"


# --------------------------------------------------------------- B1 (SITL sweep)
def B1():
    d = BASE / "B1_sitl"
    rows = _rows(d / "B1_sitl_sweep.csv")
    if not rows:
        return "B1: no data"
    noisy = [r for r in rows if r["seed"] != "ideal"]
    # nav + solve tables per N (over the 10 noisy seeds)
    nav = defaultdict(list); solve = defaultdict(list); p99 = defaultdict(list); over = defaultdict(list)
    maxphi = []
    for r in noisy:
        N = int(r["N"])
        if r["success"] == "1":
            nav[N].append(_f(r["nav_time"]))
        solve[N].append(_f(r["t_solve_median_ms"])); p99[N].append(_f(r["t_solve_p99_ms"]))
        over[N].append(_f(r["pct_over_budget"])); maxphi.append(_f(r["max_phi"]))
    nav_tab = [dict(N=N, n_success=len(nav[N]),
                    nav_mean=round(st.mean(nav[N]), 2) if nav[N] else np.nan,
                    nav_std=round(st.pstdev(nav[N]), 2) if len(nav[N]) > 1 else 0.0,
                    gap_pct=_gap(st.mean(nav[N]), CANON_TOPT) if nav[N] else np.nan) for N in NS]
    solve_tab = [dict(N=N, solve_med=round(st.median(solve[N]), 1), solve_p99=round(max(p99[N]), 1),
                      pct_over_33ms=round(st.mean(over[N]), 1),
                      feasible=("yes" if st.median(solve[N]) <= BUDGET else "no")) for N in NS]
    _md_table(TABS / "B1_sitl_nav.md", nav_tab, ["N", "n_success", "nav_mean", "nav_std", "gap_pct"])
    _md_table(TABS / "B1_sitl_solve.md", solve_tab, ["N", "solve_med", "solve_p99", "pct_over_33ms", "feasible"])
    # solve-time feasibility figure
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(NS, [s["solve_med"] for s in solve_tab], "o-", label="median solve")
    ax.plot(NS, [s["solve_p99"] for s in solve_tab], "s--", label="p99 solve")
    ax.axhline(BUDGET, color="r", ls=":", label="30 Hz budget (33.3 ms)")
    ax.set_xlabel("N"); ax.set_ylabel("solve time [ms]"); ax.set_xticks(NS); ax.grid(alpha=0.3); ax.legend()
    ax.set_title("B1 SITL real-time feasibility (30 Hz)")
    fig.tight_layout(); fig.savefig(FIGS / "B1_solve_feasibility.png", dpi=140); plt.close(fig)
    # N=28 representative flight (first noisy seed) -> trajectory, control, phi
    reps = sorted((d / "traj").glob("NFMPC_N28_seed0.npz"))
    if reps:
        z = np.load(reps[0]); P = z["true_pos"]; U = z["u_cmd"]; phi = z["phi"]; t = z["t"]
        fig, ax = plt.subplots(figsize=(6, 6)); _world(ax, z["Obst"])
        ax.plot(P[:, 0], P[:, 1], "C0", lw=1.6); ax.plot(*z["start"][:2], "ko", ms=7); ax.plot(*z["target"][:2], "r*", ms=13)
        ax.set_title("B1 SITL N=28 representative trajectory"); fig.tight_layout()
        fig.savefig(FIGS / "B1_rep_N28_trajectory.png", dpi=140); plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(t, np.linalg.norm(U[:, :2], axis=1), "k", lw=1, label="|u_xy|")
        ax.plot(t, U[:, 0], "C0", lw=0.7, alpha=0.7, label="u_x"); ax.plot(t, U[:, 1], "C1", lw=0.7, alpha=0.7, label="u_y")
        ax.axhline(1.0, color="0.5", ls="--", lw=0.7); ax.set_xlabel("t [s]"); ax.set_ylabel("accel"); ax.legend(fontsize=8)
        ax.set_title("B1 SITL N=28 control primitives"); fig.tight_layout()
        fig.savefig(FIGS / "B1_rep_N28_control.png", dpi=140); plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.plot(t, phi, "C0", lw=1); ax.axhline(1.0, color="r", ls="--", label="$\\varphi_k=1$")
        ax.set_xlabel("t [s]"); ax.set_ylabel("$\\varphi_k$"); ax.legend(); ax.set_ylim(0, 1.05)
        ax.set_title("B1 SITL N=28 safety ($\\varphi_k<1$)"); fig.tight_layout()
        fig.savefig(FIGS / "B1_rep_N28_phi.png", dpi=140); plt.close(fig)
    return f"B1: {len(rows)} runs, sweep-wide max phi_k={max(maxphi):.4f}"


# --------------------------------------------------------------- B2 (SITL baselines)
def B2():
    d = BASE / "B2_baselines"
    rows = _rows(d / "B2_baselines.csv")
    if not rows:
        return "B2: no data"
    for r in rows:                       # recompute gap vs corrected canonical optimum
        r["gap_pct"] = _gap(_f(r["nav_time"]), CANON_TOPT) if r["nav_time"] not in ("", None) else ""
    _md_table(TABS / "B2_baselines.md", rows, ["method", "N", "seed", "nav_time", "gap_pct",
              "success", "collision", "max_phi"])
    return f"B2: {len(rows)} baseline runs"


def _md_table(path, rows, cols):
    if not rows:
        return
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    Path(path).write_text("\n".join(lines))


def main():
    for name, fn in [("A1", A1), ("A2", A2), ("B1", B1), ("B2", B2)]:
        try:
            print(fn())
        except Exception as e:
            print(f"{name}: ERROR {e}")
    print(f"figures -> {FIGS}, tables -> {TABS}")


if __name__ == "__main__":
    main()
