# S1 (M5.6) — Canonical world T_opt: re-solve, lock, reconciliation + provenance

**Gate:** G3 · **Owner:** Controls · **Status:** ⏸ presented for user sign-off (lock)
**Date:** 2026-06-30 · run on i9-13900HX / WSL2 (Ubuntu, `/home/leeorr/venv_linux`)

## Locked value

**`T_opt = 7.70 s`** (exact re-solve `7.7012 s` at the locked `N = 200`).

This **AGREES with §5's reported 7.70 s** → no `[CLAIM]` against the locked §5
number. The lock is presented for G3 sign-off only.

- max `φ_k` along path = **0.9875 < 1** (safety / boundary-hug satisfied)
- at-rest endpoints: `‖ν(x_S)‖ ≈ 2e-30`, `‖ν(x_T)‖ ≈ 7e-29` ≈ 0 (hard constraints)
- primitive counts @N=200: Free 126 / Vel 59 / Obst 16 / ObstVel 0
  (matches spec 04c §2's "Free126 / Vel59 / Obst16 / Both0")

## World solved (canonical = `CONFIGS["D"]` == spec 04c §2)

Outer disc `r0 = 5.5` @ origin; 7 internal discs (center, radius):
O1 (-2.5, 2.5) 0.84 · **O2 (2.0, 2.0) 1.40** · O3 (-1.0, 1.0) 0.70 ·
O4 (-1.0,-3.0) 0.70 · O5 (1.0,-2.0) 0.70 · O6 (-1.0,-1.0) 0.70 · O7 (1.0, 0.0) 0.70.
Start `x_S = (-4.0,-3.0)`, target `x_T = (3.5,3.5)`, `u_max = 1`, `ν_max = 2`, `k = 4`.

## Reconciliation: §5's 7.70 vs code's 7.95 vs re-solved

| Source | Value | What it is |
|---|---|---|
| §5 (locked/black) | **7.70 s** | reported number; from the §5 figure re-solve (log 2026-06-30 row, `7.7012 s`) |
| code `T_expected` annotation | 7.95 s | **stale hand-entered guess** in `CONFIGS["D"]`, never a solver output |
| fresh re-solve (this run, N=200) | **7.7012 s** | multi-start CasADi/IPOPT, factored β≥0 NF form, margin 0.05 |

**N-refinement (discretization is NOT the source of any gap):**

| N | T_opt (s) | max φ_k | wall |
|---|---|---|---|
| 100 | 7.7028 | 0.9875 | 27 s |
| 200 (locked) | 7.7012 | 0.9875 | 56 s |
| 400 | 7.7022 | 0.9878 | 115 s |

Spread across N = 100→400 is **< 0.002 s (< 0.03 %)** → fully converged; the
choice of `N` does not move T_opt. **Conclusion:** the `7.95` annotation is a
stale placeholder, not a competing solution. There is no real 7.70-vs-7.95
discrepancy to resolve — the solved time has always been ~7.70 s. The `7.95`
hint in `generate_section5_figures.py::CONFIGS["D"]["T_expected"]` should be
corrected to `7.70` (a non-reported code comment; flagged, **not edited**, since
the run was Controls/Gemini's leg).

Multi-start mattered: the `nf_flow` warm start lands in a slower homotopy class
(T = 8.74 s); the `straight` warm start threads the centre corridor (T = 7.70 s)
and is taken as the min. This is exactly the suboptimal-homotopy risk the spec
flags — the GT solver's multi-start handles it.

## Provenance (for the locked `.mat`)

- **Artifact:** `data/optimal_trajectory_7obst_canonical.mat` (keys: `pos_opt`,
  `vel_opt`, `acc_opt`, `t`, `T_opt`, `Obst`, `k_nav`, `u_max`, `v_max`, `N`,
  `margin`, `start`, `target`, `phi_max`, `phi`). NOTE: `data/` is gitignored by
  design (project convention: GT is regenerated from the script, not committed).
- **Regenerate:** `python experiments/ground_truth/resolve_canonical_topt.py`
  (machine summary written to `experiments/ground_truth/canonical_topt_summary.json`).
- **Solver:** CasADi 3.7.2 / IPOPT, limited-memory BFGS Hessian, `mu_strategy=adaptive`,
  `tol=1e-6`, `acceptable_tol=1e-4`, `max_iter=3000`; two-phase homotopy
  (fixed-T min-effort → free-T min-time); factored per-obstacle β≥0 NF constraint;
  margin = 0.05; N = 200.
- **Multi-start:** straight-line + NF-gradient warm starts, min over feasible. Deterministic (no RNG seed).
- **Env:** numpy 2.3.5, Linux-5.15 WSL2, CPU 13th Gen Intel i9-13900HX. Timestamp 2026-06-30 17:41.

## G3 decision requested

Lock `T_opt = 7.70 s` (7.7012 s @ N=200) for the canonical world. No change to
§5 (the value agrees). On sign-off, S2 is released.
