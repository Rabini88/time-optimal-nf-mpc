import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import scipy.io

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJECT_ROOT))

from src.navigation.navigations_functions_utils import construct_obst_from_xml, phi_k, plot_obstacles

def generate_m4_figures():
    out_dir = _PROJECT_ROOT / "docs" / "MPC_Paper_IEEE_Trans_Format" / "Figures" / "SITL_Results"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Load Summary Data
    summary_csv = _PROJECT_ROOT / "results" / "experiment_data" / "experiment_summary.csv"
    df_summary = pd.read_csv(summary_csv)
    
    # Load Optimal Trajectory
    opt_mat = _PROJECT_ROOT / "data" / "optimal_trajectory_7obst.mat"
    mat_data = scipy.io.loadmat(opt_mat)
    t_opt = mat_data['t'].flatten()
    pos_opt = mat_data['pos_opt']
    opt_time = t_opt[-1]
    opt_start = pos_opt[0]
    opt_target = pos_opt[-1]
    
    # 7-obstacle configuration from the MPC paper
    Obst_n = np.array([
        [0.0, 0.0, 5.5],
        [-2.5, 2.5, 0.84],
        [2.5, 2.5, 0.98],
        [-1.0, 1.0, 0.7],
        [-1.0, -3.0, 0.7],
        [1.0, -2.0, 0.7],
        [-1.0, -1.0, 0.7],
        [1.0, 0.0, 0.7]
    ])
    
    k_nav = 6.0
    
    # We will use N=24, seed=0 as the representative trajectory
    rep_csv = _PROJECT_ROOT / "results" / "experiment_data" / "traj_N24_seed0.csv"
    df_rep = pd.read_csv(rep_csv)
    
    t_sim = df_rep['time'].values
    pos_sim = df_rep[['px', 'py']].values
    ref_sim = df_rep[['ref_x', 'ref_y']].values
    u_sim = df_rep[['ux', 'uy']].values
    
    # 1. phi_k vs time
    phi_vals = np.zeros(len(pos_sim))
    for i in range(len(pos_sim)):
        phi_vals[i] = phi_k(pos_sim[i], opt_target[:2], Obst_n, k_nav)
        
    plt.figure(figsize=(7.16, 3.5)) # IEEE double column width
    plt.plot(t_sim, phi_vals, 'b-', linewidth=2, label=r'SITL Trajectory $\Phi_k$')
    plt.axhline(1.0, color='r', linestyle='--', linewidth=2, label=r'Boundary $\Phi_k = 1$')
    plt.xlabel('Time [s]', fontsize=12)
    plt.ylabel(r'Navigation Function $\Phi_k$', fontsize=12)
    plt.title(r'Safety Validation: $\Phi_k < 1$ Over Time', fontsize=14)
    plt.grid(True)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(out_dir / "phi_k_safety.pdf")
    plt.savefig(out_dir / "phi_k_safety.eps")
    plt.close()
    
    phi_max = np.max(phi_vals)
    print(f"Phi_k Max: {phi_max:.4f}")
    
    # Save phi_k data
    df_phi = pd.DataFrame({'time': t_sim, 'phi_k': phi_vals})
    df_phi.to_csv(out_dir / "phi_k_safety_data.csv", index=False)
    
    # 2. Disc world trajectory overlay
    plt.figure(figsize=(7, 7))
    plot_obstacles(Obst_n)
    plt.plot(pos_opt[:, 0], pos_opt[:, 1], 'g--', linewidth=2.5, label='Optimal (Open-Loop)')
    plt.plot(pos_sim[:, 0], pos_sim[:, 1], 'b-', linewidth=2.5, label='SITL MPC (Closed-Loop)')
    plt.plot(opt_start[0], opt_start[1], 'ro', markersize=8, label='Start')
    plt.plot(opt_target[0], opt_target[1], 'r*', markersize=12, label='Target')
    
    # Mark the terminal controller takeover boundary
    circle = plt.Circle(opt_target[:2], 2.5, color='orange', fill=False, linestyle=':', linewidth=2, label='Terminal Controller Zone (2.5m)')
    plt.gca().add_patch(circle)
    
    plt.xlabel('X [m]', fontsize=14)
    plt.ylabel('Y [m]', fontsize=14)
    plt.axis('equal')
    plt.grid(True)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(out_dir / "trajectory_overlay.pdf")
    plt.savefig(out_dir / "trajectory_overlay.eps")
    plt.close()
    
    # Save trajectory overlay data
    df_traj_sim = pd.DataFrame({'time': t_sim, 'px': pos_sim[:, 0], 'py': pos_sim[:, 1]})
    df_traj_sim.to_csv(out_dir / "trajectory_overlay_sim_data.csv", index=False)
    df_traj_opt = pd.DataFrame({'time': t_opt, 'px': pos_opt[:, 0], 'py': pos_opt[:, 1]})
    df_traj_opt.to_csv(out_dir / "trajectory_overlay_opt_data.csv", index=False)
    
    # 3. Control inputs vs time
    dist_to_target = np.linalg.norm(pos_sim - opt_target[:2], axis=1)
    terminal_idx = np.where(dist_to_target < 2.5)[0][0] if np.any(dist_to_target < 2.5) else len(t_sim)
    
    u_norm = np.linalg.norm(u_sim, axis=1)
    plt.figure(figsize=(7.16, 3.5))
    plt.plot(t_sim, u_sim[:, 0], 'r-', label=r'$u_x$')
    plt.plot(t_sim, u_sim[:, 1], 'b-', label=r'$u_y$')
    plt.plot(t_sim, u_norm, 'k--', label=r'$|u_{xy}|$')
    
    if terminal_idx < len(t_sim):
        plt.axvline(t_sim[terminal_idx], color='orange', linestyle=':', linewidth=2, label='Terminal Controller Takeover')
    
    # Annotate primitives
    plt.text(1.0, 1.2, r'Approx. $\mathcal{B}^{\pm\pm}$ / $\mathcal{O}$', fontsize=12, ha='center')
    if terminal_idx < len(t_sim):
        plt.text((t_sim[terminal_idx]+t_sim[-1])/2, 1.2, 'Goal-Stop', fontsize=12, ha='center')
    
    plt.xlabel('Time [s]', fontsize=12)
    plt.ylabel(r'Commanded Acceleration [m/s$^2$]', fontsize=12)
    plt.grid(True)
    plt.legend(loc='lower right', fontsize=10)
    plt.tight_layout()
    plt.savefig(out_dir / "control_inputs.pdf")
    plt.savefig(out_dir / "control_inputs.eps")
    plt.close()
    
    # Save control inputs data
    df_ctrl = pd.DataFrame({'time': t_sim, 'ux': u_sim[:, 0], 'uy': u_sim[:, 1], 'u_norm': u_norm})
    df_ctrl.to_csv(out_dir / "control_inputs_data.csv", index=False)
    

    # 4. Table: Navigation times
    df_nav = df_summary.groupby('N').agg({'nav_time': 'mean'}).reset_index()
    print("===== TABLE: Navigation Times =====")
    print(df_nav.to_string(index=False))
    print(f"Optimal Time: {opt_time:.2f} s")
    
    # 5. Table: Solver computation times
    df_solve = df_summary.groupby('N').agg({'avg_t_solve': 'mean', 'max_t_solve': 'max'}).reset_index()
    # Convert to ms
    df_solve['avg_t_solve_ms'] = df_solve['avg_t_solve'] * 1000
    df_solve['max_t_solve_ms'] = df_solve['max_t_solve'] * 1000
    print("\n===== TABLE: Solver Computation Times =====")
    print(df_solve[['N', 'avg_t_solve_ms', 'max_t_solve_ms']].to_string(index=False))
    print("Control period dt = 20.8 ms")
    
    # Write Tables to LaTeX fragments
    with open(out_dir / "table_nav_times.tex", "w") as f:
        f.write(r"\begin{table}[h]" + "\n")
        f.write(r"\centering" + "\n")
        f.write(r"\caption{Navigation Times vs Prediction Horizon}" + "\n")
        f.write(r"\label{tab:nav_times}" + "\n")
        f.write(r"\begin{tabular}{cc}" + "\n")
        f.write(r"\toprule" + "\n")
        f.write(r"Horizon $N$ & Navigation Time [s] \\" + "\n")
        f.write(r"\midrule" + "\n")
        for _, row in df_nav.iterrows():
            f.write(f"{int(row['N'])} & {row['nav_time']:.2f} \\\\\n")
        f.write(r"\midrule" + "\n")
        f.write(f"GT Optimal & {opt_time:.2f} \\\\\n")
        f.write(r"\bottomrule" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"\end{table}" + "\n")
        
    with open(out_dir / "table_solve_times.tex", "w") as f:
        f.write(r"\begin{table}[h]" + "\n")
        f.write(r"\centering" + "\n")
        f.write(r"\caption{Solver Computation Times vs Prediction Horizon}" + "\n")
        f.write(r"\label{tab:solve_times}" + "\n")
        f.write(r"\begin{tabular}{ccc}" + "\n")
        f.write(r"\toprule" + "\n")
        f.write(r"Horizon $N$ & Mean $t_{solve}$ [ms] & Max $t_{solve}$ [ms] \\" + "\n")
        f.write(r"\midrule" + "\n")
        for _, row in df_solve.iterrows():
            f.write(f"{int(row['N'])} & {row['avg_t_solve_ms']:.2f} & {row['max_t_solve_ms']:.2f} \\\\\n")
        f.write(r"\bottomrule" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"\end{table}" + "\n")
        
    print(f"\nAll outputs saved to: {out_dir}")

if __name__ == "__main__":
    generate_m4_figures()
