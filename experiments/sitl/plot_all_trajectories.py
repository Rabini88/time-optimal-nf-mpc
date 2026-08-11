import numpy as np
import scipy.io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from pathlib import Path

def draw_obstacles(ax, Obst, drone_radius=0.1):
    ax.add_patch(Circle((Obst[0, 0], Obst[0, 1]), Obst[0, 2], color="k", fill=False, lw=1.4))
    for i in range(1, Obst.shape[0]):
        ax.add_patch(Circle((Obst[i, 0], Obst[i, 1]), Obst[i, 2], edgecolor="k",
                            facecolor=(0.55, 0.55, 0.55), lw=1.2, zorder=3))

def main():
    data_dir = Path("results/experiment_data_mocap")
    out_dir = Path("user requested plots")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Load optimal trajectory
    opt = scipy.io.loadmat("data/optimal_trajectory_7obst.mat")
    pos_opt = opt["pos_opt"]
    T_opt = float(np.ravel(opt["T_opt"])[0])
    
    Ns = [12, 16, 20, 24, 28]
    seeds = range(10)
    
    for N in Ns:
        fig, ax = plt.subplots(figsize=(7, 7))
        Obst_drawn = False
        target = None
        
        # Plot optimal trajectory first
        ax.plot(pos_opt[:, 0], pos_opt[:, 1], "-", c="#7f3fbf", lw=2.4, label=f"Time-optimal ground truth")
        
        for seed in seeds:
            file_path = data_dir / f"flight_log_N{N}_seed{seed}.npz"
            if not file_path.exists():
                print(f"Skipping {file_path}")
                continue
            
            D = np.load(file_path, allow_pickle=True)
            if not D['success']:
                continue
                
            true_pos = D["true_pos"]
            
            if not Obst_drawn:
                Obst = D["Obst"]
                target = D["target"]
                draw_obstacles(ax, Obst)
                ax.scatter(*true_pos[0, :2], c="lime", marker="^", s=130, edgecolor="k", zorder=7, label="Start")
                ax.scatter(target[0], target[1], c="magenta", marker="X", s=130, edgecolor="k", zorder=7, label="Goal")
                Obst_drawn = True
                
            # Plot individual true trajectory
            ax.plot(true_pos[:, 0], true_pos[:, 1], "-", alpha=0.5, lw=1.5, label=f"Seed {seed}" if seed == 0 else "")

        ax.set_aspect("equal")
        ax.set_xlim(-5.8, 5.8)
        ax.set_ylim(-5.8, 5.8)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(f"All Realistic SITL Trajectories for N={N} (Overlay)")
        
        # Avoid huge legends
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        # Keep only the unique ones we care about
        keys = ["Time-optimal ground truth", "Start", "Goal", "Seed 0"]
        filtered_handles = [by_label[k] for k in keys if k in by_label]
        ax.legend(filtered_handles, ["Optimal", "Start", "Goal", "Realistic Flights"], loc="upper right", fontsize=9)
        
        out_path = out_dir / f"trajectories_N{N}.png"
        fig.savefig(out_path, bbox_inches="tight", dpi=300)
        plt.close(fig)
        print(f"Saved {out_path}")

if __name__ == "__main__":
    main()
