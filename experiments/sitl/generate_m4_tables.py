import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path

def main():
    if len(sys.argv) > 1:
        data_dir = Path(sys.argv[1]).parent
    else:
        data_dir = Path("results/experiment_data")
    out_dir = Path("docs/MPC_Paper_IEEE_Trans_Format/Figures/SITL_Results")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Summary CSV for Nav Times and Success Rates
    summary_path = data_dir / "experiment_summary.csv"
    if not summary_path.exists():
        print(f"Error: {summary_path} not found.")
        return
        
    summary_df = pd.read_csv(summary_path)

    # Exclude the noise-free 'ideal' baseline from the reported numbers: at exactly
    # zero process/measurement noise the firmware EKF hits a singular covariance
    # update and aborts, which is a degenerate estimator artifact, not a controller
    # failure. The paper reports the realistic stochastic sweep (numeric seeds).
    summary_df = summary_df[summary_df['seed'].astype(str).str.lower() != 'ideal']

    # Analyze Nav Times
    nav_stats = []
    T_opt = 5.89 # approximate ground truth T_opt
    
    solve_stats = []
    
    for N in sorted(summary_df['N'].unique()):
        # Filter summary for N
        df_N = summary_df[summary_df['N'] == N]
        success_mask = df_N['success'].astype(str).str.lower() == 'true'
        success_rate = success_mask.mean() * 100.0
        nav_times = df_N[success_mask]['nav_time']
        
        mean_nav = nav_times.mean()
        std_nav = nav_times.std()
        
        nav_stats.append({
            'N': N,
            'Success (%)': f"{success_rate:.1f}",
            'Mean Time [s]': f"{mean_nav:.2f} \pm {std_nav:.2f}",
            'Gap to $T_{opt}$ [%]': f"{((mean_nav - T_opt)/T_opt)*100.0:.1f}" if not pd.isna(mean_nav) else "N/A"
        })
        
        # Load all log files for solve times
        all_solve_times = []
        for seed in range(10):
            # Check for .npz format (new realistic sweep)
            npz_file = data_dir / f"flight_log_N{N}_seed{seed}.npz"
            # Fallback to .csv format (old fallback KF sweep)
            csv_file = data_dir / f"traj_N{N}_seed{seed}.csv"
            
            if npz_file.exists():
                data = np.load(npz_file)
                # drop the first 2 solves (warmup overhead)
                if len(data['t_solve']) > 2:
                    t_solve = data['t_solve'][2:]
                    all_solve_times.extend(t_solve)
            elif csv_file.exists():
                t_df = pd.read_csv(csv_file)
                # drop the first 2 solves (warmup overhead)
                if len(t_df) > 2:
                    t_solve = t_df['t_solve'].values[2:] 
                    all_solve_times.extend(t_solve)
            else:
                pass
                
        if len(all_solve_times) == 0:
            print(f"WARNING: No solve times found for N={N}. npz_file={npz_file}")
            continue

        all_solve_times = np.array(all_solve_times) * 1000.0 # Convert to ms
        
        # Filter out CasADi JIT compilation overhead (any single solve > 1000ms is a compile)
        clean_solve_times = all_solve_times[all_solve_times < 1000.0]
        
        mean_t = np.mean(clean_solve_times)
        p50_t = np.percentile(clean_solve_times, 50)
        p99_t = np.percentile(clean_solve_times, 99)
        max_t = np.max(clean_solve_times)
        
        budget_48hz = 20.83
        over_budget = np.mean(clean_solve_times > budget_48hz) * 100.0
        
        solve_stats.append({
            'N': N,
            'Mean [ms]': f"{mean_t:.1f}",
            'Median [ms]': f"{p50_t:.1f}",
            '99th %ile [ms]': f"{p99_t:.1f}",
            'Max [ms]': f"{max_t:.1f}",
            '>20.8ms [%]': f"{over_budget:.1f}\%"
        })

    # Generate Latex for Nav Times
    nav_df = pd.DataFrame(nav_stats)
    nav_tex = nav_df.to_latex(index=False, escape=False)
    
    with open(out_dir / "table_nav_times.tex", "w") as f:
        f.write(nav_tex)
        
    print("Nav times table:")
    print(nav_df)
    
    # Generate Latex for Solve Times
    solve_df = pd.DataFrame(solve_stats)
    solve_tex = solve_df.to_latex(index=False, escape=False)
    
    with open(out_dir / "table_solve_times.tex", "w") as f:
        f.write(solve_tex)
        
    print("\nSolve times table:")
    print(solve_df)
    
    print(f"Tables saved to {out_dir}")

if __name__ == "__main__":
    main()
