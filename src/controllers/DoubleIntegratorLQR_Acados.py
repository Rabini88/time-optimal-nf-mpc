import os
import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel

def main():
    # --- 1. Settings ---
    T_horizon = 1.0
    N = 10
    dt = T_horizon / N
    
    # --- 2. Define Model ---
    model = AcadosModel()
    model.name = 'simple_double_integrator'
    
    p = ca.SX.sym('p')
    v = ca.SX.sym('v')
    x = ca.vertcat(p, v)
    u = ca.SX.sym('u')
    
    model.f_expl_expr = ca.vertcat(v, u)
    model.x = x
    model.u = u
    
    # --- 3. OCP Setup ---
    ocp = AcadosOcp()
    ocp.model = model
    ocp.dims.N = N
    ocp.solver_options.tf = T_horizon

    # --- 4. Cost ---
    ocp.cost.cost_type = 'LINEAR_LS'
    ocp.cost.cost_type_e = 'LINEAR_LS'
    
    nx, nu, ny = 2, 1, 3
    
    ocp.cost.W = np.diag([10.0, 1.0, 0.001])
    ocp.cost.W_e = np.diag([10.0, 1.0])
    
    ocp.cost.Vx = np.eye(ny, nx)
    ocp.cost.Vu = np.zeros((ny, nu)); ocp.cost.Vu[nx:, :] = np.eye(nu)
    ocp.cost.Vx_e = np.eye(nx)
    
    y_ref = np.array([1.0, 0.0, 0.0])
    ocp.cost.yref = y_ref
    ocp.cost.yref_e = y_ref[:nx]

    # --- 5. Constraints ---
    ocp.constraints.lbu = np.array([-1.0])
    ocp.constraints.ubu = np.array([1.0])
    ocp.constraints.idxbu = np.array([0])
    ocp.constraints.x0 = np.array([0.0, 0.0])

    # --- 6. Solver Options ---
    ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
    ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
    ocp.solver_options.integrator_type = 'ERK'
    ocp.solver_options.nlp_solver_type = 'SQP_RTI'
    
    print("Generating Acados solver...")
    solver = AcadosOcpSolver(ocp, json_file='acados_simple.json')
    print("Solver generated!")

    # --- 7. Simulation Loop ---
    curr_x = np.array([0.0, 0.0])
    
    sim_x = [curr_x[0]]
    sim_u = []
    solve_times = [] # <--- LIST TO STORE TIMES
    
    print("Starting simulation...")
    for i in range(50):
        # Set current state
        solver.set(0, "lbx", curr_x)
        solver.set(0, "ubx", curr_x)
        
        # Solve
        status = solver.solve()
        
        # --- MEASURE TIME HERE ---
        t_solve = solver.get_stats("time_tot")
        solve_times.append(t_solve)
        
        if status != 0:
            print(f"Solver failed at step {i}")
        
        # Get control
        u_opt = solver.get(0, "u")
        sim_u.append(u_opt[0])
        
        # Physics Update
        curr_x[0] += curr_x[1] * dt
        curr_x[1] += u_opt[0] * dt
        
        sim_x.append(curr_x[0])
        
        # Print step info
        print(f"Step {i}: Pos={curr_x[0]:.3f} | Solve Time={t_solve*1000:.3f} ms")

        if abs(curr_x[0] - 1.0) < 0.01 and abs(curr_x[1]) < 0.01:
            print(f"Goal reached at step {i}!")
            break

    # --- 8. Statistics & Plotting ---
    avg_time = np.mean(solve_times)
    max_time = np.max(solve_times)
    print(f"\nStats:\nAverage Time: {avg_time*1000:.3f} ms\nMax Time: {max_time*1000:.3f} ms")

    plt.figure(figsize=(10, 8))
    
    plt.subplot(3,1,1)
    plt.plot(sim_x, label='Position')
    plt.axhline(1.0, color='r', linestyle='--', label='Target')
    plt.ylabel('Position [m]')
    plt.legend()
    plt.grid()
    plt.title(f'Acados Simulation (Avg Time: {avg_time*1000:.2f} ms)')
    
    plt.subplot(3,1,2)
    plt.plot(sim_u, label='Control (Acc)', color='orange')
    plt.ylabel('Acceleration [m/s^2]')
    plt.legend()
    plt.grid()

    plt.subplot(3,1,3)
    plt.plot(np.array(solve_times)*1000, label='Solve Time', color='green')
    plt.ylabel('Time [ms]')
    plt.xlabel('Simulation Step')
    plt.legend()
    plt.grid()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()