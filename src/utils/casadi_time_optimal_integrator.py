import casadi as ca
import numpy as np
import matplotlib.pyplot as plt 

def solve_double_integrator_1D():
    opti = ca.Opti()

    N = 100
    v_max = 1.0
    u_max = 1.0

    # Decision variables
    T = opti.variable() #final time
    x = opti.variable(2,N+1)
    u = opti.variable(1,N)

    pos = x[0,:]
    vel = x[1,:]

    #dynamic constraints
    dt = T/N

    for k in range(N):
        pos_next = pos[k] + vel[k]*dt+0.5*u[k]*dt**2
        vel_next = vel[k] + u[k]*dt
        opti.subject_to(x[0,k+1]==pos_next)
        opti.subject_to(x[1,k+1]==vel_next)
    
    #initial conditions
    opti.subject_to(x[:,0]==[0,0])
    #final conditions
    opti.subject_to(x[:,N]==[1,0])

    #velocity constraint
    opti.subject_to(opti.bounded(-v_max, vel, v_max))
    #acceleration constraint
    opti.subject_to(opti.bounded(-u_max, u, u_max))

    opti.subject_to(T>=0.01)

    #cost
    opti.minimize(T)

    #inital guess
    opti.set_initial(T,5.0)
    opti.set_initial(pos, np.linspace(0, 10, N+1))
    opti.set_initial(vel, 1.0)


    opts = {
            'ipopt.print_level': 0,
            'print_time': 1,
            'ipopt.sb': 'yes',
            'jit': True,
            'jit_options': {'flags': '-O3'}
        }
    opti.solver('ipopt', opts)
    try:
        sol = opti.solve()
    except:
        print("Solver failed, retrieving debug values...")
        sol = opti.debug

    T_opt = sol.value(T)
    x_opt = sol.value(x)
    stats = sol.stats()
    t_solve = stats['t_wall_total']

    time_grid = np.linspace(0, T_opt, N+1)
    pos_opt = sol.value(pos)
    vel_opt = sol.value(vel)
    u_opt = sol.value(u)
    # Duplicate last control for plotting dimension match
    u_opt_plot = np.append(u_opt, u_opt[-1])

    print(f"Optimal time: {T_opt}")
    print(f"Solver time: {t_solve} seconds")

    plt.figure(figsize=(10, 8))

    plt.subplot(3, 1, 1)
    plt.plot(time_grid, pos_opt, 'b-', label='Position')
    plt.ylabel('Position [m]')
    plt.grid(True)
    plt.title(f'Double Integrator Time Optimal Control (T={T_opt:.2f}s)')
    plt.legend()
    plt.subplot(3, 1, 2)
    plt.plot(time_grid, vel_opt, 'r-', label='Velocity')
    plt.axhline(v_max, color='k', linestyle='--', alpha=0.5)
    plt.axhline(-v_max, color='k', linestyle='--', alpha=0.5)
    plt.ylabel('Velocity [m/s]')
    plt.grid(True)

    plt.subplot(3, 1, 3)
    plt.step(time_grid, u_opt_plot, 'g-', where='post', label='Acceleration')
    plt.axhline(u_max, color='k', linestyle='--', alpha=0.5)
    plt.axhline(-u_max, color='k', linestyle='--', alpha=0.5)
    plt.ylabel('Control [m/s^2]')
    plt.xlabel('Time [s]')
    plt.grid(True)

    plt.tight_layout()
    plt.show()

def solve_double_integrator_2D():
    opti = ca.Opti()

    #parameters
    N = 100
    v_max = 1.0
    u_max = 1.0

    #boundary conditions [x,y]
    start_pos = [0,0,0,0]
    end_pos = [1,2,0,0]

    # Desision variables
    T = opti.variable() #final time
    x = opti.variable(4,N+1)
    u = opti.variable(2,N)

    p_x = x[0,:]
    p_y = x[1,:]
    v_x = x[2,:]
    v_y = x[3,:]
    u_x = u[0,:]
    u_y = u[1,:]

    #dynamic constraints
    dt = T/N

    for k in range(N):
        p_x_next = p_x[k] + v_x[k]*dt+0.5*u_x[k]*dt**2
        p_y_next = p_y[k] + v_y[k]*dt+0.5*u_y[k]*dt**2
        v_x_next = v_x[k] + u_x[k]*dt
        v_y_next = v_y[k] + u_y[k]*dt
        opti.subject_to(p_x[k+1]==p_x_next)
        opti.subject_to(p_y[k+1]==p_y_next)
        opti.subject_to(v_x[k+1]==v_x_next)
        opti.subject_to(v_y[k+1]==v_y_next)

        #norm velocity constraint
        opti.subject_to(v_x[k]**2+v_y[k]**2<=v_max**2)
        #norm u constraint
        opti.subject_to(u_x[k]**2+u_y[k]**2<=u_max**2)
    
    #final node velocity norm
    opti.subject_to(v_x[N]**2+v_y[N]**2<=v_max**2)

    #initial conditions
    opti.subject_to(x[:,0]==np.array(start_pos))
    #final conditions
    opti.subject_to(x[:,N]==np.array(end_pos))

    # Time must be positive
    opti.subject_to(T >= 0.01)

    #cost
    opti.minimize(T)

    opti.set_initial(T, 5.0)
    opti.set_initial(p_x, np.linspace(start_pos[0], end_pos[0], N+1))
    opti.set_initial(p_y, np.linspace(start_pos[1], end_pos[1], N+1))

    opts = {
            'ipopt.print_level': 0,
            'print_time': 1,
            'ipopt.sb': 'yes',
            'jit': True,
            'jit_options': {'flags': '-O3'}
        }
    opti.solver('ipopt', opts)
    try:
        sol = opti.solve()
    except:
        print("Solver failed, retrieving debug values...")
        sol = opti.debug

    T_opt = sol.value(T)
    x_opt = sol.value(x)
    stats = sol.stats()
    t_solve = stats['t_wall_total']

    time_grid = np.linspace(0, T_opt, N+1)
    u_opt = sol.value(u)
    # Duplicate last control for plotting dimension match
    u_opt_plot = np.append(u_opt, u_opt[-1])

    print(f"Optimal time: {T_opt}")
    print(f"Solver time: {t_solve} seconds")
    
    #prepare data to plot
    v_norm = np.sqrt(x_opt[2,:]**2+x_opt[3,:]**2)
    u_norm = np.sqrt(u_opt[0,:]**2+u_opt[1,:]**2)

    plt.figure(figsize=(12, 10))

    plt.subplot(4, 1, 1)
    plt.plot(time_grid, x_opt[0,:], 'b-', label='Position X')
    plt.plot(time_grid, x_opt[1,:], 'r-', label='Position Y')
    plt.ylabel('Position [m]')
    plt.grid(True)
    plt.title(f'2D Double Integrator Time Optimal Control (T={T_opt:.2f}s) solve time: {1000*t_solve:.2f}ms')
    plt.legend()

    plt.subplot(4, 1, 2)
    plt.plot(time_grid, x_opt[2,:], 'b-', label='Velocity X')
    plt.plot(time_grid, x_opt[3,:], 'r-', label='Velocity Y')
    plt.plot(time_grid, v_norm, 'g--', label='Velocity Norm')
    plt.axhline(v_max, color='k', linestyle='--', alpha=0.5)
    plt.ylabel('Velocity [m/s]')
    plt.grid(True)
    plt.legend()

    plt.subplot(4, 1, 3)
    plt.step(time_grid[:-1], u_opt[0,:], 'b.-', where='post', label='Acceleration X')
    plt.step(time_grid[:-1], u_opt[1,:], 'r.-', where='post', label='Acceleration Y')
    plt.plot(time_grid[:-1], u_norm, 'g--', label='Acceleration Norm')
    plt.axhline(u_max, color='k', linestyle='--', alpha=0.5)
    plt.ylabel('Control [m/s^2]')
    plt.grid(True)
    plt.legend()

    plt.subplot(4, 1, 4)
    plt.plot(x_opt[0,:], x_opt[1,:], 'b-')
    plt.plot(start_pos[0], start_pos[1], 'go', markersize=10, label='Start')
    plt.plot(end_pos[0], end_pos[1], 'rx', markersize=10, label='End')
    plt.xlabel('Position X [m]')
    plt.ylabel('Position Y [m]')
    plt.grid(True)
    plt.legend()
    plt.axis('equal')
    plt.tight_layout()
    plt.show()

def solve_double_integrator_3D():
    opti = ca.Opti()

    #parameters
    N = 100
    v_max = 1.0
    u_max = 1.0

    # obstacle paramters
    obs_x = 0.5
    obs_y = 1.0
    obs_r = 0.4

    #boundary conditions [x,y,z]
    start_pos = [0,0,0,0,0,0]
    end_pos = [1,2,3,0,0,0]

    # Desision variables
    T = opti.variable() #final time
    x = opti.variable(6,N+1)
    u = opti.variable(3,N)

    p_x = x[0,:]
    p_y = x[1,:]
    p_z = x[2,:]
    v_x = x[3,:]
    v_y = x[4,:]
    v_z = x[5,:]
    u_x = u[0,:]
    u_y = u[1,:]
    u_z = u[2,:]

    #dynamic constraints
    dt = T/N

    for k in range(N):
        p_x_next = p_x[k] + v_x[k]*dt+0.5*u_x[k]*dt**2
        p_y_next = p_y[k] + v_y[k]*dt+0.5*u_y[k]*dt**2
        p_z_next = p_z[k] + v_z[k]*dt+0.5*u_z[k]*dt**2
        v_x_next = v_x[k] + u_x[k]*dt
        v_y_next = v_y[k] + u_y[k]*dt
        v_z_next = v_z[k] + u_z[k]*dt
        opti.subject_to(p_x[k+1]==p_x_next)
        opti.subject_to(p_y[k+1]==p_y_next)
        opti.subject_to(p_z[k+1]==p_z_next)
        opti.subject_to(v_x[k+1]==v_x_next)
        opti.subject_to(v_y[k+1]==v_y_next)
        opti.subject_to(v_z[k+1]==v_z_next)

        #norm velocity constraint
        opti.subject_to(v_x[k]**2+v_y[k]**2+v_z[k]**2<=v_max**2)
        #norm u constraint
        opti.subject_to(u_x[k]**2+u_y[k]**2+u_z[k]**2<=u_max**2)
    
    #final node velocity norm
    opti.subject_to(v_x[N]**2+v_y[N]**2+v_z[N]**2<=v_max**2)

    for k in range(N+1):
        dist_sq = (p_x[k]-obs_x)**2 + (p_y[k]-obs_y)**2
        opti.subject_to(dist_sq>=(obs_r+0.01)**2)



    #initial conditions
    opti.subject_to(x[:,0]==np.array(start_pos))
    #final conditions
    opti.subject_to(x[:,N]==np.array(end_pos))

    # Time must be positive
    opti.subject_to(T >= 0.01)

    #cost
    opti.minimize(T)

    opti.set_initial(T, 5.0)
    opti.set_initial(p_x, np.linspace(start_pos[0], end_pos[0], N+1))
    opti.set_initial(p_y, np.linspace(start_pos[1], end_pos[1], N+1))
    opti.set_initial(p_z, np.linspace(start_pos[2], end_pos[2], N+1))

    opts = {
            'ipopt.print_level': 0,
            'print_time': 1,
            'ipopt.sb': 'yes',
            'jit': True,
            'jit_options': {'flags': '-O3'}
        }

    opti.solver('ipopt', opts)
    try:
        sol = opti.solve()
    except:
        print("Solver failed, retrieving debug values...")
        sol = opti.debug

    T_opt = sol.value(T)
    x_opt = sol.value(x)
    stats = sol.stats()
    t_solve = stats['t_wall_total']

    time_grid = np.linspace(0, T_opt, N+1)
    u_opt = sol.value(u)

    print(f"Optimal time: {T_opt}")
    print(f"Solver time: {t_solve} seconds")

    #prepare data to plot
    v_norm = np.sqrt(x_opt[3,:]**2+x_opt[4,:]**2+x_opt[5,:]**2)
    u_norm = np.sqrt(u_opt[0,:]**2+u_opt[1,:]**2+u_opt[2,:]**2)

    plt.figure(figsize=(12, 10))

    plt.subplot(4, 1, 1)
    plt.plot(time_grid, x_opt[0,:], 'b-', label='Position X')
    plt.plot(time_grid, x_opt[1,:], 'r-', label='Position Y')
    plt.plot(time_grid, x_opt[2,:], 'g-', label='Position Z')
    plt.ylabel('Position [m]')
    plt.grid(True)
    plt.title(f'3D Double Integrator Time Optimal Control (T={T_opt:.2f}s) solve time: {1000*t_solve:.2f}ms')
    plt.legend()

    plt.subplot(4, 1, 2)
    plt.plot(time_grid, x_opt[3,:], 'b-', label='Velocity X')
    plt.plot(time_grid, x_opt[4,:], 'r-', label='Velocity Y')
    plt.plot(time_grid, x_opt[5,:], 'g-', label='Velocity Z')
    plt.plot(time_grid, v_norm, 'k--', label='Velocity Norm')
    plt.axhline(v_max, color='k', linestyle='--', alpha=0.5)
    plt.ylabel('Velocity [m/s]')
    plt.grid(True)
    plt.legend()

    plt.subplot(4, 1, 3)
    plt.step(time_grid[:-1], u_opt[0,:], 'b.-', where='post', label='Acceleration X')
    plt.step(time_grid[:-1], u_opt[1,:], 'r.-', where='post', label='Acceleration Y')
    plt.step(time_grid[:-1], u_opt[2,:], 'g.-', where='post', label='Acceleration Z')
    plt.plot(time_grid[:-1], u_norm, 'k--', label='Acceleration Norm')
    plt.axhline(u_max, color='k', linestyle='--', alpha=0.5)
    plt.ylabel('Control [m/s^2]')
    plt.xlabel('Time [s]')
    plt.grid(True)
    plt.legend()

    ax = plt.subplot(4, 1, 4, projection='3d')
    plt.plot(x_opt[0,:], x_opt[1,:], x_opt[2,:], 'b-')
    plt.plot([start_pos[0]], [start_pos[1]], [start_pos[2]], 'go', markersize=10, label='Start')
    plt.plot([end_pos[0]], [end_pos[1]], [end_pos[2]], 'rx', markersize=10, label='End')

    z_cyl = np.linspace(0, max(start_pos[2], end_pos[2]), 50)
    theta = np.linspace(0, 2*np.pi, 50)
    theta_grid, z_grid = np.meshgrid(theta, z_cyl)
    x_cyl = obs_x + obs_r * np.cos(theta_grid)
    y_cyl = obs_y + obs_r * np.sin(theta_grid)
    
    ax.plot_surface(x_cyl, y_cyl, z_grid, color='r', alpha=0.3)

    plt.legend()
    plt.tight_layout()
    plt.show()
if __name__ == "__main__":
    solve_double_integrator_3D()
    