import casadi as ca
import numpy as np
import matplotlib.pyplot as plt

class DoubleIntegratorMPC:
    def __init__(self,Q,R,dt = 0.1, N=10, max_acc = 1, max_vel = 1):
        self.dt = dt
        self.N = N
        self.max_acc = max_acc
        self.max_vel = max_vel
        self.prev_u = np.zeros((3, N))
        self.next_u_ind = 1

        self.opti = ca.Opti()

        #vars
        self.x = self.opti.variable(6, self.N+1)
        self.u = self.opti.variable(3, self.N)

        #slack variables
        self.velocity_slack = self.opti.variable(1, self.N+1)

        self.x0 = self.opti.parameter(6)
        self.ref = self.opti.parameter(6)

        #dynamic constraints
        for k in range(self.N):
            p_k = self.x[0:3,k]
            v_k = self.x[3:6,k]
            u_k = self.u[:,k]

            p_next = p_k + self.dt*v_k + 0.5*u_k* self.dt**2
            v_next = v_k + u_k*self.dt

            self.opti.subject_to(self.x[0:3, k+1]==p_next)
            self.opti.subject_to(self.x[3:6, k+1]==v_next)

        #initial conditions
        self.opti.subject_to(self.x[:,0]==self.x0)

        #spherical control constraint
        for k in range(self.N):
            self.opti.subject_to(ca.sumsqr(self.u[:,k])<=self.max_acc**2)

        #spherical velocity soft constraint
        self.opti.subject_to(self.velocity_slack>=0) #slack variables are always positive!

        for k in range(self.N):
            self.opti.subject_to(ca.sumsqr(self.x[3:6,k])<=self.max_vel**2 + self.velocity_slack[k])


        #cost function
        J = 0
        Weight_slack = 100000.0
        for k in range(self.N):
            e = self.x[:,k]-self.ref
            u_k = self.u[:,k]
            J+=e.T @ Q @ e + u_k.T @ R @ u_k
            J+= Weight_slack * self.velocity_slack[k]**2
        
        e = self.x[:,self.N]-self.ref
        J+= e.T @ Q @ e
        J += Weight_slack * self.velocity_slack[self.N]**2

        self.opti.minimize(J)

        #solver
        opts = {
            'ipopt.print_level': 0,
            'print_time': 1,
            'ipopt.sb': 'yes',
            'jit': True,
            'jit_options': {'flags': '-O3'}
        }
        self.opti.solver("ipopt",opts) # add opts later

    def solve(self, current_state, target_state):
        self.opti.set_value(self.x0, current_state)
        self.opti.set_value(self.ref, target_state)

        #warm start
        self.opti.set_initial(self.x, np.repeat(current_state.reshape(6,1), self.N+1, axis=1))
        try:
            sol = self.opti.solve()
            stats = sol.stats()
            t_solve = stats['t_wall_total']
            self.prev_u = sol.value(self.u)
            self.next_u_ind = 1
            return sol.value(self.u[:,0]), sol.value(self.x), t_solve
        except:
            print("Solver failed")
            return self.prev_u[:,self.next_u_ind], np.zeros((6, self.N+1)),-1.0
        
class DoubleIntegratorLQR_WithObstacles:
    def __init__(self,Q,R,Obst,dt = 0.1, N=10, max_acc = 1, max_vel = 1):
        """
        Obst_n: Numpy array of shape (N_obs, 3). Each row is [x, y, r].
                The first row (index 0) is treated as an OUTER obstacle (stay inside).
                All other rows (index 1+) are INNER obstacles (stay outside).
        """
        self.dt = dt
        self.N = N
        self.max_acc = max_acc
        self.max_vel = max_vel
        self.prev_u = np.zeros((3, N))
        self.next_u_ind = 1

        self.num_obst = Obst.shape[0]
        self.initial_obstacles = Obst

        self.opti = ca.Opti()

        #vars
        self.x = self.opti.variable(6, self.N+1)
        self.u = self.opti.variable(3, self.N)
        self.velocity_slack = self.opti.variable(1, self.N+1)

        #params
        self.x0 = self.opti.parameter(6)
        self.ref = self.opti.parameter(6)
        self.obst_params = self.opti.parameter(self.num_obst, 3)

        #dynamic constraints
        for k in range(self.N):
            p_k = self.x[0:3,k]
            v_k = self.x[3:6,k]
            u_k = self.u[:,k]

            p_next = p_k + self.dt*v_k + 0.5*u_k* self.dt**2
            v_next = v_k + u_k*self.dt

            self.opti.subject_to(self.x[0:3, k+1]==p_next)
            self.opti.subject_to(self.x[3:6, k+1]==v_next)

        #initial conditions
        self.opti.subject_to(self.x[:,0]==self.x0)

        #spherical control constraints
        for k in range(self.N):
            self.opti.subject_to(ca.sumsqr(self.u[:,k])<=self.max_acc**2)

        #spherical velocity soft constraint
        self.opti.subject_to(self.velocity_slack>=0) #slack variables are always positive!
        for k in range(self.N):
            self.opti.subject_to(ca.sumsqr(self.x[3:6,k])<=self.max_vel**2 + self.velocity_slack[k])

        #obstacle constraints
        # outer obstacle - row 0
        ox_out = self.obst_params[0, 0]
        oy_out = self.obst_params[0, 1]
        r_out  = self.obst_params[0, 2]
        
        for k in range(1, self.N+1):
            dist_sq = (self.x[0,k] - ox_out)**2 + (self.x[1,k] - oy_out)**2
            self.opti.subject_to(dist_sq <= r_out**2)

        #inner obstacle 
        for i in range(1, self.num_obst):
            ox_in = self.obst_params[i, 0]
            oy_in = self.obst_params[i, 1]
            r_in  = self.obst_params[i, 2]
            
            for k in range(1, self.N+1):
                dist_sq = (self.x[0,k] - ox_in)**2 + (self.x[1,k] - oy_in)**2
                self.opti.subject_to(dist_sq >= r_in**2)
        
        #cost function
        J = 0
        Weight_slack = 100000.0

        for k in range(self.N):
            e = self.x[:,k]-self.ref
            u_k = self.u[:,k]
            J += e.T @ Q @ e + u_k.T @ R @ u_k
            J += Weight_slack * self.velocity_slack[k]**2
        
        e = self.x[:,self.N]-self.ref
        J += e.T @ Q @ e
        J += Weight_slack * self.velocity_slack[self.N]**2

        self.opti.minimize(J)

        #solver
        opts = {
            'ipopt.print_level': 0,
            'print_time': 1,
            'ipopt.sb': 'yes',
            'jit': True,
            'jit_options': {'flags': '-O3'}
        }
        self.opti.solver("ipopt",opts)

    def solve(self, current_state, target_state,current_obstacles = None):
        """
        current_obstacles: Optional. If passed, updates obstacle positions/radii.
                           Must be shape (N_obs, 3).
        """
        self.opti.set_value(self.x0, current_state)
        self.opti.set_value(self.ref, target_state)
        
        # Update obstacles parameter
        if current_obstacles is not None:
            self.opti.set_value(self.obst_params, current_obstacles)
        else:
            self.opti.set_value(self.obst_params, self.initial_obstacles)

        # Warm start
        self.opti.set_initial(self.x, np.repeat(current_state.reshape(6,1), self.N+1, axis=1))
        self.opti.set_initial(self.u, self.prev_u)

        try:
            sol = self.opti.solve()
            stats = sol.stats()
            t_solve = stats['t_wall_total']
            
            # Save warm start for next iteration
            current_u = sol.value(self.u)
            self.prev_u = np.hstack((current_u[:, 1:], current_u[:, -1:]))
            
            return sol.value(self.u[:,0]), sol.value(self.x), t_solve
        except Exception as e:
            print(f"Solver failed: {e}")
            # Fallback
            return np.zeros(3), np.zeros((6, self.N+1)), 0.0

class TimeOptimalMPC:
    def __init__(self,dt = 0.1, N=10, max_acc = 1, max_vel = 1):
        self.dt = dt
        self.N = N
        self.max_acc = max_acc
        self.max_vel = max_vel

        self.prev_u = np.zeros((3, N))
        self.next_u_ind = 1

        self.opti = ca.Opti()

        #vars
        self.x = self.opti.variable(6, self.N+1)
        self.u = self.opti.variable(3, self.N)

        #slack variables
        self.velocity_limit_slack = self.opti.variable(1, self.N+1) # slack for velocity limit

        #L1 norm slack
        self.L1_slack = self.opti.variable(6, self.N+1)

        self.x0 = self.opti.parameter(6)
        self.ref = self.opti.parameter(6)

        #dynamic constraints
        for k in range(self.N):
            p_k = self.x[0:3,k]
            v_k = self.x[3:6,k]
            u_k = self.u[:,k]

            p_next = p_k + self.dt*v_k + 0.5*u_k* self.dt**2
            v_next = v_k + u_k*self.dt

            self.opti.subject_to(self.x[0:3, k+1]==p_next)
            self.opti.subject_to(self.x[3:6, k+1]==v_next)

        #initial conditions
        self.opti.subject_to(self.x[:,0]==self.x0)

         #spherical control constraint
        for k in range(self.N):
            self.opti.subject_to(ca.sumsqr(self.u[:,k])<=self.max_acc**2)

        #spherical velocity soft constraint
        self.opti.subject_to(self.velocity_limit_slack>=0) #slack variables are always positive!

        for k in range(self.N):
            self.opti.subject_to(ca.sumsqr(self.x[3:6,k])<=self.max_vel**2 + self.velocity_limit_slack[k])

        #L1 Norm constraint
        for k in range(1,self.N+1):
            e = self.x[:,k] - self.ref
            self.opti.subject_to(self.L1_slack[:,k] >= e)
            self.opti.subject_to(self.L1_slack[:,k] >= -e)

        #cost function
        J = 0
        W_stage = 10.0
        for k in range(1,self.N+1):
            J+=W_stage*ca.sum1(self.L1_slack[:,k])

        W_terminal = 1000.0
        J+=W_terminal*ca.sum1(self.L1_slack[:,self.N])

        Weight_velocity_limit_slack = 10000.0

        W_control = 0.0001
        for k in range(self.N):
            u_k = self.u[:,k]
            J+= W_control * u_k.T @ u_k
            J+= Weight_velocity_limit_slack * self.velocity_limit_slack[k]**2

        J+= Weight_velocity_limit_slack * self.velocity_limit_slack[self.N]**2

        self.opti.minimize(J)

        #solver
        opts = {
            'ipopt.print_level': 0,
            'print_time': 1,
            'ipopt.sb': 'yes',
            'jit': True,
            'jit_options': {'flags': '-O3'}
        }
        self.opti.solver("ipopt",opts)
    
    def solve(self, current_state, target_state):
        self.opti.set_value(self.x0, current_state)
        self.opti.set_value(self.ref, target_state)

        #warm start
        self.opti.set_initial(self.x, np.repeat(current_state.reshape(6,1), self.N+1, axis=1))
        try:
            sol = self.opti.solve()
            stats = sol.stats()
            t_solve = stats['t_wall_total']
            self.prev_u = sol.value(self.u)
            self.next_u_ind = 1
            return sol.value(self.u[:,0]), sol.value(self.x), t_solve
        except:
            print("Solver failed")
            return self.prev_u[:,self.next_u_ind], np.zeros((6, self.N+1)),-1.0


if __name__ == "__main__":
    Q_diag = np.array([1,1,1,0.5,0.5,0.5])
    Q = np.diag(Q_diag)
    R = 0.01*np.eye(3)
    dt = 0.1
    N = 20
    max_steps = 100

    Obst_n = np.array([
    [0.0, 0.0, 5.5],
    [0.5, 1.0, 0.55]
    ])

    # mpc_lqr = DoubleIntegratorMPC(Q,R,dt = dt, N=N, max_acc = 1, max_vel = 1)
    mpc_lqr = DoubleIntegratorLQR_WithObstacles(Q,R,Obst_n,dt = dt, N=N, max_acc = 1, max_vel = 1)


    current_state = np.array([0,0,0,0,0,0])
    target_state = np.array([1,2,3,0,0,0])

    lqr_sim_results = {'time': [], 'x': [], 'u': [], 'solve_time': []}

    t = 0
    lqr_sim_results['time'].append(t)
    lqr_sim_results['x'].append(current_state)
    
    print("starting lqr mpc simulation...")
    for i in range(max_steps):
        t += dt
        u, path, t_solve = mpc_lqr.solve(current_state, target_state)
        p = current_state[0:3]
        v = current_state[3:6]
        
        lqr_sim_results['solve_time'].append(t_solve)
        p_next = p + dt*v + 0.5*u*dt**2
        v_next = v + u*dt
        current_state = np.concatenate((p_next, v_next))

        lqr_sim_results['time'].append(t)
        lqr_sim_results['x'].append(current_state)
        lqr_sim_results['u'].append(u)
        print("Control input:", u)

        dist_to_target = np.linalg.norm(current_state[0:3] - target_state[0:3])
        if dist_to_target < 0.001:
            print(f"Target reached at step {t} [s]!")
            break
    
    mpc_time_optimal = TimeOptimalMPC(dt = dt, N=N, max_acc = 1, max_vel = 1)

    current_state = np.array([0,0,0,0,0,0])
    #target_state = np.array([1,1,1,0,0,0])

    time_optimal_sim_results = {'time': [], 'x': [], 'u': [], 'solve_time': []}

    t = 0
    time_optimal_sim_results['time'].append(t)
    time_optimal_sim_results['x'].append(current_state)

    # print("starting time optimal mpc simulation...")
    # for i in range(max_steps):
    #     t += dt
    #     u, path, t_solve = mpc_time_optimal.solve(current_state, target_state)
    #     p = current_state[0:3]
    #     v = current_state[3:6]  
        
    #     time_optimal_sim_results['solve_time'].append(t_solve)
    #     p_next = p + dt*v + 0.5*u*dt**2
    #     v_next = v + u*dt
    #     current_state = np.concatenate((p_next, v_next))

    #     time_optimal_sim_results['time'].append(t)
    #     time_optimal_sim_results['x'].append(current_state)
    #     time_optimal_sim_results['u'].append(u)
    #     print("Control input:", u)

    #     dist_to_target = np.linalg.norm(current_state[0:3] - target_state[0:3])
    #     if dist_to_target < 0.001:
    #         print(f"Target reached at step {t} [s]!")
    #         break
        


    # prepare lqr results
    lqr_t = np.array(lqr_sim_results['time'])
    lqr_x = np.array(lqr_sim_results['x'])
    lqr_v = lqr_x[:,3:6]
    lqr_v_norm = np.linalg.norm(lqr_v, axis=1)
    lqr_u = np.array(lqr_sim_results['u'])
    lqr_u_norm = np.linalg.norm(lqr_u, axis=1)

    # #prepare time optimal results
    # to_t = np.array(time_optimal_sim_results['time'])
    # to_x = np.array(time_optimal_sim_results['x'])
    # to_v = to_x[:,3:6]
    # to_v_norm = np.linalg.norm(to_v, axis=1)
    # to_u = np.array(time_optimal_sim_results['u'])
    # to_u_norm = np.linalg.norm(to_u, axis=1)


    # plot 1 position
    fig1 = plt.figure()
    ax1 = fig1.add_subplot(121, projection='3d')
    ax1.plot(lqr_x[:,0], lqr_x[:,1], lqr_x[:,2],label = 'lqr position')
    # ax1.plot(to_x[:,0], to_x[:,1], to_x[:,2],label = 'time optimal position',linestyle = '--')
    ax1.plot(target_state[0], target_state[1], target_state[2], 'ro', label = 'target')

    # Plot obstacles
    z_cyl = np.linspace(0, max(target_state[2], np.max(lqr_x[:,2])) + 0.5, 50)
    theta_cyl = np.linspace(0, 2*np.pi, 50)
    theta_grid, z_grid = np.meshgrid(theta_cyl, z_cyl)
    for i in range(1, len(Obst_n)):
        x_cyl = Obst_n[i,0] + Obst_n[i,2] * np.cos(theta_grid)
        y_cyl = Obst_n[i,1] + Obst_n[i,2] * np.sin(theta_grid)
        ax1.plot_surface(x_cyl, y_cyl, z_grid, color='r', alpha=0.3)

    ax1.legend()
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_zlabel('z')
    ax1.set_title('position')
    
    ax2 = fig1.add_subplot(122)
    ax2.plot(lqr_t, lqr_x[:,0], label = 'lqr x')
    ax2.plot(lqr_t, lqr_x[:,1], label = 'lqr y')
    ax2.plot(lqr_t, lqr_x[:,2], label = 'lqr z')
    # ax2.plot(to_t, to_x[:,0], label = 'time optimal x', linestyle = '-')
    # ax2.plot(to_t, to_x[:,1], label = 'time optimal y', linestyle = '-')
    # ax2.plot(to_t, to_x[:,2], label = 'time optimal z', linestyle = '-')
    ax2.axhline(target_state[0], color = 'r', linestyle = '--', label = 'target x')
    ax2.axhline(target_state[1], color = 'g', linestyle = '--', label = 'target y')
    ax2.axhline(target_state[2], color = 'b', linestyle = '--', label = 'target z')
    ax2.legend()
    ax2.set_xlabel('time')
    ax2.set_ylabel('position')
    ax2.set_title('Position over time')
    ax2.grid(True)

    #plot 2 control
    fig2 = plt.figure()
    ax1 = fig2.add_subplot(121)
    ax1.plot(lqr_t[1:], lqr_u[:,0], label = 'lqr u_x')
    ax1.plot(lqr_t[1:], lqr_u[:,1], label = 'lqr u_y')
    ax1.plot(lqr_t[1:], lqr_u[:,2], label = 'lqr u_z')
    # ax1.plot(to_t[1:], to_u[:,0], label = 'time optimal u_x')
    # ax1.plot(to_t[1:], to_u[:,1], label = 'time optimal u_y')
    # ax1.plot(to_t[1:], to_u[:,2], label = 'time optimal u_z')
    ax1.legend()
    ax1.set_xlabel('time')
    ax1.set_ylabel('control input')
    ax1.set_title('Control inputs over time')
    ax1.grid(True)

    ax2 = fig2.add_subplot(122)
    ax2.plot(lqr_t[1:], lqr_u_norm, label = 'lqr u_norm')
    # ax2.plot(to_t[1:], to_u_norm, label = 'time optimal u_norm')
    ax2.hlines(mpc_lqr.max_acc, lqr_t[0], lqr_t[-1], color = 'r', linestyle = '--', label = 'max acc')
    ax2.legend()
    ax2.set_xlabel('time')
    ax2.set_ylabel('control input norm')
    ax2.set_title('Control input norm over time')
    ax2.grid(True)

    #plot 3 velocity
    fig3 = plt.figure()
    ax1 = fig3.add_subplot(121)
    ax1.plot(lqr_t, lqr_v[:,0], label = 'lqr v_x')
    ax1.plot(lqr_t, lqr_v[:,1], label = 'lqr v_y')
    ax1.plot(lqr_t, lqr_v[:,2], label = 'lqr v_z')
    # ax1.plot(to_t, to_v[:,0], label = 'time optimal v_x')
    # ax1.plot(to_t, to_v[:,1], label = 'time optimal v_y')
    # ax1.plot(to_t, to_v[:,2], label = 'time optimal v_z')
    ax1.axhline(target_state[3], color = 'r', linestyle = '--', label = 'target v_x')
    ax1.axhline(target_state[4], color = 'g', linestyle = '--', label = 'target v_y')
    ax1.axhline(target_state[5], color = 'b', linestyle = '--', label = 'target v_z')
    ax1.legend()
    ax1.set_xlabel('time')
    ax1.set_ylabel('velocity')
    ax1.set_title('Velocity over time')
    ax1.grid(True)

    ax2 = fig3.add_subplot(122)
    ax2.plot(lqr_t, lqr_v_norm, label = 'lqr v_norm')
    # ax2.plot(to_t, to_v_norm, label = 'time optimal v_norm')
    ax2.hlines(mpc_lqr.max_vel, lqr_t[0], lqr_t[-1], color = 'r', linestyle = '--', label = 'max vel')
    ax2.legend()
    ax2.set_xlabel('time')
    ax2.set_ylabel('velocity norm')
    ax2.set_title('Velocity norm over time')
    ax2.grid(True)

    #plot 4 solve time
    fig4 = plt.figure()
    ax1 = fig4.add_subplot(111)
    ax1.plot(lqr_t[1:], lqr_sim_results['solve_time'], label = 'lqr solve time')
    # ax1.plot(to_t[1:], time_optimal_sim_results['solve_time'], label = 'time optimal solve time')
    ax1.legend()
    ax1.set_xlabel('time')
    ax1.set_ylabel('solve time [s]')
    ax1.set_title('Solve time over time')
    ax1.grid(True)

    plt.show()
