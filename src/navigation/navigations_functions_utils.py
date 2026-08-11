import numpy as np
import matplotlib.pyplot as plt 
import xml.etree.ElementTree as ET
# Utility functions for navigation in environments with circular obstacles in 2D space.

class DroneNavigationFunctionController:
    """
    Navigation function based controller for a drone in 3D space with cylndrical obstacles.
    The drone navigates in the XY plane using a navigation function while maintaining a constant altitude in Z.
    """
    def __init__(self,Obst,k,c = 0.1,z_d = 1.0,dt=0.01,N = 10):
        """
        Args:
            Obst: Obstacle array of shape (m+1, 3) where m is the number of inner obstacles.
                  Each row is [x_center, y_center, radius]. The first row is the outer boundary.
            k: navigation function parameter
            c: damping coefficient for dynamic navigation
            z_d: desired constant altitude
        """
        self.Obst = Obst
        self.k = k
        self.c = c
        self.z_d = z_d
        self.dt = dt
        self.N = N  # prediction horizon steps

    def compute_velocity_control(self,speed, xy_pos, xy_vel, target_pos):
        """
        Integrates the navigation function velocity forward N steps to generate a 
        smooth reference trajectory for the geometric controller.

        Returns:
            ref_pos (3,): Target position [x, y, z_d]
            ref_vel (3,): Target velocity [vx, vy, 0]
            ref_acc (3,): Target acceleration [ax, ay, 0]
            ref_yaw (float): Target yaw angle (facing flight direction)
        """
        ref_pos = np.zeros((3, self.N))
        ref_vel = np.zeros((3, self.N))
        ref_acc = np.zeros((3, self.N))
        ref_yaw = np.zeros((self.N))
        
        dist_to_target = np.linalg.norm(xy_pos - target_pos)
        if dist_to_target > 0.3:
            for i in range(self.N):
                grad, grad_norm = grad_phi_k(xy_pos, target_pos, self.Obst, self.k)
                u = -grad_norm * speed  # desired velocity direction scaled by speed
                # Euler integration
                xy_pos = xy_pos + u * self.dt
                xy_vel = u

                ref_pos[0:2, i] = xy_pos
                ref_pos[2, i] = self.z_d
                ref_vel[0:2, i] = xy_vel
                ref_vel[2, i] = 0.0
                if i > 0:
                    ref_acc[0:2, i] = (ref_vel[0:2, i] - ref_vel[0:2, i - 1]) / self.dt
                    ref_acc[2, i] = 0.0
                else:
                    ref_acc[:, i] = np.zeros(3)
                
                # Yaw angle aligned with velocity direction
                if np.linalg.norm(xy_vel) > 1e-3:
                    ref_yaw[i] = np.arctan2(xy_vel[1], xy_vel[0])
                else:
                    ref_yaw[i] = 0.0  # default yaw if no velocity

            return ref_pos[:, 1], ref_vel[:, 1], ref_acc[:, 1], ref_yaw[1]
        else:
            # If close to target, hold position
            return np.array([target_pos[0], target_pos[1], self.z_d]), np.zeros(3), np.zeros(3), 0.0


def construct_obst_from_xml(xml_path, world_radius = 5.5):
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except FileNotFoundError:
        print(f"Error: File {xml_path} not found.")
        return np.array([[0, 0, world_radius]])

    # Find the worldbody tag
    worldbody = root.find('worldbody')
    if worldbody is None:
        print("Error: No <worldbody> found in XML.")
        return np.array([[0, 0, world_radius]])

    inner_obstacles = []

    # Iterate over all geoms
    for geom in worldbody.findall('geom'):
        # We only treat cylinders as circular obstacles
        if geom.get('type') == 'cylinder':
            
            # 1. Extract Position [x, y, z]
            pos_str = geom.get('pos')
            if pos_str:
                pos = [float(x) for x in pos_str.split()]
                x_center = pos[0]
                y_center = pos[1]
            else:
                x_center, y_center = 0.0, 0.0

            # 2. Extract Radius
            # MuJoCo size for cylinder is "radius half_height"
            size_str = geom.get('size')
            if size_str:
                dims = [float(x) for x in size_str.split()]
                radius = dims[0] # The first number is radius
            else:
                radius = 0.1 # Default fallback

            # Add obstacle buffer? (Optional)
            # It's good practice to inflate the radius slightly by the drone's size
            radius += 0.05 

            inner_obstacles.append([x_center, y_center, radius])

    # Convert to numpy array
    inner_obstacles = np.array(inner_obstacles)

    # 3. Construct Row 0 (Outer Boundary)
    # The math requires the first row to be the "World" circle the drone must stay INSIDE.
    outer_boundary = np.array([[0.0, 0.0, world_radius]])

    # 4. Stack them: [Outer; Inner_1; Inner_2; ...]
    if len(inner_obstacles) > 0:
        Obst = np.vstack([outer_boundary, inner_obstacles])
    else:
        Obst = outer_boundary

    print(f"Constructed Obst Matrix with {len(inner_obstacles)} inner obstacles.")
    return Obst

def norm2_squared(x):
    #Calculate the squared Euclidean norm of a vector.
    return np.dot(x, x)

def beta_i(x,p_i,r_i):
    # internal circle obstacle implicit representation
    # x is the location, p_i is the center of the circle, r_i is the radius
    b = norm2_squared(x - p_i) - r_i**2
    if b <= 0:
        return 0.0
    else:
        return b
    
def beta_0(x,p_0,r_0):
    # outer circle obstacle implicit representation
    # x is the location, p_0 is the center of the circle, r_0 is the radius
    b = r_0**2 - norm2_squared(x - p_0)
    if b <= 0:
        return 0.0
    else:
        return b
    
def phi_k(x,p_t,Obst,k):
    x = np.asarray(x, dtype=np.float64)
    p_t = np.asarray(p_t, dtype=np.float64)
    m = Obst.shape[0] - 1  # number of inner obstacles
    #compute denominator value
    p_0 = Obst[0, :2]  # outer obstacle center
    r_0 = Obst[0, 2]  # outer obstacle radius
    beta = beta_0(x, p_0, r_0)
    for i in range(0, m):
        p_i = Obst[i + 1, :2]
        r_i = Obst[i + 1, 2]
        beta *= beta_i(x, p_i, r_i)
    d = (norm2_squared(x - p_t)**k + beta)**(1/k)
    gamma = norm2_squared(x - p_t)
    return gamma / d


def grad_phi_k(x, p_t, Obst, k):
    x = np.asarray(x, dtype=np.float64)
    p_t = np.asarray(p_t, dtype=np.float64)
    m = Obst.shape[0] - 1  # number of inner obstacles
    p_0 = Obst[0, :2]
    r_0 = Obst[0, 2]
    
    # compute beta
    beta = beta_0(x, p_0, r_0)
    for i in range(m):
        p_i = Obst[i + 1, :2]
        r_i = Obst[i + 1, 2]
        beta *= beta_i(x, p_i, r_i)
    
    d = (norm2_squared(x - p_t)**k + beta)**(1 / k)
    d_grad = grad_d(x, p_t, Obst, k)
    
    gamma = norm2_squared(x - p_t)
    grad = (2 * d * (x - p_t) - gamma * d_grad) / (d**2)
    
    grad_norm = np.linalg.norm(grad)
    grad_normalized = grad / grad_norm if grad_norm != 0 else grad
    
    return grad, grad_normalized    

def grad_d(x, p_t, Obst, k):
    x = np.asarray(x, dtype=np.float64)
    p_t = np.asarray(p_t, dtype=np.float64)
    m = Obst.shape[0] - 1  # number of inner obstacles
    
    # First term (i = 0)
    prod = -2 * x
    for j in range(m):
        p_j = Obst[j + 1, :2]
        r_j = Obst[j + 1, 2]
        prod *= beta_i(x, p_j, r_j)
    total_sum = prod

    # Inner loop for 1 <= i <= m
    for i in range(m):
        p_i = Obst[i + 1, :2]
        r_i = Obst[i + 1, 2]
        prod = 2 * (x - p_i)

        # j = 0 case (outer obstacle)
        p_j = Obst[0, :2]
        r_j = Obst[0, 2]
        prod *= beta_0(x, p_j, r_j)

        for j in range(m):
            if j != i:
                p_j = Obst[j + 1, :2]
                r_j = Obst[j + 1, 2]
                prod *= beta_i(x, p_j, r_j)

        total_sum += prod

    # Target term
    norm_term = np.linalg.norm(x - p_t)**(2 * k - 2)
    target_term = 2 * k * norm_term * (x - p_t)

    # Final gradient
    p_0 = Obst[0, :2]
    r_0 = Obst[0, 2]
    beta = beta_0(x, p_0, r_0)
    for i in range(m):
        p_i = Obst[i + 1, :2]
        r_i = Obst[i + 1, 2]
        beta *= beta_i(x, p_i, r_i)

    coeff = (1 / k) * (np.linalg.norm(x - p_t)**(2 * k) + beta)**((1 - k) / k)
    grad = coeff * (target_term + total_sum)

    return grad

def kinematic_navigation(t,x,x_t,Obst,k):
    grad,v = grad_phi_k(x, x_t, Obst, k)
    u = -v
    dxdt = u
    return dxdt

def dynamic_navigation(t,x,x_t,Obst,k,c):
    grad,grad_norm = grad_phi_k(x[0:2], x_t, Obst, k)
    u = -grad - c * x[2:4]  # damping term
    dxdt = np.zeros_like(x)
    # Kinematic model: dx/dt = v, dv/dt = u
    dxdt[0:2] = x[2:4]
    dxdt[2:4] = u
    return dxdt

def reach_goal_event(t,x,x_t,Obst,k,c=0.5):
    # Event function to detect when the robot reaches the goal
    dist = np.linalg.norm(x[0:2] - x_t)
    return dist-1e-4

reach_goal_event.terminal = True  # Stop the integration when the event is triggered
reach_goal_event.direction = 0  # Trigger the event in both directions

def plot_obstacles(Obst):
    m = Obst.shape[0] - 1
    ax = plt.gca()
    
    # Outer obstacle (usually world boundary)
    outer = Obst[0]
    outer_circle = plt.Circle(outer[:2], outer[2], edgecolor='k', facecolor='none', linewidth=2.0)
    ax.add_patch(outer_circle)
    
    # Inner obstacles
    for i in range(1, m + 1):
        obs = Obst[i]
        circle = plt.Circle(obs[:2], obs[2], edgecolor='k', facecolor=[0.5, 0.5, 0.5], linewidth=2.)
        ax.add_patch(circle)
        ax.text(obs[0] - 0.5 * obs[2], obs[1], f'$O_{{{i}}}$', fontsize=14)

    #ax.set_aspect('equal')
    #plt.grid(True)


def is_in_obstacle(x,Obst):
    m = Obst.shape[0] - 1  # number of inner obstacles
    p_0 = Obst[0, :2]
    r_0 = Obst[0, 2]
    if norm2_squared(x - p_0) >= r_0**2:
        return True  # outside the outer boundary
    for i in range(m):
        p_i = Obst[i + 1, :2]
        r_i = Obst[i + 1, 2]
        if norm2_squared(x - p_i) <= r_i**2:
            return True  # inside an inner obstacle
    return False  # in free space

def sample_start_and_target(num_agents,Obst,d_min = 1.0, d_agent = 0.3,is_seed = False):
    if is_seed:
        np.random.seed(42)
    x_s = np.zeros((num_agents, 2))
    x_t = np.zeros((num_agents, 2))

    xy_max = np.max(Obst[0, 2])
    i = 0 # first agent
    valid_start = False
    valid_target = False
    while valid_start is False or valid_target is False:
        if valid_start is False:
            start_i = np.array([np.random.uniform(-xy_max, xy_max), np.random.uniform(-xy_max, xy_max)])
        if valid_target is False:
            target_i = np.array([np.random.uniform(-xy_max, xy_max), np.random.uniform(-xy_max, xy_max)])
        #check validity
        if not is_in_obstacle(start_i,Obst):
            valid_start = True
        if not is_in_obstacle(target_i,Obst):
            if np.linalg.norm(target_i - start_i) >= d_min:
                valid_target = True
    x_s[i,:] = start_i
    x_t[i,:] = target_i
    
    for i in range(1,num_agents):#other agents
        valid_start = False
        valid_target = False
        while valid_start is False or valid_target is False:
            if valid_start is False:
                start_i = np.array([np.random.uniform(-xy_max, xy_max), np.random.uniform(-xy_max, xy_max)])
            if valid_target is False:
                target_i = np.array([np.random.uniform(-xy_max, xy_max), np.random.uniform(-xy_max, xy_max)])
            d = np.zeros((i,2))
            for j in range(i):
                d[j,0] = np.linalg.norm(start_i - x_s[j,:])
                d[j,1] = np.linalg.norm(target_i - x_t[j,:])
            #check validity
            if not is_in_obstacle(start_i,Obst):
                if np.min(d[:,0]) >= d_agent:
                    valid_start = True
            if not is_in_obstacle(target_i,Obst):
                if np.linalg.norm(target_i - start_i) >= d_min:
                    if np.min(d[:,1]) >= d_agent:
                        valid_target = True
        x_s[i,:] = start_i
        x_t[i,:] = target_i
    
    return x_s, x_t
            
    
