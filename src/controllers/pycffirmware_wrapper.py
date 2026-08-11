import sys
import math
import numpy as np
from pathlib import Path

# Add pycffirmware to path
pycffirmware_path = str(Path(__file__).resolve().parents[2] / 'third_party' / 'pycffirmware' / 'wrapper')
sys.path.append(pycffirmware_path)

try:
    import pycffirmware as fw
except ImportError:
    print("Warning: pycffirmware not found. SITL Mellinger controller will not work.")
    fw = None

class PycffirmwareWrapper:
    def __init__(self, dt=0.01):
        if fw is None:
            raise RuntimeError("pycffirmware is not available.")
        
        fw.controllerMellingerInit()
        
        self.control = fw.control_t()
        self.setpoint = fw.setpoint_t()
        self.sensors = fw.sensorData_t()
        self.state = fw.state_t()
        self.tick = 0
        self.dt = dt
        self.dt_ms = int(dt * 1000)
        
        # Mellinger specific constants
        # By default crazyflie thrust is mapped 0-65535.
        # We will extract the actual thrust and torques or directly compute RPM if we use a mixer.
        # Crazyflie mass is roughly 27g. Mellinger controller has mass set internally in its params, 
        # but the wrapper outputs normalized thrust (0-65535).
        # A simple mixer for quadX converts thrust, roll, pitch, yaw to motor PWM/RPM.
        
    def compute_rpms(self, current_state, target_pos, target_vel, target_acc, target_yaw=0.0):
        """
        current_state: [x, y, z, qx, qy, qz, qw, vx, vy, vz, wx, wy, wz] (from PyBullet Drones standard)
        target_pos: [x, y, z]
        target_vel: [vx, vy, vz]
        target_acc: [ax, ay, az]
        """
        # 1. Parse PyBullet 20-element state array
        pos = current_state[0:3]
        quat_xyzw = current_state[3:7]
        rpy = current_state[7:10]
        vel = current_state[10:13]
        ang_vel_world = current_state[13:16]
        
        # Populate state_t
        self.state.position.x = pos[0]
        self.state.position.y = pos[1]
        self.state.position.z = pos[2]
        
        self.state.velocity.x = vel[0]
        self.state.velocity.y = vel[1]
        self.state.velocity.z = vel[2]
        
        # PyBullet provides RPY directly
        self.state.attitude.roll = math.degrees(rpy[0])
        self.state.attitude.pitch = -math.degrees(rpy[1]) # pycffirmware pitch is inverted
        self.state.attitude.yaw = math.degrees(rpy[2])
        
        # 2. Populate setpoint_t
        self.setpoint.position.x = target_pos[0]
        self.setpoint.position.y = target_pos[1]
        self.setpoint.position.z = target_pos[2]
        
        self.setpoint.velocity.x = target_vel[0]
        self.setpoint.velocity.y = target_vel[1]
        self.setpoint.velocity.z = target_vel[2]
        
        self.setpoint.acceleration.x = target_acc[0]
        self.setpoint.acceleration.y = target_acc[1]
        self.setpoint.acceleration.z = target_acc[2]
        
        self.setpoint.attitude.yaw = target_yaw
        
        # Set modes
        self.setpoint.mode.x = fw.modeAbs
        self.setpoint.mode.y = fw.modeAbs
        self.setpoint.mode.z = fw.modeAbs
        self.setpoint.mode.quat = fw.modeDisable
        self.setpoint.mode.roll = fw.modeDisable
        self.setpoint.mode.pitch = fw.modeDisable
        self.setpoint.mode.yaw = fw.modeAbs
        
        # 3. Populate sensors_t (used for gyro in Mellinger)
        # Convert PyBullet's world-frame angular velocity to body-frame
        import pybullet as p
        R_flat = p.getMatrixFromQuaternion(quat_xyzw)
        R = np.array(R_flat).reshape((3, 3))
        ang_vel_body = R.T @ ang_vel_world
        
        self.sensors.gyro.x = math.degrees(ang_vel_body[0])
        self.sensors.gyro.y = math.degrees(ang_vel_body[1])
        self.sensors.gyro.z = math.degrees(ang_vel_body[2])
        
        # 4. Call Controller
        fw.controllerMellinger(self.control, self.setpoint, self.sensors, self.state, self.tick)
        self.tick += self.dt_ms
        
        # 5. Extract control and map to RPM
        # Mellinger outputs thrust (0-65535) and roll/pitch/yaw in -32768 to 32767
        thrust = self.control.thrust
        roll_cmd = self.control.roll
        pitch_cmd = self.control.pitch
        yaw_cmd = self.control.yaw
        
        # Standard Crazyflie power distribution
        m1 = np.clip(thrust - roll_cmd / 2.0 + pitch_cmd / 2.0 + yaw_cmd, 0, 65535)
        m2 = np.clip(thrust - roll_cmd / 2.0 - pitch_cmd / 2.0 - yaw_cmd, 0, 65535)
        m3 = np.clip(thrust + roll_cmd / 2.0 - pitch_cmd / 2.0 + yaw_cmd, 0, 65535)
        m4 = np.clip(thrust + roll_cmd / 2.0 + pitch_cmd / 2.0 - yaw_cmd, 0, 65535)
        
        # Convert PWM (0-65535) to RPM using calibrated square root mapping.
        # The Mellinger controller outputs exactly 34962 for hover feedforward.
        # PyBullet requires exactly 14450 RPM to hover (m=0.027, kf=3.16e-10).
        # We map m_i -> RPM_i such that m_i=34962 -> RPM_i=14450.
        
        # Helper function for safe square root mapping
        def pwm_to_rpm(m):
            return np.sqrt(np.clip(m / 34962.0, 0, None)) * 14450.0
            
        rpm_m1 = pwm_to_rpm(m1)
        rpm_m2 = pwm_to_rpm(m2)
        rpm_m3 = pwm_to_rpm(m3)
        rpm_m4 = pwm_to_rpm(m4)
        
        # PyBullet CF2X motor mapping:
        # 0: Front-left
        # 1: Back-right
        # 2: Front-right
        # 3: Back-left
        # Crazyflie firmware mapping:
        # m1: back-right
        # m2: front-right
        # m3: front-left
        # m4: back-left
        rpms = np.array([rpm_m3, rpm_m1, rpm_m2, rpm_m4])
        
        return rpms.reshape(1, 4)

    def compute_rpms_from_acc(self, current_state, target_acc, target_yaw=0.0):
        """
        Bypasses the Mellinger inner-loop PID entirely. 
        Uses the DroneAccelerationController algebraic solver to find T and tau,
        and directly translates those to PyBullet motor RPMs.
        """
        import sys
        from pathlib import Path
        src_path = str(Path(__file__).resolve().parents[2])
        if src_path not in sys.path:
            sys.path.append(src_path)
            
        from src.controllers.drone_controller import DroneAccelerationController
        
        # 1. Construct the 18-element state vector for DroneAccelerationController
        # current_state: [x, y, z, qx, qy, qz, qw, vx, vy, vz, wx, wy, wz]
        pos = current_state[0:3]
        quat_xyzw = current_state[3:7]
        v = current_state[10:13]
        ang_vel_world = current_state[13:16]
        
        import pybullet as p
        R_flat = p.getMatrixFromQuaternion(quat_xyzw)
        R = np.array(R_flat).reshape((3, 3))
        ang_vel_body = R.T @ ang_vel_world
        
        state_18 = np.zeros(18)
        state_18[0:3] = pos
        state_18[3:6] = v
        state_18[6:15] = R.flatten()
        state_18[15:18] = ang_vel_body
        
        if not hasattr(self, 'acc_controller'):
            self.acc_controller = DroneAccelerationController(k_R=np.zeros(3), k_w=np.zeros(3)) # We only need it for F_des and R_d
            from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
            from gym_pybullet_drones.utils.enums import DroneModel
            self.pid = DSLPIDControl(drone_model=DroneModel.CF2X)
            
        u = self.acc_controller.compute_control(state_18, target_acc, target_yaw)
        T = u[0]
        
        # We need the target rotation matrix R_d computed by the controller
        # Re-compute R_d algebraically here:
        m = 0.027
        g = 9.81
        e3 = np.array([0,0,1])
        F_des = m*g*e3 + m*target_acc
        
        F_des_norm = np.linalg.norm(F_des)
        if F_des_norm < 1e-6:
            b3_d = np.array([0,0,1])
        else:
            b3_d = F_des / F_des_norm
            
        b1_c = np.array([np.cos(target_yaw), np.sin(target_yaw), 0])
        b2_d = np.cross(b3_d, b1_c)
        if np.linalg.norm(b2_d) < 1e-6:
            b2_d = R @ np.array([0,1,0])
        else:
            b2_d /= np.linalg.norm(b2_d)
            
        b1_d = np.cross(b2_d, b3_d)
        R_d = np.column_stack((b1_d, b2_d, b3_d))
        
        from scipy.spatial.transform import Rotation
        target_euler = Rotation.from_matrix(R_d).as_euler('XYZ', degrees=False)
        
        # Convert T (Newtons) to PID thrust units (PWM equivalent)
        # In DSLPIDControl, thrust is passed to _dslPIDAttitudeControl.
        # Wait, _dslPIDAttitudeControl expects `thrust` which is computed via:
        # scalar_thrust = T
        # thrust_pwm = (math.sqrt(scalar_thrust / (4*self.pid.KF)) - self.pid.PWM2RPM_CONST) / self.pid.PWM2RPM_SCALE
        scalar_thrust = max(0.0, T)
        thrust_pwm = (math.sqrt(scalar_thrust / (4*self.pid.KF)) - self.pid.PWM2RPM_CONST) / self.pid.PWM2RPM_SCALE
        
        # Call the Attitude PID
        rpms = self.pid._dslPIDAttitudeControl(control_timestep=self.dt, 
                                               thrust=thrust_pwm,
                                               cur_quat=quat_xyzw,
                                               target_euler=target_euler,
                                               target_rpy_rates=np.zeros(3))
        
        return rpms.reshape(1, 4)
