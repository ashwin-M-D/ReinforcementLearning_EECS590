import gymnasium as gym
from gymnasium import spaces

from shapely.geometry import Point, Polygon, LineString
from shapely.affinity import translate
import numpy as np
from copy import deepcopy
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as PlotPolygon


class DynamicObstacle:
    def __init__(self, start_pos, size, is_dynamic=False, dt=0.1, grid_size=100):
        self.pos = np.array(start_pos, dtype=np.float32)
        self.size = size
        self.is_dynamic = is_dynamic
        self.dt = dt
        self.grid_size = grid_size

        # Geometry
        half_size = size / 2.0
        self.shape_coords = np.array(
            [
                [-half_size, -half_size],
                [-half_size, half_size],
                [half_size, half_size],
                [half_size, -half_size],
            ]
        )
        self.poly = Polygon(self.shape_coords + self.pos)

        # Motion (Ornstein-Uhlenbeck Noise state)
        self.velocity = np.zeros(2)
        self.theta = 0.15  # Mean reversion
        self.sigma = 0.2  # Volatility
        self.mu = np.zeros(2)  # Mean velocity

        if self.is_dynamic:
            self.velocity = np.random.uniform(-0.5, 0.5, size=2)

    def step(self):
        if not self.is_dynamic:
            return

        # Apply OU Noise
        noise = np.random.normal(0, 1, size=2)
        dx = self.theta * (self.mu - self.velocity) * self.dt + self.sigma * noise
        self.velocity += dx

        # Update Position
        self.pos += self.velocity * self.dt

        # Bounce off walls
        for i in range(2):
            if self.pos[i] < 0 + self.size:
                self.pos[i] = 0 + self.size
                self.velocity[i] *= -1
            elif self.pos[i] > self.grid_size - self.size:
                self.pos[i] = self.grid_size - self.size
                self.velocity[i] *= -1

        # Update Polygon Geometry
        # Calculate the delta from the previous position
        dx = self.velocity[0] * self.dt
        dy = self.velocity[1] * self.dt
        self.poly = translate(self.poly, xoff=dx, yoff=dy)


class ShipNavEnv(gym.Env):

    metadata = {"render.modes": ["data", "human"]}

    def __init__(self, *args, **kwargs):
        super(ShipNavEnv, self).__init__()

        self.setEnvParams()

        self.reward_range = (-1000, 1000)

        # Action: [Throttle (-1, 1), Rudder Angle (-1, 1)]
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float64),
            high=np.array([1.0, 1.0], dtype=np.float64),
            dtype=np.float64,
        )

        # Observation Space:
        # [LiDAR (32), RelTarget (2), SurgeVel (1), SwayVel (1), YawRate (1), Heading (1), ShipPos (2)]
        self.lidar_dim = self.num_beams
        obs_dim = self.lidar_dim + 2 + 3 + 1 + 2

        low_obs = -np.inf * np.ones(obs_dim)
        high_obs = np.inf * np.ones(obs_dim)

        self.observation_space = spaces.Box(
            low=low_obs, high=high_obs, dtype=np.float64
        )

    def setEnvParams(self):

        self.current_step = 0
        self.max_steps = 1500

        self.gridsize = 100

        # Dimensions: 2.4m Diameter USV
        self.agentSize = 1.2  # Radius

        # Mass Properties (50kg USV)
        self.mass = 50.0
        self.inertia = 20.0  # Rotational Inertia

        # Drag Coefficients (Quadratic: F = -C * v * |v|)
        # Tuned so max speed is approx 3.0 m/s with max thrust
        self.drag_surge = 10.0  # Forward drag
        self.drag_sway = 40.0  # Sideways drag (Keel resistance)
        self.drag_yaw = 20.0  # Rotational drag

        # Actuator Limits
        self.max_thrust = 100.0  # Newtons
        self.max_torque = 20.0  # N*m

        self.targetSize = 2.0

        self.numObstacles_max = 20
        self.numObstacles_min = 10
        self.maxObstacleSize = 4.0
        self.dynamic_ratio = 0.5

        self.timestep = 0.1  # dt

        # LiDAR Parameters
        self.lidar_range = 25.0
        self.lidar_fov = 180
        self.num_beams = 32
        self.lidar_noise_std = 0.1

    def reset(self, seed=None, num_obstacles=None):
        super().reset(seed=seed)
        self.current_step = 0

        # Physics State Initialization [u, v, r]
        self.velocity_local = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        # Random Start and Target
        # Ensure they are far apart
        dist = 0
        while dist < self.gridsize * 0.5:
            self.startPoint = np.random.rand(2) * (self.gridsize - 5) + 2.5
            self.target = np.random.rand(2) * (self.gridsize - 5) + 2.5
            dist = np.linalg.norm(self.startPoint - self.target)

        # Initialize Obstacles (Non-Overlapping Logic)
        self.obstacles = []

        # We need a safeguard to prevent infinite loops if the grid is too crowded
        max_attempts_per_obs = 100

        if num_obstacles is not None:
            self.numObstacles = num_obstacles
        else:
            self.numObstacles = np.random.randint(
                self.numObstacles_min, self.numObstacles_max + 1
            )

        for _ in range(self.numObstacles):
            valid = False
            attempts = 0

            while not valid and attempts < max_attempts_per_obs:
                attempts += 1

                # Generate random position and size
                pos = np.random.rand(2) * self.gridsize
                size = np.random.uniform(2.0, self.maxObstacleSize)

                # Create a temporary candidate obstacle to check geometry
                is_dyn = np.random.rand() < self.dynamic_ratio
                candidate_obs = DynamicObstacle(
                    pos,
                    size,
                    is_dynamic=is_dyn,
                    dt=self.timestep,
                    grid_size=self.gridsize,
                )

                # Check 1: Distance from Start and Target (Keep clear zone)
                # We add a buffer of 5m so the ship doesn't spawn trapped
                if (np.linalg.norm(pos - self.startPoint) < 10) or (
                    np.linalg.norm(pos - self.target) < 10
                ):
                    continue

                # Check 2: Overlap with EXISTING obstacles
                overlap_found = False
                for existing_obs in self.obstacles:
                    # buffer(1.0) adds a 1-meter safety margin so they don't touch
                    if candidate_obs.poly.intersects(existing_obs.poly.buffer(1.0)):
                        overlap_found = True
                        break

                if not overlap_found:
                    self.obstacles.append(candidate_obs)
                    valid = True

        self.shipPos = deepcopy(self.startPoint)

        # Point towards target initially
        self.heading = self.getTargetHeading()
        self.pathTaken = [deepcopy(self.shipPos)]
        self.prevDistancetoTarget = self.getDistanceToTarget()

        return self.get_observation(), {}

    def step(self, action):
        self.current_step += 1

        # Update Physics (Ship)
        self.update_ship_physics(action)

        # Update Physics (Obstacles)
        for obs in self.obstacles:
            obs.step()

        # Calculate Reward
        reward = self.calculate_reward_PI(action)

        # Check Termination
        terminated, truncated = self.check_termination()

        # Get Observation
        observation = self.get_observation()

        # Speed for info is magnitude of velocity vector
        current_speed = np.linalg.norm(self.velocity_local[:2])

        info = {
            "step": self.current_step,
            "speed": current_speed,
            "heading": self.heading,
            "distance_to_target": self.getDistanceToTarget(),
        }

        return observation, reward, terminated, truncated, info

    def get_observation(self):
        lidar_scan = self.getLidarReadings()
        rel_target = self.target - self.shipPos

        # Normalize pos to roughly [-1, 1] range for neural network stability
        # Assuming grid size 100
        norm_pos = self.shipPos / self.gridsize

        # Obervation now includes full dynamic state: [u, v, r]
        # This helps the agent learn drift and inertia
        obs = np.hstack(
            [
                lidar_scan,
                rel_target,
                self.velocity_local,
                [self.heading],
                norm_pos,
            ]  # [u, v, r] + norm_pos
        )

        return obs.astype(np.float32)

    def getLidarReadings(self):
        start_angle = self.heading - (self.lidar_fov / 2)
        ray_angles = np.linspace(
            np.radians(start_angle),
            np.radians(start_angle + self.lidar_fov),
            self.num_beams,
        )

        readings = []
        ship_point = Point(self.shipPos)

        # FAST BROAD-PHASE: Pure NumPy Euclidean distance to obstacle centers
        ship_pos_arr = np.array(self.shipPos)
        nearby_obstacles = []

        for o in self.obstacles:
            # We add o.size (the bounding radius) to the lidar range to ensure we don't miss edges
            if np.linalg.norm(ship_pos_arr - o.pos) <= (self.lidar_range + o.size):
                nearby_obstacles.append(o.poly)

        for angle in ray_angles:
            end_x = self.shipPos[0] + self.lidar_range * np.cos(angle)
            end_y = self.shipPos[1] + self.lidar_range * np.sin(angle)
            ray = LineString([self.shipPos, (end_x, end_y)])
            min_dist = self.lidar_range

            for poly in nearby_obstacles:
                if ray.intersects(poly):
                    intersection = ray.intersection(poly)
                    if intersection.geom_type == "Point":
                        d = ship_point.distance(intersection)
                    elif intersection.geom_type == "MultiPoint":
                        d = min([ship_point.distance(p) for p in intersection.geoms])
                    else:
                        d = ship_point.distance(intersection)

                    if d < min_dist:
                        min_dist = d

            noise = np.random.normal(0, self.lidar_noise_std)
            readings.append(np.clip(min_dist + noise, 0, self.lidar_range))

        return np.array(readings, dtype=np.float32)

    def update_ship_physics(self, action):
        # Action is normalized [-1, 1]
        throttle_cmd = float(np.clip(action[0], -1, 1))
        steering_cmd = float(np.clip(action[1], -1, 1))

        # Calculate Forces (Input)
        thrust = throttle_cmd * self.max_thrust
        torque = steering_cmd * self.max_torque

        # Get Current State [Surge, Sway, YawRate]
        u, v, r = self.velocity_local

        # Calculate Drag Forces (Quadratic)
        # Sign(v) * v^2 preserves direction
        fd_u = -self.drag_surge * u * abs(u)
        fd_v = -self.drag_sway * v * abs(v)
        fd_r = -self.drag_yaw * r * abs(r)

        # Calculate Accelerations (F = ma)
        du = (thrust + fd_u) / self.mass
        dv = (fd_v) / self.mass
        dr = (torque + fd_r) / self.inertia

        # Integration (Euler)
        u += du * self.timestep
        v += dv * self.timestep
        r += dr * self.timestep

        self.velocity_local = np.array([u, v, r])

        # Global Kinematics
        # Update Heading
        self.heading += np.degrees(r * self.timestep)
        self.heading = ((self.heading + 180) % 360) - 180

        # Convert Local Vel to Global Pos
        rad_heading = np.radians(self.heading)
        c, s = np.cos(rad_heading), np.sin(rad_heading)

        # Rotation Matrix
        v_global_x = u * c - v * s
        v_global_y = u * s + v * c

        self.shipPos[0] += v_global_x * self.timestep
        self.shipPos[1] += v_global_y * self.timestep

        # Clip to grid
        self.shipPos = np.clip(self.shipPos, 0, self.gridsize)
        self.pathTaken.append(deepcopy(self.shipPos))

    def calculate_reward(self):
        dist = self.getDistanceToTarget()
        reward = self.prevDistancetoTarget - dist
        self.prevDistancetoTarget = dist

        if self.check_collision():
            reward -= 100
        if dist < self.targetSize:
            reward += 100

        return reward

    def calculate_reward_PI(self, action):
        # Progress Reward (Scaled up)
        dist = self.getDistanceToTarget()
        r_progress = (self.prevDistancetoTarget - dist) * 10.0
        if r_progress < 0:
            r_progress = 2 * r_progress
        self.prevDistancetoTarget = dist

        # Heading Alignment Reward
        target_heading = self.getTargetHeading()
        angle_diff = np.radians((self.heading - target_heading + 180) % 360 - 180)
        r_heading = (
            np.cos(angle_diff) - 1
        ) * 2.0  # Strong incentive to look at the target

        # Efficiency Penalty (Sway and Yaw)
        u, v, r = self.velocity_local
        r_efficiency = -0.2 * abs(v) - 0.1 * abs(r)
        if u < 0:  # Penalize going backwards
            r_efficiency -= 0.1 * abs(u)

        # Safety Penalty
        # Only apply speed penalties if dangerously close to an obstacle (< 5 meters)
        min_lidar = self.getLidarReadings().min()
        if min_lidar < 5.0:
            speed = np.sqrt(u**2 + v**2)
            # Proximity factor: 0 at 5m distance, 1 at 0m distance
            proximity_factor = 1.0 - (min_lidar / 5.0)
            r_safety = -1.0 * speed * proximity_factor
        else:
            r_safety = 0.0

        # Sparse Events
        r_event = 0
        if self.check_collision():
            r_event = -200.0
        elif dist < self.targetSize:
            r_event = 1000.0

        # Control Effort
        r_control = -0.05 * np.sum(np.square(action))

        total_reward = (
            r_progress + r_heading + r_efficiency + r_safety + r_event + r_control
        )
        return float(total_reward)

    def check_collision(self):
        # Boundary Check
        if np.any(self.shipPos <= 0.5) or np.any(self.shipPos >= self.gridsize - 0.5):
            return True

        ship_point = Point(self.shipPos)

        for obs in self.obstacles:
            # Broad-Phase Bounding Circle Check (Fast)
            # If the distance between centers is greater than their combined radii, a collision is impossible.
            dist_to_center = np.linalg.norm(self.shipPos - obs.pos)
            if dist_to_center > (
                self.agentSize + obs.size * 0.707
            ):  # 0.707 roughly accounts for square corners
                continue

            # Narrow-Phase Exact Polygon Check
            if ship_point.distance(obs.poly) < self.agentSize:
                return True

        return False

    def check_termination(self):
        terminated = False
        truncated = False
        dist = self.getDistanceToTarget()

        # Goal Reached
        if dist < self.targetSize:
            terminated = True

        # Collision
        if self.check_collision():
            terminated = True

        # Max Steps Reached
        if self.current_step >= self.max_steps:
            truncated = True

        return terminated, truncated

    def getDistanceToTarget(self):
        return np.linalg.norm(self.shipPos - self.target)

    def getTargetHeading(self):
        dx = self.target[0] - self.shipPos[0]
        dy = self.target[1] - self.shipPos[1]
        return np.degrees(np.arctan2(dy, dx))

    def render(self, mode="human"):
        if mode == "human":
            plt.clf()
            ax = plt.gca()
            ax.set_xlim(0, self.gridsize)
            ax.set_ylim(0, self.gridsize)
            ax.set_aspect("equal")

            # Draw Obstacles
            for obs in self.obstacles:
                color = "red" if obs.is_dynamic else "black"
                poly = PlotPolygon(
                    list(obs.poly.exterior.coords), color=color, alpha=0.5
                )
                ax.add_patch(poly)

            # Draw Ship
            # Hitbox (Circle)
            hitbox = plt.Circle(
                self.shipPos, self.agentSize, color="blue", alpha=0.2, linestyle="--"
            )
            ax.add_patch(hitbox)

            # Orientation (Triangle)
            rad = np.radians(self.heading)
            vis_size = self.agentSize * 1.2
            v1 = (
                self.shipPos[0] + vis_size * np.cos(rad),
                self.shipPos[1] + vis_size * np.sin(rad),
            )
            v2 = (
                self.shipPos[0] + vis_size * np.cos(rad + 2.5),
                self.shipPos[1] + vis_size * np.sin(rad + 2.5),
            )
            v3 = (
                self.shipPos[0] + vis_size * np.cos(rad - 2.5),
                self.shipPos[1] + vis_size * np.sin(rad - 2.5),
            )
            ship_shape = PlotPolygon([v1, v2, v3], color="blue", alpha=1.0)
            ax.add_patch(ship_shape)

            # Draw Target
            target = plt.Circle(self.target, self.targetSize, color="green", alpha=0.6)
            ax.add_patch(target)

            # Path
            path = np.array(self.pathTaken)
            if len(path) > 1:
                plt.plot(path[:, 0], path[:, 1], color="blue", linestyle=":", alpha=0.5)

            # LiDAR Rays
            lidar_dists = self.getLidarReadings()
            start_angle = self.heading - (self.lidar_fov / 2)
            angle_inc = self.lidar_fov / (self.num_beams - 1)
            for i, dist in enumerate(lidar_dists):
                if dist < self.lidar_range:
                    angle = np.radians(start_angle + i * angle_inc)
                    ex = self.shipPos[0] + dist * np.cos(angle)
                    ey = self.shipPos[1] + dist * np.sin(angle)
                    plt.plot(
                        [self.shipPos[0], ex],
                        [self.shipPos[1], ey],
                        color="orange",
                        linewidth=0.5,
                        alpha=0.3,
                    )

            plt.pause(0.01)
