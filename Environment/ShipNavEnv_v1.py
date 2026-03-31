import gymnasium as gym
from gymnasium import spaces

from shapely.geometry import Point, Polygon as Polyshape
from shapely.ops import nearest_points

import numpy as np
import itertools
from copy import deepcopy
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon


class ShipNavEnv(gym.Env):

    metadata = {"render.modes": ["data", "human"]}

    def __init__(self, *args, **kwargs):
        super(ShipNavEnv, self).__init__()
        
        self.setEnvParams()

        self.reward_range = (
            -1000,
            1000,
        )  # This is a default value. The rewards are not clipped to be within this value in this environment

        self.action_space = spaces.Box(
            low=np.array([-self.maxTrottle, -self.maxRudderAngle], dtype=np.float32),
            high=np.array([self.maxTrottle, self.maxRudderAngle], dtype=np.float32),
            dtype=np.float32,
        )  # [Throttle, RudderAngle]

        low_obs = np.hstack(
            (
                np.zeros(
                    self.numVisibleObstacles * 2
                ),  # positions of visible obstacles
                np.zeros(2),  # Position of Target
                np.zeros(2),  # Current Position of ship
                np.ones(1) * -180,  # Current Heading
                np.ones(1) * -1 * self.maxAngSpeed,  # Current angular speed
                np.zeros(1),  # Current Speed
                np.ones(1) * -180,  # Ocean Currents Direction
                np.zeros(1),  # Ocean Currents Speed
            ),
            dtype=np.float32,
        )
        high_obs = np.hstack(
            (
                np.ones(self.numVisibleObstacles * 2)
                * self.gridsize,  # positions of visible obstacles
                np.ones(2) * self.gridsize,  # Position of Target
                np.ones(2) * self.gridsize,  # Current Position of ship
                np.ones(1) * 180,  # Current Heading
                np.ones(1) * self.maxAngSpeed,  # Current angular speed
                np.ones(1) * self.maxSpeed,  # Current Speed
                np.ones(1) * 180,  # Ocean Currents Direction
                np.ones(1) * self.maxOceanSpeed,  # Ocean Currents Speed
            ),
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(
            low=low_obs, high=high_obs, dtype=np.float32
        )

        self.env_params = {
            "gridsize": self.gridsize,
            "max_steps": self.max_steps,
        }

    def setEnvParams(self):

        self.current_step = 0
        self.max_steps = 1000

        self.gridsize = 30

        self.maxRudderAngle = 1
        self.maxTrottle = 1

        self.DefaultNumObstacles = 15
        self.maxObstaceSize = 3
        self.numVisibleObstacles = 5

        self.DefaultStartPoint = [1, 1]
        self.DefaultTarget = [self.gridsize - 1, self.gridsize - 1]

        self.timestep = 1.0  # Each decision is made every n sec

        self.acceleration = 0.8  # acceleration or deceleration is 0.8m/s/s
        self.angularA = 20  # angular acceleration or deceleration is 20 deg/s/s

        self.maxSpeed = 1
        self.minSpeed = 0.3
        self.maxAngSpeed = 20
        self.limitheading = 45
        self.obstacles = []
        self.polypoints = []

        self.maxOceanSpeed = 0.3

        self.agentSize = 0.3  # diameter of agent
        self.targetSize = 2  # diameter of target

    # Call this function at the start of each iteration to get the first observation and reset the environment.
    def reset(self, obstacles=[], numObstacles=None, startpoint=None, target=None):
        self.current_step = 0

        self.OceanSpeed = np.random.rand(1) * self.maxOceanSpeed

        self.OceanDirection = (np.random.rand(1) * 360) - 180

        flip = np.random.rand(1)

        if startpoint == None:
            if flip > 0.7:
                self.startPoint = np.random.rand(2)
                self.startPoint[0] = 1 + self.startPoint[0] * (self.gridsize - 1)
                self.startPoint[1] = 1 + self.startPoint[1] * (self.gridsize - 1)
            else:
                self.startPoint = deepcopy(self.DefaultStartPoint)
        else:
            self.startPoint = startpoint

        if target == None:
            if flip < 0.7:
                self.target = self.DefaultTarget
            else:
                d_temp = 0
                count = 0
                while d_temp <= self.gridsize and count <= 50:
                    t = np.random.rand(2)
                    t[0] = 1 + t[0] * (self.gridsize - 1)
                    t[1] = 1 + t[1] * (self.gridsize - 1)
                    if d_temp < np.linalg.norm(self.startPoint - t):
                        d_temp = np.linalg.norm(self.startPoint - t)
                        self.target = t
                    count = count + 1
        else:
            self.target = target

        if obstacles == []:
            self.obstacles = []
            self.polypoints = []
            if numObstacles == None:
                self.numObstacles = deepcopy(self.DefaultNumObstacles)
            else:
                self.numObstacles = numObstacles
            # self.obstacles = np.round((np.random.rand(self.numObstacles,2)*(np.array(self.gridsize))),2)
            points = np.arange(
                1, self.gridsize - self.maxObstaceSize - 1, self.maxObstaceSize + 0.5
            )
            points = np.array(list(itertools.product(points, points)))
            final_points = []
            for point in points:
                dist_target = np.linalg.norm(self.target - point)
                dist_start = np.linalg.norm(self.startPoint - point)
                if dist_start >= 6 and dist_target >= 6:
                    final_points.append(point)

            final_points = np.array(final_points)
            self.numObstacles = min(self.numObstacles, len(final_points))
            points_i = np.random.choice(
                np.arange(len(final_points)), self.numObstacles, replace=False
            )
            points = final_points[points_i]
            for i in range(self.numObstacles):
                r1 = np.random.rand() * (self.maxObstaceSize - 0.5) + 0.5
                r2 = np.random.rand() * (self.maxObstaceSize - 0.5) + 0.5
                p_temp = np.array(
                    [
                        [points[i][0], points[i][1]],
                        [points[i][0], points[i][1] + r2],
                        [points[i][0] + r1, points[i][1] + r2],
                        [points[i][0] + r1, points[i][1]],
                    ]
                )
                self.polypoints.append(p_temp)
                self.obstacles.append(Polyshape(self.polypoints[i]))
        else:
            self.numObstacles = len(obstacles)
            self.obstacles = obstacles
            self.polypoints = []
            for obstacle in obstacles:
                self.polypoints.append(list(obstacle.exterior.coords)[:-1])

        self.polypoints = np.array(self.polypoints)
        self.shipPos = deepcopy(self.startPoint)

        self.initialHeading = self.getTargetHeading()

        self.pathTaken = np.array([self.shipPos])
        self.speed = 0
        self.angularSpeed = 0
        self.heading = deepcopy(self.initialHeading)

        visibleObstacles = self.getVisibleObstacles()

        self.distancetoTarget = self.getDistanceToTarget()
        self.OlddistancetoTarget = deepcopy(self.distancetoTarget)
        self.initialDistancetoTarget = deepcopy(self.distancetoTarget)
        self.movingCounter = 0

        obs = np.hstack(
            (
                np.array(visibleObstacles).flatten(),
                self.target,
                self.startPoint,
                self.heading,
                self.angularSpeed,
                self.speed,
                self.OceanDirection,
                self.OceanSpeed,
            )
        )

        return (obs, {})

    # Call this function with the action as arguments to get the reward for the action, update the environment and get the next observation
    def step(self, action):

        self.current_step += 1

        self.update_env(action)

        reward = self.reward()

        done1, done2 = self.doneness()

        visibleObstacles = self.getVisibleObstacles()

        obs = np.hstack(
            (
                np.array(visibleObstacles).flatten(),
                self.target,
                self.shipPos,
                self.heading,
                self.angularSpeed,
                self.speed,
                self.OceanSpeed,
                self.OceanDirection,
            )
        )

        return (
            obs,
            reward,
            done1,
            done2,
            {
                "step": self.current_step,
                "obs": obs,
                "previousAction": action,
                "reward": reward,
                "speed": self.speed,
                "Heading": self.heading,
                "angularSpeed": self.angularSpeed,
                "Position": self.shipPos,
                "obstacles": self.obstacles,
                "StartPoint": self.startPoint,
                "Target": self.target,
                "OceanCurrentSpeed:": self.OceanSpeed,
                "OceanCurrentDirection": self.OceanDirection,
            },
        )

    # Render Function for non notebook run
    def render(self, mode="human", saveAnim=False, logDir=".", modelName="model"):
        if mode == "data":
            print("Step: ", self.current_step)
            print("Ship Pos: ", self.shipPos)
            print("Target: ", self.target)
            print("Path Taken: ", self.pathTaken)
            print()
        if mode == "human":
            plt.clf()
            plt.title("Unmanned Ship Tracker step: " + str(self.current_step))
            plt.xlabel("X / m")
            plt.ylabel("Y / m")

            # plt.scatter(self.obstacles[:,0], self.obstacles[:,1], color='black',label='Obstacles')
            for p in self.polypoints:
                poly = Polygon(p)
                plt.gca().add_patch(poly)
            plt.scatter(self.target[0], self.target[1], color="green", label="Target")
            plt.scatter(
                self.startPoint[0], self.startPoint[1], color="red", label="Start"
            )

            plt.plot(
                self.pathTaken[:, 0], self.pathTaken[:, 1], color="blue", label="Path"
            )

            plt.grid()
            plt.legend()
            if saveAnim:
                figName = logDir + "/fig/"+modelName+ "_" + str(self.current_step)
                plt.savefig(figName)
            
            plt.show(block=False)
            plt.pause(0.1)

    # Returns the coordinates of the n closest obstacles to the ship
    def getVisibleObstacles(self):
        _, closest_points, _ = self.getDistanceToObstacles()
        return closest_points[0 : self.numVisibleObstacles]

    # Returns the distance from the ship to all obstacles
    def getDistanceToObstacles(self):
        # temp = (self.obstacles-self.shipPos)**2
        # distance_to_obstacles = np.sqrt((temp[:,0])+(temp[:,1])) - (self.agentSize+self.obstacleSize)*0.5
        distance_to_obstacles = []
        closest_points = []
        centroids = []
        point = Point(self.shipPos)
        for obstacle in self.obstacles:
            distance_to_obstacles.append(point.distance(obstacle))
            p_, _ = nearest_points(obstacle, point)
            if point.distance(obstacle) == 0:
                p_ = Point(self.shipPos)
            closest_points.append([p_.x, p_.y])
            centroid = obstacle.centroid
            centroids.append([centroid.coords[0][0], centroid.coords[0][1]])
        distance_to_obstacles = np.array(distance_to_obstacles) - self.agentSize
        distance_to_obstacles = np.maximum(distance_to_obstacles, 0.0)
        closest_points = np.array(closest_points)
        centroids = np.array(centroids)
        inds = distance_to_obstacles.argsort()
        distance_to_obstacles = distance_to_obstacles[inds]
        closest_points = closest_points[inds]
        centroids = centroids[inds]
        return distance_to_obstacles, closest_points, centroids

    # Returns the distance to the target from the current position
    def getDistanceToTarget(self):
        dist = (
            np.linalg.norm(np.array(self.shipPos) - np.array(self.target))
            - (self.agentSize + self.targetSize) * 0.5
        )
        return dist

    # Returns the heading that would result in a straight line path the the target from the current positon
    def getTargetHeading(self):
        targetHeading = (
            np.arctan2(
                self.target[1] - self.shipPos[1], self.target[0] - self.shipPos[0]
            )
            * 180
            / np.pi
        )
        return targetHeading

    # Makes an angle be in the range of -180 to 180
    def getAnglesToRange(self, angle):
        retAng = ((angle + 180) % 360) - 180
        return retAng

    # This method updates the invorment based on the actions provided by the agent
    def update_env(self, action):
        OldshipPos = deepcopy(self.shipPos)
        OldSpeed = deepcopy(self.speed)
        OldAngularSpeed = deepcopy(self.angularSpeed)
        OldHeading = deepcopy(self.heading)
        self.OlddistancetoTarget = self.getDistanceToTarget()

        throttle = action[0]
        rudderAngle = action[1]

        # Clip the actions if not done by the agent
        if throttle < -self.maxTrottle:
            throttle = -self.maxTrottle
        elif throttle > self.maxTrottle:
            throttle = self.maxTrottle

        if rudderAngle < -self.maxRudderAngle:
            rudderAngle = -self.maxRudderAngle
        elif rudderAngle > self.maxRudderAngle:
            rudderAngle = self.maxRudderAngle

        speed = (
            OldSpeed + (throttle / self.maxTrottle) * self.acceleration * self.timestep
        )  # Update speed

        angularSpeed = (
            OldAngularSpeed
            + (rudderAngle / self.maxRudderAngle) * self.angularA * self.timestep
        )  # Update angular speed

        heading = (
            OldHeading + (angularSpeed + OldAngularSpeed) * 0.5 * self.timestep
        )  # Define the new heading
        heading = self.getAnglesToRange(heading)

        # Limit Ship speed
        if speed < self.minSpeed:
            speed = self.minSpeed
        elif speed > self.maxSpeed:
            speed = self.maxSpeed

        # Limit Ship angular speed
        if angularSpeed > self.maxAngSpeed:
            angularSpeed = self.maxAngSpeed
        elif angularSpeed < -self.maxAngSpeed:
            angularSpeed = -self.maxAngSpeed

        # Limit Ship heading
        targetHeading = self.getTargetHeading()
        h1 = targetHeading + self.limitheading
        h2 = targetHeading - self.limitheading

        heading = self.clip_heading(heading, h1, h2)

        # Ocean Current Effects
        dx = (
            self.OceanSpeed
            * (np.cos(self.OceanDirection * np.pi / 180))
            * self.timestep
        )
        dy = (
            self.OceanSpeed
            * (np.sin(self.OceanDirection * np.pi / 180))
            * self.timestep
        )

        avg_heading = self.getAnglesToRange(
            heading + 0.5 * self.getAnglesToRange(OldHeading - heading)
        )

        # Get the new position of the ship
        xPos = (
            OldshipPos[0]
            + dx
            + (speed + OldSpeed)
            * 0.5
            * self.timestep
            * np.cos(avg_heading * np.pi / 180)
        )
        yPos = (
            OldshipPos[1]
            + dy
            + (speed + OldSpeed)
            * 0.5
            * self.timestep
            * np.sin(avg_heading * np.pi / 180)
        )

        shipPos = np.squeeze([xPos, yPos])
        shipPos = np.round(shipPos, 2)

        shipPos = np.maximum(shipPos, 0)
        shipPos = np.minimum(shipPos, self.gridsize)

        if np.all(OldshipPos == shipPos):
            self.movingCounter += 1
        else:
            self.movingCounter = 0

        self.shipPos = deepcopy(shipPos)
        self.speed = deepcopy(speed)
        self.angularSpeed = deepcopy(angularSpeed)
        self.heading = deepcopy(heading)
        self.distancetoTarget = self.getDistanceToTarget()
        self.pathTaken = np.vstack((self.pathTaken, self.shipPos))

    def clip_heading(self, heading, boundary1, boundary2):
        h_s = self.getAnglesToRange(heading)
        h_1 = self.getAnglesToRange(boundary1)
        h_2 = self.getAnglesToRange(boundary2)

        diff = self.getAnglesToRange(h_2 - h_1)
        if diff >= 0:
            start = h_1
            end = h_2
        else:
            start = h_2
            end = h_1

        is_inside = False
        if start <= end:
            if h_s >= start and h_s <= end:
                is_inside = True
        else:
            if h_s >= start or h_s <= end:
                is_inside = True

        if is_inside:
            return h_s
        else:
            dist_to_b1 = abs(self.getAnglesToRange(h_1 - h_s))
            dist_to_b2 = abs(self.getAnglesToRange(h_2 - h_s))

            if dist_to_b1 <= dist_to_b2:
                return h_1
            else:
                return h_2

    # Returns whether the environment is done
    def doneness(self):
        done1 = False
        done2 = False

        # If max number of steps is exceeded
        if self.current_step >= self.max_steps:
            done1 = True

        # If collisition with obstacle
        distance_to_obstacles, _, _ = self.getDistanceToObstacles()
        if any(distance_to_obstacles <= 0):
            done2 = True

        # If ship reaches target
        if self.distancetoTarget <= 0:
            done1 = True
            done2 = True

        # If ship is not moving for a while
        if self.movingCounter >= 5:
            done1 = True

        # If ship hits boundaries of the grid
        if any(self.shipPos <= 0) or any(self.shipPos >= self.gridsize):
            done2 = True

        return done1, done2

    def reward(self):
            reward = 0

            # 1. Goal Reward
            if self.distancetoTarget <= 0:
                reward1 = 100.0 # Strong positive signal for success
            else:
                reward1 = 0.0

            # 2. Obstacle Avoidance Penalty
            distanceToObstacles, _, _ = self.getDistanceToObstacles()
            min_dist_to_obstacle = np.min(distanceToObstacles)
            
            # Prevent division by zero and limit the maximum penalty
            safe_dist = max(min_dist_to_obstacle, 0.01)
            reward2 = -np.clip(1.0 / safe_dist, 0.0, 100.0)

            # 3. Potential-Based Distance Reward
            # Positive if we moved closer, negative if we moved further away
            reward3 = (self.OlddistancetoTarget - self.distancetoTarget) * 2.0

            # 4. Boundary Collision Penalty
            if np.any(self.shipPos >= self.gridsize) or np.any(self.shipPos <= 0):
                reward4 = -50.0
            else:
                reward4 = 0.0

            # 5. Heading Alignment (Encourage pointing at the target when clear)
            targetHeading = self.getTargetHeading()
            diffHeading = self.getAnglesToRange(self.heading - targetHeading)
            # np.radians is required because np.cos expects radians, not degrees
            reward5 = 0.5 * np.cos(np.radians(diffHeading)) 

            # 6. Step Penalty (Encourages efficiency)
            reward6 = -0.1

            reward = reward1 + reward2 + reward3 + reward4 + reward5 + reward6
            return reward

if __name__=="__main__":
    env = ShipNavEnv()
    obs, _ = env.reset()
    env.render()
    done = False
    max_steps = 500
    steps = 0
    while not done and steps < max_steps:
        action = env.action_space.sample()
        obs, reward, done1, done2, info = env.step(action)
        done = done1 or done2
        env.render()