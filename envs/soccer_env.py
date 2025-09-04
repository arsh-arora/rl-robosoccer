import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
import os

class RoboSoccerEnv(gym.Env):
    def __init__(self, render_mode=None):
        # Load MuJoCo model
        model_path = os.path.join(os.path.dirname(__file__), "../models/soccer_arena.xml")
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        
        # Rendering
        self.render_mode = render_mode
        self.renderer = None
        if render_mode == "human":
            self.renderer = mujoco.Renderer(self.model)
        
        # Action space: [vx, vy, vrot] for controlled robot
        self.action_space = spaces.Box(low=-1, high=1, shape=(3,), dtype=np.float32)
        
        # Observation space: robot1_pos(3), robot2_pos(3), ball_pos(3), ball_vel(3)
        self.observation_space = spaces.Box(low=-10, high=10, shape=(12,), dtype=np.float32)
        
        # Game state
        self.steps = 0
        self.max_steps = 2000  # Increased for longer episodes
        self.score = {"blue": 0, "red": 0}
        self.last_ball_x = 0
        self.ball_touched_by_blue = False
        
    def reset(self, seed=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        
        # Random starting positions (keeping robots away from walls)
        self.data.qpos[0] = np.random.uniform(0.5, 1.5)   # robot1 x
        self.data.qpos[1] = np.random.uniform(-1.0, 1.0)  # robot1 y
        self.data.qpos[3] = np.random.uniform(-1.5, -0.5) # robot2 x
        self.data.qpos[4] = np.random.uniform(-1.0, 1.0)  # robot2 y
        self.data.qpos[6] = np.random.uniform(-0.3, 0.3)  # ball x
        self.data.qpos[7] = np.random.uniform(-0.3, 0.3)  # ball y
        self.data.qpos[8] = 0.05  # ball z
        
        # Reset velocities
        self.data.qvel[:] = 0
        
        self.steps = 0
        self.last_ball_x = self.data.qpos[6]
        self.ball_touched_by_blue = False
        mujoco.mj_forward(self.model, self.data)
        
        return self._get_obs(), {}
    
    def _get_obs(self):
        # Get positions
        robot1_pos = self.data.qpos[0:3].copy()
        robot2_pos = self.data.qpos[3:6].copy()
        ball_pos = self.data.qpos[6:9].copy()
        ball_vel = self.data.qvel[6:9].copy()
        
        return np.concatenate([robot1_pos, robot2_pos, ball_pos, ball_vel]).astype(np.float32)
    
    def _keep_in_bounds(self):
        """Keep robots and ball within field boundaries"""
        # Robot 1 boundaries
        self.data.qpos[0] = np.clip(self.data.qpos[0], -2.7, 2.7)
        self.data.qpos[1] = np.clip(self.data.qpos[1], -1.8, 1.8)
        
        # Robot 2 boundaries
        self.data.qpos[3] = np.clip(self.data.qpos[3], -2.7, 2.7)
        self.data.qpos[4] = np.clip(self.data.qpos[4], -1.8, 1.8)
        
        # Ball boundaries with bounce
        ball_x, ball_y = self.data.qpos[6], self.data.qpos[7]
        ball_vx, ball_vy = self.data.qvel[6], self.data.qvel[7]
        
        # Check wall collisions and reverse velocity if hit
        if abs(ball_x) > 2.9:
            self.data.qpos[6] = np.clip(ball_x, -2.9, 2.9)
            self.data.qvel[6] = -ball_vx * 0.7  # Dampen bounce
            
        if abs(ball_y) > 1.9:
            self.data.qpos[7] = np.clip(ball_y, -1.9, 1.9)
            self.data.qvel[7] = -ball_vy * 0.7  # Dampen bounce
        
        # Keep ball on ground
        self.data.qpos[8] = max(0.05, self.data.qpos[8])
        
    def _check_ball_possession(self):
        """Check which robot is closer to ball for possession tracking"""
        robot1_pos = self.data.qpos[0:2]
        robot2_pos = self.data.qpos[3:5]
        ball_pos = self.data.qpos[6:8]
        
        dist1 = np.linalg.norm(robot1_pos - ball_pos)
        dist2 = np.linalg.norm(robot2_pos - ball_pos)
        
        if dist1 < 0.3:  # Close enough to influence ball
            self.ball_touched_by_blue = True
        elif dist2 < 0.3:
            self.ball_touched_by_blue = False
            
        return dist1, dist2
    
    def step(self, action):
        # Apply action to robot1 with better control
        self.data.ctrl[0:3] = action * 1.5  # Increased control authority
        
        # Improved AI for robot2
        robot2_pos = self.data.qpos[3:5]
        ball_pos = self.data.qpos[6:8]
        diff = ball_pos - robot2_pos
        dist = np.linalg.norm(diff)
        
        if dist > 0.25:  # Move to ball
            direction = diff / max(dist, 0.01)
            self.data.ctrl[3:5] = direction * 0.8
        else:  # Push ball towards blue goal
            goal_pos = np.array([2.8, 0])
            to_goal = goal_pos - ball_pos
            to_goal_norm = np.linalg.norm(to_goal)
            if to_goal_norm > 0:
                self.data.ctrl[3:5] = (to_goal / to_goal_norm) * 1.0
        
        # Step simulation with smaller timesteps for stability
        for _ in range(5):
            mujoco.mj_step(self.model, self.data)
            self._keep_in_bounds()  # Apply boundaries each substep
        
        self.steps += 1
        
        # Get distances for rewards
        dist1, dist2 = self._check_ball_possession()
        
        # Check for goals
        reward = 0
        done = False
        ball_x = self.data.qpos[6]
        ball_y = self.data.qpos[7]
        
        # More lenient goal detection
        if ball_x > 2.6 and abs(ball_y) < 0.6:  # Blue scores in red goal
            if self.ball_touched_by_blue:
                reward = 1000  # Big reward for scoring
                self.score["blue"] += 1
                print(f"GOAL! Blue team scores! Ball at x={ball_x:.2f}, y={ball_y:.2f}")
                done = True
            else:
                reward = -500  # Own goal
                self.score["red"] += 1
                done = True
                
        elif ball_x < -2.6 and abs(ball_y) < 0.6:  # Red scores in blue goal
            if not self.ball_touched_by_blue:
                reward = -1000  # Opponent scored
                self.score["red"] += 1
                print(f"GOAL! Red team scores! Ball at x={ball_x:.2f}, y={ball_y:.2f}")
            else:
                reward = 500  # Own goal in our favor
                self.score["blue"] += 1
            done = True
        
        # Continuous rewards
        if not done:
            # Reward for ball possession
            if dist1 < dist2:
                reward += 0.1
            
            # Reward for moving ball towards goal
            ball_progress = ball_x - self.last_ball_x
            if self.ball_touched_by_blue and ball_progress > 0:
                reward += ball_progress * 10  # Reward pushing ball forward
            
            # Penalty for being too far from ball
            reward -= dist1 * 0.05
            
            # Small reward for ball being in opponent's half
            if ball_x > 0:
                reward += 0.02
                
        self.last_ball_x = ball_x
        
        # Episode timeout
        if self.steps >= self.max_steps:
            done = True
            
        info = {
            "score": self.score,
            "ball_pos": [ball_x, ball_y],
            "dist_to_ball": dist1
        }
        
        return self._get_obs(), reward, done, False, info
    
    def render(self):
        if self.render_mode == "human" and self.renderer:
            self.renderer.update_scene(self.data)
            return self.renderer.render()
        return None
    
    def close(self):
        if self.renderer:
            self.renderer.close()