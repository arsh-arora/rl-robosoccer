import time
import numpy as np
from stable_baselines3 import PPO
from envs.soccer_env import RoboSoccerEnv
import mujoco.viewer

def evaluate(model_path="models/robosoccer_final", num_episodes=5):
    # Load model
    model = PPO.load(model_path)
    
    # Create environment
    env = RoboSoccerEnv(render_mode="human")
    
    print(f"Evaluating for {num_episodes} episodes...")
    
    # Run evaluation with visualization
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance = 5.0
        viewer.cam.elevation = -30
        
        for episode in range(num_episodes):
            obs, _ = env.reset()
            done = False
            episode_reward = 0
            steps = 0
            
            print(f"\nEpisode {episode + 1}")
            
            while viewer.is_running() and not done:
                # Get action from trained model
                action, _ = model.predict(obs, deterministic=True)
                
                # Step environment
                obs, reward, done, truncated, info = env.step(action)
                episode_reward += reward
                steps += 1
                
                # Update viewer
                viewer.sync()
                time.sleep(0.01)  # Slow down for visualization
                
                if done:
                    print(f"Episode finished - Reward: {episode_reward:.2f}, Steps: {steps}")
                    print(f"Score - Blue: {info['score']['blue']}, Red: {info['score']['red']}")
                    time.sleep(1)  # Pause before next episode
    
    env.close()

def evaluate_random(num_episodes=3):
    """Test with random actions to verify environment works"""
    env = RoboSoccerEnv(render_mode="human")
    
    print(f"Running {num_episodes} episodes with random actions...")
    
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance = 5.0
        viewer.cam.elevation = -30
        
        for episode in range(num_episodes):
            obs, _ = env.reset()
            done = False
            
            while viewer.is_running() and not done:
                action = env.action_space.sample()
                obs, reward, done, truncated, info = env.step(action)
                viewer.sync()
                time.sleep(0.01)
    
    env.close()

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "random":
        evaluate_random()
    else:
        # Check if model exists
        import os
        if os.path.exists("models/robosoccer_final.zip"):
            evaluate()
        else:
            print("No trained model found. Running random agent...")
            evaluate_random()