import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from envs.soccer_env import RoboSoccerEnv

def train():
    # Create directories
    os.makedirs("logs", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("videos", exist_ok=True)
    
    # Create environment
    env = RoboSoccerEnv()
    env = Monitor(env, "logs")
    
    # Create eval environment
    eval_env = RoboSoccerEnv()
    eval_env = Monitor(eval_env, "logs/eval")
    
    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path="./models/",
        name_prefix="robosoccer_model"
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/best/",
        log_path="./logs/",
        eval_freq=5000,
        deterministic=True,
        render=False
    )
    
    # Create model
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=1,
        tensorboard_log="./logs/tensorboard/"
    )
    
    # Train
    print("Starting training...")
    model.learn(
        total_timesteps=500000,
        callback=[checkpoint_callback, eval_callback],
        progress_bar=True
    )
    
    # Save final model
    model.save("models/robosoccer_final")
    print("Training complete! Model saved to models/robosoccer_final")
    
    env.close()
    eval_env.close()

if __name__ == "__main__":
    train()