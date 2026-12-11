"""Train the phase 1 PPO policy for eight-segment eel steering. Turning only

Parameters: num_envs controls parallel environments; total_timesteps controls training duration; learning_rate, batch_size, and n_steps configure PPO."""

import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList, BaseCallback
import torch

from envs.eel_env import EelEnv

# Record reward components and motion statistics during training.
class TensorboardCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(TensorboardCallback, self).__init__(verbose)

        self.log_keys = [
            "rew_total", "rew_task",
            "rew_lat", "rew_offset",
            "rew_smoothness"
        ]

    def _on_step(self) -> bool:
        if self.n_calls % 10 == 0:
            infos = self.locals.get("infos")
            if infos:

                for key in self.log_keys:
                    vals = [info.get(key, 0) for info in infos if key in info]
                    if vals:
                        self.logger.record(f"reward/{key}", np.mean(vals))

                cv_forward = [info.get("current_v", 0) for info in infos]
                tv_forward = [info.get("target_v", 0) for info in infos]

                cv_lateral = [info.get("current_v_lat", 0) for info in infos]
                ye = [info.get("yaw_error", 0) for info in infos]

                self.logger.record("env_stats/velocity_forward_actual", np.mean(cv_forward))
                self.logger.record("env_stats/velocity_forward_target", np.mean(tv_forward))

                self.logger.record("env_stats/velocity_lateral", np.mean(cv_lateral))
                self.logger.record("env_stats/yaw_error_deg_abs", np.rad2deg(np.mean(np.abs(ye))))
        return True

def make_env(rank, level):
    def _init():
        return EelEnv(curriculum_level=level)
    return _init

# Configure and train the phase 1 policy.
def run_phase1_training():

    num_envs = 16
    tb_log = "./logs/eel_locomotion/"
    os.makedirs("saved_models", exist_ok=True)
    os.makedirs("./logs/checkpoints/p1", exist_ok=True)

    print("\n" + "="*50)
    print("Starting phase 1: eight-segment eel steering training (level 1)")
    print("="*50)

    env_p1 = SubprocVecEnv([make_env(i, 1) for i in range(num_envs)])

    env_p1 = VecNormalize(env_p1, norm_obs=True, norm_reward=True)

    policy_kwargs = dict(
        activation_fn=torch.nn.Tanh,
        net_arch=dict(pi=[128, 128], vf=[128, 128])
    )

    model = PPO(
        "MlpPolicy",
        env_p1,
        verbose=1,
        tensorboard_log=tb_log,
        learning_rate=3e-4,
        batch_size=2048,
        n_steps=2048,
        policy_kwargs=policy_kwargs,
        device="cpu"
    )

    cb1 = CallbackList([
        CheckpointCallback(save_freq=100000//num_envs, save_path='./logs/checkpoints/p1', name_prefix='p1'),
        TensorboardCallback()
    ])

    model.learn(total_timesteps=3_000_000, callback=cb1, tb_log_name="P1_Steering_8DOF")

    model.save("saved_models/phase1_model_8dof")
    env_p1.save("saved_models/phase1_vecnorm_8dof.pkl")
    env_p1.close()

    print("\nPhase 1 training complete.")
    print("Model and normalization data saved to:")
    print(" - saved_models/phase1_model_8dof.zip")
    print(" - saved_models/phase1_vecnorm_8dof.pkl")

if __name__ == "__main__":
    run_phase1_training()
