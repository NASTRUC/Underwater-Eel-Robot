"""Continue PPO training for smooth speed and heading tracking. turning + speeding

Parameters: num_envs controls parallel environments; model_path and vecnorm_path select phase 1 artifacts; total_timesteps and learning_rate control training."""

import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList, BaseCallback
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

# Load phase 1 artifacts and train the tracking policy.
def resume_phase_2():
    num_envs = 24
    tb_log = "./logs/eel_locomotion/"

    print("\n" + "="*50)
    print("Starting phase 2: eight-segment eel target tracking (level 2)")
    print("="*50)

    env_p2 = SubprocVecEnv([make_env(i, 2) for i in range(num_envs)])

    vecnorm_path = "saved_models/phase1_vecnorm_8dof.pkl"
    if not os.path.exists(vecnorm_path):
        raise FileNotFoundError(f"Phase 1 normalization file not found: {vecnorm_path}. Complete phase 1 first.")

    env_p2 = VecNormalize.load(vecnorm_path, env_p2)
    env_p2.training = True
    env_p2.norm_reward = True

    model_path = "saved_models/phase1_model_8dof"
    if not os.path.exists(model_path + ".zip"):
        raise FileNotFoundError(f"Phase 1 model file not found: {model_path}.zip")

    model = PPO.load(
        model_path,
        env=env_p2,
        device="cpu",

        custom_objects={"learning_rate": 1e-4}
    )

    cb2 = CallbackList([
        CheckpointCallback(save_freq=100000//num_envs, save_path='./logs/checkpoints/p2', name_prefix='p2_8dof'),
        TensorboardCallback()
    ])

    model.learn(total_timesteps=3_000_000, callback=cb2, tb_log_name="P2_SmoothTracker_8DOF")

    model.save("saved_models/final_model_8dof")
    env_p2.save("saved_models/final_vecnorm_8dof.pkl")
    env_p2.close()

    print("\nPhase 2 training complete. Model saved to saved_models/final_model_8dof")

if __name__ == "__main__":
    resume_phase_2()
