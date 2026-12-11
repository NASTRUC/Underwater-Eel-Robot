"""Evaluate a trained policy across episodes and export locomotion metrics. Only use for quantitive evaluation

Parameters: model_path selects the PPO model; num_episodes sets the evaluation count; render is accepted but currently unused."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from envs.eel_env import EelEnv

# Collect episode trajectories and summarize tracking and energy metrics.
def run_quantitative_evaluation(model_path, num_episodes=10, render=False):

    env = EelEnv(curriculum_level=2)
    model = PPO.load(model_path)

    episodes_metrics = []

    print(f"==========================================")
    print(f" Quantitative evaluation: model path = {model_path}")
    print(f" Number of episodes = {num_episodes}")
    print(f"==========================================")

    for ep in range(num_episodes):
        obs, info = env.reset(seed=42 + ep)
        done = False

        history = {
            "vx_error": [],
            "yaw_error": [],
            "power": [],
            "vx": [],
            "vy": [],
            "w": [],
            "actions": [],
            "torques": [],
            "joint_vels": [],
            "pos_x": [],
            "pos_y": []
        }

        step_count = 0
        total_work = 0.0

        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step_count += 1

            vx = info.get("current_v", 0.0)
            vy = info.get("current_v_lat", 0.0)
            w = info.get("current_w", 0.0)
            target_v = info.get("target_v", 0.0)
            yaw_error = info.get("yaw_error", 0.0)

            torques = env.data.actuator_force.copy()

            # The first six velocity entries describe the free base.
            joint_vels = env.data.qvel[6 : 6 + env.num_joints].copy()

            inst_power = np.sum(np.abs(torques * joint_vels))

            total_work += inst_power * env.dt

            com_pos = env.data.xpos[env.body_ids[0]][:2]

            history["vx_error"].append(vx - target_v)
            history["yaw_error"].append(yaw_error)
            history["power"].append(inst_power)
            history["vx"].append(vx)
            history["vy"].append(vy)
            history["w"].append(w)
            history["actions"].append(action)
            history["pos_x"].append(com_pos[0])
            history["pos_y"].append(com_pos[1])

        actions_arr = np.array(history["actions"])

        # Use the second action difference as a smoothness measure.
        action_jerk = np.mean(np.square(np.diff(actions_arr, n=2, axis=0))) if len(actions_arr) > 2 else 0.0

        total_distance = np.sqrt((history["pos_x"][-1] - history["pos_x"][0])**2 +
                                 (history["pos_y"][-1] - history["pos_y"][0])**2)
        mass = np.sum(env.model.body_mass)
        g = 9.81
        cot = total_work / (mass * g * total_distance) if total_distance > 0.01 else np.nan

        ep_summary = {
            "Episode": ep + 1,
            "RMSE_Vx (m/s)": np.sqrt(np.mean(np.square(history["vx_error"]))),
            "MAE_Yaw (rad)": np.mean(np.abs(history["yaw_error"])),
            "Avg_Power (W)": np.mean(history["power"]),
            "CoT (Cost of Transport)": cot,
            "Action_Jerk": action_jerk,
            "Drift_Ratio (|Vy|/|Vx|)": np.sum(np.abs(history["vy"])) / (np.sum(np.abs(history["vx"])) + 1e-5),
            "Total_Distance (m)": total_distance
        }
        episodes_metrics.append(ep_summary)
        print(f"Ep {ep+1:02d} | RMSE_Vx: {ep_summary['RMSE_Vx (m/s)']:.4f} | MAE_Yaw: {ep_summary['MAE_Yaw (rad)']:.4f} | CoT: {cot:.4f}")

    df = pd.DataFrame(episodes_metrics)
    print("\n================ Quantitative evaluation results (Mean ± Std) ================")
    summary_df = pd.DataFrame({
        "Mean": df.mean(numeric_only=True),
        "Std": df.std(numeric_only=True)
    })
    print(summary_df.to_string())

    df.to_csv("evaluation_results.csv", index=False)
    print("\nEvaluation data saved to `evaluation_results.csv`")

    return df, history

if __name__ == "__main__":

    MODEL_PATH = "saved_models/final_model_8dof.zip"
    if os.path.exists(MODEL_PATH):
        df_results, last_ep_history = run_quantitative_evaluation(MODEL_PATH, num_episodes=10)
    else:
        print(f"Model file not found: {MODEL_PATH}. Check the path.")
