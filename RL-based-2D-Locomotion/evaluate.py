"""Interactively evaluate a trained eel policy and record its trajectory.

Parameters: TEST_PHASE selects the phase 1 or phase 2 model; arrow keys set speed and heading; R resets and S saves the trajectory."""

import time
from datetime import datetime
from pathlib import Path
import numpy as np
import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from pynput import keyboard
from envs.eel_env import EelEnv

# Select the trained policy to evaluate.
TEST_PHASE = 2

current_pressed_key = None
reset_triggered = False
save_trajectory_triggered = False

# Handle keyboard input for interactive control.
def on_press(key):
    global current_pressed_key, reset_triggered, save_trajectory_triggered
    try:
        if key.char == 'r': reset_triggered = True
        if key.char == 's': save_trajectory_triggered = True
    except AttributeError: pass
    current_pressed_key = key

def on_release(key):
    global current_pressed_key
    if current_pressed_key == key: current_pressed_key = None

def get_yaw(quat):
    return np.arctan2(2.0 * (quat[0] * quat[3] + quat[1] * quat[2]),
                      1.0 - 2.0 * (quat[2]**2 + quat[3]**2))

# Load the model, display live tracking plots, and record trajectories.
def main():
    global reset_triggered, save_trajectory_triggered

    max_len = 100
    time_data = np.linspace(-10, 0, max_len)
    v_target_buffer = np.zeros(max_len)
    v_actual_buffer = np.zeros(max_len)
    y_target_buffer = np.zeros(max_len)
    y_actual_buffer = np.zeros(max_len)

    plt.ion()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
    line_vt, = ax1.plot(time_data, v_target_buffer, 'r--', label='Smoothed Target V')
    line_va, = ax1.plot(time_data, v_actual_buffer, 'b-', label='Actual V')
    line_yt, = ax2.plot(time_data, y_target_buffer, 'r--', label='Smoothed Target Yaw')
    line_ya, = ax2.plot(time_data, y_actual_buffer, 'g-', label='Actual Yaw')

    ax1.set_ylabel("Velocity (m/s)")
    ax1.set_ylim(-0.6, 0.8)
    ax1.legend(loc='upper left')
    ax1.grid(True)

    ax2.set_ylabel("Yaw (deg)")
    ax2.set_ylim(-180, 180)
    ax2.legend(loc='upper left')
    ax2.grid(True)
    ax2.set_xlabel("Time relative to present (s)")
    fig.tight_layout()

    fig_traj, ax_traj = plt.subplots(figsize=(3.35, 3.0), layout='constrained')
    fig_traj.canvas.manager.set_window_title('Eel trajectory')
    trajectory_x, trajectory_y = [], []
    line_traj, = ax_traj.plot([], [], color='#185a9d', linewidth=1.4,
                              label='Head trajectory', zorder=2)
    start_marker, = ax_traj.plot([], [], marker='o', linestyle='none',
                                 markerfacecolor='white', markeredgecolor='#16734a',
                                 markeredgewidth=1.2, markersize=5, label='Start', zorder=3)
    current_marker, = ax_traj.plot([], [], marker='s', linestyle='none',
                                   color='#b32e2e', markersize=4.5, label='Current', zorder=3)
    ax_traj.set_xlabel('World $x$ (m)', fontsize=9)
    ax_traj.set_ylabel('World $y$ (m)', fontsize=9)
    ax_traj.set_aspect('equal', adjustable='box')
    ax_traj.tick_params(labelsize=8, direction='in')
    ax_traj.grid(True, color='0.88', linewidth=0.5)
    ax_traj.legend(loc='best', fontsize=7, frameon=False)

    model_path = "saved_models/final_model_8dof" if TEST_PHASE == 2 else "saved_models/phase1_model_8dof"
    norm_path = "saved_models/final_vecnorm_8dof.pkl" if TEST_PHASE == 2 else "saved_models/phase1_vecnorm_8dof.pkl"

    env = DummyVecEnv([lambda: EelEnv(curriculum_level=TEST_PHASE)])
    try:
        env = VecNormalize.load(norm_path, env)
        env.training = False
        env.norm_reward = False
    except:
        print(f"⚠️ Warning: No VecNormalize file found at {norm_path}.")

    model = PPO.load(model_path, env=env, device="cpu")
    obs = env.reset()
    base_env = env.envs[0]
    head_id = mujoco.mj_name2id(base_env.model, mujoco.mjtObj.mjOBJ_BODY, "car1")
    if head_id < 0:
        raise ValueError("MuJoCo model does not contain the head body 'car1'.")

    def reset_trajectory():
        x, y = base_env.data.xpos[head_id, :2]
        trajectory_x[:] = [float(x)]
        trajectory_y[:] = [float(y)]

    reset_trajectory()

    user_goal_v = 0.0
    user_goal_yaw = get_yaw(base_env.data.xquat[head_id])

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    print("\n" + "="*50)
    print("Eel controls:")
    print(" - Up / Down: adjust target speed")
    print(" - Left / Right: adjust target heading (yaw)")
    print(" - R: reset the environment")
    print(" - S: save the current trajectory (PDF and PNG)")
    print("="*50 + "\n")

    with mujoco.viewer.launch_passive(base_env.model, base_env.data) as viewer:
        while viewer.is_running():
            step_start = time.time()

            if reset_triggered:
                obs = env.reset()
                user_goal_v = 0.0
                user_goal_yaw = get_yaw(base_env.data.xquat[head_id])
                reset_trajectory()
                reset_triggered = False

            if current_pressed_key == keyboard.Key.up:    user_goal_v = min(0.4, user_goal_v + 0.02)
            if current_pressed_key == keyboard.Key.down:  user_goal_v = max(0, user_goal_v - 0.02)
            if current_pressed_key == keyboard.Key.left:  user_goal_yaw += 0.08
            if current_pressed_key == keyboard.Key.right: user_goal_yaw -= 0.08
            user_goal_yaw = (user_goal_yaw + np.pi) % (2 * np.pi) - np.pi

            # Override randomly sampled commands with keyboard goals.
            base_env.steps_since_new_command = 0
            base_env.goal_v = user_goal_v
            base_env.goal_yaw = user_goal_yaw

            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, infos = env.step(action)
            viewer.sync()

            # DummyVecEnv resets automatically; keep episodes separate.
            if dones[0]:
                reset_trajectory()
            else:
                x, y = base_env.data.xpos[head_id, :2]
                trajectory_x.append(float(x))
                trajectory_y.append(float(y))

            info = infos[0]
            plot_target_v = info.get("target_v", user_goal_v)
            plot_target_yaw = np.rad2deg(info.get("target_yaw", user_goal_yaw))

            actual_v = info.get("current_v", 0)
            actual_y = np.rad2deg(get_yaw(base_env.data.xquat[head_id]))

            v_target_buffer = np.append(v_target_buffer[1:], plot_target_v)
            v_actual_buffer = np.append(v_actual_buffer[1:], actual_v)
            y_target_buffer = np.append(y_target_buffer[1:], plot_target_yaw)
            y_actual_buffer = np.append(y_actual_buffer[1:], actual_y)

            line_vt.set_ydata(v_target_buffer)
            line_va.set_ydata(v_actual_buffer)
            line_yt.set_ydata(y_target_buffer)
            line_ya.set_ydata(y_actual_buffer)
            line_traj.set_data(trajectory_x, trajectory_y)
            start_marker.set_data([trajectory_x[0]], [trajectory_y[0]])
            current_marker.set_data([trajectory_x[-1]], [trajectory_y[-1]])

            xmin, xmax = min(trajectory_x), max(trajectory_x)
            ymin, ymax = min(trajectory_y), max(trajectory_y)
            span = max(xmax - xmin, ymax - ymin, 0.2)
            margin = span * 0.1
            ax_traj.set_xlim(xmin - margin, xmax + margin)
            ax_traj.set_ylim(ymin - margin, ymax + margin)

            fig.canvas.draw()
            fig.canvas.flush_events()
            fig_traj.canvas.draw()
            fig_traj.canvas.flush_events()

            if save_trajectory_triggered:
                output_dir = Path(__file__).resolve().parent / 'trajectory_results'
                output_dir.mkdir(exist_ok=True)
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                for extension in ('pdf', 'png'):
                    path = output_dir / f'trajectory_{timestamp}.{extension}'
                    fig_traj.savefig(path, dpi=300, facecolor='white')
                    print(f'Trajectory saved: {path}')
                save_trajectory_triggered = False

            elapsed = time.time() - step_start
            if elapsed < base_env.dt:
                time.sleep(base_env.dt - elapsed)

if __name__ == "__main__":
    main()
