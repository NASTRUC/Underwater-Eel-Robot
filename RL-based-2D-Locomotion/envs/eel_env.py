"""Define the MuJoCo reinforcement learning environment for eel locomotion.

Parameters: xml_path selects the model; max_steps limits an episode; curriculum_level selects the command and reward settings."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco

from controllers.cpg_network import CPGNetwork
from physics.hydrodynamics import Hydrodynamics

# Simulate command tracking, observations, and rewards.
class EelEnv(gym.Env):

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, xml_path="assets/eel_8dof.xml", max_steps=1000, curriculum_level=2):
        super().__init__()
        self.curriculum_level = curriculum_level

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.num_joints = 7
        self.cpg = CPGNetwork(num_joints=self.num_joints)

        body_names = [f"car{i}" for i in range(1, 9)]
        self.hydro = Hydrodynamics(self.model, body_names=body_names, ct=2, cn=15.0)

        self.frame_skip = 8
        self.dt = self.model.opt.timestep * self.frame_skip

        self.max_steps = max_steps
        self.current_step = 0

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2 + self.num_joints,), dtype=np.float32)

        obs_dim = 3 + self.num_joints + 2
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.goal_v = 0.0
        self.goal_yaw = 0.0

        self.target_v = 0.0
        self.target_yaw = 0.0

        self.steps_since_new_command = 0

        self.prev_ctrl = np.zeros(self.num_joints)
        self.prev_action = np.zeros(2 + self.num_joints)

        self.prev_pos = np.zeros(2)
        self.prev_yaw = 0.0

        self.smoothed_dir = np.array([1.0, 0.0])
        self.smoothed_yaw = 0.0
        self.smoothed_v = 0.0
        self.smoothed_v_lat = 0.0
        self.smoothed_w = 0.0

        self.body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
                         for name in body_names]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.cpg = CPGNetwork(num_joints=self.num_joints)
        self.current_step = 0

        self.prev_ctrl = np.zeros(self.num_joints)
        self.prev_action = np.zeros(2 + self.num_joints)

        current_pos_all = np.array([self.data.xpos[b_id][:2] for b_id in self.body_ids])
        self.prev_pos = np.mean(current_pos_all, axis=0).copy()

        # Initialize heading from the head-to-tail direction.
        head_id = self.body_ids[0]
        tail_id = self.body_ids[-1]
        head_pos = self.data.xpos[head_id][:2]
        tail_pos = self.data.xpos[tail_id][:2]
        body_vec = head_pos - tail_pos
        initial_yaw = np.arctan2(body_vec[1], body_vec[0])

        self.prev_yaw = initial_yaw
        self.smoothed_yaw = initial_yaw
        self.smoothed_dir = np.array([np.cos(initial_yaw), np.sin(initial_yaw)])

        self.smoothed_v = 0.0
        self.smoothed_v_lat = 0.0
        self.smoothed_w = 0.0

        self.target_v = 0.0
        self.target_yaw = initial_yaw
        self.goal_v = 0.0
        self.goal_yaw = initial_yaw

        self._sample_new_command()

        return self._get_obs(), {}

    # Sample speed and heading goals for the selected curriculum.
    def _sample_new_command(self):
        if self.curriculum_level == 1:
            self.goal_v = 0.3
            self.goal_yaw = self.target_yaw + self.np_random.uniform(-np.pi/2, np.pi/2)
        else:
            self.goal_v = self.np_random.uniform(0.0, 0.5)
            self.goal_yaw = self.target_yaw + self.np_random.uniform(-np.pi/2, np.pi/2)

        self.goal_yaw = (self.goal_yaw + np.pi) % (2 * np.pi) - np.pi
        self.steps_since_new_command = 0

    # Smooth commands, drive the CPG, and advance the simulation.
    def step(self, action):
        self.current_step += 1
        self.steps_since_new_command += 1

        if self.steps_since_new_command > self.np_random.integers(30, 50):
            self._sample_new_command()

        alpha_target = 0.02
        self.target_v = (1.0 - alpha_target) * self.target_v + alpha_target * self.goal_v

        yaw_diff_goal = (self.goal_yaw - self.target_yaw + np.pi) % (2 * np.pi) - np.pi
        self.target_yaw += alpha_target * yaw_diff_goal
        self.target_yaw = (self.target_yaw + np.pi) % (2 * np.pi) - np.pi

        yaw_error_from_target = (self.target_yaw - self.smoothed_yaw + np.pi) % (2 * np.pi) - np.pi

        freq = np.interp(action[0], [-1.0, 1.0], [0.2, 2.5])
        raw_amp = np.interp(action[1], [-1.0, 1.0], [0.05, 1.2])

        offsets = np.array([np.interp(a, [-1.0, 1.0], [-0.3, 0.3]) for a in action[2:]])

        amp = raw_amp

        is_idle = False
        if abs(self.target_v) < 0.05 and abs(yaw_error_from_target) < 0.15:
            freq, amp, offsets = 0.0, 0.0, np.zeros(self.num_joints)
            is_idle = True

        for _ in range(self.frame_skip):
            if is_idle:
                base_targets = np.zeros(self.num_joints)
            else:
                base_targets = self.cpg.step(self.model.opt.timestep, frequency=freq, amplitude=amp)

                amp_envelope = np.linspace(0.4, 1.0, self.num_joints)

                base_targets = base_targets * amp_envelope

            ctrl = np.zeros(self.num_joints)
            for i in range(self.num_joints):
                ctrl[i] = base_targets[i] + offsets[i]

            alpha_ctrl = 0.7
            ctrl = alpha_ctrl * self.prev_ctrl + (1 - alpha_ctrl) * ctrl
            self.prev_ctrl = ctrl.copy()

            self.data.ctrl[:self.num_joints] = ctrl
            self.hydro.apply_drag(self.data)
            mujoco.mj_step(self.model, self.data)

        # Extract heading and velocity from the simulated motion.
        head_id = self.body_ids[0]

        head_quat = self.data.xquat[head_id]
        w, x, y, z = head_quat[0], head_quat[1], head_quat[2], head_quat[3]

        inst_yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y**2 + z**2))

        inst_dir_x, inst_dir_y = np.cos(inst_yaw), np.sin(inst_yaw)

        self.smoothed_dir[0] = 0.8 * self.smoothed_dir[0] + 0.2 * inst_dir_x
        self.smoothed_dir[1] = 0.8 * self.smoothed_dir[1] + 0.2 * inst_dir_y
        self.smoothed_yaw = np.arctan2(self.smoothed_dir[1], self.smoothed_dir[0])

        current_pos_all = np.array([self.data.xpos[b_id][:2] for b_id in self.body_ids])
        current_com = np.mean(current_pos_all, axis=0)
        global_v = (current_com - self.prev_pos) / self.dt
        self.prev_pos = current_com.copy()

        target_dir_x = np.cos(self.target_yaw)
        target_dir_y = np.sin(self.target_yaw)

        inst_v_forward = global_v[0] * target_dir_x + global_v[1] * target_dir_y
        inst_v_lateral = global_v[0] * (-target_dir_y) + global_v[1] * target_dir_x

        yaw_diff_actual = (self.smoothed_yaw - self.prev_yaw + np.pi) % (2 * np.pi) - np.pi
        inst_w = yaw_diff_actual / self.dt
        self.prev_yaw = self.smoothed_yaw

        self.smoothed_v = 0.85 * self.smoothed_v + 0.15 * inst_v_forward
        self.smoothed_v_lat = 0.85 * self.smoothed_v_lat + 0.15 * inst_v_lateral

        self.smoothed_w = 0.7 * self.smoothed_w + 0.3 * inst_w

        obs = self._get_obs()
        reward_dict = self._compute_reward(action)

        terminated = False
        truncated = bool(self.current_step >= self.max_steps)

        info = {
            "target_v": self.target_v,
            "goal_v": self.goal_v,
            "target_yaw": self.target_yaw,
            "current_v": self.smoothed_v,
            "current_v_lat": self.smoothed_v_lat,
            "current_w": self.smoothed_w,
            "curriculum_level": self.curriculum_level,
            "yaw_error": yaw_error_from_target
        }
        info.update(reward_dict)

        return obs, reward_dict["rew_total"], terminated, truncated, info

    def _get_obs(self):
        yaw_error = (self.target_yaw - self.smoothed_yaw + np.pi) % (2 * np.pi) - np.pi

        joint_angles = self.data.qpos[7 : 7 + self.num_joints]

        obs_list = [self.smoothed_v, self.smoothed_v_lat, self.smoothed_w]
        obs_list.extend(joint_angles)
        obs_list.extend([self.target_v, yaw_error])

        return np.array(obs_list, dtype=np.float32)

    # Combine tracking rewards with motion and action penalties.
    def _compute_reward(self, action):
        v_error = abs(self.smoothed_v - self.target_v)
        yaw_error = abs((self.target_yaw - self.smoothed_yaw + np.pi) % (2 * np.pi) - np.pi)

        if self.curriculum_level == 1:
            r_v = np.exp(-5.0 * (v_error ** 2))
            r_yaw = np.exp(-1.0 * (yaw_error ** 2))
        else:
            r_v = np.exp(-10.0 * (v_error ** 2))
            r_yaw = np.exp(-1.5 * (yaw_error ** 2))

        task_reward = 0.7 * r_v + 0.3 * r_yaw

        r_lat = -0.5 * (self.smoothed_v_lat ** 2)

        raw_offsets = action[2:]
        r_offset = -0.01 * np.sum(np.square(raw_offsets))

        r_smooth = -0.05 * np.sum((action - self.prev_action)**2)
        self.prev_action = action.copy()

        total_reward = 0.6*task_reward + 0.4*r_lat + 0.2*r_offset + 0.1*r_smooth + 0.1

        return {
            "rew_total": total_reward,
            "rew_task": task_reward,
            "rew_lat": r_lat,
            "rew_offset": r_offset,
            "rew_smoothness": r_smooth
        }
