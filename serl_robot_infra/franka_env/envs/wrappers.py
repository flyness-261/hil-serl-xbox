import time
from gymnasium import Env, spaces
import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box
import copy
from franka_env.spacemouse.spacemouse_expert import SpaceMouseExpert
import requests
from scipy.spatial.transform import Rotation as R
from franka_env.envs.franka_env import FrankaEnv
from typing import List
from franka_env.xbox.intervention_utils import GamepadController    

sigmoid = lambda x: 1 / (1 + np.exp(-x))

class HumanClassifierWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
    
    def step(self, action):
        obs, rew, done, truncated, info = self.env.step(action)
        if done:
            while True:
                try:
                    rew = int(input("Success? (1/0)"))
                    assert rew == 0 or rew == 1
                    break
                except:
                    continue
        info['succeed'] = rew
        return obs, rew, done, truncated, info
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs, info
    
class MultiCameraBinaryRewardClassifierWrapper(gym.Wrapper):
    """
    This wrapper uses the camera images to compute the reward,
    which is not part of the observation space
    """

    def __init__(self, env: Env, reward_classifier_func, target_hz = None):
        super().__init__(env)
        self.reward_classifier_func = reward_classifier_func
        self.target_hz = target_hz

    def compute_reward(self, obs):
        if self.reward_classifier_func is not None:
            return self.reward_classifier_func(obs)
        return 0

    def step(self, action):
        start_time = time.time()
        obs, rew, done, truncated, info = self.env.step(action)
        rew = self.compute_reward(obs)
        done = done or rew
        info['succeed'] = bool(rew)
        if self.target_hz is not None:
            time.sleep(max(0, 1/self.target_hz - (time.time() - start_time)))
            
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info['succeed'] = False
        return obs, info
    
    
class MultiStageBinaryRewardClassifierWrapper(gym.Wrapper):
    def __init__(self, env: Env, reward_classifier_func: List[callable]):
        super().__init__(env)
        self.reward_classifier_func = reward_classifier_func
        self.received = [False] * len(reward_classifier_func)
    
    def compute_reward(self, obs):
        rewards = [0] * len(self.reward_classifier_func)
        for i, classifier_func in enumerate(self.reward_classifier_func):
            if self.received[i]:
                continue

            logit = classifier_func(obs).item()
            if sigmoid(logit) >= 0.75:
                self.received[i] = True
                rewards[i] = 1

        reward = sum(rewards)
        return reward

    def step(self, action):
        obs, rew, done, truncated, info = self.env.step(action)
        rew = self.compute_reward(obs)
        done = (done or all(self.received)) # either environment done or all rewards satisfied
        info['succeed'] = all(self.received)
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.received = [False] * len(self.reward_classifier_func)
        info['succeed'] = False
        return obs, info


class Quat2EulerWrapper(gym.ObservationWrapper):
    """
    Convert the quaternion representation of the tcp pose to euler angles
    """

    def __init__(self, env: Env):
        super().__init__(env)
        assert env.observation_space["state"]["tcp_pose"].shape == (7,)
        # from xyz + quat to xyz + euler
        self.observation_space["state"]["tcp_pose"] = spaces.Box(
            -np.inf, np.inf, shape=(6,)
        )

    def observation(self, observation):
        # convert tcp pose from quat to euler
        tcp_pose = observation["state"]["tcp_pose"]
        observation["state"]["tcp_pose"] = np.concatenate(
            (tcp_pose[:3], R.from_quat(tcp_pose[3:]).as_euler("xyz"))
        )
        return observation


class Quat2R2Wrapper(gym.ObservationWrapper):
    """
    Convert the quaternion representation of the tcp pose to rotation matrix
    """

    def __init__(self, env: Env):
        super().__init__(env)
        assert env.observation_space["state"]["tcp_pose"].shape == (7,)
        # from xyz + quat to xyz + euler
        self.observation_space["state"]["tcp_pose"] = spaces.Box(
            -np.inf, np.inf, shape=(9,)
        )

    def observation(self, observation):
        tcp_pose = observation["state"]["tcp_pose"]
        r = R.from_quat(tcp_pose[3:]).as_matrix()
        observation["state"]["tcp_pose"] = np.concatenate(
            (tcp_pose[:3], r[..., :2].flatten())
        )
        return observation


class DualQuat2EulerWrapper(gym.ObservationWrapper):
    """
    Convert the quaternion representation of the tcp pose to euler angles
    """

    def __init__(self, env: Env):
        super().__init__(env)
        assert env.observation_space["state"]["left/tcp_pose"].shape == (7,)
        assert env.observation_space["state"]["right/tcp_pose"].shape == (7,)
        # from xyz + quat to xyz + euler
        self.observation_space["state"]["left/tcp_pose"] = spaces.Box(
            -np.inf, np.inf, shape=(6,)
        )
        self.observation_space["state"]["right/tcp_pose"] = spaces.Box(
            -np.inf, np.inf, shape=(6,)
        )

    def observation(self, observation):
        # convert tcp pose from quat to euler
        tcp_pose = observation["state"]["left/tcp_pose"]
        observation["state"]["left/tcp_pose"] = np.concatenate(
            (tcp_pose[:3], R.from_quat(tcp_pose[3:]).as_euler("xyz"))
        )
        tcp_pose = observation["state"]["right/tcp_pose"]
        observation["state"]["right/tcp_pose"] = np.concatenate(
            (tcp_pose[:3], R.from_quat(tcp_pose[3:]).as_euler("xyz"))
        )
        return observation
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.observation(obs), info

class GripperCloseEnv(gym.ActionWrapper):
    """
    Use this wrapper to task that requires the gripper to be closed
    """

    def __init__(self, env):
        super().__init__(env)
        ub = self.env.action_space
        assert ub.shape == (7,)
        self.action_space = Box(ub.low[:6], ub.high[:6])

    def action(self, action: np.ndarray) -> np.ndarray:
        new_action = np.zeros((7,), dtype=np.float32)
        new_action[:6] = action.copy()
        return new_action

    def step(self, action):
        new_action = self.action(action)
        obs, rew, done, truncated, info = self.env.step(new_action)
        if "intervene_action" in info:
            info["intervene_action"] = info["intervene_action"][:6]
        return obs, rew, done, truncated, info
    
    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    
class SpacemouseIntervention(gym.ActionWrapper):
    """
    包裹在原始环境中，负责在每一步step
    """
    def __init__(self, env, action_indices=None):
        super().__init__(env)

        self.gripper_enabled = True
        if self.action_space.shape == (6,):
            self.gripper_enabled = False

        self.expert = SpaceMouseExpert()
        self.left, self.right = False, False
        self.action_indices = action_indices

    def action(self, action: np.ndarray) -> np.ndarray:
        """
        Input:
        - action: policy action
        Output:
        - action: spacemouse action if nonezero; else, policy action
        """
        expert_a, buttons = self.expert.get_action()
        self.left, self.right = tuple(buttons)
        intervened = False
        
        if np.linalg.norm(expert_a) > 0.001:
            intervened = True

        if self.gripper_enabled:
            if self.left:  # close gripper
                gripper_action = np.random.uniform(-1, -0.9, size=(1,))
                intervened = True
            elif self.right:  # open gripper
                gripper_action = np.random.uniform(0.9, 1, size=(1,))
                intervened = True
            else:
                gripper_action = np.zeros((1,))
            expert_a = np.concatenate((expert_a, gripper_action), axis=0)

        if self.action_indices is not None:
            filtered_expert_a = np.zeros_like(expert_a)
            filtered_expert_a[self.action_indices] = expert_a[self.action_indices]
            expert_a = filtered_expert_a

        if intervened:
            return expert_a, True

        return action, False

    def step(self, action):

        new_action, replaced = self.action(action)

        obs, rew, done, truncated, info = self.env.step(new_action)
        if replaced:
            info["intervene_action"] = new_action
        info["left"] = self.left
        info["right"] = self.right
        return obs, rew, done, truncated, info

#xbox干预层
import os
from pathlib import Path
class XboxIntervention(gym.ActionWrapper):
    """
    Xbox手柄干预包装器
    职责:监听Xbox输入,并决定是否覆盖Agent动作,标记干预状态
    """
    def __init__(self,env):
        super().__init__(env)
        #初始化Xbox控制器    启动人类信号接收器
        current_dir = os.path.dirname(os.path.abspath(__file__))        #获取当前文件路径
        franka_env_dir = Path(current_dir).parent
        json_path = os.path.join(franka_env_dir,"xbox", "controller_config.json")
        self.controller = GamepadController(config_path = json_path) 
        self.controller.start() #驱动启动

    def action(self, action:np.ndarray):
        """
        仲裁逻辑：如果人类在动摇杆或按按键，则使用手柄动作。每一帧都在进行人类信号的接收
        """
        self.controller.update()    #该函数中读取了键盘和手柄的输入，同时根据手柄rb_button的状态更新intervention_flag的值
        dx, dy, dz = self.controller.get_deltas()
        is_intervening = self.controller.should_intervene() # 通常是 RB 键
        gripper_val = self.controller.gripper_command()   # 获取 LT/RT 线性值

        # 判定条件：如果按下了干预键，或者摇杆有明显位移
        if is_intervening :#or np.linalg.norm([dx, dy, dz]) > 0.0001:
            # 构造 7D 动作 [dx, dy, dz, rx, ry, rz, gripper]
            # 手柄通常只控制位移，旋转设为 0
            expert_action = np.array([dx, dy, dz, 0, 0, 0, gripper_val], dtype=np.float32)
            return expert_action, True

        return action, False
    def step(self, action):
        """流程执行与数据标记
            步骤：
                1.通过action获取动作指令
                2.将动作传递给下一层wrapper(如RelativeFrame)
                3.记录标记
        """
        # 1. 尝试获取手柄动作
        new_action, replaced = self.action(action)

        # 2. 执行动作
        obs, rew, done, truncated, info = self.env.step(new_action)

        # 3. 记录干预标记（供数据采集和算法学习使用）
        if replaced:
            info["intervene_action"] = new_action
            info["is_intervention"] = True
            
        return obs, rew, done, truncated, info

    def close(self):
        # 确保环境关闭时手柄线程也停止
        if hasattr(self, "controller"):
            self.controller.stop()
        return self.env.close()


class XboxTeleopWrapper(gym.ActionWrapper):
    """
    Xbox 遥操作包装器（无 RB 门控）
    摇杆始终控制机械臂，不需要按住RB键激活干预。
    通过手柄按钮管理 episode 生命周期：
      A (×)  — 保存当前episode + reset
      B (○)  — 丢弃当前episode + reset
      X (□)  — 结束采集
      Y (△)  — 暂停/恢复
    """

    def __init__(self, env):
        super().__init__(env)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        franka_env_dir = Path(current_dir).parent
        json_path = os.path.join(franka_env_dir, "xbox", "controller_config.json")
        self.controller = GamepadController(config_path=json_path)
        self.controller.start()
        self._paused = False
        self._quit_requested = False
        self._prev_a = False
        self._prev_b = False
        self._prev_x = False
        self._prev_y = False

    def action(self, action: np.ndarray):
        """摇杆始终控制机器人，无 RB 门控。"""
        self.controller.update()
        # 诊断：读取摇杆原始数值
        import pygame
        try:
            raw_lx = self.controller.joystick.get_axis(0)
            raw_ly = self.controller.joystick.get_axis(1)
            raw_ry = self.controller.joystick.get_axis(
                self.controller.controller_config.get("axes", {}).get("right_y", 3)
            )
        except Exception:
            raw_lx = raw_ly = raw_ry = -999
        dx, dy, dz = self.controller.get_deltas()
        gripper_val = self.controller.gripper_command()
        expert_action = np.array([dx, dy, dz, 0, 0, 0, gripper_val], dtype=np.float32)
        # 每 100 帧打印一次原始摇杆值和实际下发的动作
        if getattr(self, '_action_count', 0) % 100 == 0:
            print(f"[XboxTeleopWrapper] 摇杆原始值: lx={raw_lx:+.3f} ly={raw_ly:+.3f} ry={raw_ry:+.3f} | "
                  f"下发动作: dx={dx:+.4f} dy={dy:+.4f} dz={dz:+.4f} | 夹爪: {gripper_val:+.3f}")
        self._action_count = getattr(self, '_action_count', 0) + 1
        return expert_action

    def step(self, action):
        new_action = self.action(action)
        obs, rew, done, truncated, info = self.env.step(new_action)
        info["intervene_action"] = new_action
        return obs, rew, done, truncated, info

    @property
    def paused(self):
        return self._paused

    @paused.setter
    def paused(self, value):
        self._paused = value

    @property
    def quit_requested(self):
        return self._quit_requested

    def get_episode_buttons(self):
        """
        读取 Y/A/B/X 按钮的上升沿事件。
        返回 dict: {'save': bool, 'discard': bool, 'quit': bool, 'pause': bool}
        """
        import pygame
        buttons = self.controller.controller_config.get("buttons", {})
        y_btn = buttons.get("y", 3)
        a_btn = buttons.get("a", 0)
        b_btn = buttons.get("b", 1)
        x_btn = buttons.get("x", 2)

        curr_a = self.controller.joystick.get_button(a_btn)
        curr_b = self.controller.joystick.get_button(b_btn)
        curr_x = self.controller.joystick.get_button(x_btn)
        curr_y = self.controller.joystick.get_button(y_btn)

        result = {
            "save": curr_a and not self._prev_a,
            "discard": curr_b and not self._prev_b,
            "quit": curr_x and not self._prev_x,
            "pause": curr_y and not self._prev_y,
        }

        self._prev_a = curr_a
        self._prev_b = curr_b
        self._prev_x = curr_x
        self._prev_y = curr_y

        if result["quit"]:
            self._quit_requested = True
        if result["pause"]:
            self._paused = not self._paused

        return result

    def close(self):
        if hasattr(self, "controller"):
            self.controller.stop()
        return self.env.close()


class DualSpacemouseIntervention(gym.ActionWrapper):
    def __init__(self, env, action_indices=None, gripper_enabled=True):
        super().__init__(env)

        self.gripper_enabled = gripper_enabled

        self.expert = SpaceMouseExpert()
        self.left1, self.left2, self.right1, self.right2 = False, False, False, False
        self.action_indices = action_indices

    def action(self, action: np.ndarray) -> np.ndarray:
        """
        Input:
        - action: policy action
        Output:
        - action: spacemouse action if nonezero; else, policy action
        """
        intervened = False
        expert_a, buttons = self.expert.get_action()
        self.left1, self.left2, self.right1, self.right2 = tuple(buttons)


        if self.gripper_enabled:
            if self.left1:  # close gripper
                left_gripper_action = np.random.uniform(-1, -0.9, size=(1,))
                intervened = True
            elif self.left2:  # open gripper
                left_gripper_action = np.random.uniform(0.9, 1, size=(1,))
                intervened = True
            else:
                left_gripper_action = np.zeros((1,))

            if self.right1:  # close gripper
                right_gripper_action = np.random.uniform(-1, -0.9, size=(1,))
                intervened = True
            elif self.right2:  # open gripper
                right_gripper_action = np.random.uniform(0.9, 1, size=(1,))
                intervened = True
            else:
                right_gripper_action = np.zeros((1,))
            expert_a = np.concatenate(
                (expert_a[:6], left_gripper_action, expert_a[6:], right_gripper_action),
                axis=0,
            )

        if self.action_indices is not None:
            filtered_expert_a = np.zeros_like(expert_a)
            filtered_expert_a[self.action_indices] = expert_a[self.action_indices]
            expert_a = filtered_expert_a

        if np.linalg.norm(expert_a) > 0.001:
            intervened = True

        if intervened:
            return expert_a, True
        return action, False

    def step(self, action):

        new_action, replaced = self.action(action)

        obs, rew, done, truncated, info = self.env.step(new_action)
        if replaced:
            info["intervene_action"] = new_action
        info["left1"] = self.left1
        info["left2"] = self.left2
        info["right1"] = self.right1
        info["right2"] = self.right2
        return obs, rew, done, truncated, info
    
    def reset(self, **kwargs):
        return self.env.reset(**kwargs)


class GripperPenaltyWrapper(gym.RewardWrapper):
    def __init__(self, env, penalty=0.1):
        super().__init__(env)
        assert env.action_space.shape == (7,)
        self.penalty = penalty
        self.last_gripper_pos = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_gripper_pos = obs["state"][0, 0]
        return obs, info

    def reward(self, reward: float, action) -> float:
        if (action[6] < 0.5 and self.last_gripper_pos > 0.95) or (
            action[6] > 1.5 and self.last_gripper_pos < 0.05        #xbox控制下action[6]是0-2的数值，0.5和1.5是判断开/关动作的阈值
        ):
            return reward - self.penalty
        else:
            return reward

    def step(self, action):
        """Modifies the :attr:`env` :meth:`step` reward using :meth:`self.reward`."""
        observation, reward, terminated, truncated, info = self.env.step(action)
        #确保使用的是介入后的动作(Xbox动作)进行惩罚判定
        if "intervene_action" in info:
            action = info["intervene_action"]
        reward = self.reward(reward, action)
        self.last_gripper_pos = observation["state"][0, 0]
        return observation, reward, terminated, truncated, info

class DualGripperPenaltyWrapper(gym.RewardWrapper):
    def __init__(self, env, penalty=0.1):
        super().__init__(env)
        assert env.action_space.shape == (14,)
        self.penalty = penalty
        self.last_gripper_pos_left = 0 #TODO: this assume gripper starts opened
        self.last_gripper_pos_right = 0 #TODO: this assume gripper starts opened
    
    def reward(self, reward: float, action) -> float:
        if (action[6] < -0.5 and self.last_gripper_pos_left==0):
            reward -= self.penalty
            self.last_gripper_pos_left = 1
        elif (action[6] > 0.5 and self.last_gripper_pos_left==1):
            reward -= self.penalty
            self.last_gripper_pos_left = 0
        if (action[13] < -0.5 and self.last_gripper_pos_right==0):
            reward -= self.penalty
            self.last_gripper_pos_right = 1
        elif (action[13] > 0.5 and self.last_gripper_pos_right==1):
            reward -= self.penalty
            self.last_gripper_pos_right = 0
        return reward
    
    def step(self, action):
        """Modifies the :attr:`env` :meth:`step` reward using :meth:`self.reward`."""
        observation, reward, terminated, truncated, info = self.env.step(action)
        if "intervene_action" in info:
            action = info["intervene_action"]
        reward = self.reward(reward, action)
        return observation, reward, terminated, truncated, info