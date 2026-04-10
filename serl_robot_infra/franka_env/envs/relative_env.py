import copy
from scipy.spatial.transform import Rotation as R
import gymnasium as gym
import numpy as np
from gym import Env
# 确保此路径指向您存放 intervention_utils.py 的位置
from franka_env.xbox.intervention_utils import GamepadController 
from franka_env.utils.transformations import (
    construct_transform_matrix,
    construct_homogeneous_matrix,
)

class RelativeFrame(gym.Wrapper):
    """
    此 Wrapper 将观测值和动作转换为末端执行器(EE)坐标系。
    集成了 Xbox 控制器用于人类在环(HIL)干预。
    """

    def __init__(self, env: Env, include_relative_pose=True):
        super().__init__(env)
        self.transform_matrix = np.zeros((6, 6))
        self.include_relative_pose = include_relative_pose
        if self.include_relative_pose:
            self.T_r_o_inv = np.zeros((4, 4))

    def step(self, action: np.ndarray):
        # 坐标转换：将末端系动作转为基座系执行
        transformed_action = self.transform_action(action)
        obs, reward, done, truncated, info = self.env.step(transformed_action)

        # 更新变换矩阵
        self.transform_matrix = construct_transform_matrix(obs["state"]["tcp_pose"])

        # 6. 将观测值转换回末端系
        transformed_obs = self.transform_observation(obs)
        return transformed_obs, reward, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.controller.reset() # 重置手柄状态
        
        info['original_state_obs'] = copy.deepcopy(obs['state'])
        self.transform_matrix = construct_transform_matrix(obs["state"]["tcp_pose"])
        
        if self.include_relative_pose:
            self.T_r_o_inv = np.linalg.inv(
                construct_homogeneous_matrix(obs["state"]["tcp_pose"])
            )

        return self.transform_observation(obs), info

    def transform_observation(self, obs):
        transform_inv = np.linalg.inv(self.transform_matrix)
        obs["state"]["tcp_vel"] = transform_inv @ obs["state"]["tcp_vel"]

        if self.include_relative_pose:
            T_b_o = construct_homogeneous_matrix(obs["state"]["tcp_pose"])
            T_b_r = self.T_r_o_inv @ T_b_o
            p_b_r = T_b_r[:3, 3]
            theta_b_r = R.from_matrix(T_b_r[:3, :3]).as_quat()
            obs["state"]["tcp_pose"] = np.concatenate((p_b_r, theta_b_r))
        return obs

    def transform_action(self, action: np.ndarray):
        action = np.array(action)
        action[:6] = self.transform_matrix @ action[:6]
        return action

    def transform_action_inv(self, action: np.ndarray):
        action = np.array(action)
        action[:6] = np.linalg.inv(self.transform_matrix) @ action[:6]
        return action

    def close(self):
        """确保在关闭环境时停止手柄线程。"""
        if hasattr(self, "controller"):
            self.controller.stop()
        return self.env.close()


class DualRelativeFrame(gym.Wrapper):
    """
    This wrapper transforms the observation and action to be expressed in the end-effector frame.
    Optionally, it can transform the tcp_pose into a relative frame defined as the reset pose.

    This wrapper is expected to be used on top of the base Franka environment, which has the following
    observation space:
    {
        "state": spaces.Dict(
            {
                "left/tcp_pose": spaces.Box(-np.inf, np.inf, shape=(7,)), # xyz + quat
                ...
                "right/tcp_pose": spaces.Box(-np.inf, np.inf, shape=(7,)), # xyz + quat
                ...
            }
        ),
        ......
    }, and at least 12 DoF action space
    """

    def __init__(self, env: Env, include_relative_pose=True):
        super().__init__(env)
        self.left_transform_matrix = np.zeros((6, 6))
        self.right_transform_matrix = np.zeros((6, 6))

        self.include_relative_pose = include_relative_pose
        if self.include_relative_pose:
            # Homogeneous transformation matrix from reset pose's relative frame to base frame
            self.left_T_r_o_inv = np.zeros((4, 4))
            self.right_T_r_o_inv = np.zeros((4, 4))

    def step(self, action: np.ndarray):
        # action is assumed to be (x, y, z, rx, ry, rz, gripper)
        # Transform action from end-effector frame to base frame
        transformed_action = self.transform_action(action)
        obs, reward, done, truncated, info = self.env.step(transformed_action)

        # this is to convert the spacemouse intervention action
        if "intervene_action" in info:
            info["intervene_action"] = self.transform_action_inv(info["intervene_action"])

        # Update transform matrix
        self.left_transform_matrix = construct_transform_matrix(obs["state"]["left/tcp_pose"])
        self.right_transform_matrix = construct_transform_matrix(obs["state"]["right/tcp_pose"])

        # Transform observation to spatial frame
        transformed_obs = self.transform_observation(obs)
        return transformed_obs, reward, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        # Update transform matrix
        self.left_transform_matrix = construct_transform_matrix(obs["state"]["left/tcp_pose"])
        self.right_transform_matrix = construct_transform_matrix(obs["state"]["right/tcp_pose"])

        if self.include_relative_pose:
            # Update transformation matrix from the reset pose's relative frame to base frame
            self.left_T_r_o_inv = np.linalg.inv(
                construct_homogeneous_matrix(obs["state"]["left/tcp_pose"])
            )
            self.right_T_r_o_inv = np.linalg.inv(
                construct_homogeneous_matrix(obs["state"]["right/tcp_pose"])
            )
        # Transform observation to spatial frame
        return self.transform_observation(obs), info

    def transform_observation(self, obs):
        """
        Transform observations from spatial(base) frame into body(end-effector) frame
        using the transform matrix
        """
        left_transform_inv = np.linalg.inv(self.left_transform_matrix)
        obs["state"]["left/tcp_vel"] = left_transform_inv @ obs["state"]["left/tcp_vel"]

        right_transform_inv = np.linalg.inv(self.right_transform_matrix)
        obs["state"]["right/tcp_vel"] = right_transform_inv @ obs["state"]["right/tcp_vel"]

        if self.include_relative_pose:
            left_T_b_o = construct_homogeneous_matrix(obs["state"]["left/tcp_pose"])
            left_T_b_r = self.left_T_r_o_inv @ left_T_b_o

            # Reconstruct transformed tcp_pose vector
            left_p_b_r = left_T_b_r[:3, 3]
            left_theta_b_r = R.from_matrix(left_T_b_r[:3, :3]).as_quat()
            obs["state"]["left/tcp_pose"] = np.concatenate((left_p_b_r, left_theta_b_r))

            right_T_b_o = construct_homogeneous_matrix(obs["state"]["right/tcp_pose"])
            right_T_b_r = self.right_T_r_o_inv @ right_T_b_o

            # Reconstruct transformed tcp_pose vector
            right_p_b_r = right_T_b_r[:3, 3]
            right_theta_b_r = R.from_matrix(right_T_b_r[:3, :3]).as_quat()
            obs["state"]["right/tcp_pose"] = np.concatenate((right_p_b_r, right_theta_b_r))


        return obs

    def transform_action(self, action: np.ndarray):
        """
        Transform action from body(end-effector) frame into into spatial(base) frame
        using the transform matrix
        """
        action = np.array(action)  # in case action is a jax read-only array
        if len(action) == 12:
            action[:6] = self.left_transform_matrix @ action[:6]
            action[6:] = self.right_transform_matrix @ action[6:]
        elif len(action) == 14:
            action[:6] = self.left_transform_matrix @ action[:6]
            action[7:13] = self.right_transform_matrix @ action[7:13]
        else:
            raise ValueError("Action dimension not supported")
        return action

    def transform_action_inv(self, action: np.ndarray):
        """
        Transform action from spatial(base) frame into body(end-effector) frame
        using the transform matrix.
        """
        action = np.array(action)
        if len(action) == 12:
            action[:6] = np.linalg.inv(self.left_transform_matrix) @ action[:6]
            action[6:] = np.linalg.inv(self.right_transform_matrix) @ action[6:]
        elif len(action) == 14:
            action[:6] = np.linalg.inv(self.left_transform_matrix) @ action[:6]
            action[7:13] = np.linalg.inv(self.right_transform_matrix) @ action[7:13]
        else:
            raise ValueError("Action dimension not supported")
        return action