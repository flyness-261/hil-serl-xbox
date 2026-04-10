import os
import jax
import numpy as np
import jax.numpy as jnp
import cv2

from franka_env.envs.wrappers import (
    Quat2EulerWrapper,
    XboxIntervention,
    MultiCameraBinaryRewardClassifierWrapper,
)
from franka_env.envs.relative_env import RelativeFrame
from franka_env.envs.franka_env import DefaultEnvConfig
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from serl_launcher.wrappers.chunking import ChunkingWrapper
from serl_launcher.networks.reward_classifier import load_classifier_func

from experiments.config import DefaultTrainingConfig
from experiments.usb_pickup_insertion.wrapper import USBEnv, GripperPenaltyWrapper


class EnvConfig(DefaultEnvConfig):
    SERVER_URL: str = "http://127.0.0.1:5000/"
    REALSENSE_CAMERAS = {
        "wrist_1": {
            "serial_number": "141322252015",
            "dim": (1280, 720),
            "exposure": 10500,
        },
        "side_policy": {            # Camera mounted on the side, share with side_classifier
            "serial_number": "309122300168",
            "dim": (1280, 720),
            "exposure": 13000,
        },
        "side_classifier": {
            "serial_number": "309122300168",
            "dim": (1280, 720),
            "exposure": 13000,
        },
    }
    # 1.  初始化，这里的IMAGE_CROP是默认的截取框位置
    GRIPPER_SLEEP = 0.4
    IMAGE_CROP = {"wrist_1": lambda img: img[50:-200, 200:-200],
                  "side_policy": lambda img: img[250:500, 350:650],         #用于策略训练的侧面视角
                  "side_classifier": lambda img: img[270:398, 500:628]}     #用于奖励判断的缩放视角
    def calibrate_crops_with_mouse(self,cameras):
        """
        人为介入:使用鼠标截取图像并更新IMAGE_CROP
        cameras:传入已启动的相机对象字典
        """
        print("\n"+"="*50)
        print("开始交互式相机标定(ROI Selecting)")
        print("操作指南:1.鼠标拉框选择 2.按ENTER确认 3. 按c取消重选")
        print("\n"+"="*50)
        
        for cam_name in self.REALSENSE_CAMERAS.keys():
            #获取一帧原始图像
            #注意：这里需要确保相机对象有获取图像的方法，通常是cameras[cam_name].read()
            rgb = cameras[cam_name].read()
            window_name = f"Select Crop for {cam_name}"
            
            #使用OpenCV进行ROI选择交互区域[x,y,w,h]
            roi = cv2.selectROI(window_name,rgb,fromCenter=False,showCrosshair=True)
            cv2.destroyWindow(window_name)
            
            x,y,w,h = roi
            if w>0 and h>0:
                #核心步骤：将坐标转化为lambda并覆盖旧的配置
                #闭包获取当前的y,h,x,w
                self.IMAGE_CROP[cam_name] = lambda img, y=y ,h=h,x=x , w=w : img[y:y+h,x:x+w]
                print(f"✅ {cam_name} 已更新坐标: [{y}:{y+h}, {x}:{x+w}]")
            else:
                print(f"❌ {cam_name} 未选择，保留默认坐标")


    
    TARGET_POSE = np.array([0.553,0.1769683108549487,0.25097833796596336, np.pi, 0, -np.pi/2])
    RESET_POSE = TARGET_POSE + np.array([0, 0.03, 0.05, 0, 0, 0])
    ACTION_SCALE = np.array([0.04, 0.1, 1])
    RANDOM_RESET = True
    DISPLAY_IMAGE = True
    RANDOM_XY_RANGE = 0.01
    RANDOM_RZ_RANGE = 0.1
    ABS_POSE_LIMIT_HIGH = TARGET_POSE + np.array([0.03, 0.06, 0.05, 0.1, 0.1, 0.3])
    ABS_POSE_LIMIT_LOW = TARGET_POSE - np.array([0.03, 0.01, 0.03, 0.1, 0.1, 0.3])
    COMPLIANCE_PARAM = {
        "translational_stiffness": 2000,
        "translational_damping": 89,
        "rotational_stiffness": 150,
        "rotational_damping": 7,
        "translational_Ki": 0,
        "translational_clip_x": 0.02,
        "translational_clip_y": 0.02,
        "translational_clip_z": 0.020,
        "translational_clip_neg_x": 0.005,
        "translational_clip_neg_y": 0.005,
        "translational_clip_neg_z": 0.0035,
        "rotational_clip_x": 0.02,
        "rotational_clip_y": 0.02,
        "rotational_clip_z": 0.015,
        "rotational_clip_neg_x": 0.02,
        "rotational_clip_neg_y": 0.02,
        "rotational_clip_neg_z": 0.015,
        "rotational_Ki": 0,
    }
    PRECISION_PARAM = {
        "translational_stiffness": 2000,
        "translational_damping": 89,
        "rotational_stiffness": 150,
        "rotational_damping": 7,
        "translational_Ki": 0.0,
        "translational_clip_x": 0.01,
        "translational_clip_y": 0.01,
        "translational_clip_z": 0.01,
        "translational_clip_neg_x": 0.01,
        "translational_clip_neg_y": 0.01,
        "translational_clip_neg_z": 0.01,
        "rotational_clip_x": 0.03,
        "rotational_clip_y": 0.03,
        "rotational_clip_z": 0.03,
        "rotational_clip_neg_x": 0.03,
        "rotational_clip_neg_y": 0.03,
        "rotational_clip_neg_z": 0.03,
        "rotational_Ki": 0.0,
    }
    MAX_EPISODE_LENGTH = 120


class TrainConfig(DefaultTrainingConfig):
    image_keys = ["side_policy", "wrist_1"]
    classifier_keys = ["side_classifier"]
    proprio_keys = ["tcp_pose", "tcp_vel", "tcp_force", "tcp_torque", "gripper_pose"]
    checkpoint_period = 2000
    cta_ratio = 2
    random_steps = 0
    discount = 0.98
    buffer_period = 1000
    encoder_type = "resnet-pretrained"
    setup_mode = "single-arm-learned-gripper"

    def get_environment(self, fake_env=False, save_video=False, classifier=False):
        env_config = EnvConfig()  # 创建实例
        env = USBEnv(
            fake_env=fake_env, save_video=save_video, config=env_config  # 使用实例
        )

        #人为介入：标定裁剪坐标
        if not fake_env:
            # 这里的 env.unwrapped.cameras 对应的是底层 FrankaEnv 中启动的相机实例
            if hasattr(env.unwrapped,"camera"):
                EnvConfig.calibrate_crops_with_mouse(env.unwrapped.camera)
        
        if not fake_env:
            env = XboxIntervention(env)
        env = RelativeFrame(env)
        env = Quat2EulerWrapper(env)
        env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)
        env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)
        if classifier:
            classifier = load_classifier_func(
                key=jax.random.PRNGKey(0),
                sample=env.observation_space.sample(),
                image_keys=self.classifier_keys,
                checkpoint_path=os.path.abspath("classifier_ckpt/"),
            )

            def reward_func(obs):
                sigmoid = lambda x: 1 / (1 + jnp.exp(-x))
                return int(sigmoid(classifier(obs)) > 0.7 and obs["state"][0, 0] > 0.4)

            env = MultiCameraBinaryRewardClassifierWrapper(env, reward_func)
        env = GripperPenaltyWrapper(env, penalty=-0.02)
        return env