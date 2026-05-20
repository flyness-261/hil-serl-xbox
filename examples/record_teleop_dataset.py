"""
claude --resume b70f8306-93a7-43ad-a3e3-9cbf4c489730
Franka Xbox 遥操作数据集采集脚本

使用 Xbox 手柄控制 Franka 机械臂进行遥操作演示数据采集。
输出 HDF5（低维数据）+ MP4 视频（全分辨率 640x480），可通过
convert_teleop_to_lerobot.py 转换为 LeRobot 格式。

手柄映射（始终激活，无 RB 门控）：
  左摇杆        — XY 平面位移
  右摇杆 Y 轴   — Z 轴升降
  LT/RT        — 线性夹爪控制
  A (×)        — 保存当前 episode + joint reset + 录制下一条
  B (○)        — 丢弃当前 episode + joint reset + 重新录制
  X (□)        — 结束采集 + joint reset + 保存数据
  Y (△)        — 暂停 / 恢复录制

用法：
  python examples/record_teleop_dataset.py \
      --robot_server_url http://127.0.0.1:5000/ \
      --wrist_cam_serial 141322252015 \
      --side_cam_serial 309122300168 \
      --num_episodes 50 \
      --output_dir ./teleop_data \
      --task_name pickup
"""

import copy
import datetime
import json
import os
import queue
import shutil
import sys
import time
from collections import OrderedDict

import cv2
import h5py
import numpy as np
import requests
from absl import app, flags

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "serl_robot_infra"),
)

from franka_env.camera.rs_capture import RSCapture
from franka_env.camera.video_capture import VideoCapture
from franka_env.envs.franka_env import DefaultEnvConfig, FrankaEnv
from franka_env.envs.relative_env import RelativeFrame
from franka_env.envs.wrappers import XboxTeleopWrapper
from franka_env.utils.rotations import euler_2_quat

FLAGS = flags.FLAGS
flags.DEFINE_string("robot_server_url", "http://127.0.0.1:5000/", "Franka 服务器 URL")
flags.DEFINE_string("wrist_cam_serial", "141322252015", "腕部 RealSense 相机序列号")
flags.DEFINE_string("side_cam_serial", "309122300168", "第三人称 RealSense 相机序列号")
flags.DEFINE_integer("control_hz", 10, "控制频率 (Hz)")
flags.DEFINE_integer("camera_fps", 10, "相机采集帧率 (用于 RealSense 初始化)")
flags.DEFINE_integer("num_episodes", 30, "需要采集的 episode 数量")
flags.DEFINE_string("output_dir", "./teleop_data", "输出目录")
flags.DEFINE_string("task_name", "pick the object right to left", "任务名称")
flags.DEFINE_list(
    "reset_joint_angles",
    [0, -1/4 * np.pi, 0, -3/4 * np.pi, 0, 1/2 * np.pi, 1/4 * np.pi],
    "复位关节角度 (弧度)",
)
flags.DEFINE_integer("max_episode_steps", 500, "单条 episode 最大步数")

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
CAMERA_DIM = (640, 480)   # 全分辨率
OBS_DIM = (128, 128)      # 观测分辨率


# ---------------------------------------------------------------------------
# 遥操作环境配置
# ---------------------------------------------------------------------------
class TeleopEnvConfig(DefaultEnvConfig):
    """遥操作采集专用配置：无图像裁剪，2 相机。"""

    def __init__(self, server_url, wrist_serial, side_serial, camera_fps=30):
        self.SERVER_URL = server_url
        self.REALSENSE_CAMERAS = {
            "wrist_1": {
                "serial_number": wrist_serial,
                "dim": CAMERA_DIM,
                "exposure": 10500,
            },
            "side": {
                "serial_number": side_serial,
                "dim": CAMERA_DIM,
                "exposure": 13000,
            },
        }
        self.IMAGE_CROP = {}
        self.DISPLAY_IMAGE = True
        self.GRIPPER_SLEEP = 0.4
        self.MAX_EPISODE_LENGTH = 500
        self.COMPLIANCE_PARAM = {
            "translational_stiffness": 2000,
            "translational_damping": 89,
            "rotational_stiffness": 150,
            "rotational_damping": 7,
            "translational_Ki": 0,
            "translational_clip_x": 0.02,
            "translational_clip_y": 0.02,
            "translational_clip_z": 0.02,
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
        self.PRECISION_PARAM = {
            "translational_stiffness": 2000,
            "translational_damping": 89,
            "rotational_stiffness": 150,
            "rotational_damping": 7,
            "translational_Ki": 0,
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
            "rotational_Ki": 0,
        }
        self.ABS_POSE_LIMIT_HIGH = np.array([0.8, 0.5, 0.6, np.pi, np.pi, np.pi])
        self.ABS_POSE_LIMIT_LOW = np.array([0.3, -0.5, 0.05, -np.pi, -np.pi, -np.pi])
        self.ACTION_SCALE = np.array([0.04, 0.1, 1])


# ---------------------------------------------------------------------------
# 遥操作专用环境
# ---------------------------------------------------------------------------
class TeleopFrankaEnv(FrankaEnv):
    """扩展 FrankaEnv：get_im 同时返回观测（128x128）和全分辨率帧（640x480）。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._full_res_frames = {}

    def get_im(self):
        images = {}
        display_images = {}
        full_res = {}
        for key, cap in self.cap.items():
            try:
                rgb = cap.read()
                full_res[key] = rgb.copy()
                resized = cv2.resize(rgb, OBS_DIM)
                images[key] = resized[..., ::-1]   # BGR → RGB
                display_images[key] = resized
                display_images[key + "_full"] = rgb
            except queue.Empty:
                input(f"{key} 相机卡顿，检查连接后按 Enter 重连...")
                cap.close()
                self.init_cameras(self.config.REALSENSE_CAMERAS)
                return self.get_im()

        self._full_res_frames = full_res
        if self.display_image:
            self.img_queue.put(display_images)
        return images

    @property
    def full_res_frames(self):
        return copy.deepcopy(self._full_res_frames)


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------
def _as_flat(arr):
    """确保值为 1 维 numpy float32 数组，方便 HDF5 存储。"""
    return np.atleast_1d(np.asarray(arr, dtype=np.float32))


def _stack_column(records):
    """将 list of (1D array or scalar) 堆叠为 (T, D) float32 数组。"""
    flat = [_as_flat(r) for r in records]
    return np.stack(flat, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------
def main(_):
    if not FLAGS.wrist_cam_serial or not FLAGS.side_cam_serial:
        print("错误：必须通过 --wrist_cam_serial 和 --side_cam_serial 指定相机序列号")
        sys.exit(1)

    reset_angles = [float(x) for x in FLAGS.reset_joint_angles]
    num_episodes = FLAGS.num_episodes
    control_hz = FLAGS.control_hz
    output_root = os.path.join(FLAGS.output_dir, FLAGS.task_name)
    videos_root = os.path.join(output_root, "videos")
    os.makedirs(videos_root, exist_ok=True)

    print("=" * 60)
    print("  Franka Xbox 遥操作数据集采集")
    print(f"  任务: {FLAGS.task_name}")
    print(f"  目标 episode 数: {num_episodes}")
    print(f"  控制频率: {control_hz} Hz")
    print(f"  相机帧率: {FLAGS.camera_fps} fps")
    print(f"  复位关节角度: {reset_angles}")
    print(f"  输出目录: {output_root}")
    print("=" * 60)
    print("  摇杆: 左=XY | 右Y=Z | LT/RT=夹爪")
    print("  A (×): 保存+复位 | B (○): 丢弃+复位")
    print("  X (□): 结束采集 | Y (△): 暂停/恢复")
    print("=" * 60)

    # ---- 构建环境 ----
    config = TeleopEnvConfig(
        server_url=FLAGS.robot_server_url,
        wrist_serial=FLAGS.wrist_cam_serial,
        side_serial=FLAGS.side_cam_serial,
        camera_fps=FLAGS.camera_fps,
    )
    env = TeleopFrankaEnv(hz=control_hz, fake_env=False, save_video=False, config=config)
    env = XboxTeleopWrapper(env)
    teleop_env = env     # 保留 XboxTeleopWrapper 引用，用于直接调用 step()
    env = RelativeFrame(env)
    print("环境初始化完成。")

    def joint_reset():
        requests.post(FLAGS.robot_server_url + "update_param", json=config.PRECISION_PARAM)
        time.sleep(0.3)
        requests.post(
            FLAGS.robot_server_url + "jointreset",
            json={"joint_angles": reset_angles},
        )
        time.sleep(1.0)
        requests.post(FLAGS.robot_server_url + "update_param", json=config.COMPLIANCE_PARAM)
        time.sleep(0.3)

    # ---- 采集状态 ----
    saved_count = 0
    episode_buf = None      # 当前 episode 帧缓存
    ep_tmp_dir = None        # 临时目录
    ep_video_writers = None  # cv2.VideoWriter dict
    step_count = 0

    def _open_video_writers(ep_dir):
        writers = {}
        for cam_name in env.unwrapped.cap.keys():
            path = os.path.join(ep_dir, f"{cam_name}.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writers[cam_name] = cv2.VideoWriter(path, fourcc, control_hz, CAMERA_DIM)
        return writers

    def _close_video_writers(writers):
        if writers:
            for w in writers.values():
                w.release()

    def start_episode():
        nonlocal episode_buf, ep_tmp_dir, ep_video_writers, step_count
        ep_idx = saved_count + 1
        ep_tmp_dir = os.path.join(output_root, f"episode_{ep_idx:03d}_tmp")
        os.makedirs(ep_tmp_dir, exist_ok=True)
        episode_buf = {
            "tcp_pose": [],
            "joint_positions": [],
            "joint_velocities": [],
            "gripper_pos": [],
            "tcp_force": [],
            "tcp_torque": [],
            "action": [],
            "timestamps": [],
        }
        ep_video_writers = _open_video_writers(ep_tmp_dir)
        step_count = 0

    def finish_episode(save):
        nonlocal saved_count, episode_buf, ep_tmp_dir, ep_video_writers
        _close_video_writers(ep_video_writers)
        ep_video_writers = None

        if not save or episode_buf is None or len(episode_buf["action"]) == 0:
            if ep_tmp_dir and os.path.exists(ep_tmp_dir):
                shutil.rmtree(ep_tmp_dir)
            episode_buf = None
            ep_tmp_dir = None
            if save:
                print("  [跳过] 没有数据可保存")
            else:
                print("  ✗ Episode 已丢弃")
            return

        # 堆叠帧数据
        data = {k: _stack_column(v) for k, v in episode_buf.items()}
        T = len(data["action"])

        # 重命名目录
        final_dir = os.path.join(output_root, f"episode_{saved_count:03d}")
        if os.path.exists(final_dir):
            shutil.rmtree(final_dir)
        os.rename(ep_tmp_dir, final_dir)

        # 移动视频到 videos/
        for cam_name in env.unwrapped.cap.keys():
            src = os.path.join(final_dir, f"{cam_name}.mp4")
            dst = os.path.join(videos_root, f"episode_{saved_count:03d}_{cam_name}.mp4")
            if os.path.exists(src):
                os.rename(src, dst)

        # 写 HDF5
        h5_path = os.path.join(final_dir, "data.h5")
        with h5py.File(h5_path, "w") as f:
            obs_grp = f.create_group("observations")
            obs_grp.create_dataset("tcp_pose", data=data["tcp_pose"])
            obs_grp.create_dataset("joint_positions", data=data["joint_positions"])
            obs_grp.create_dataset("joint_velocities", data=data["joint_velocities"])
            obs_grp.create_dataset("gripper_pos", data=data["gripper_pos"])
            obs_grp.create_dataset("tcp_force", data=data["tcp_force"])
            obs_grp.create_dataset("tcp_torque", data=data["tcp_torque"])
            f.create_dataset("action", data=data["action"])
            f.create_dataset("timestamp", data=data["timestamps"])
            f.attrs["episode_index"] = saved_count
            f.attrs["num_frames"] = T
            f.attrs["control_hz"] = control_hz

        print(f"  ✓ Episode {saved_count:03d} 已保存 ({T} 帧)")
        saved_count += 1
        episode_buf = None
        ep_tmp_dir = None

    # ---- 首次初始化 ----
    def do_episode_reset():
        """关节复位 + 将 Cartesian 复位目标同步为当前 TCP 实际位姿 + 环境 reset"""
        joint_reset()
        env.unwrapped.update_currpos()
        env.unwrapped.resetpos = env.unwrapped.currpos.copy()
        time.sleep(0.3)
        return env.reset()

    obs, _ = do_episode_reset()
    start_episode()

    print("\n开始采集。操作手柄控制机械臂...\n")

    try:
        while saved_count < num_episodes:
            # ---- 暂停循环 ----
            while teleop_env.paused:
                time.sleep(0.1)
                teleop_env.controller.update()
                teleop_env.get_episode_buttons()
            if teleop_env.quit_requested:
                break

            # ---- 获取控制器动作并执行一步 ----
            # 传零动作，wrapper 内部会读取手柄并替换
            # 直接调用 XboxTeleopWrapper.step()，绕过 RelativeFrame，
            # 与 record_success_fail.py 保持一致的模式
            action = np.zeros(7, dtype=np.float32)
            next_obs, rew, done, truncated, info = teleop_env.step(action)
            actual_action = info.get("intervene_action", action)

            # 诊断输出：每 50 步打印一次手柄实际下发的动作量
            if step_count % 100 == 0:
                dx, dy, dz = actual_action[:3]
                print(f"  [DEBUG] step {step_count}: 手柄动作量 dx={dx:+.4f} dy={dy:+.4f} dz={dz:+.4f} | 夹爪={actual_action[6]:+.4f}")

            step_count += 1

            # ---- 读取按钮事件 ----
            buttons = teleop_env.get_episode_buttons()

            if buttons["quit"]:
                print("\n  X 键触发：结束采集")
                break

            # ---- 存储帧 ----
            state = obs["state"]
            episode_buf["tcp_pose"].append(state["tcp_pose"])
            episode_buf["joint_positions"].append(env.unwrapped.q.copy())
            episode_buf["joint_velocities"].append(env.unwrapped.dq.copy())
            episode_buf["gripper_pos"].append(state["gripper_pose"])
            episode_buf["tcp_force"].append(state["tcp_force"])
            episode_buf["tcp_torque"].append(state["tcp_torque"])
            episode_buf["action"].append(actual_action)
            episode_buf["timestamps"].append(time.time())

            # ---- 写全分辨率视频帧 ----
            full_frames = env.unwrapped.full_res_frames
            for cam_name, writer in ep_video_writers.items():
                if cam_name in full_frames:
                    writer.write(full_frames[cam_name])

            obs = next_obs

            # ---- 按钮动作 ----
            if buttons["save"]:
                print("\n  A 键触发：保存 episode")
                finish_episode(save=True)
                if saved_count >= num_episodes:
                    print(f"\n  已采集 {saved_count} 条 episode，任务完成。")
                    break
                obs, _ = do_episode_reset()
                start_episode()
                continue

            if buttons["discard"]:
                print("\n  B 键触发：丢弃 episode")
                finish_episode(save=False)
                obs, _ = do_episode_reset()
                start_episode()
                continue

            # ---- 超步数 ----
            if step_count >= FLAGS.max_episode_steps:
                print(f"\n  达到最大步数 ({FLAGS.max_episode_steps})，自动保存")
                finish_episode(save=True)
                if saved_count >= num_episodes:
                    break
                obs, _ = do_episode_reset()
                start_episode()

    except KeyboardInterrupt:
        print("\n用户手动中断。正在保存当前数据...")

    finally:
        # 收尾：保存或丢弃当前 episode
        _close_video_writers(ep_video_writers)
        ep_video_writers = None  # 防止 finish_episode 内二次 release
        if episode_buf is not None and len(episode_buf["action"]) > 0:
            print("保存最后一个未完成的 episode...")
            finish_episode(save=True)
        elif ep_tmp_dir and os.path.exists(ep_tmp_dir):
            shutil.rmtree(ep_tmp_dir)

        # ---- 全局元数据 ----
        metadata = {
            "task_name": FLAGS.task_name,
            "robot_type": "franka",
            "control_mode": "cartesian_impedance",
            "action_space": "ee_delta_7d",
            "action_dim": 7,
            "state_fields": [
                "tcp_pose", "joint_positions", "joint_velocities",
                "gripper_pos", "tcp_force", "tcp_torque",
            ],
            "cameras": {
                "wrist_1": {"resolution": list(CAMERA_DIM), "fps": FLAGS.camera_fps},
                "side": {"resolution": list(CAMERA_DIM), "fps": FLAGS.camera_fps},
            },
            "control_hz": control_hz,
            "video_fps": control_hz,
            "reset_joint_angles": reset_angles,
            "num_episodes": saved_count,
            "collected_at": datetime.datetime.now().isoformat(),
        }
        with open(os.path.join(output_root, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        env.close()
        print(f"\n采集结束。共保存 {saved_count} 条 episode。")
        print(f"数据目录: {output_root}")


if __name__ == "__main__":
    app.run(main)
