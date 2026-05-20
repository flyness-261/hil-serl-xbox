"""Gym Interface for Franka"""
import os
import numpy as np
import gymnasium as gym
import cv2
import copy
from scipy.spatial.transform import Rotation
import time
import requests
import queue
import threading
from datetime import datetime
from collections import OrderedDict
from typing import Dict

from franka_env.camera.video_capture import VideoCapture
from franka_env.camera.rs_capture import RSCapture
from franka_env.utils.rotations import euler_2_quat, quat_2_euler
#从图像中获取环境信息，通过读取机器人传感器数据获取机器人状态，通过发送指令给机器人控制机器人

class ImageDisplayer(threading.Thread):
    """后台线程，实时显示相机图像流（优先全分辨率），叠加 FPS 和分辨率信息"""

    def __init__(self, queue, name):
        threading.Thread.__init__(self)
        self.queue = queue
        self.daemon = True
        self.name = name

    def run(self):
        import time

        fps_counter = 0
        fps_timer = time.time()
        fps_display = 0.0

        while True:
            img_array = self.queue.get()
            if img_array is None:
                break

            # 优先使用全分辨率帧（_full 后缀），否则回退到观测分辨率
            full_keys = {k.replace("_full", ""): v for k, v in img_array.items() if k.endswith("_full")}
            if full_keys:
                frames = list(full_keys.values())
                h, w = frames[0].shape[:2]
                display_h = h
            else:
                frames = [v for k, v in img_array.items() if "full" not in k]
                frames = [cv2.resize(f, (320, 240)) for f in frames]
                h, w = 240, 320
                display_h = h

            panel = np.concatenate(frames, axis=1)

            # FPS 计算
            fps_counter += 1
            now = time.time()
            if now - fps_timer >= 1.0:
                fps_display = fps_counter / (now - fps_timer)
                fps_counter = 0
                fps_timer = now

            # 叠加相机名称 / 分辨率 / FPS
            font = cv2.FONT_HERSHEY_SIMPLEX
            for i, (cam_name, _) in enumerate(full_keys.items() if full_keys else enumerate(frames)):
                x0 = i * (panel.shape[1] // max(len(frames), 1))
                cv2.putText(panel, cam_name, (x0 + 5, 25), font, 0.6, (0, 255, 0), 2)
                res_text = f"{frames[0].shape[1]}x{frames[0].shape[0]}"
                cv2.putText(panel, res_text, (x0 + 5, display_h - 20), font, 0.5, (0, 255, 0), 1)

            cv2.putText(panel, f"FPS: {fps_display:.1f}", (5, panel.shape[0] - 5),
                        font, 0.55, (0, 255, 255), 2)

            cv2.imshow(self.name, panel)
            cv2.waitKey(1)


##############################################################################


class DefaultEnvConfig:
    """配置容器（纯数据类）. 
    作用:作为命名空间，将相关的配置常量组织在一起。
    这些变量直接定义在class语句块下,而不是在__init__方法中,它们属于类对象本身,而非类的实例
    """

    SERVER_URL: str = "http://127.0.0.1:5000/"
    REALSENSE_CAMERAS: Dict = {
        "wrist_1": "130322274175",
        "wrist_2": "127122270572",
    }
    #下面这些配置都使用的是变量注解语法：variable_name : type = value
    IMAGE_CROP: dict[str, callable] = {}
    TARGET_POSE: np.ndarray = np.zeros((6,))
    GRASP_POSE: np.ndarray = np.zeros((6,))
    REWARD_THRESHOLD: np.ndarray = np.zeros((6,))
    ACTION_SCALE = np.zeros((3,))   #动作空间的缩放比例(平移、旋转、夹爪)
    RESET_POSE = np.zeros((6,))
    RANDOM_RESET = False
    RANDOM_XY_RANGE = (0.0,)
    RANDOM_RZ_RANGE = (0.0,)
    ABS_POSE_LIMIT_HIGH = np.zeros((6,))
    ABS_POSE_LIMIT_LOW = np.zeros((6,))
    COMPLIANCE_PARAM: Dict[str, float] = {}#这种声明方式表示：字典的key必须为字符串，value必须为float.
    RESET_PARAM: Dict[str, float] = {}
    PRECISION_PARAM: Dict[str, float] = {}
    LOAD_PARAM: Dict[str, float] = {
        "mass": 0.0,
        "F_x_center_load": [0.0, 0.0, 0.0],
        "load_inertia": [0, 0, 0, 0, 0, 0, 0, 0, 0]
    }
    DISPLAY_IMAGE: bool = True
    GRIPPER_SLEEP: float = 0.6
    MAX_EPISODE_LENGTH: int = 100
    JOINT_RESET_PERIOD: int = 0


##############################################################################


class FrankaEnv(gym.Env):
    """
    核心环境类,继承自gym.Env.实现了强化学习所需的标准接口,封装了具体的机器人控制逻辑、相机读取和状态观测。
    充当RL算法和物理机器人硬件之间的翻译官
    """
    def __init__(
        self,
        hz=10,
        fake_env=False,
        save_video=False,
        config: DefaultEnvConfig = None,
        set_load=False,
    ):
        """
        作用：初始化环境，负责建立连接和定义“规则”
            配置加载:从config对象中读取关键参数

        """
        self.action_scale = config.ACTION_SCALE
        self._TARGET_POSE = config.TARGET_POSE
        self._RESET_POSE = config.RESET_POSE
        self._REWARD_THRESHOLD = config.REWARD_THRESHOLD
        self.url = config.SERVER_URL
        self.config = config
        self.max_episode_length = config.MAX_EPISODE_LENGTH
        self.display_image = config.DISPLAY_IMAGE
        self.gripper_sleep = config.GRIPPER_SLEEP

        # convert last 3 elements from euler to quat, from size (6,) to (7,)
        self.resetpos = np.concatenate(
            [config.RESET_POSE[:3], euler_2_quat(config.RESET_POSE[3:])]
        )
        self._update_currpos()
        self.last_gripper_act = time.time()
        self.lastsent = time.time()
        self.randomreset = config.RANDOM_RESET
        self.random_xy_range = config.RANDOM_XY_RANGE
        self.random_rz_range = config.RANDOM_RZ_RANGE
        self.hz = hz
        self.joint_reset_cycle = config.JOINT_RESET_PERIOD  # reset the robot joint every 200 cycles
        self._last_cmd_pos = None  # 上一帧下发的位姿，摇杆不动时维持不变防止重力下沉

        self.save_video = save_video
        if self.save_video:
            print("Saving videos!")
            self.recording_frames = []

        # boundary box
        self.xyz_bounding_box = gym.spaces.Box(
            config.ABS_POSE_LIMIT_LOW[:3],
            config.ABS_POSE_LIMIT_HIGH[:3],
            dtype=np.float64,
        )
        self.rpy_bounding_box = gym.spaces.Box(
            config.ABS_POSE_LIMIT_LOW[3:],
            config.ABS_POSE_LIMIT_HIGH[3:],
            dtype=np.float64,
        )
        # Action/Observation Space
        self.action_space = gym.spaces.Box(
            np.ones((7,), dtype=np.float32) * -1,
            np.ones((7,), dtype=np.float32),
        )
        #定义了agent可以输出的动作范围
        """
        .Box是gym库中用于表示连续空间的类
        .Box(low, high, shape)
            np.ones((7,), dtype=np.float32) * -1  表示创建一个全为-1的7维向量(动作向量中的每个元素的最小值为-1)
            np.ones((7,), dtype=np.float32)  表示创建一个全为1的7维向量(动作向量中的每个元素的最大值为1)
        TCP:末端执行器  0,1,2:位置控制  3,4,5:姿态控制  6:夹爪控制
        这里进行归一化(限制在-1,1之间)的目的是方便神经网络使用。
        """

        #定义观测空间，定义了agent能“看到”的数据格式
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(
                    {
                        "tcp_pose": gym.spaces.Box(
                            -np.inf, np.inf, shape=(7,)
                        ),  # xyz + quat
                        "tcp_vel": gym.spaces.Box(-np.inf, np.inf, shape=(6,)),
                        "gripper_pose": gym.spaces.Box(-1, 1, shape=(1,)),
                        "tcp_force": gym.spaces.Box(-np.inf, np.inf, shape=(3,)),
                        "tcp_torque": gym.spaces.Box(-np.inf, np.inf, shape=(3,)),
                    }
                ),
                "images": gym.spaces.Dict(
                    {key: gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8) 
                                for key in config.REALSENSE_CAMERAS}
                ),
            }
        )
        self.cycle_count = 0

        if fake_env:
            return

        self.cap = None
        self.init_cameras(config.REALSENSE_CAMERAS)  #初始化摄像头驱动
        if self.display_image:
            self.img_queue = queue.Queue()
            self.displayer = ImageDisplayer(self.img_queue, self.url)
            self.displayer.start() #启动一个后台线程来实时显示图像，防止图像渲染阻塞训练主循环。

        if set_load:
            input("Put arm into programing mode and press enter.")
            requests.post(self.url + "set_load", json=self.config.LOAD_PARAM)
            input("Put arm into execution mode and press enter.")
            for _ in range(2):
                self._recover()
                time.sleep(1)

        if not fake_env:
            from pynput import keyboard
            self.terminate = False
            def on_press(key):
                if key == keyboard.Key.esc:
                    self.terminate = True
            self.listener = keyboard.Listener(on_press=on_press)
            self.listener.start()

        print("Initialized Franka")

    def clip_safety_box(self, pose: np.ndarray) -> np.ndarray:
        """Clip the pose to be within the safety box."""
        #位置限制
        pose[:3] = np.clip(
            pose[:3], self.xyz_bounding_box.low, self.xyz_bounding_box.high
        )
        #姿态转换：处理位姿的后4个元素（四元数），转换为欧拉角，便于进行值限制
        euler = Rotation.from_quat(pose[3:]).as_euler("xyz")

        # 对欧拉角第一维(roll，绕x轴)的数据进行限制
        #限制原因：欧拉角存在周期性（$\pi$ 和 $-\pi$ 是相接的），直接截断可能会导致跳变。
        sign = np.sign(euler[0])
        euler[0] = sign * (
            np.clip(
                np.abs(euler[0]),
                self.rpy_bounding_box.low[0],
                self.rpy_bounding_box.high[0],
            )
        )

        euler[1:] = np.clip(
            euler[1:], self.rpy_bounding_box.low[1:], self.rpy_bounding_box.high[1:]
        )
        pose[3:] = Rotation.from_euler("xyz", euler).as_quat()

        return pose
#！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！
    def step(self, action: np.ndarray) -> tuple:  #np.ndarray是action   ->tuple(元组)是返回类型
        """standard gym step function.
        作用:RL Agent与真实机器人交互的核心循环,每当Agent决定执行一个动作时,都会调用这个函数
        RL训练中最关键的函数,接收Agent的动作,驱动机器人,并返回反馈。
        具体实现功能：
            将抽象的神经网络输出(数值)转化为具体的机器人运动(物理指令),还负责维护控制频率、保障安全以及计算奖励

        input: action 一个 NumPy 数组，通常包含 7 个浮点数（[-1, 1]），分别代表 [dx, dy, dz, drx, dry, drz, gripper]
        output: 返回标准的 Gym 5元组 (observation, reward, terminated, truncated, info)
        """
        start_time = time.time()
        action = np.clip(action, self.action_space.low, self.action_space.high) 

        #计算目标位置 采取增量控制：Agent输出的不是绝对坐标，而是"相对于当前位置移动多少"
        xyz_delta = action[:3]

        # 混合策略：摇杆动时从当前实际位置累积增量（防止目标位姿漂移出工作空间），
        # 摇杆不动时维持上次下发的指令位姿（防止重力下沉）
        active = np.any(np.abs(xyz_delta) > 1e-6) or np.any(np.abs(action[3:6]) > 1e-6)

        if active:
            # 摇杆活跃：以实际位置为基准 + 增量（每次重锚定，防止无限累积）
            self.nextpos = self.currpos.copy()
            self.nextpos[:3] = self.nextpos[:3] + xyz_delta * self.action_scale[0]
            self.nextpos[3:] = (
                Rotation.from_rotvec(action[3:6] * self.action_scale[1])
                * Rotation.from_quat(self.currpos[3:])
            ).as_quat()
            self._last_cmd_pos = self.nextpos.copy()
        elif self._last_cmd_pos is not None:
            # 摇杆不动：维持上次指令位姿，不被重力拉低
            self.nextpos = self._last_cmd_pos.copy()
        else:
            self.nextpos = self.currpos.copy()

        gripper_action = action[6] * self.action_scale[2]

        # 诊断输出：每 100 帧打印 FrankaEnv 层级收到的动作量
        if not hasattr(self, '_step_count'):
            self._step_count = 0
        if self._step_count % 100 == 0:
            print(f"[FrankaEnv.step] 收到动作: xyz_delta=({xyz_delta[0]:+.4f}, {xyz_delta[1]:+.4f}, {xyz_delta[2]:+.4f}) "
                  f"| 缩放后=({xyz_delta[0]*self.action_scale[0]:+.4f}, {xyz_delta[1]*self.action_scale[0]:+.4f}, {xyz_delta[2]*self.action_scale[0]:+.4f}) "
                  f"| 目标位置: ({self.nextpos[0]:.4f}, {self.nextpos[1]:.4f}, {self.nextpos[2]:.4f})")
        self._step_count += 1

        self._send_gripper_command(gripper_action)
        self._send_pos_command(self.clip_safety_box(self.nextpos))

        self.curr_path_length += 1
        dt = time.time() - start_time
        time.sleep(max(0, (1.0 / self.hz) - dt))

        self._update_currpos()   #通过传感器获取此时的机器人位置
        ob = self._get_obs()     #构建观测，将零散的传感器数据组装成RL算法能够理解的标准数据结构。
        reward = self.compute_reward(ob)  #该函数从ob中获取当前的TCP位姿，计算它与预设目标位姿之间的欧式距离和角度差
        #这里计算的是稀疏奖励，如果误差小于阈值，则返回True，表示成功。

        done = self.curr_path_length >= self.max_episode_length or reward or self.terminate
        return ob, int(reward), done, False, {"succeed": reward}  #返回一个元组，包含观测、奖励、是否结束、截断、信息

    def compute_reward(self, obs) -> bool:
        current_pose = obs["state"]["tcp_pose"]    #这里是字典的嵌套，其中"state"的值是字典，"tcp_pose"是前面这个字典的键
        # convert from quat to euler first
        current_rot = Rotation.from_quat(current_pose[3:]).as_matrix()
        target_rot = Rotation.from_euler("xyz", self._TARGET_POSE[3:]).as_matrix()
        diff_rot = current_rot.T  @ target_rot
        diff_euler = Rotation.from_matrix(diff_rot).as_euler("xyz")
        delta = np.abs(np.hstack([current_pose[:3] - self._TARGET_POSE[:3], diff_euler]))
        # print(f"Delta: {delta}")
        if np.all(delta < self._REWARD_THRESHOLD):
            return True
        else:
            # print(f'Goal not reached, the difference is {delta}, the desired threshold is {self._REWARD_THRESHOLD}')
            return False

    def get_im(self) -> Dict[str, np.ndarray]:
        """Get images from the realsense cameras.
        从相机中获取图像
        """
        images = {}
        display_images = {}
        full_res_images = {}  # New dictionary to store full resolution cropped images
        for key, cap in self.cap.items():
            try:
                rgb = cap.read()
                cropped_rgb = self.config.IMAGE_CROP[key](rgb) if key in self.config.IMAGE_CROP else rgb
                resized = cv2.resize(
                    cropped_rgb, self.observation_space["images"][key].shape[:2][::-1]
                )
                images[key] = resized[..., ::-1]
                display_images[key] = resized
                display_images[key + "_full"] = cropped_rgb
                full_res_images[key] = copy.deepcopy(cropped_rgb)  # Store the full resolution cropped image
            except queue.Empty:
                input(
                    f"{key} camera frozen. Check connect, then press enter to relaunch..."
                )
                cap.close()
                self.init_cameras(self.config.REALSENSE_CAMERAS)
                return self.get_im()

        # Store full resolution cropped images separately
        if self.save_video:
            self.recording_frames.append(full_res_images)

        if self.display_image:
            self.img_queue.put(display_images)
        return images

    def interpolate_move(self, goal: np.ndarray, timeout: float):
        """Move the robot to the goal position with linear interpolation.
        让机器人在指定时间内，平滑地从当前位置移动到目标位置
        """
        if goal.shape == (6,):
            goal = np.concatenate([goal[:3], euler_2_quat(goal[3:])])
        #路径生成代码：_update_currpos()获取当前位置作为起点，steps为计算的步数，path为通过Numpy的线性插值函数函数生成的起点终点之间的基于中间点的平滑轨迹
        steps = int(timeout * self.hz)
        self._update_currpos()
        path = np.linspace(self.currpos, goal, steps)
        #执行轨迹
        for p in path:
            self._send_pos_command(p)
            time.sleep(1 / self.hz)
        #最后再次从传感器读取最终的实际位置currpos,确保环境状态与物理世界同步
        self.nextpos = p
        self._update_currpos()

    def go_to_reset(self, joint_reset=False):
        """
        重置
        The concrete steps to perform reset should be
        implemented each subclass for the specific task.
        Should override this method if custom reset procedure is needed.
        """
        # Change to precision mode for reset        # Use compliance mode for coupled reset
        self._update_currpos()
        self._send_pos_command(self.currpos)
        time.sleep(0.3)
        requests.post(self.url + "update_param", json=self.config.PRECISION_PARAM)
        time.sleep(0.5)

        # Perform joint reset if needed
        if joint_reset:
            print("JOINT RESET")
            requests.post(self.url + "jointreset")
            time.sleep(0.5)

        # Perform Carteasian reset
        if self.randomreset:  # randomize reset position in xy plane
            reset_pose = self.resetpos.copy()
            reset_pose[:2] += np.random.uniform(
                -self.random_xy_range, self.random_xy_range, (2,)
            )
            euler_random = self._RESET_POSE[3:].copy()
            euler_random[-1] += np.random.uniform(
                -self.random_rz_range, self.random_rz_range
            )
            reset_pose[3:] = euler_2_quat(euler_random)
            self.interpolate_move(reset_pose, timeout=1)
        else:
            reset_pose = self.resetpos.copy()
            self.interpolate_move(reset_pose, timeout=1)

        # Change to compliance mode
        requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)

    def reset(self, joint_reset=False, **kwargs):
        """
        gym环境的标准接口,用于每一轮开始前将环境重置到初始状态
        """
        self.last_gripper_act = time.time()
        requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)
        if self.save_video:
            self.save_video_recording()

        self.cycle_count += 1
        if self.joint_reset_cycle!=0 and self.cycle_count % self.joint_reset_cycle == 0:
            self.cycle_count = 0
            joint_reset = True

        self._recover()
        self.go_to_reset(joint_reset=joint_reset)
        self._recover()
        self.curr_path_length = 0

        self._update_currpos()
        self._last_cmd_pos = self.currpos.copy()  # 初始化指令位姿
        obs = self._get_obs()
        self.terminate = False
        return obs, {"succeed": False}

    def save_video_recording(self):
        try:
            if len(self.recording_frames):
                if not os.path.exists('./videos'):
                    os.makedirs('./videos')
                
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                
                for camera_key in self.recording_frames[0].keys():
                    if self.url == "http://127.0.0.1:5000/":
                        video_path = f'./videos/left_{camera_key}_{timestamp}.mp4'
                    else:
                        video_path = f'./videos/right_{camera_key}_{timestamp}.mp4'
                    
                    # Get the shape of the first frame for this camera
                    first_frame = self.recording_frames[0][camera_key]
                    height, width = first_frame.shape[:2]
                    
                    video_writer = cv2.VideoWriter(
                        video_path,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        10,
                        (width, height),
                    )
                    
                    for frame_dict in self.recording_frames:
                        video_writer.write(frame_dict[camera_key])
                    
                    video_writer.release()
                    print(f"Saved video for camera {camera_key} at {video_path}")
                
            self.recording_frames.clear()
        except Exception as e:
            print(f"Failed to save video: {e}")

    def init_cameras(self, name_serial_dict=None):
        """Init both wrist cameras."""
        if self.cap is not None:  # close cameras if they are already open
            self.close_cameras()

        self.cap = OrderedDict()
        for cam_name, kwargs in name_serial_dict.items():
            cap = VideoCapture(
                RSCapture(name=cam_name, **kwargs)
            )
            self.cap[cam_name] = cap

    def close_cameras(self):
        """Close both wrist cameras."""
        try:
            for cap in self.cap.values():
                cap.close()
        except Exception as e:
            print(f"Failed to close cameras: {e}")

    def _recover(self):
        """Internal function to recover the robot from error state."""
        requests.post(self.url + "clearerr")

    def _send_pos_command(self, pos: np.ndarray):
        """Internal function to send position command to the robot.
        通过HTTP网络将控制信号从算法层面发送给机器人"""
        self._recover()
        arr = np.array(pos).astype(np.float32)
        data = {"arr": arr.tolist()}
        # --- 添加以下调试打印 ---
        # 打印当前尝试发送给服务器的绝对坐标目标值（前3位是XYZ）
        #print(f"DEBUG [Client]: 正在发起 HTTP POST 请求到 {self.url + 'pose'}")
        #print(f"DEBUG [Client]: 发送的目标位姿 arr[:3] = {arr[:3]}")
        # -----------------------

        try:
            response = requests.post(self.url + "pose", json=data, timeout=0.2)
            # 检查服务器返回的状态码
            if response.status_code != 200:
                print(f"⚠️ DEBUG [Server Error]: 服务器返回状态码 {response.status_code}")
        except requests.exceptions.RequestException as e:
            print(f"❌ DEBUG [Network Error]: 无法连接到服务器! 错误原因: {e}")

        requests.post(self.url + "pose", json=data)

    def _send_gripper_command(self, pos: float, mode="binary"):
        """Internal function to send gripper command to the robot."""
        if mode == "binary":
            if (pos <= -0.5) and (self.curr_gripper_pos > 0.85) and (time.time() - self.last_gripper_act > self.gripper_sleep):  # close gripper
                requests.post(self.url + "close_gripper")
                self.last_gripper_act = time.time()
                time.sleep(self.gripper_sleep)
            elif (pos >= 0.5) and (self.curr_gripper_pos < 0.85) and (time.time() - self.last_gripper_act > self.gripper_sleep):  # open gripper
                requests.post(self.url + "open_gripper")
                self.last_gripper_act = time.time()
                time.sleep(self.gripper_sleep)
            else: 
                return
        elif mode == "continuous":
            raise NotImplementedError("Continuous gripper control is optional")

    def _update_currpos(self):
        """
        从底层的机器人控制服务器同步更新最新的物理状态数据
        Internal function to get the latest state of the robot and its gripper.
        """
        ps = requests.post(self.url + "getstate").json()
        self.currpos = np.array(ps["pose"])
        self.currvel = np.array(ps["vel"])

        self.currforce = np.array(ps["force"])
        self.currtorque = np.array(ps["torque"])
        self.currjacobian = np.reshape(np.array(ps["jacobian"]), (6, 7))

        self.q = np.array(ps["q"])
        self.dq = np.array(ps["dq"])

        self.curr_gripper_pos = np.array(ps["gripper_pos"])

    def update_currpos(self):
        """
        Internal function to get the latest state of the robot and its gripper.
        """
        ps = requests.post(self.url + "getstate").json()
        self.currpos = np.array(ps["pose"])
        self.currvel = np.array(ps["vel"])

        self.currforce = np.array(ps["force"])
        self.currtorque = np.array(ps["torque"])
        self.currjacobian = np.reshape(np.array(ps["jacobian"]), (6, 7))

        self.q = np.array(ps["q"])
        self.dq = np.array(ps["dq"])

        self.curr_gripper_pos = np.array(ps["gripper_pos"])

    def _get_obs(self) -> dict:
        images = self.get_im()
        state_observation = {
            "tcp_pose": self.currpos,
            "tcp_vel": self.currvel,
            "gripper_pose": self.curr_gripper_pos,
            "tcp_force": self.currforce,
            "tcp_torque": self.currtorque,
        }
        return copy.deepcopy(dict(images=images, state=state_observation))

    def close(self):
        if hasattr(self, 'listener'):
            self.listener.stop()
        self.close_cameras()
        if self.display_image:
            self.img_queue.put(None)
            cv2.destroyAllWindows()
            self.displayer.join()