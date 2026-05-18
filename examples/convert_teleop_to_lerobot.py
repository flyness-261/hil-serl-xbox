"""
将 collect_teleop_dataset.py 采集的 HDF5 + MP4 数据集转换为 LeRobot 标准格式。

用法：
  python examples/convert_teleop_to_lerobot.py \
      --input_dir ./teleop_data/pickup \
      --output_dir ./lerobot_data/pickup

输出目录结构：
  lerobot_data/pickup/
    data/chunk-000/
      episode_000000.parquet
      ...
    videos/chunk-000/
      observation.images.wrist_1/
        episode_000000.mp4
        ...
      observation.images.side/
        episode_000000.mp4
        ...
    meta/
      info.json
"""

import argparse
import json
import os
import shutil
import sys

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def convert_to_lerobot(input_dir, output_dir, robot_type="franka"):
    input_dir = os.path.abspath(input_dir)
    output_dir = os.path.abspath(output_dir)

    # ---- 读取元数据 ----
    meta_path = os.path.join(input_dir, "metadata.json")
    if not os.path.exists(meta_path):
        print(f"错误：找不到 {meta_path}")
        sys.exit(1)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    camera_names = list(meta["cameras"].keys())
    num_episodes = meta["num_episodes"]
    control_hz = meta["control_hz"]

    # ---- 输出目录 ----
    data_dir = os.path.join(output_dir, "data", "chunk-000")
    video_dir = os.path.join(output_dir, "videos", "chunk-000")
    meta_dir = os.path.join(output_dir, "meta")
    for d in [data_dir, meta_dir]:
        os.makedirs(d, exist_ok=True)

    for cam in camera_names:
        os.makedirs(
            os.path.join(video_dir, f"observation.images.{cam}"), exist_ok=True
        )

    # ---- 逐 episode 转换 ----
    state_dim = None
    action_dim = None
    global_frame_offset = 0
    converted = 0

    for ep_idx in range(num_episodes):
        h5_path = os.path.join(input_dir, f"episode_{ep_idx:03d}", "data.h5")
        if not os.path.exists(h5_path):
            print(f"  [跳过] episode_{ep_idx:03d}/data.h5 不存在")
            continue

        with h5py.File(h5_path, "r") as f:
            tcp_pose = f["observations/tcp_pose"][:]          # (T, 7)
            joint_pos = f["observations/joint_positions"][:]  # (T, 7)
            joint_vel = f["observations/joint_velocities"][:] # (T, 7)
            gripper = f["observations/gripper_pos"][:]        # (T, 1)
            force = f["observations/tcp_force"][:]            # (T, 3)
            torque = f["observations/tcp_torque"][:]          # (T, 3)
            action = f["action"][:]                           # (T, 7)
            ts = f["timestamp"][:]                            # (T,)

        T = len(action)
        if T == 0:
            continue

        # 拼接 state 向量
        state = np.concatenate(
            [tcp_pose, joint_pos, joint_vel, gripper, force, torque],
            axis=1,
        ).astype(np.float32)                                   # (T, D)
        action = action.astype(np.float32)

        if state_dim is None:
            state_dim = state.shape[1]
            action_dim = action.shape[1]

        # 相对时间戳（秒，从 0 开始）
        ts_norm = (ts - ts[0]).astype(np.float32)

        # ---- 构建 PyArrow Table ----
        table = pa.table({
            "observation.state": pa.array(
                [s.tolist() for s in state],
                type=pa.list_(pa.float32()),
            ),
            "action": pa.array(
                [a.tolist() for a in action],
                type=pa.list_(pa.float32()),
            ),
            "episode_index": pa.array([ep_idx] * T, type=pa.int64()),
            "frame_index": pa.array(list(range(T)), type=pa.int64()),
            "timestamp": pa.array(ts_norm.tolist(), type=pa.float32()),
            "index": pa.array(
                list(range(global_frame_offset, global_frame_offset + T)),
                type=pa.int64(),
            ),
            "next.done": pa.array(
                [False] * (T - 1) + [True],
                type=pa.bool_(),
            ),
        })

        parquet_path = os.path.join(data_dir, f"episode_{ep_idx:06d}.parquet")
        pq.write_table(table, parquet_path)

        # ---- 拷贝视频 ----
        for cam in camera_names:
            src = os.path.join(input_dir, "videos", f"episode_{ep_idx:03d}_{cam}.mp4")
            dst = os.path.join(
                video_dir, f"observation.images.{cam}", f"episode_{ep_idx:06d}.mp4"
            )
            if os.path.exists(src):
                shutil.copy2(src, dst)
            else:
                print(f"  [警告] 视频文件缺失: {src}")

        global_frame_offset += T
        converted += 1
        print(f"  episode_{ep_idx:06d}.parquet : {T} 帧")

    # ---- 写 meta/info.json ----
    features = {
        "observation.state":  {"dtype": "float32", "shape": [state_dim]},
        "action":             {"dtype": "float32", "shape": [action_dim]},
        "episode_index":      {"dtype": "int64",   "shape": [1]},
        "frame_index":        {"dtype": "int64",   "shape": [1]},
        "timestamp":          {"dtype": "float32", "shape": [1]},
        "index":              {"dtype": "int64",   "shape": [1]},
        "next.done":          {"dtype": "bool",    "shape": [1]},
    }
    for cam in camera_names:
        cam_meta = meta["cameras"][cam]
        features[f"observation.images.{cam}"] = {
            "dtype": "video",
            "shape": list(cam_meta["resolution"]) + [3],
            "names": ["height", "width", "channels"],
        }

    info = {
        "codebase_version": "1.0",
        "robot_type": robot_type,
        "total_episodes": converted,
        "total_frames": global_frame_offset,
        "total_tasks": 1,
        "fps": control_hz,
        "features": features,
    }
    with open(os.path.join(meta_dir, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print(f"\n转换完成。")
    print(f"  Episodes : {converted}")
    print(f"  总帧数   : {global_frame_offset}")
    print(f"  状态维度 : {state_dim}")
    print(f"  动作维度 : {action_dim}")
    print(f"  输出目录 : {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HDF5 + MP4 → LeRobot 格式转换"
    )
    parser.add_argument("--input_dir", required=True, help="采集数据目录")
    parser.add_argument("--output_dir", required=True, help="LeRobot 输出目录")
    parser.add_argument("--robot_type", default="franka", help="机器人类型标识")
    args = parser.parse_args()
    convert_to_lerobot(args.input_dir, args.output_dir, args.robot_type)
