import os
from tqdm import tqdm
import numpy as np
import copy
import pickle as pkl
import datetime
from absl import app, flags
import time

from experiments.mappings import CONFIG_MAPPING

# 修改说明：
# 1. 介入逻辑已封装在环境包装器（RelativeFrame）中。
# 2. record_demos.py 现在只需通过 step(zeros) 触发环境内部的手柄轮询。
# 3. 通过手柄按键（Y/A）控制的成功/失败状态会通过 info 字典传回。

FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("successes_needed", 20, "Number of successful demos to collect.")

def main(_):
    assert FLAGS.exp_name in CONFIG_MAPPING, 'Experiment folder not found.'
    #可选项："ram_insertion"，"usb_pickup_insertion","object_handover"，"egg_flip" 
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    
    # 创建环境。注意：此时 env 已经包含了你修改后的 RelativeFrame 包装器
    env = config.get_environment(fake_env=False, save_video=False, classifier=False)
    
    obs, info = env.reset()
    print("Reset done. Use Xbox Controller to demonstrate. RB to intervene, Y to save success.")
    
    transitions = []
    success_count = 0
    success_needed = FLAGS.successes_needed
    pbar = tqdm(total=success_needed)
    trajectory = []
    returns = 0
    
    while success_count < success_needed:
        # 传入全 0 动作。
        # 核心逻辑：RelativeFrame 会在内部检测 Xbox 摇杆，如果有输入，会自动覆盖这个 zeros 动作。
        actions = np.zeros(env.action_space.sample().shape) 
        next_obs, rew, done, truncated, info = env.step(actions)
        
        # 检查是否发生了手柄干预
        # 根据你修改后的 relative_env.py，干预动作会被记录在 info["intervene_action"] 中
        if "intervene_action" in info:
            actions = info["intervene_action"]
        
        # 累加奖励（用于进度条显示）
        returns += rew

        transition = copy.deepcopy(
            dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=rew,
                masks=1.0 - done,
                dones=done,
                infos=info,
            )
        )
        trajectory.append(transition)
        
        pbar.set_description(f"Successes: {success_count}/{success_needed} | Current Return: {returns}")

        obs = next_obs
        
        # 任务结束判定
        # 注意：这里的 done 可能由环境自动判定（如分类器成功），
        # 也可以通过 Xbox 手柄的 Y 键（成功）或 A 键（失败）触发
        if done:
            # 只有当 info["succeed"] 为 True 时才保存这条轨迹
            # 你的 RelativeFrame 或底层环境应确保在任务完成时设置此标志
            if info.get("succeed", False):
                for t in trajectory:
                    transitions.append(copy.deepcopy(t))
                success_count += 1
                pbar.update(1)
                print(f"\nDemo {success_count} saved!")
            else:
                print("\nEpisode ended without success, discarding trajectory.")
            
            # 重置变量，开始下一轮
            trajectory = []
            returns = 0
            obs, info = env.reset()
    
    # 保存数据
    if not os.path.exists("./demo_data"):
        os.makedirs("./demo_data")
    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    file_name = f"./demo_data/{FLAGS.exp_name}_{success_needed}_demos_{uuid}.pkl"
    with open(file_name, "wb") as f:
        pkl.dump(transitions, f)
        print(f"Successfully saved {success_needed} demos to {file_name}")

    # 显式关闭环境以释放手柄资源（调用你在 relative_env.py 中添加的 close 方法）
    env.close()

if __name__ == "__main__":
    app.run(main)