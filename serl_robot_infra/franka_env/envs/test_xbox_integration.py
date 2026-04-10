#xbox手柄介入有效性验证脚本

import numpy as np
import time
from absl import app, flags
import gymnasium as gym

# 导入你的配置映射
from examples.experiments.mappings import CONFIG_MAPPING
# 确保能够导入你修改后的 Wrappers
from franka_env.envs.relative_env import RelativeFrame
from franka_env.envs.wrappers import XboxIntervention

FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", "usb_pickup_insertion", "使用的实验配置名称")

def main(_):
    # 1. 加载任务配置
    assert FLAGS.exp_name in CONFIG_MAPPING, f"找不到实验: {FLAGS.exp_name}"
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    
    # 2. 实例化环境 (此时会调用你修改后的 get_environment)
    # 建议先在 config.py 中确保 get_environment 已经穿上了 XboxIntervention 和 RelativeFrame
    print(f"正在初始化环境: {FLAGS.exp_name}...")
    env = config.get_environment(fake_env=False) 
    
    try:
        obs, info = env.reset()
        print("\n" + "="*50)
        print("环境启动成功！现在请操作 Xbox 手柄：")
        print("1. 按住 RB 键：激活干预（机械臂应随摇杆移动）")
        print("2. 拨动左摇杆：观察 XYZ 增量")
        print("3. 按下 LT/RT：观察夹爪数值变化")
        print("4. Ctrl+C 退出测试")
        print("="*50 + "\n")

        while True:
            # 发送全 0 动作，看手柄是否能成功“篡权”
            action = np.zeros(env.action_space.shape)
            
            # 执行一步
            obs, reward, done, truncated, info = env.step(action)
            
            # 检查关键标志位
            is_intervening = info.get("is_intervention", False)
            if is_intervening:
                # 获取被 XboxIntervention 注入的原始动作
                teleop_action = info.get("intervene_action", np.zeros(7))
                
                # 打印调试信息
                print(f"\r[干预中] 动作输入: X:{teleop_action[0]:.3f} Y:{teleop_action[1]:.3f} Z:{teleop_action[2]:.3f} | 夹爪:{teleop_action[6]:.2f}", end="")
            else:
                print(f"\r[自动模式] 等待手柄输入 (按住 RB 键)...", end="")
            
            if done:
                env.reset()
                
            time.sleep(0.05) # 约 20Hz 刷新

    except KeyboardInterrupt:
        print("\n检测到退出信号，正在关闭环境...")
    finally:
        env.close()

if __name__ == "__main__":
    app.run(main)