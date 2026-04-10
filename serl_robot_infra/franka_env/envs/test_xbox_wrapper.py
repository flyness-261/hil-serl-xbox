import sys
import os
import gymnasium as gym
import numpy as np
import time

# --- 核心修复：更强力的路径注入 ---
# 获取当前脚本所在目录: .../franka_env/envs/
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录 (包含 franka_env 的那一层): .../serl_robot_infra/
ROOT_DIR = os.path.dirname(os.path.dirname(CURRENT_DIR))

# 将根目录插入到 sys.path 的最开头，确保优先搜索
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# 确保当前目录不会干扰导入逻辑
if CURRENT_DIR in sys.path:
    sys.path.remove(CURRENT_DIR)

# 现在开始导入，Python 会从 ROOT_DIR 开始寻找 franka_env 包
try:
    from franka_env.envs.wrappers import XboxIntervention
    print("✅ 模块导入成功！")
except ImportError as e:
    print(f"❌ 导入失败！报错信息: {e}")
    print(f"当前 sys.path: {sys.path[:3]}") # 打印前几项查看路径
    sys.exit(1)

class DummyEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(7,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict({
            "state": gym.spaces.Box(low=-1, high=1, shape=(10,), dtype=np.float32)
        })
    def step(self, action):
        # 模拟返回基础环境数据
        return {"state": np.zeros(10)}, 0.0, False, False, {}
    def reset(self, seed=None, **kwargs):
        return {"state": np.zeros(10)}, {}

def test_xbox_logic():
    print("="*50)
    print("XboxIntervention 独立插件检测工具")
    print("="*50)
    
    base_env = DummyEnv()
    try:
        env = XboxIntervention(base_env)
        print("\n[OK] 环境初始化成功。")
        print("[TEST] 请按住 RB 键并拨动左摇杆...")
        
        env.reset()
        for i in range(200):
            # 模拟 AI 发出的恒定动作 (0.5)
            fake_ai_action = np.ones(7) * 0.5  
            obs, rew, done, truncated, info = env.step(fake_ai_action)
            
            is_intervention = info.get("is_intervention", False)
            # 如果介入了，final_action 应该是手柄数值；否则是 AI 的 0.5
            final_action = info.get("intervene_action", fake_ai_action)

            if is_intervention:
                print(f"\r✅ [干预中] 动作: {np.round(final_action[:3], 3)} | 夹爪: {final_action[6]:.2f}", end="")
            else:
                print(f"\r⚪ [自动模式] 使用 AI 动作 (0.5, 0.5, 0.5)", end="")
            
            time.sleep(0.05)
            
    except Exception as e:
        print(f"\n❌ 运行时错误: {e}")
    finally:
        if 'env' in locals(): env.close()
        print("\n检测结束。")

if __name__ == "__main__":
    test_xbox_logic()