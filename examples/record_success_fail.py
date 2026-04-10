import copy
import os
from tqdm import tqdm
import numpy as np
import pickle as pkl
import datetime
import cv2
from absl import app, flags
from pynput import keyboard

from experiments.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("successes_needed", 200, "Number of successful transitions to collect.")

# 全局成功标记变量
success_key = False

def on_press(key):
    global success_key
    try:
        if str(key) == 'Key.space':
            success_key = True
    except AttributeError:
        pass

def find_intervention_env(env):
    """递归遍历环境包装栈，寻找 XboxIntervention 层"""
    curr_e = env
    while hasattr(curr_e, 'env'):
        if "XboxIntervention" in str(type(curr_e)):
            return curr_e
        curr_e = curr_e.env
    return None 

def main(_):
    global success_key
    
    # 启动键盘监听
    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    
    assert FLAGS.exp_name in CONFIG_MAPPING, 'Experiment folder not found.'
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    
    # 初始化环境
    env = config.get_environment(fake_env=False, save_video=False, classifier=False)
    
    # 核心修正：通过递归查找手柄介入层
    intervention_env = find_intervention_env(env)
    
    print("\n" + "="*50)
    if intervention_env:
        print("✅ 已定位到 XboxIntervention 包装层")
        print("--- 键位映射检查模式已开启 ---")
    else:
        print("❌ 错误: 环境栈中缺少 XboxIntervention 层，请检查 config.py")
    print("="*50 + "\n")

    obs, _ = env.reset()
    successes = []
    failures = []
    success_needed = FLAGS.successes_needed
    pbar = tqdm(total=success_needed, desc="成功采集进度")
    
    try:
        while len(successes) < success_needed:
            # 默认动作（静止）
            default_action = np.zeros(env.action_space.sample().shape)
            actions = default_action
            
            if intervention_env:
                # 1. 刷新硬件状态
                intervention_env.controller.update()
                
                # 2. 【新增】扫描所有按下的按钮索引，用于检查映射
                # 遍历手柄所有按钮，找出当前被按下的编号
                num_buttons = intervention_env.controller.joystick.get_numbuttons()
                pressed_btns = [i for i in range(num_buttons) if intervention_env.controller.joystick.get_button(i)]
                
                if pressed_btns:
                    # 在 tqdm 进度条上方打印当前按下的所有键位索引
                    tqdm.write(f"DEBUG: 检测到按键按下，索引编号为: {pressed_btns}")

                # 3. 判定干预逻辑
                # 这里的 5 是大多数 Xbox 手柄 RB 的默认值。
                # 如果你在按下 RB 时，上面打印的编号是 4，请把下面的 5 改成 4。
                is_intervening = intervention_env.controller.should_intervene()
                if is_intervening:
                    # 获取手柄计算出的增量动作
                    action_result = intervention_env.action(default_action)
                    if isinstance(action_result,tuple) and len(action_result) == 2:
                        actions, is_replaced = action_result
                        if is_replaced:
                            print("手柄控制已接管")
                    else:
                        actions = action_result
                    
                    # 进一步调试：确保 actions 内部不是全 0
                    if np.any(actions[:3] != 0):
                        tqdm.write(f"DEBUG: 接管成功！下发位移: {actions[:3]}")
                    else:
                        # 如果进了这里，说明 RB 判定对了，但摇杆 Axis 映射可能也有问题
                        tqdm.write("DEBUG: RB已按下，但摇杆动作量为 0，请检查 Axis 映射")

                # 4. 手柄 B 键标记成功 (通常索引为 1)
                if 1 in pressed_btns:
                    success_key = True

            # --- 执行物理步进 ---
            next_obs, rew, done, truncated, info = intervention_env.step(actions)

            # 构造并存储数据
            transition = copy.deepcopy(
                dict(
                    observations=obs,
                    actions=actions,
                    next_observations=next_obs,
                    rewards=rew,
                    masks=1.0 - done,
                    dones=done,
                )
            )
            
            if success_key:
                successes.append(transition)
                pbar.update(1)
                success_key = False
                tqdm.write(f">>> 成功标记样本 #{len(successes)} <<<")
            else:
                failures.append(transition)

            obs = next_obs

            if done or truncated:
                tqdm.write("环境重置中...")
                obs, _ = env.reset()

    except KeyboardInterrupt:
        print("\n用户手动停止采集。")

    # --- 保存逻辑保持不变 ---
    if not os.path.exists("./classifier_data"):
        os.makedirs("./classifier_data")
    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if successes:
        with open(f"./classifier_data/{FLAGS.exp_name}_{len(successes)}_success_{uuid}.pkl", "wb") as f:
            pkl.dump(successes, f)
    if failures:
        with open(f"./classifier_data/{FLAGS.exp_name}_failure_{uuid}.pkl", "wb") as f:
            pkl.dump(failures, f)
            
    env.close()

if __name__ == "__main__":
    app.run(main)