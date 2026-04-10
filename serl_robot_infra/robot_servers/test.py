import pygame
import time
import sys

def test_controller():
    # 初始化 pygame 的手柄模块
    pygame.init()
    pygame.joystick.init()

    # 检查手柄数量
    joystick_count = pygame.joystick.get_count()
    if joystick_count == 0:
        print("❌ 未检测到任何手柄！请检查物理连接或驱动。")
        return

    # 初始化第一个手柄
    joystick = pygame.joystick.Joystick(0)
    joystick.init()

    print(f"✅ 已成功连接: {joystick.get_name()}")
    print("="*50)
    print("开始测试 (按 Ctrl+C 退出):")
    print("  - 按住 [RB] 键检查干预信号")
    print("  - 拨动 [左/右摇杆] 检查位移信号")
    print("  - 按下 [B键] 检查成功标记")
    print("="*50)

    try:
        while True:
            # 必须调用 pump 来刷新事件队列
            pygame.event.pump()

            # 1. 检查 RB 键 (通常索引为 5 或根据日志显示)
            # 你的日志显示: 5 button: Intervention
            rb_pressed = joystick.get_button(5)
            
            # 2. 检查 B 键 (你的日志显示 B 可能对应索引 1)
            b_pressed = joystick.get_button(1)

            # 3. 检查轴数据 (摇杆)
            left_x = joystick.get_axis(0) # 左摇杆 X
            left_y = joystick.get_axis(1) # 左摇杆 Y
            right_y = joystick.get_axis(3) # 右摇杆 Y (垂直位移)

            # 状态反馈
            status = " [ACTIVE] " if rb_pressed else " [IDLE]   "
            output = f"\r模式:{status} | RB(干预):{rb_pressed} | B(成功):{b_pressed} | 左摇杆:({left_x:+.2f}, {left_y:+.2f}) | 右轴(Z):{right_y:+.2f}"
            
            sys.stdout.write(output)
            sys.stdout.flush()

            time.sleep(0.05) # 20Hz 刷新频率

    except KeyboardInterrupt:
        print("\n\n测试结束。")
        pygame.quit()

if __name__ == "__main__":
    test_controller()