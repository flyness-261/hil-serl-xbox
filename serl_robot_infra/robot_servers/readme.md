robot_servers这个文件夹主要作用是构建硬件驱动层，作为HTTP服务器(基于Flash)，充当了上层RL训练代码(Gym环境)与底层ROS硬件控制之间的"中间件"

具体来说：
    franka_server.py:主入口文件，用于控制 Franka 机械臂的本体运动。
        功能：启动一个 Flask 服务器，将 HTTP 请求转换为 ROS 消息，直接控制机器人的阻抗控制器（Impedance Controller）
        主要职责：
            运动控制：接收 /pose 请求，发布目标位姿到 ROS 话题，驱动机械臂移动。
            状态反馈：接收 /getstate 请求，订阅 ROS 话题获取机械臂当前的位姿、速度、力矩和雅可比矩阵，并返回给 Gym 环境。
            控制器管理：提供 /startimp 和 /stopimp 接口，用于动态开启或停止阻抗控制器。
            复位逻辑：实现了 reset_joint，用于在长时间运行后将机械臂关节重置到安全位置。

    franka_eggflip_server.py:针对“翻鸡蛋”（Egg Flip）这一高动态任务的专用服务器版本。
        功能：配合 egg_flip_controller（一个基于力旋量的简单控制器）使用。
        主要职责：
            由于翻鸡蛋任务需要快速的动力学动作，标准的阻抗控制器可能不够灵活或参数不同，<font color=red>这个文件专门适配了该任务所需的控制指令和状态读取方式</font>。
            它可能会发布到不同的 ROS 话题（例如力控相关的话题），以实现甩锅的动作。

    gripper_server.py:这是一个抽象基类或接口定义文件
        功能：定义了所有夹爪必须具备的标准操作接口，保证 franka_server.py 可以统一调用不同的夹爪。
        主要定义：规定了 open()（开）、close()（关）、move()（移动到指定宽度）等方法的标准名称。

    franka_gripper_server.py:franka原生夹爪
        功能：实现了 GripperServer 接口，专门用于控制 Franka Panda 机器人自带的 Franka Hand。
        实现原理：通过 franka_gripper 的 ROS Action 服务器（如 MoveAction, GraspAction）来执行具体的开闭动作。

    robotiq_gripper_server.py:robotiq 夹爪
        功能：实现了 GripperServer 接口，专门用于控制第三方 Robotiq 2F-85/140 夹爪。
        实现原理：
            Robotiq 夹爪与 Franka 原生夹爪不同，上电后需要显式的“激活”步骤。
            这个文件实现了额外的 /activate_gripper 和 /reset_gripper 逻辑。
            它通常通过 Socket 或 ROS 驱动向 Robotiq 控制器发送指令。