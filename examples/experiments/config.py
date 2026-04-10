from abc import abstractmethod
from typing import List

#具体任务的配置文件
class DefaultTrainingConfig:
    """Default training configuration. """

    agent: str = "drq"
    max_traj_length: int = 100
    batch_size: int = 256
    cta_ratio: int = 2
    discount: float = 0.97

    max_steps: int = 1000000
    replay_buffer_capacity: int = 200000 #重放缓冲区大小

    random_steps: int = 0
    training_starts: int = 100
    #steps_per_update：每轮循环的梯度更新次数或重放比率控制
    steps_per_update: int = 50

    #日志记录频率(控制多久向wandb或终端打印一次训练指标)
    log_period: int = 10
    eval_period: int = 2000 #评估频率  控制多久暂停训练，去测试一下当前模型的性能

    # "resnet" for ResNet10 from scratch and "resnet-pretrained" for frozen ResNet10 with pretrained weights
    # 这些参数决定了你的Agent“长什么样”、“看什么数据”以及“怎么保存进度”
    encoder_type: str = "resnet-pretrained"
    demo_path: str = None #专家演示数据的路径  具体训练时，learner需要读取这个文件来填充Demo Buffer，如果没有这个路径，Agent会缺少先验知识，很难学会任务
    checkpoint_period: int = 0 #模型权重保存频率（训练多少次迭代后保存一次权重）
    buffer_period: int = 0

    eval_checkpoint_step: int = 0 #单独运行评估脚本时，这个参数指定评估第多少次迭代得到的的模型
    eval_n_trajs: int = 5

    #下面这一组参数决定了神经网络的输入层接收哪些数据
    image_keys: List[str] = None    #指定策略网络使用的相机视角
    #eg:['wrist_1', 'wrist_2']
    classifier_keys: List[str] = None #奖励分类器使用的相机视角(分类器可能需要一个特定的视角（比如正对着插槽的特写镜头 front_cam），这个视角可能与 Agent 决策用的视角不同)
    proprio_keys: List[str] = None  #本体感知状态的键名（告诉 Agent：“除了看图，你还需要知道自己的手在哪、速度多少、夹爪张开多大。”这些数据会被拼接成一个向量，与图像特征融合后输入 MLP。）
    #eg:['tcp_pose', 'tcp_vel', 'gripper_pose']

    # "single-arm-learned-gripper", "dual-arm-learned-gripper" for with learned gripper, 
    # "single-arm-fixed-gripper", "dual-arm-fixed-gripper" for without learned gripper (i.e. pregrasped)
    setup_mode: str = "single-arm-fixed-gripper"

    @abstractmethod #常出现在Wrapper类或更高级的配置管理类中，用于标准化不同实验
    def get_environment(self, fake_env=False, save_video=False, classifier=False):
        raise NotImplementedError
    
    @abstractmethod #预处理演示数据，使其适配当前的训练任务
    def process_demos(self, demo):
        raise NotImplementedError
    
