from .continuous.bc import BCAgent
from .continuous.sac import SACAgent
from .continuous.sac_hybrid_single import SACAgentHybridSingleArm
from .continuous.sac_hybrid_dual import SACAgentHybridDualArm

agents = {
    "bc": BCAgent,
    "sac": SACAgent,
    "sac_hybrid_single": SACAgentHybridSingleArm,
    "sac_hybrid_dual": SACAgentHybridDualArm,
}

"""
agents作用:通过字符串名称动态选择算法类

example:
# 假设用户在命令行输入了: python train.py --agent_name=sac
agent_name = FLAGS.agent_name  # 拿到字符串 "sac"

# 1. 查表：从 agents 字典里找到对应的类
# 如果没有这个字典，你可能需要写一堆 if-else
if agent_name in agents:
    AgentClass = agents[agent_name]  # 拿到 SACAgent 这个类
else:
    raise ValueError("算法不存在")

# 2. 实例化：创建对象
agent = AgentClass(config=...)
"""
