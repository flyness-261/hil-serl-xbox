from functools import partial
from typing import Iterable, Optional, Tuple, FrozenSet

import chex
import distrax
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp

from serl_launcher.common.common import JaxRLTrainState, ModuleDict, nonpytree_field
from serl_launcher.common.encoding import EncodingWrapper
from serl_launcher.common.optimizers import make_optimizer
from serl_launcher.common.typing import Batch, Data, Params, PRNGKey
from serl_launcher.networks.actor_critic_nets import Critic, Policy, ensemblize
from serl_launcher.networks.lagrange import GeqLagrangeMultiplier
from serl_launcher.networks.mlp import MLP
from serl_launcher.utils.train_utils import _unpack


class SACAgent(flax.struct.PyTreeNode):
    """
    Online actor-critic supporting several different algorithms depending on configuration:
     - SAC (default)
     - TD3 (policy_kwargs={"std_parameterization": "fixed", "fixed_std": 0.1})
     - REDQ (critic_ensemble_size=10, critic_subsample_size=2)
     - SAC-ensemble (critic_ensemble_size>>1)
    """

    state: JaxRLTrainState
    config: dict = nonpytree_field() #在进行梯度计算、参数更新时，完全无视config字段，将config视为静态的

    def forward_critic(   #当前价值网络
        self,
        observations: Data,
        actions: jax.Array,
        rng: PRNGKey,   #JAX的随机数密钥
        *,
        grad_params: Optional[Params] = None,
        train: bool = True, #标记当前是训练模式还是测试模式
    ) -> jax.Array:
        """
        Forward pass for critic network.
        Pass grad_params to use non-default parameters (e.g. for gradients).
        通过预先定义好的神经网络"模版"来计算输出，不负责"更新"网络权重,只进行前向传播,即根据输入状态s和动作a->经过网络计算->输出Q值
            这个模版是在networks/actor_critic_nets.py里定义的Critic类
                定义阶段：写好了 class Critic(nn.Module):...，里面定义了有多少层 MLP,每层多少个神经元。这就是“模版”。
                初始化阶段:程序启动时,JAX 根据这个模版创建了具体的模型实例,并放入了ModuleDict中。
                调用阶段: forward_critic里的self.state.apply_fn(..., name="critic") 就是在说:“请按照Critic模版的结构,让数据流过这个网络。”
        """
        if train:
            assert rng is not None, "Must specify rng when training"
        return self.state.apply_fn(     #self.state.apply_fn是ModuleDict的入口函数
            {"params": grad_params or self.state.params},  #Flax的标准调用格式，第一个参数是模型参数的字典
            observations,
            actions,
            name="critic",  #告诉模型只运行Critic部分
            rngs={"dropout": rng} if train else {},
            train=train,
        )

        #定义这两个网络(Current Critic和Target Critic)的主要目的是为了计算TD误差(Temporal Difference Error) 以更新价值网络
    def forward_target_critic(  #目标价值网络
        self,
        observations: Data,
        actions: jax.Array,
        rng: PRNGKey,
    ) -> jax.Array:
        """
        Forward pass for target critic network.
        Pass grad_params to use non-default parameters (e.g. for gradients).
        """
        return self.forward_critic( #套用forword_critic的网络架构
            observations, actions, rng=rng, grad_params=self.state.target_params
        )

    @jax.jit  #定义一个高性能加速版的前向传播函数，JIT代表just-in-time表示即时编译
    def jitted_forward_target_critic(
        self,
        observations: Data,
        actions: jax.Array,
        rng: PRNGKey,
    ) -> jax.Array:
        """
        Forward pass for target critic network.
        Pass grad_params to use non-default parameters (e.g. for gradients).
        """
        return self.forward_critic(
            observations, actions, rng=rng, grad_params=self.state.target_params
        )

    def forward_policy(
        self,
        observations: Data,
        rng: Optional[PRNGKey] = None,
        *,
        grad_params: Optional[Params] = None,
        train: bool = True,
    ) -> distrax.Distribution: #Distribution是来自Distrax库的一个类，在JAX框架中用于表示概率分布
        """策略网络前向传播接口
        作用：驱动已经定义好的网络跑起来,并管理输入输出格式
        """
        if train:
            assert rng is not None, "Must specify rng when training"
        return self.state.apply_fn(   #声明此时开始运行模型大礼包
            {"params": grad_params or self.state.params},
            observations,
            name="actor",
            rngs={"dropout": rng} if train else {},
            train=train,
        )
        """
        参数注入：(params) 原理:JAX 是纯函数式编程(Functional Programming),网络本身不存储权重。
                                    如果不传grad_params,就用保存在state里的当前权重(用于推理)
                                    如果传了grad_params(在计算梯度时),就用这组临时权重
                                    相当于脑细胞
        路由分发：(name="actor") 工作原理：这是 ModuleDict 发挥作用的地方。
                                     ModuleDict内部装着{"actor": ActorNet(), "critic": CriticNet(), ...}。
                                     当你传入name="actor"时,ModuleDict的__call__方法会收到这个信号,只激活名为"actor"的子网络。
        """

    def forward_temperature(   # Temperature(α)：熵值计算网络    函数作用：获取当前的α值
        self, *, grad_params: Optional[Params] = None
    ) -> distrax.Distribution:
        """
        Forward pass for temperature Lagrange multiplier.
        Pass grad_params to use non-default parameters (e.g. for gradients).
        """
        return self.state.apply_fn(
            {"params": grad_params or self.state.params}, name="temperature"
        )

    def temperature_lagrange_penalty( #计算用于更新α的Loss(拉格朗日乘子惩罚项)
        #背景介绍：现代 SAC 算法不手动调节α，而是设定一个目标熵。算法会自动调整α，使得策略的熵稳定在目标熵附近。
        self, entropy: jnp.ndarray, *, grad_params: Optional[Params] = None
    ) -> distrax.Distribution:
        """
        Forward pass for Lagrange penalty for temperature.
        Pass grad_params to use non-default parameters (e.g. for gradients).
        """
        return self.state.apply_fn(
            {"params": grad_params or self.state.params},
            lhs=entropy,
            rhs=self.config["target_entropy"],
            name="temperature",
        )

    def _compute_next_actions(self, batch, rng):
        """shared computation between loss functions
        辅助函数，用于推断“下一步”的情况
        输入:batch  包含经验数据
            rng    随机密钥，保证采样动作的随机性
        输出:
            next_actions            :下一步的预测动作
            next_actions_log_probs  :该动作的对数概率 log π(a'|s')
        """
        batch_size = batch["rewards"].shape[0]

        next_action_distributions = self.forward_policy(  
            batch["next_observations"], rng=rng     #batch的类型是dict[str, jax.Array]或dict[str,data]
        )#根据下一时刻的观测，得到动作的概率分布
        (
            next_actions,
            next_actions_log_probs,
        ) = next_action_distributions.sample_and_log_prob(seed=rng)
        chex.assert_equal_shape([batch["actions"], next_actions])
        chex.assert_shape(next_actions_log_probs, (batch_size,))

        return next_actions, next_actions_log_probs

    def critic_loss_fn(self, batch, params: Params, rng: PRNGKey):
        """classes that inherit this class can change this function
        critic更新的核心函数,定义了Critic应该如何"自我修正"

        输入:batch, params, rng
            batch: 训练数据
            params: 模型参数
            rng: 随机数
        输出:critic_loss, critic_metrics
            critic_loss: critic的loss
            info         记录日志的数据
        """
        batch_size = batch["rewards"].shape[0]
        rng, next_action_sample_key = jax.random.split(rng)
        next_actions, next_actions_log_probs = self._compute_next_actions(
            batch, next_action_sample_key   #next_action_sample_key:用于生成下一个动作采样的随机种子
        )

        # Evaluate next Qs for all ensemble members (cheap because we're only doing the forward pass)
        #target_next_qs: 目标网络预测的未来Q值
        target_next_qs = self.forward_target_critic(
            batch["next_observations"],
            next_actions,
            rng=rng,
        )  # (critic_ensemble_size, batch_size)

        # Subsample if requested
        """实现随机子采样
        目的:在保证高UTD比率的同时,有效缓解Q值的高估计偏差,并减少计算开销
        """
        if self.config["critic_subsample_size"] is not None:    #检查是否启动子采样 REDQ等算法有时可能会建立一个更大的critic集合(如10个)，但每次只随机挑一小部分来算最小值，这是这个判断逻辑起作用
            rng, subsample_key = jax.random.split(rng)      #从这句开始是用来生成随机索引    
            subsample_idcs = jax.random.randint(            #subsample_idcs是一个包含随机整数的数组
                subsample_key,
                (self.config["critic_subsample_size"],),    #形状：要选多少个
                0,                                          #最小值：索引从0开始
                self.config["critic_ensemble_size"],        #最大值：索引不能超过总数
            )
            target_next_qs = target_next_qs[subsample_idcs]

        # Minimum Q across (subsampled) ensemble members(集合成员)
        target_next_min_q = target_next_qs.min(axis=0)
        chex.assert_shape(      #形状断言，检查变量的维度是否符合预期
            target_next_min_q,  #被检查的变量
            (batch_size,)       #期望的维度
            ) 

        target_q = (                             #监督学习的目标值(贝尔曼目标值) #贝尔曼方程：y = 即时奖励 + 折扣因子 * 掩码 * 下一个状态的最小Q值
            batch["rewards"]
            + self.config["discount"] * batch["masks"] * target_next_min_q  #掩码作用：如果当前状态是终止状态，则下一个状态的最小Q值为0
        )
        chex.assert_shape(target_q, (batch_size,)) #形状断言，检查变量的维度是否符合预期
        if self.config["backup_entropy"]:
            temperature = self.forward_temperature()
            target_q = target_q - temperature * next_actions_log_probs

        predicted_qs = self.forward_critic(        #当前网络对"现在"价值的判断
            batch["observations"], batch["actions"], rng=rng, grad_params=params
        )

        chex.assert_shape(
            predicted_qs, (self.config["critic_ensemble_size"], batch_size)
        )
        target_qs = target_q[None].repeat(self.config["critic_ensemble_size"], axis=0)
        chex.assert_equal_shape([predicted_qs, target_qs])
        critic_loss = jnp.mean((predicted_qs - target_qs) ** 2)  #(MSE)最小化误差,通过梯度下降让预测值逼近目标值

        info = {
            "critic_loss": critic_loss,
            "predicted_qs": jnp.mean(predicted_qs),
            "target_qs": jnp.mean(target_qs),
            "rewards": batch["rewards"].mean(),
        }

        return critic_loss, info

    def policy_loss_fn(self, batch, params: Params, rng: PRNGKey): #actor更新   
        """
        SAC算法的核心之一:策略网络损失函数的计算
        函数作用:训练policy网络,使其生成的动作既能拿到高分(Q值高),又能保持一定的随机性(熵高)
        目标:最大化Q值+熵
        输入:
        - batch: 批次数据
        - params: 策略网络的参数
        - rng: 随机数生成器

        输出：策略网络的损失函数和信息
        """
        batch_size = batch["rewards"].shape[0]
        temperature = self.forward_temperature()

        rng, policy_rng, sample_rng, critic_rng = jax.random.split(rng, 4) #把一把随机数'母钥匙'分裂成4把全新的，互不相关的‘子钥匙‘
        action_distributions = self.forward_policy(
            batch["observations"], rng=policy_rng, grad_params=params
        )
        
        actions, log_probs = action_distributions.sample_and_log_prob(seed=sample_rng)

        predicted_qs = self.forward_critic(
            batch["observations"],
            actions,
            rng=critic_rng,
        )
        predicted_q = predicted_qs.mean(axis=0)  #predicted_qs是一个二维数组，形状通常为(ensemble_size, batch_size)
        chex.assert_shape(predicted_q, (batch_size,))
        chex.assert_shape(log_probs, (batch_size,))

        actor_objective = predicted_q - temperature * log_probs
        actor_loss = -jnp.mean(actor_objective)

        info = {
            "actor_loss": actor_loss,
            "temperature": temperature,
            "entropy": -log_probs.mean(),
        }

        return actor_loss, info
    
    #SAC算法中，价值网络和策略网络交替进行更新，critic越准，actor就能学的越好；actor越好，产生的数据质量越高，critic也就越准。

    def temperature_loss_fn(self, batch, params: Params, rng: PRNGKey):
        """
        熵值损失函数计算函数
        """
        rng, next_action_sample_key = jax.random.split(rng)
        next_actions, next_actions_log_probs = self._compute_next_actions(
            batch, next_action_sample_key
        )

        entropy = -next_actions_log_probs.mean()
        temperature_loss = self.temperature_lagrange_penalty(
            entropy,
            grad_params=params,
        )
        return temperature_loss, {"temperature_loss": temperature_loss}
    
    def loss_fns(self, batch):
        return {
            "critic": partial(self.critic_loss_fn, batch),     #partial函数的使用:partial接收一个函数，把它的部分参数先填好(固定下来)，
            "actor": partial(self.policy_loss_fn, batch),      #然后返回一个新的函数。这个新函数在被调用时，只需要传入剩下的参数即可
            "temperature": partial(self.temperature_loss_fn, batch)
        }
    """partial使用举例
    函数原定义:def critic_loss_fn(self, batch, params, rng): ...
    使用partial函数后,相当于把batch这个参数“冻结(提前塞进去)”,现在可以得到只需要两个参数的新函数 def new_critic_loss_fn(params, rng): ...
    优点(目的):便于底层优化器对该函数的调用
        底层的优化器（或 apply_loss_fns 函数）通常写得很通用，它只希望接收一个格式固定的函数，
        比如 func(params, rng)。它不想(也不应该)关心你具体用什么数据(batch)来算 Loss。
    
    """

    @partial(jax.jit, static_argnames=("pmap_axis", "networks_to_update")) #修饰器，提高代码执行效率
    def update(    
        self,
        batch: Batch,
        *,
        pmap_axis: Optional[str] = None,
        networks_to_update: FrozenSet[str] = frozenset(
            {"actor", "critic", "temperature"}
        ),
        **kwargs
    ) -> Tuple["SACAgent", dict]:
        """
        Take one gradient step on all (or a subset) of the networks in the agent.
        指挥从数据处理到反向传播的全过程。
        Parameters:
            batch: Batch of data to use for the update. Should have keys:
                "observations", "actions", "next_observations", "rewards", "masks". masks 被用来判断是否结束
            pmap_axis: Axis to use for pmap (if None, no pmap is used).
            networks_to_update: Names of networks to update (default: all networks).
                For example, in high-UTD settings it's common to update the critic
                many times and only update the actor (and other networks) once.
        Returns:
            Tuple of (new agent, info dict).
        """
        #检查数据形状是否对齐
        batch_size = batch["rewards"].shape[0]
        chex.assert_tree_shape_prefix(batch, (batch_size,))

        if self.config["image_keys"][0] not in batch["next_observations"]:
            batch = _unpack(batch)

        #图像数据增强：对图像进行随机变换，防止过拟合
        rng, aug_rng = jax.random.split(self.state.rng)
        if "augmentation_function" in self.config.keys() and self.config["augmentation_function"] is not None:
            batch = self.config["augmentation_function"](batch, aug_rng)

        #奖励偏移：有时候为了数值稳定性，会给所有奖励加一个常数（比如 +1 或 -1）。
        batch = batch.copy(
            add_or_replace={"rewards": batch["rewards"] + self.config["reward_bias"]}
        )

        # Compute gradients and update params
        loss_fns = self.loss_fns(batch, **kwargs)

        # Only compute gradients for specified steps
        #过滤不需要更新的网络
        assert networks_to_update.issubset(   #networks_to_update:这是一个极具工程价值的参数，在RL实践中，通常系统critic更新得比actor快(如)
            loss_fns.keys()                   #实现中，如果当前步骤不想更新actor，就把loss_fus["actor"]替换成一个空函数(返回0.0loss，不产生梯度)，这样apply_loss_fns运行时，actor的参数就不会变
        ), f"Invalid gradient steps: {networks_to_update}"
        for key in loss_fns.keys() - networks_to_update:
            loss_fns[key] = lambda params, rng: (0.0, {})

        new_state, info = self.state.apply_loss_fns(
            loss_fns, pmap_axis=pmap_axis, has_aux=True
        )

        # Update target network (if requested)
        if "critic" in networks_to_update:
            new_state = new_state.target_update(self.config["soft_target_update_rate"])

        # Update RNG
        new_state = new_state.replace(rng=rng)

        # Log learning rates
        for name, opt_state in new_state.opt_states.items():
            if (
                hasattr(opt_state, "hyperparams")
                and "learning_rate" in opt_state.hyperparams.keys()
            ):
                info[f"{name}_lr"] = opt_state.hyperparams["learning_rate"]

        return self.replace(state=new_state), info  #replace函数是flax.struct.PyTreeNode中的方法，用于创建对象的副本并更新指定字段。
        #replace函数创建当前对象(SACAgent)的副本，只更新指定的字段，其他字段不变

    @partial(jax.jit, static_argnames=("argmax",))
    def sample_actions(                 #
        self,
        observations: Data,
        *,                              #* 后面的变量(seed,argmax)在函数调用时必须指定参数名，不能直接传入值：  agent.sample_actions(obs, seed=key ,argmax=True)
        seed: Optional[PRNGKey] = None,
        argmax: bool = False,
        **kwargs,
    ) -> jnp.ndarray:
        """
        函数内部调用forward_policy时写死了train=False,无论在训练还是测试,只要调用这个函数,Dropout和BatchNorm都会被关闭,该函数只做决策,不算梯度
        Sample actions from the policy network, **using an external RNG** (or approximating the argmax by the mode).
        The internal RNG will not be updated.
        """

        dist = self.forward_policy(observations, rng=seed, train=False)
        if argmax:
            return dist.mode()  #distrax.Distribution.mode():返回分布的众数，取概率最大的动作，是一种确定性策略，用于评估模型性能
        else:
            return dist.sample(seed=seed)  #此时argmax=False,行为：从概率分布中随机抽样，用在收集数据阶段

    @classmethod
    def create(     #SACAgent类的工厂方法。作用是从零开始构建并初始化一个SAC智能体
        cls,
        rng: PRNGKey,
        observations: Data,
        actions: jnp.ndarray,
        # Models
        actor_def: nn.Module,
        critic_def: nn.Module,
        temperature_def: nn.Module,
        # Optimizer
        actor_optimizer_kwargs={
            "learning_rate": 3e-4,
        },
        critic_optimizer_kwargs={
            "learning_rate": 3e-4,
        },
        temperature_optimizer_kwargs={
            "learning_rate": 3e-4,
        },
        # Algorithm config
        discount: float = 0.95,
        soft_target_update_rate: float = 0.005,     #控制Target Network(目标网络)跟踪Main Network(主网络)的速度
        target_entropy: Optional[float] = None,     # 目标熵
        entropy_per_dim: bool = False,              # 作用：决定目标熵是按“每一维动作”计算，还是按“整体”计算
        backup_entropy: bool = False,               # 决定在计算Critic的目标值(target Q)时,要不要把熵奖励加进去
        critic_ensemble_size: int = 2,              # 建立多少个critic网络来打分
        critic_subsample_size: Optional[int] = None,# 作用：每次计算Target Q时，从上面的Ensemble中随机选择多少个critic网络来算最小值
        image_keys: Iterable[str] = None,           # 告诉agent,在输入的observations字典里，哪些键对应的是图像数据(比如image，wrist_camera)
        augmentation_function: Optional[callable] = None,  # 传入一个JAX函数，用于在训练前对Batch中的图像数据进行数据增强
        reward_bias: float = 0.0,
        **kwargs,       #接收config字典中的所有其他参数，保证代码的兼容性
    ):
        """
        分配(初始化神经网络参数)、准备工具(创建优化器)、配置超参数，最后打包成一个对象返回

        """
        networks = {
            "actor": actor_def,
            "critic": critic_def,
            "temperature": temperature_def,
        }#这个字典中的值的类型是继承自flax.linen.Module的自定义类的"实例"

        model_def = ModuleDict(networks)

        # Define optimizers 优化器
        # 优化器的作用：更新网络参数(权重和偏置)，使得损失函数的值最小化
        """
        具体负责的内容：
            1.接收信号:查看损失函数算出的梯度
            2.决定步长:结合预设的学习率，决定这次要改多少
            3.执行修改:按照计算出的数值，修改神经网络里的参数
        """
        txs = {
            "actor": make_optimizer(**actor_optimizer_kwargs),   
            "critic": make_optimizer(**critic_optimizer_kwargs),
            "temperature": make_optimizer(**temperature_optimizer_kwargs),
        }
        """
        **用于解包字典，将字典中的键值对，转换为函数的关键字参数
        应用举例：
        config={
            "a":1,
            "b":2
        }
        调用make_optimizer(**config)时,python解释器自动转换出:make_optimizer(a=1,b=2)
        """

        rng, init_rng = jax.random.split(rng)  # 把当前的随机数钥匙裂变出两把钥匙:一把留着以后用(rng),一把拿去现在用(init_rng)
        params = model_def.init(               # 这个init函数是flax.linen.Module这个基类中定义的，ModuleDict类间接继承自flax.linen.Module
            init_rng,
            actor=[observations],
            critic=[observations, actions],
            temperature=[],
        )["params"]

        rng, create_rng = jax.random.split(rng)
        state = JaxRLTrainState.create(
            apply_fn=model_def.apply,
            params=params,
            txs=txs,
            target_params=params,
            rng=create_rng,
        )  #create函数：JaxRLTrainState的构造工厂方法。作用是：把“静态的代码逻辑”和“动态的训练数据”打包成一个统一的 state 对象，作为后续训练循环中唯一需要传递的载体。

        # Config
        assert not entropy_per_dim, "Not implemented"  #监控每一维的熵的好处：保证每个动作维度的动作随机性
        if target_entropy is None:
            target_entropy = -actions.shape[-1] / 2  

        return cls(                    #这段代码是create函数(工厂方法)的最后一步。作用:把之前准备好的所有东西打包，正式生成一个SACAgent类的实例对象
            state=state,               #这段代码在说：好了，大脑(state)初始化好了，参数表(config)也填好了，现在把他们组装成一个完整的智能体，交给用户开始训练。
            config=dict(
                critic_ensemble_size=critic_ensemble_size,
                critic_subsample_size=critic_subsample_size,
                discount=discount,
                soft_target_update_rate=soft_target_update_rate,
                target_entropy=target_entropy,
                backup_entropy=backup_entropy,
                image_keys=image_keys,
                reward_bias=reward_bias,
                augmentation_function=augmentation_function,
                **kwargs,
            ),
        )

    @classmethod
    def create_pixels(        #SACAgent类中的一个工厂方法，用于构建一个"基于视觉"的SAC智能体
        cls,                  #与之前create方法相比，这个方法不仅初始化了Agent，还自动组装了视觉编码器，把图像输入变成向量，再喂给Actor和Critic
        rng: PRNGKey,
        observations: Data,
        actions: jnp.ndarray,
        # Model architecture
        encoder_type: str = "resnet-pretrained",
        use_proprio: bool = False,
        critic_network_kwargs: dict = {
            "hidden_dims": [256, 256],
        },
        policy_network_kwargs: dict = {
            "hidden_dims": [256, 256],
        },
        policy_kwargs: dict = {
            "tanh_squash_distribution": True,
            "std_parameterization": "uniform",
        },
        critic_ensemble_size: int = 2,
        critic_subsample_size: Optional[int] = None,
        temperature_init: float = 1.0,
        image_keys: Iterable[str] = ("image",),
        augmentation_function: Optional[callable] = None,
        **kwargs,
    ):
        """
        Create a new pixel-based agent, with no encoders.
        """

        policy_network_kwargs["activate_final"] = True
        critic_network_kwargs["activate_final"] = True

        #构建视觉编码器，支持两种ResNet
        if encoder_type == "resnet":
            from serl_launcher.vision.resnet_v1 import resnetv1_configs
            #从头训练的resnet
            encoders = {
                image_key: resnetv1_configs["resnetv1-10"](
                    pooling_method="spatial_learned_embeddings",
                    num_spatial_blocks=8,
                    bottleneck_dim=256,
                    name=f"encoder_{image_key}",
                )
                for image_key in image_keys
            }
        #预训练的ResNet（默认推荐）
        #这是一个混合架构
        #底层(frozen):加载ImageNet或R3M等预训练好的权重，并且冻结(不更新参数)。这能提取通用的视觉特征(边缘、纹理)
        #顶层(trainable):在预训练网络之上，加了基层新的卷积层。这部分是可训练的，用于适配当前的具体任务
        elif encoder_type == "resnet-pretrained":
            from serl_launcher.vision.resnet_v1 import (
                PreTrainedResNetEncoder,
                resnetv1_configs,
            )

            pretrained_encoder = resnetv1_configs["resnetv1-10-frozen"](
                pre_pooling=True,
                name="pretrained_encoder",
            )  #冻结权重部分

            encoders = {
                image_key: PreTrainedResNetEncoder(
                    pooling_method="spatial_learned_embeddings",
                    num_spatial_blocks=8,
                    bottleneck_dim=256,
                    pretrained_encoder=pretrained_encoder,      #把冻结的部分传进去
                    name=f"encoder_{image_key}",
                )
                for image_key in image_keys
            }
        else:
            raise NotImplementedError(f"Unknown encoder type: {encoder_type}")

        encoder_def = EncodingWrapper(  #EncodingWrapper是一个总线.它负责接收原始观测字典(包含图片、关节角度),把图片通过刚才定义的ResNet跑一遍，取出特征向量，然后把关节角度拼接到这个向量后面。
            encoder=encoders,
            use_proprio=use_proprio,    #是否把关节角度(proprioception)也拼进去
            enable_stacking=True,       #是否把多张图像拼在一起
            image_keys=image_keys,
        )

        encoders = {
            "critic": encoder_def,
            "actor": encoder_def,       #注意：这里Actor和Critic共享同一个编码器定义
        }

        # Define networks   组装网络
        critic_backbone = partial(MLP, **critic_network_kwargs)
        critic_backbone = ensemblize(critic_backbone, critic_ensemble_size)(
            name="critic_ensemble"
        )#这里用ensemblize()函数把一个普通的MLP变成了并行运行的N个MLP(默认为2个)，实现了Clipped Double Q-Learning

        #最终Critic = 编码器+MLP主干
        critic_def = partial(
            Critic, encoder=encoders["critic"], network=critic_backbone
        )(name="critic")

        #创建Actor：视觉编码器->MLP主干->动作输出层(高斯分布)
        policy_def = Policy(
            encoder=encoders["actor"],
            network=MLP(**policy_network_kwargs),
            action_dim=actions.shape[-1],
            **policy_kwargs,
            name="actor",
        )

        temperature_def = GeqLagrangeMultiplier(
            init_value=temperature_init,
            constraint_shape=(),
            constraint_type="geq",
            name="temperature",
        )

        agent = cls.create(
            rng,
            observations,
            actions,
            actor_def=policy_def,
            critic_def=critic_def,
            temperature_def=temperature_def,
            critic_ensemble_size=critic_ensemble_size,
            critic_subsample_size=critic_subsample_size,
            image_keys=image_keys,
            augmentation_function=augmentation_function,
            **kwargs,
        )
        #加载预训练参数(如果是Pretrained模式)
        if "pretrained" in encoder_type:  # load pretrained weights for ResNet-10
            from serl_launcher.utils.train_utils import load_resnet10_params
            agent = load_resnet10_params(agent, image_keys)  #该函数会把下载好的ResNet-10权重文件读取进来，覆盖掉Agent中对应的卷积层参数

        return agent
