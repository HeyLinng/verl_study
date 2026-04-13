# verl-main 深度研究笔记（第二轮）

## 1. 研究范围与总判断

这份笔记基于对 `verl-main` 当前代码的第二轮系统阅读，重点覆盖：

- 顶层架构与分层职责
- `main_ppo.py` 到 `RayPPOTrainer.fit()` 的完整训练链路
- 单控制器 Ray 架构、`WorkerGroup` 分发机制、资源池与 colocate/fused worker
- 新模型引擎 worker 路径与旧 FSDP / Megatron worker 路径的差异
- rollout、reward、teacher、checkpoint engine 这些“旁路系统”如何插入主训练流程
- `DataProto`、配置系统、验证逻辑、恢复逻辑、性能与调试机制
- 容易被忽略的特殊处理与边界条件

一句话结论：

`verl` 不是一个“把 PPO loss 写出来”的训练脚本集合，而是一个围绕 **大模型 RL 训练编排** 构建的系统工程框架。它真正的核心竞争力不在某一个 loss，而在于它把训练、推理、奖励、蒸馏、权重同步、资源调度、多轮交互、工具调用、恢复与观测性统一到了同一套控制流里。

---

## 2. 仓库整体结构

顶层目录大致可以分为几类：

- `verl/`：核心框架代码
- `examples/`：训练脚本、recipe、示例配置
- `docs/`：架构、worker、reward loop、HybridFlow 等说明
- `tests/`：测试
- `scripts/`、`recipe/`：脚本与可复现实验配方

`verl/` 内部最重要的子系统：

- `trainer/`：训练入口、trainer 主循环、PPO/蒸馏算法实现
- `workers/`：actor / critic / rollout / ref 等 worker 与 engine
- `single_controller/`：单控制器分发抽象，负责 dispatch / collect / worker group
- `experimental/agent_loop/`：异步 rollout、单轮/多轮 agent loop、多模态、工具调用
- `experimental/reward_loop/`：分布式 reward worker、reward model router、reward manager
- `experimental/teacher_loop/`：teacher model 管理与 on-policy distillation
- `checkpoint_engine/`：trainer 到 rollout 的权重同步后端
- `utils/`：配置、设备、数据集、Ray、分布式、模型工具
- `protocol.py`：`DataProto` 数据交换协议

```mermaid
flowchart TD
    A["Hydra Entrypoint"] --> B["trainer"]
    B --> C["single_controller"]
    B --> D["workers"]
    B --> E["experimental/agent_loop"]
    B --> F["experimental/reward_loop"]
    B --> G["experimental/teacher_loop"]
    B --> H["checkpoint_engine"]
    C --> I["protocol.py / DataProto"]
    D --> I
    E --> I
    F --> I
    G --> I
```

---

## 3. 设计哲学：HybridFlow 与单控制器

从 `docs/hybrid_flow.rst`、`docs/examples/ppo_code_architecture.rst`、`docs/workers/ray_trainer.rst` 与代码实现可以看出，`verl` 的设计哲学是：

- 把“控制流”集中到 driver / controller 侧
- 把“重计算”下沉到 Ray worker 侧
- 用统一协议和统一调度抽象把训练端、推理端、奖励端连接起来

这带来几个直接效果：

- 训练流程可以被一个主循环统一编排，而不是散落在多个 launcher 脚本里
- rollout/reward/teacher/checkpoint 这些旁路系统可以在同一主循环中被显式插入
- 多种训练后端可以共存：FSDP、FSDP2、Megatron、VeOmni、TorchTitan、MindSpeed、Automodel
- 多种推理后端可以共存：vLLM、SGLang、TensorRT-LLM、vllm_omni
- 通过资源池与 colocate/fused worker，可以在同一硬件资源上动态切换“谁在醒着、谁在睡眠”

`verl` 不是把 rollout 和 trainer 粗暴分成两个独立进程集群，而是把它们视为一个受单控制器统一管理的分布式系统。

---

## 4. 核心抽象

### 4.1 `DataProto`：跨模块统一数据协议

`verl/protocol.py` 里的 `DataProto` 是整个仓库最关键的基础抽象之一。它把批数据拆成三层：

- `batch`：`TensorDict`，放 tensor 数据
- `non_tensor_batch`：NumPy object 数组字典，放字符串、列表、结构化对象
- `meta_info`：字典，放元信息

这使得同一批数据既能承载训练 tensor，也能承载：

- 原始对话消息
- multimodal 额外字段
- tool schema 与 tool 结果
- reward extra info
- teacher 相关附加信息
- uid、turn 数、日志标签等元数据

`DataProto` 提供的能力非常丰富：

- 构造：`from_dict`、`from_tensordict`、`from_single_dict`
- 设备迁移：`to`
- 选择与切片：`select`、`select_idxs`、`slice`、`pop`、`rename`
- 拼接与拆分：`chunk`、`split`、`concat`、`union`
- 复制：`repeat`
- 填充与去填充：`pad_dataproto_to_divisor`、`unpad_dataproto`
- 延迟结果：`DataProtoFuture`

```mermaid
flowchart LR
    A["DataProto"] --> B["batch: TensorDict"]
    A --> C["non_tensor_batch: object ndarray dict"]
    A --> D["meta_info: dict"]
    B --> E["prompts / responses / log_probs / values / advantages"]
    C --> F["raw_prompt / data_source / extra_info / tools / multimodal"]
    D --> G["uid / reward_extra_keys / timing / tags"]
```

为什么它重要：

- `trainer`、`worker`、`agent loop`、`reward loop`、`teacher loop` 都用同一种批协议
- dispatch/collect 可以只针对 `DataProto` 做 chunk/concat
- padding / unpadding 可以在控制层统一处理
- 多模态与多轮对话不需要重新设计单独的数据通道

一个很关键的细节：

- `DataProto` 支持自动 padding，再由 collect 阶段剥掉补进去的样本，这正是很多 DP dispatch 能安全工作的基础

### 4.2 `Worker` / `WorkerGroup` / `register`

`verl/single_controller/base/decorator.py` 和 `worker_group.py` 定义了 `verl` 的调度语义。

worker 方法不是普通 RPC，而是带有 dispatch / collect 语义的“分布式方法”。通过 `@register(...)` 给方法附加：

- `dispatch_mode`
- `execute_mode`
- `blocking`
- `materialize_futures`

核心 dispatch 模式包括：

- `ONE_TO_ALL`
- `ALL_TO_ALL`
- `DP_COMPUTE`
- `DP_COMPUTE_PROTO`
- `DP_COMPUTE_PROTO_WITH_FUNC`
- `DP_COMPUTE_METRIC`
- `DIRECT_ROLLOUT_METHOD`

这套机制让主控制器可以用统一接口表达：

- 把同一个请求广播给所有 worker
- 把一个 `DataProto` 切成 N 份发给 N 个 worker
- 用 worker 自己上报的 mesh / dp rank 信息决定如何分发
- 把返回的各分片重新 concat 成一个 `DataProto`

### 4.3 `RayResourcePool` / `ResourcePoolManager`

资源池不是“一个类名上的分组”，而是真正的 GPU 分配模型。

它解决的问题：

- actor / critic / ref / rollout / reward / teacher 是否共用同一组 GPU
- rollout 副本怎么从大资源池切分出多个 replica
- colocate 模式下不同 worker 如何落到同一个 node / GPU

代码里的关键实现点：

- 基于 Ray placement group
- placement group 会按 node IP 排序，尽量稳定 rank 到 node 的映射
- 支持 `split_resource_pool`
- 支持 `merge_resource_pool`
- 支持 detached / sub resource pool

### 4.4 colocated / fused worker

`verl/single_controller/ray/base.py` 里有两套重要机制：

- `create_colocated_worker_cls`
- `create_colocated_worker_cls_fused`

目的都是让多个逻辑 worker 在同一 Ray actor / 同一资源上协同工作。实际意义是：

- actor、critic、ref、rollout 可以物理上更紧密地共存
- 同一 GPU 上可以按阶段切换“谁负责计算”
- 让 weight sync、sleep/wake、路由回放这类逻辑更容易做

---

## 5. 配置系统与校验

### 5.1 Hydra 入口

`verl/trainer/main_ppo.py` 使用：

- `@hydra.main(config_path="config", config_name="ppo_trainer")`

默认主配置是 `verl/trainer/config/ppo_trainer.yaml`，它再组合：

- `actor`
- `critic`
- `data`
- `ref`
- `rollout`
- `reward`
- `distillation`
- `rollout_correction`
- `model_engine`

### 5.2 dataclass 化配置

`verl/utils/config.py` 的 `omega_conf_to_dataclass()` 会把 OmegaConf 配置转换成 dataclass，或者根据 `_target_` 做 Hydra instantiate。

这样做的好处是：

- 运行前就能做结构化校验
- 各后端能把自己的特殊参数封装在对应 dataclass 中
- 很多兼容逻辑放进 `__post_init__` 完成

### 5.3 关键配置对象

重要 dataclass 主要分布在：

- `verl/workers/config/model.py`
- `verl/workers/config/engine.py`
- `verl/workers/config/actor.py`
- `verl/workers/config/critic.py`
- `verl/workers/config/rollout.py`
- `verl/workers/config/reward.py`
- `verl/workers/config/distillation.py`
- `verl/trainer/config/algorithm.py`

### 5.4 配置校验里真正重要的逻辑

`validate_config()` 不是表面校验，而是直接决定很多训练路径能否工作。

重要检查包括：

- 总 GPU 数与最小可行 batch size 的整除关系
- actor / critic 的 micro batch 配置互斥
- ref 与 rollout 的 `log_prob_micro_batch_size` 旧字段和新字段互斥
- validation 采样时如果 `do_sample=True`，温度必须大于 0
- vLLM 的 LoRA rank 需要通过 `get_vllm_max_lora_rank`
- 同时开启 in-reward KL 与 actor KL loss 只会打印 notice，不会直接禁止

### 5.5 几个特别容易漏的 `__post_init__`

#### `HFModelConfig`

- `path`、`hf_config_path`、`tokenizer_path` 可以分离
- 会自动 `copy_to_local`
- 会初始化 tokenizer 与 processor
- 如果 processor 没有 chat template、而 tokenizer 有，会同步过去
- `custom_chat_template` 会覆盖模板
- 会读取 HF config 与 generation config
- 强制要求 `architectures` 长度为 1
- 对 `kimi_vl` 做了特定 patch：`topk_method = "greedy"`
- 会校验 `target_modules` 类型

#### `RolloutConfig`

- `mode="sync"` 已被彻底移除，直接报错
- 非 `async` 只给 warning
- 非 TRT-LLM 时，`expert_parallel_size` 必须等于 `tensor_model_parallel_size * data_parallel_size`
- `moe_tensor_parallel_size` 只支持 TRT-LLM
- TRT-LLM 下会把默认值 1 转成 `None`，让后端按“未指定”语义处理
- vLLM / SGLang / TRT-LLM 都不支持 `pipeline_model_parallel_size > 1`

#### `ActorConfig`

- 非 dynamic batch 时，`ppo_micro_batch_size` 和 `ppo_micro_batch_size_per_gpu` 不能同时设
- `loss_agg_mode` 只能是固定几个值
- FSDP/FSDP2 下如果开 sequence parallel，要求 model 开 `use_remove_padding`

#### `CriticConfig`

- 同样校验微批大小互斥
- FSDP/FSDP2 的 critic sequence parallel 也要求 `use_remove_padding`

#### `DistillationConfig`

这是一个很容易被忽略的“会改写自己配置”的对象。

- 开启 distillation 后，会检查 teacher 的最大上下文长度是否能容纳：
  - 学生 prompt
  - 学生完整 response
  - 再加 1 个 teacher 生成 token
- 然后它会直接改写：
  - `teacher_model.inference.prompt_length += response_length`
  - `teacher_model.inference.response_length = 1`
- 如果 teacher loss 需要 top-k，则会强制对齐 vLLM 的 `max_logprobs`

这意味着 teacher rollout 配置不是“原样使用”，而是被转换成“对完整学生序列求 prompt logprobs”的配置。

---

## 6. 训练入口：从 `main_ppo.py` 到 trainer

训练主链路非常清晰：

```mermaid
flowchart TD
    A["main(config)"] --> B["auto_set_device"]
    B --> C["migrate_legacy_reward_impl"]
    C --> D["run_ppo(config)"]
    D --> E["ray.init(runtime_env)"]
    E --> F["Remote TaskRunner.run(config)"]
    F --> G["select workers + resource pools + validate config"]
    G --> H["build dataset / sampler / tokenizer"]
    H --> I["RayPPOTrainer(...)"]
    I --> J["init_workers()"]
    J --> K["fit()"]
```

### 6.1 `main(config)`

做两件事：

- `auto_set_device(config)`：如果在 NPU 环境会自动改设备
- `migrate_legacy_reward_impl(config)`：把旧 reward 配置迁移到新 reward loop 命名空间

### 6.2 `run_ppo(config)`

职责：

- 如果 Ray 尚未初始化，则组装 runtime env 后 `ray.init`
- 合并默认 runtime env 与用户自定义 env
- 如果 `transfer_queue.enable`，向 runtime env 注入 `TRANSFER_QUEUE_ENABLE=1`
- 如果控制器侧开了 nsys profiling，给 `TaskRunner` 的 runtime env 注入 nsight 配置
- 远程创建 `TaskRunner` 并执行 `run(config)`

这里已经能看出 `verl` 的核心组织方式：

- 本地进程只是“控制器”
- 真正的训练编排在 Ray 的 `TaskRunner` actor 里继续进行

---

## 7. `TaskRunner`：系统装配器

`TaskRunner` 负责在真正训练前把整个分布式系统装起来。

### 7.1 actor / rollout worker 选择逻辑

`add_actor_rollout_worker(config)` 是最关键的分支之一。

如果：

- `config.trainer.use_legacy_worker_impl == "disable"`

则走新模型引擎实现：

- 使用 `verl.workers.engine_workers.ActorRolloutRefWorker`

这时还会判断 `ref_in_actor`：

- 如果 LoRA rank > 0，或者配置了 `lora_adapter_path`
- 且训练需要 reference policy

则 ref policy 被认为可以与 actor 放在同一 worker 内部处理，而不是再单独起一组 ref worker。

如果走 legacy 实现：

- FSDP/FSDP2 使用 `verl.workers.fsdp_workers.AsyncActorRolloutRefWorker`
- Megatron 使用 `verl.workers.megatron_workers.AsyncActorRolloutRefWorker`
- VeOmni / TorchTitan / MindSpeed 不支持 legacy 路径

### 7.2 critic worker 选择逻辑

`add_critic_worker(config)` 根据后端与 `use_legacy_worker_impl` 选择：

- legacy FSDP -> `fsdp_workers.CriticWorker`
- legacy Megatron -> `megatron_workers.CriticWorker`
- new path -> `engine_workers.TrainingWorker`

即使 actor 走新路径，critic 仍然可能有自己的独立实现分支。

### 7.3 reward 与 teacher 的资源池注册

`TaskRunner` 对 reward model 与 teacher model 做了一个很重要的处理：

- 它们不一定注册成常规 role-worker 映射
- 但会注册到 resource pool mapping 里

也就是说：

- reward / teacher 不一定像 actor / critic 那样有固定 Ray worker group
- 但它们的资源必须提前纳入总体规划

### 7.4 资源池初始化

`init_resource_pool_mgr(config)`：

- 总会创建 `global_pool`
- 如果 reward model 开独立资源池，会创建 `reward_pool`
- 如果 teacher model 开独立资源池，会创建 `teacher_pool`
- 否则它们的 `nnodes` 与 `n_gpus_per_node` 会被覆写成 trainer 同级资源

这个设计意味着：

- reward / teacher 默认与训练共池
- 只有显式声明 `enable_resource_pool` 才会真正分离

### 7.5 tokenizer / processor / dataset / sampler

`TaskRunner.run()` 会：

- `copy_to_local` 主模型
- 创建 tokenizer 与 processor
- 构造 train / val dataset
- 构造 sampler
- 创建 `RayPPOTrainer`
- 调用 `init_workers()`
- 最终进入 `fit()`

---

## 8. 数据集与 sampler

### 8.1 `RLHFDataset`

`verl/utils/dataset/rl_dataset.py` 里的 `RLHFDataset` 不是“只把 parquet 读出来”这么简单，它做了很多训练语义相关的事情：

- 支持 parquet / json / jsonl
- 输入文件会先拷到本地缓存
- 按 tokenizer 真正 tokenized 后的 prompt 长度过滤超长样本
- 处理 multimodal placeholder，如 `<image>` / `<video>`
- 支持 `tool_config_path`
- 支持自定义 dataset class

### 8.2 一个非常重要的设计点

dataset 返回的是：

- `raw_prompt`
- `index`
- `dummy_tensor`
- `tools_kwargs`
- `interaction_kwargs`

而不是已经彻底为 rollout backend 准备好的 `input_ids`。

真正的 chat template 应用、消息格式组装、多轮上下文扩展、多模态打包，是在 agent loop 阶段完成的。

这意味着：

- dataset 层是“训练样本语义层”
- agent loop 层才是“推理请求构造层”

这也是 `verl` 能同时支持单轮、多轮、工具调用、多模态的关键。

### 8.3 sampler

`create_rl_sampler()` 的特点：

- 普通随机采样使用 `torchdata.stateful_dataloader.sampler.RandomSampler`
- 支持自定义 curriculum sampler
- 如果用 curriculum sampler，则强制 `dataloader_num_workers=0`，避免 dataloader 提前缓存数据导致课程采样失效

此外，整个 dataloader 是 stateful 的，这和断点恢复强相关。

---

## 9. 新 worker 路径：`engine_workers.py`

这是当前主路径的重点。

### 9.1 `TrainingWorker`

它本质上是一个通用训练 worker：

- 初始化全局进程组
- 设置 NUMA affinity
- 把 OmegaConf 转成 dataclass
- 从 `EngineRegistry` 选择具体 engine
- 支持：
  - `set_loss_fn`
  - `reset`
  - `train_mini_batch`
  - `train_batch`
  - `infer_batch`
  - `save_checkpoint`
  - `load_checkpoint`

它不是 actor 专用，也不是 critic 专用，而是一个“通过配置决定自己扮演什么角色”的统一训练容器。

### 9.2 `ActorRolloutRefWorker`

这个类体现了新架构的思路：

- actor：训练 worker
- ref：训练 worker
- rollout：异步推理 backend

三者被放在一个更高层的组合 worker 里。

它会根据角色组合判断自己是：

- `actor`
- `rollout`
- `ref`
- `actor_rollout`
- `actor_rollout_ref`

初始化时的关键逻辑：

- 如果需要 ref，会额外建立 ref `TrainingWorker`
- actor 的 engine batch 配置会从 actor / rollout 两边综合得到
- PPO 会设置 `ppo_loss`
- 如果启用 distillation，则切换成 `distillation_ppo_loss`
- rollout 通过 `get_rollout_class()` 拿到底层 backend

这说明新架构的分工非常明确：

- 训练模型交给 engine
- 推理服务交给 rollout backend
- actor/ref/rollout 的组合由外层 worker 做粘合

### 9.3 engine 层与训练后端矩阵

`verl/workers/config/engine.py` 说明新架构不是只面向一种训练后端，而是试图把训练执行层抽象成统一 engine 接口。

主要 engine 配置类型包括：

- `FSDPEngineConfig`
- `McoreEngineConfig`
- `VeOmniEngineConfig`
- `TorchtitanEngineConfig`
- `AutomodelEngineConfig`
- `MindSpeedEngineConfig`

这几类配置共享一层通用 `EngineConfig`，上面统一定义：

- dtype
- dynamic batch
- train/infer token budget
- forward-only
- offload
- deterministic 与 router replay

不同后端再把自己的并行维度和特殊能力挂上去。

几个关键点：

- `McoreEngineConfig` 在 TP=1 时会自动把 `sequence_parallel=False`
- `FSDPEngineConfig` 同时覆盖 FSDP1 与 FSDP2，真正版本选择靠 `strategy`
- `AutomodelEngineConfig` 明确限制 `pp_size == 1`
- `MindSpeedEngineConfig` 继承 Megatron 风格并行配置，但策略名是 `mindspeed_llm` / `mindspeed_mm`

这说明新 worker 路径的目标不是“替换 FSDP worker”，而是把所有训练后端收编进一个统一运行时接口。

---

## 10. 旧 worker 路径：`fsdp_workers.py` 与 `megatron_workers.py`

虽然默认主路径已经偏向新 engine worker，但旧实现仍然非常重要，因为很多边界兼容逻辑仍然在这里最完整。

### 10.1 `fsdp_workers.py`

承载的历史能力很多：

- FSDP/FSDP2 训练
- 设备 mesh
- Ulysses sequence parallel
- activation offload
- param / grad / optimizer offload
- LoRA / QAT
- FSDP checkpoint manager
- actor / ref / rollout 的混合 worker 逻辑

### 10.2 `megatron_workers.py`

包含：

- TP / PP / EP / CP 的并行配置
- model provider / bridge 配置
- MoE router replay
- Megatron PEFT / LoRA / QAT
- 若干 Megatron 专有路径

### 10.3 为什么旧路径仍然值得读

因为很多“为什么要这么校验”“为什么这个字段有这个语义”在旧路径里最直观。新路径是在抽象这些逻辑，而不是推翻这些逻辑。

---

## 11. rollout 子系统：`AgentLoopManager`

### 11.1 rollout 不再只是 `generate()`

在 `verl` 里，rollout 的语义远比“给 prompt 生成 response”复杂。它还要处理：

- 单轮 / 多轮对话
- 工具调用与工具返回
- multimodal 输入
- 流式 reward
- 流式 teacher
- 请求级别负载均衡
- unfinished request 的中断与恢复

### 11.2 `RolloutReplica`

`verl/workers/rollout/replica.py` 把 rollout 实例抽象成 replica，并定义三种模式：

- `HYBRID`
- `COLOCATED`
- `STANDALONE`

它会按：

- TP
- DP
- PP

计算 rollout world size，并据此决定：

- 一个 replica 需要多少 GPU
- 整个资源池能切出多少 replica

重要能力：

- `wake_up`
- `sleep`
- `abort_all_requests`
- `resume_generation`
- `clear_kv_cache`

`verl` 的 rollout 不是一次性静态服务，而是可被训练器主动睡眠、唤醒、中断、恢复的推理副本。

### 11.3 `AgentLoopManager.create(...)`

初始化时会：

- 创建 rollout replicas
- 创建全局请求负载均衡器 `GlobalRequestLoadBalancer`
- 创建多个 agent loop workers
- 可选接入 reward loop worker handle
- 可选接入 teacher manager

### 11.4 `GlobalRequestLoadBalancer`

它不仅做最少 inflight 请求分发，还带有 request 级 sticky session 语义。这样做的意义是：

- 多轮对话的后续请求能尽量回到原 server
- 部分 rollout 中断恢复时更容易接续

### 11.5 `AgentLoopWorker`

它负责真正把 dataset 输出变成推理请求：

- 应用 chat template
- 处理视觉输入
- 组织单轮或多轮消息
- 发请求到 rollout server
- 收集 response、logprobs、routed_experts、多模态数据、reward_score、teacher 信息

最终 `_postprocess()` 会把输出回填为 `DataProto`，包含：

- `responses`
- `response_mask`
- `rollout_log_probs`
- `rm_scores`（如果是流式 reward）
- `teacher_*`
- `multi_modal_inputs`
- `reward_scores`
- `__num_turns__`

### 11.6 streaming reward 的触发条件

代码里的关键判断是：

- 没有 reward model，或者
- reward model 有独立 resource pool

满足时，就可以把 reward loop worker 直接交给 agent loop，实现 sample 级流式 reward，而不是等整个 rollout 全部结束后再统一计算。

### 11.7 多轮、tool 与多模态的落点

`RolloutConfig` 里的 `multi_turn`、`agent`、`trace`、`server` 这些配置，基本都不是 dataset 层消费，而是 agent loop 层消费。

`MultiTurnConfig` 的关键字段包括：

- `enable`
- `max_assistant_turns`
- `max_user_turns`
- `tool_config_path`
- `interaction_config_path`
- `max_parallel_calls`
- `max_tool_response_length`
- `tool_response_truncate_side`
- `use_inference_chat_template`
- `tokenization_sanity_check_mode`
- `format`
- `num_repeat_rollouts`

这意味着多轮/tool 的真正执行语义是：

- dataset 只提供原始样本与额外配置引用
- agent loop 负责根据配置去组装消息历史、工具 schema、交互控制与最终推理请求

所以在 `verl` 里，多轮/tool 不是“外面自己拼字符串再丢给 rollout”，而是框架内生的一等能力。

---

## 12. reward 子系统：`RewardLoopManager`

### 12.1 reward 的三种来源

从代码和 `docs/advance/reward_loop.rst` 看，reward 主要有三类：

- 规则型 reward
- 判别式 reward model（DisRM）
- 生成式 reward model（GenRM）

另外还可以是混合型场景：

- 规则 reward + GenRM
- 规则 reward + DisRM
- 自定义 reward manager + reward router

### 12.2 旧配置迁移

`migrate_legacy_reward_impl(config)` 会把旧配置命名空间迁到新结构：

- `config.reward_model.*` -> `config.reward.*`
- `config.custom_reward_function.*` -> `config.reward.custom_reward_function.*`
- `config.sandbox_fusion.*` -> `config.reward.sandbox_fusion.*`

迁移完成后还会把旧字段删掉。

### 12.3 `RewardLoopWorker`

核心逻辑：

- 每次只处理单个 sample
- batch 级请求会拆成若干单样本 `asyncio` task 并发执行
- 如果配置了 `custom_reward_function.path`，优先直接走自定义 reward
- 否则：
  - 若 reward model 开启，默认按 DisRM 处理
  - 若 reward model 不开启，走 rule-based reward manager

特殊点：

- `_post_request()` 带最大 16 次重试
- 4xx 不重试，5xx 和连接异常会指数退避重试
- TRT-LLM reward model 当前被直接标记为不支持

### 12.4 `RewardModelManager`

如果启用了 reward model：

- 会按 rollout backend 初始化多个 reward model rollout replica
- 会建立一个 router，把多个 reward model server 聚合成单一地址
- 如果 `free_cache_engine=True`，初始化后会先 `sleep()`
- 明确要求 reward model `skip_tokenizer_init` 必须为 `False`

### 12.5 reward manager 体系

通过 `load_reward_manager()` 可以加载：

- `naive`
- `dapo`
- `rate_limited`
- `remote`
- `visual`
- `gdpo`
- 或自定义 importlib reward manager

几个值得特别记住的实现：

#### `NaiveRewardManager`

- 解码 response
- 收集 `data_source`、`ground_truth`、`extra_info`
- 把 `tool_extra_fields`、`num_turns`、`rollout_reward_scores` 注入 `extra_info`
- 支持 sync/async reward function

#### `DAPORewardManager`

- 在 `naive` 基础上加 overlong penalty
- 要求 `max_resp_len` 与 `overlong_buffer_cfg`
- 可记录 `overlong_reward` 与是否超长

#### `RateLimitedRewardManager`

非常值得注意：

- 有 class-level 全局 rate limiter
- 包括 concurrency / RPM / TPM 三层限制
- 第一次初始化后，后续实例不能真正改变这组共享 limiter
- 如果第一次初始化用了默认无限制，后面再想限速，只会警告，不会真正生效

#### `RemoteRewardManager`

- 把 reward function 放到单独 Ray 进程里执行
- 适合 CPU 密集型或默认线程池不稳定的场景
- 明确不支持 async reward score

#### `VisualRewardManager`

- 奖励针对整张图像 response，而不是 token 序列
- `compute_rm_score()` 会因此走特殊分支：`rm_scores` 是 `[B, 1]` 风格，而不是打到最后一个 response token 上

### 12.6 reward 如何回写到训练 batch

`RewardLoopManager.compute_rm_score(data)` 会：

- 必要时唤醒 reward model
- 按 reward worker 数切块
- 收集每个样本的 reward 输出
- 构造 `rm_scores`
- 汇总 `reward_extra_info`
- 再睡回 reward model

普通文本 reward：

- score 被写到每个 response 最后一个有效 token 位置

visual reward：

- 只有整条 response 一个 score

---

## 13. teacher / distillation 子系统

### 13.1 触发条件

是否需要 teacher policy，取决于：

- `is_distillation_enabled(config.distillation)`

### 13.2 `TeacherModelManager`

teacher 可以：

- 共用训练资源池
- 或使用独立 `teacher_pool`

它会：

- 初始化 teacher rollout replicas
- 创建自己的 `GlobalRequestLoadBalancer`
- 创建 `AsyncTeacherLLMServerManager`
- 建立 router
- 默认初始化完成后立刻 `sleep()`

### 13.3 teacher 实际做的不是“生成答案”

`teacher_model.py` 里真正重要的是：

- teacher 不生成完整回答
- teacher 读取的是“学生 prompt + 学生 response”拼成的完整序列
- 然后只生成 1 个 token，并返回 prompt logprobs

所以 teacher 在这里扮演的是：

- 对学生真实轨迹做打分 / 计算 top-k teacher 分布

### 13.4 padding 与 unpadding

teacher 计算前会：

- 从 left-padded prompt + right-padded response 里裁出有效序列

teacher 计算后又会：

- 把 `teacher_ids` 和 `teacher_logprobs` pad 回 batch 宽度

这也是为什么 distillation 能无缝接进训练主循环：trainer 侧收到的仍然是批对齐 tensor。

---

## 14. checkpoint engine：trainer 权重同步到 rollout

这是 `verl` 最像“系统工程”的部分之一。

### 14.1 为什么需要 checkpoint engine

训练模型和 rollout 推理服务常常不是同一个执行实体：

- trainer 侧是 engine
- rollout 侧是异步服务 / server adapter

训练每更新若干步，rollout 侧都要切到新参数，否则会产生更强的 off-policy gap。

### 14.2 抽象

`verl/checkpoint_engine/base.py` 里定义了：

- `CheckpointEngineRegistry`
- `CheckpointEngine`
- `CheckpointEngineWithCache`
- `CheckpointEngineWorker`
- `CheckpointEngineManager`

支持的 backend 从 README 和代码可见包括：

- `naive`
- `nccl`
- `hccl`
- `nixl`
- 外部自定义 backend

### 14.3 naive 与非 naive 的区别

#### `naive`

- trainer 与 rollout 共址
- 直接调用 trainer 的 `update_weights`
- 不需要额外构建跨 worker 通信拓扑

#### 非 naive

`CheckpointEngineManager.update_weights()` 的完整流程是：

1. 中断并保存所有未完成 rollout 请求
2. 从所有 rollout replica 临时拼出一个 rollout worker group
3. 让 replica `sleep()`，释放 KV cache
4. 调 `prepare()`
5. 基于 metadata 构建 trainer/rollout 双方通信拓扑
6. `init_process_group`
7. trainer 发送权重，rollout 接收并更新服务参数
8. `finalize()`
9. `wake_up()` 让 replica 恢复
10. `resume_generation()` 接续未完成请求

```mermaid
sequenceDiagram
    participant T as Trainer Engine
    participant C as CheckpointEngineManager
    participant R as Rollout Replicas
    participant CE as CheckpointEngine Workers

    C->>R: abort_all_requests()
    C->>R: sleep()
    C->>CE: prepare()
    C->>CE: build topology + init_process_group
    T->>CE: send weights
    CE->>R: update service weights
    C->>CE: finalize()
    C->>R: wake_up()
    C->>R: resume_generation()
```

这套流程说明：

- `verl` 把 rollout 当成长期运行的可中断服务，而不是“每步重启一遍的推理器”

---

## 15. `RayPPOTrainer.init_workers()`

这是把各子系统真正拉起的地方。

它会：

- 创建 resource pool
- 创建 actor/critic/ref worker group
- 在需要时做 fused / colocated worker 组合
- 对新 engine critic 注入 `value_loss`
- 初始化 actor_rollout worker group
- 在 ref_in_actor 场景下让 `ref_policy_wg = actor_rollout_wg`
- 创建 `RewardLoopManager`
- 可选创建 `TeacherModelManager`
- 加载自定义或默认 `AgentLoopManager`
- 创建 `CheckpointEngineManager`
- 并立即 `sleep_replicas()`

一个关键点是初始化顺序：

- actor_rollout 一般最后初始化

因为 rollout 侧不仅依赖模型，还依赖外围系统已经就绪。

---

## 16. `RayPPOTrainer.fit()`：完整训练主循环

这是整个仓库最关键的主流程。

### 16.1 启动阶段

在正式进入 step 循环前，主要会做：

- 初始化 logger / tracking
- `_load_checkpoint()`
- `checkpoint_manager.update_weights(self.global_steps)`，把 rollout 参数同步到当前 trainer
- 可选 initial validation
- `val_only` 模式直接退出
- 可选启用 rollout skip

### 16.2 每个 step 的完整链路

下面是主干逻辑：

```mermaid
sequenceDiagram
    participant DL as DataLoader
    participant TR as RayPPOTrainer
    participant AL as AgentLoopManager
    participant RW as RewardLoopManager
    participant TM as TeacherModelManager
    participant CW as Critic
    participant AW as Actor
    participant CK as CheckpointEngineManager

    DL->>TR: raw batch
    TR->>AL: generate_sequences(gen_batch)
    AL-->>TR: responses / rollout_log_probs / extras
    TR->>RW: compute_rm_score(batch)
    RW-->>TR: rm_scores / reward_extra_info
    TR->>TM: compute_logprobs(batch)
    TM-->>TR: teacher_ids / teacher_logprobs
    TR->>TR: old_log_probs / ref_log_probs / values / KL / advantage
    TR->>CW: update critic
    TR->>AW: update actor
    TR->>CK: update_weights(global_steps)
```

展开成更细的步骤：

#### Step A. 取一个 dataloader batch

- 从 stateful dataloader 取出 batch
- 用 `uid` 标记样本

#### Step B. 构造 rollout 输入

- 组装 `DataProto`
- 把 batch 按 `rollout.n` 重复，用于一条 prompt 多次采样

#### Step C. rollout 生成

- `async_rollout_manager.generate_sequences()`
- 拿回 response、log_probs、turn 信息、多模态信息、可能的流式 reward/teacher 附加输出
- 生成结束后让 checkpoint manager 把 rollout replica 先 `sleep_replicas()`

#### Step D. REMAX 特殊分支

- 如果是 REMAX，会再做 deterministic baseline rollout
- 用于 baseline reward 计算

#### Step E. teacher 分支

- 如果启用了 distillation，且 teacher 没在流式路径里算完，就在这里统一补 teacher logprobs

#### Step F. response mask

- 如果 batch 里还没有 `response_mask`，会计算它

#### Step G. batch balancing

- 若开启 `trainer.balance_batch`，会按 sequence length 在 DP ranks 间重排
- 如果 actor 开了 PrefixGrouper，则要求 `num_uid_groups % dp_size == 0`

#### Step H. reward

- 如果没有流式 reward 结果，就调用 `RewardLoopManager.compute_rm_score()`
- `extract_reward(batch)` 抽出 reward tensor 和额外信息

#### Step I. old log prob / bypass mode

如果 rollout correction 配置了 bypass mode：

- `old_log_probs = rollout_log_probs`
- actor policy loss 被切换到 `bypass_mode`

否则：

- 单独计算 old log probs

这里还会检查一个冲突：

- `router_replay.mode == "R2"` 与 `enable_rollout_routing_replay=True` 不能同时启

#### Step J. ref log prob

如果训练需要 reference policy：

- 计算 ref log probs

#### Step K. critic values

如果当前算法需要 critic：

- 计算 value

#### Step L. reward / KL / rollout correction / advantage

- 得到 `token_level_scores`
- 如果开启 in-reward KL，调用 `apply_kl_penalty`
- 如果 decoupled rollout correction 启用且 batch 含 `rollout_log_probs`：
  - 调 `compute_rollout_correction_and_add_to_batch`
  - 它会总是更新 `response_mask`
  - 只在需要时额外写入 `rollout_is_weights`
- 最后 driver 侧计算 advantage

#### Step M. critic update

- critic worker 做训练

#### Step N. actor warmup / schedule

- trainer 会根据全局 step 判断 actor 是否到了可更新阶段

#### Step O. actor update

- actor worker 做训练

#### Step P. checkpoint / validation / logging

- 按 save 频率或 ESI 规则存 checkpoint
- `checkpoint_manager.update_weights(self.global_steps)`，让 rollout 追上新权重
- 可选 dump rollout 数据
- 周期性 validation
- 汇总 timing、throughput、variance proxy、GDPO reward 维度指标、curriculum sampler 更新等
- 最后记录日志

### 16.3 这条链路的本质

它不是传统意义上的“先 rollout，后 PPO update”的两段式脚本，而是一个显式编排的异步系统：

- rollout 是服务
- reward 是服务
- teacher 是服务
- checkpoint sync 是服务
- trainer driver 是调度者

---

## 17. advantage、loss 与算法变体

### 17.1 advantage estimator

`verl/trainer/ppo/core_algos.py` 中 `AdvantageEstimator` 已经支持大量算法变体，包括：

- `GAE`
- `GRPO`
- `REINFORCE_PLUS_PLUS`
- `REINFORCE_PLUS_PLUS_BASELINE`
- `REMAX`
- `RLOO`
- `OPO`
- `GRPO_PASSK`
- `GPG`
- `RLOO_VECTORIZED`
- `GRPO_VECTORIZED`
- `OPTIMAL_TOKEN_BASELINE`
- `TIR_OPTIMAL_TOKEN_BASELINE`
- `GDPO`

也就是说主循环不是为单一 PPO 手写的，而是通过统一接口把不同 advantage 算法塞进同一条训练链。

### 17.2 policy loss

policy loss registry 支持的模式也很多，包括：

- `vanilla`
- `dppo_tv`
- `dppo_kl`
- `gspo`
- `sapo`
- `gpg`
- `clip_cov`
- `kl_cov`
- `geo_mean`
- `cispo`
- `reinforce`
- `bypass_mode`

### 17.3 KL controller

支持：

- `fixed`
- `adaptive`

adaptive controller 会根据 target KL 与 horizon 动态调节系数。

### 17.4 rollout correction

`rollout_corr_helper.py` 的定位非常明确：解决 off-policy 问题，来源包括：

- rollout 与训练实现不一致
- 模型更新后 rollout 轨迹陈旧
- 一般分布漂移

它支持两类机制：

- IS：importance sampling weights
- RS：rejection sampling

还支持多种粒度：

- token 级
- sequence 级
- sum / mean / max 的 divergence 统计

并且会计算大量诊断指标：

- ESS
- rejection rate
- KL
- K3 KL
- PPL
- chi-square

### 17.5 bypass mode vs decoupled mode

#### bypass mode

- 不单独算 old log probs
- 直接把 `rollout_log_probs` 作为 `old_log_probs`
- 成本低，但语义是“两策略”模式

#### decoupled mode

- 单独计算 old log probs
- 明确区分 rollout policy、old policy、current policy

一个非常重要的实现细节：

- `compute_rollout_correction_and_add_to_batch()` 总会更新 `response_mask`
- `rollout_is_weights` 只在需要时才写入 batch

这意味着 rejection sampling 与 IS weight 是解耦的。

---

## 18. validation、checkpoint 与恢复

### 18.1 validation

`_validate()` 不是单独的轻量函数，而是复用了 rollout / reward / decode / metric 聚合的完整能力。

它会：

- 把 validation batch 按 `rollout.val_kwargs.n` 重复
- 为适配 `rollout.agent.num_workers` 做 padding
- 调 rollout 生成
- 如果 reward model 与 rollout 共池、且没流式 reward，则先让 rollout 睡眠，再唤醒 RM 计算
- decode prompt / response
- 调 `extract_reward`
- 聚合 `__num_turns__`
- 可选保存 validation jsonl
- 调 `process_validation_metrics`

### 18.2 checkpoint 保存

`_save_checkpoint()` 会保存：

- actor
- critic
- dataloader state
- trainer 状态

并受这些选项控制：

- `async_save`
- `max_actor_ckpt_to_keep`
- `max_critic_ckpt_to_keep`

### 18.3 checkpoint 恢复

`_load_checkpoint()` 支持：

- `disable`
- `auto`
- `resume_path`

恢复时还会特别处理：

- dataloader state
- global step
- epoch 边界 resume 的特殊分支

### 18.4 一个很关键但容易忽略的点

`verl` 恢复的不只是模型参数，还尝试恢复“训练遍历进度”。这也是为什么它强依赖：

- stateful sampler
- stateful dataloader

### 18.5 观测性与性能相关开关

虽然 `verl` 的主叙事是 RL 训练，但代码里已经有相当多生产化性能与观测开关：

- `run_ppo()` 可把控制器放到 nsys profile runtime env 里
- `RayWorkerGroup` 也支持 worker 侧 nsight 配置
- rollout 侧支持：
  - `enable_chunked_prefill`
  - `enable_prefix_caching`
  - `free_cache_engine`
  - `enable_sleep_mode`
  - `disable_log_stats`
  - `prometheus`
- 训练侧支持：
  - `global_profiler`
  - memory snapshot
  - throughput / timing / variance proxy 统计
  - `transfer_queue.enable`

其中最值得注意的几个点：

- `free_cache_engine` 与 checkpoint sync 的 `sleep/wake` 直接耦合
- prefix caching 与 shared-prefix 训练优化是两条不同但相互呼应的线
- profiling 既有控制器侧，也有 worker 侧，不是单点打点

---

## 19. 重要边界条件与特殊处理汇总

下面这些点都是我认为最容易在浅读时漏掉，但在真实训练中非常关键的：

1. `use_legacy_worker_impl="disable"` 才是当前新主路径，actor/ref/rollout 的组合语义与旧路径不同。
2. `ref_in_actor` 由 LoRA rank 或 `lora_adapter_path` 触发，不是单独一个显式总开关。
3. reward model 与 teacher model 不一定注册成普通 worker group，但资源池一定会注册。
4. `reward.reward_model.enable_resource_pool=False` 时，reward model 会继承 trainer 的节点与 GPU 配置。
5. teacher model 也有同样的“默认共池”逻辑。
6. `RolloutConfig.mode="sync"` 已经被移除，不是 deprecated warning，而是直接报错。
7. TRT-LLM reward model 当前在 reward loop 里明确不支持。
8. visual reward 的 `rm_scores` 形状与文本 reward 不同。
9. `RewardLoopWorker` 单次只支持单样本计算，batch 并发靠外层 `asyncio.gather`。
10. `RateLimitedRewardManager` 的限速器是 class-level 全局共享资源，初始化顺序会影响后续所有实例。
11. `RemoteRewardManager` 不支持 async reward function。
12. teacher 配置会在 `DistillationConfig.__post_init__` 里被直接改写。
13. vLLM teacher top-k distillation 需要 `max_logprobs >= topk`。
14. validation 会为适配 agent loop worker 数量而自动 padding。
15. `DataProto` 的自动 padding / unpadding 是很多 DP 调度正确性的前提。
16. `PrefixGrouper` 开启时，uid group 数必须能整除 DP size，否则 `_balance_batch()` 直接失败。
17. `router_replay.mode="R2"` 与 `enable_rollout_routing_replay=True` 存在显式冲突保护。
18. FSDP/FSDP2 的 actor 与 critic 如果开 sequence parallel，要求 model `use_remove_padding=True`。
19. `HFModelConfig` 强制只接受单一 architecture，这会屏蔽一类多架构 checkpoint 的歧义。
20. `processor.chat_template` 缺失时会从 tokenizer 同步，避免多模态场景下 `apply_chat_template()` 失败。
21. reward 可以流式算，也可以 rollout 后统一算，触发条件与 reward model 是否独立资源池强相关。
22. checkpoint engine 非 naive 路径下，rollout 会被显式 `abort -> sleep -> sync -> wake -> resume`。
23. `fit()` 每个 step 后都会再把 trainer 权重同步回 rollout，不然 rollout 会长期落后。
24. `_validate()` 和训练 step 用的是同一套 rollout 基础设施，不是单独写一份 eval 推理逻辑。
25. curriculum sampler 要求 dataloader worker 为 0，否则采样顺序会被缓存破坏。

---

## 20. 对整体架构的最终理解

如果把 `verl-main` 压缩成一张心智图，我认为它的层次是：

1. 配置与入口层
   `main_ppo.py`、Hydra、config dataclass、validate_config
2. 控制器层
   `TaskRunner`、`RayPPOTrainer`
3. 分布式调度层
   `Worker`、`WorkerGroup`、`Dispatch`、`RayResourcePool`
4. 训练执行层
   actor / critic / ref 的 engine worker 或 legacy worker
5. 推理服务层
   rollout replica、agent loop、server manager
6. 奖励与蒸馏旁路层
   reward loop、teacher loop
7. 同步层
   checkpoint engine
8. 统一数据协议层
   `DataProto`

最终呈现出的不是一个“算法实现仓库”，而是一个 **可把训练、推理、奖励、蒸馏、工具、多轮交互、资源调度统一调度起来的大模型 RL 操作系统雏形**。

这也是为什么阅读 `verl` 时，不能只盯着：

- PPO loss
- advantage 公式
- rollout backend

真正决定这个仓库能力边界的，是这些系统级抽象如何被拼接在一起。

---

## 21. 端到端训练链路速查图

```mermaid
flowchart TD
    A["Hydra main_ppo.py"] --> B["run_ppo"]
    B --> C["Ray TaskRunner"]
    C --> D["worker selection"]
    C --> E["resource pools"]
    C --> F["dataset / sampler / tokenizer"]
    D --> G["RayPPOTrainer"]
    E --> G
    F --> G
    G --> H["init_workers"]
    H --> I["actor / rollout / ref worker group"]
    H --> J["critic worker group"]
    H --> K["RewardLoopManager"]
    H --> L["TeacherModelManager"]
    H --> M["AgentLoopManager"]
    H --> N["CheckpointEngineManager"]
    G --> O["fit loop"]
    O --> P["generate rollout"]
    O --> Q["compute reward"]
    O --> R["compute teacher / ref / old / value"]
    O --> S["advantage + actor/critic update"]
    O --> T["checkpoint sync back to rollout"]
    O --> U["validation / logging / resume state"]
```
