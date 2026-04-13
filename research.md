# verl-main 深度研究笔记

## 1. 研究范围与结论摘要

这个仓库是 `verl` 的主库，本质上是一个把“RL 算法控制流”和“底层大模型训练/推理计算流”解耦的 LLM 后训练框架。它并不把 PPO/GRPO 之类算法硬编码在某个特定训练后端里，而是把：

- 单进程控制器：负责训练循环、数据组织、奖励拼接、优势计算、checkpoint 调度、验证与日志。
- 多进程计算后端：负责 actor / critic / ref / rollout / reward / teacher 等高开销模型计算。
- Ray 资源池与 WorkerGroup：负责把角色映射到 GPU 资源，并把 driver 的一次方法调用自动分发/收集成分布式执行。
- `DataProto`：负责在 driver 与各类 worker 之间传递批数据、元信息、对象数组与张量。

组合成一个“单控制器 + 多计算引擎 + 可变资源映射”的 HybridFlow 体系。

如果只看训练主链路，可以把它概括为：

1. `verl/trainer/main_ppo.py` 用 Hydra 读配置、初始化 Ray、创建 `TaskRunner`。
2. `TaskRunner` 根据配置决定使用哪套 worker 实现（新 `engine_workers` 或旧 `fsdp_workers` / `megatron_workers`），并构建 tokenizer、processor、dataset、sampler、resource pool。
3. `RayPPOTrainer.init_workers()` 在 Ray placement group 上拉起 actor/critic/ref/reward/teacher/rollout 相关 worker，并装配 `AgentLoopManager`、`RewardLoopManager`、`CheckpointEngineManager`。
4. `RayPPOTrainer.fit()` 驱动完整 RL 训练：
   - 从 `StatefulDataLoader` 取 prompt batch
   - 走 rollout / agent loop 生成响应
   - 计算 reward / teacher / old log prob / ref log prob / values
   - 在 driver 上计算 token reward、KL、rollout correction、advantages
   - 回调 critic / actor 做 PPO 类更新
   - 保存 checkpoint、同步 trainer 权重到 rollout、验证、记录 metrics

这套设计最关键的特点不是“实现了 PPO”，而是“把 PPO/GRPO 等控制流写成单进程程序，但底层计算仍能灵活接 FSDP/FSDP2/Megatron/TorchTitan/VeOmni/MindSpeed，以及 vLLM/SGLang/TRT-LLM 等 rollout 后端”。

```mermaid
flowchart LR
    U["用户脚本 / examples / recipe"] --> H["Hydra 配置装配"]
    H --> M["main_ppo.py"]
    M --> T["TaskRunner"]
    T --> D["RayPPOTrainer<br/>单进程 driver 控制器"]

    D --> RP["Ray Resource Pools"]
    D --> WG["WorkerGroups"]
    D --> AL["AgentLoopManager"]
    D --> RL["RewardLoopManager"]
    D --> TL["TeacherModelManager"]
    D --> CE["CheckpointEngineManager"]

    WG --> AR["Actor / Rollout / Ref"]
    WG --> C["Critic"]
    WG --> R["Reference Policy"]

    AL --> VS["vLLM / SGLang / TRT-LLM Rollout Servers"]
    RL --> RM["规则奖励 / Reward Model / 自定义奖励"]
    TL --> TM["Teacher Inference"]
    CE --> SYNC["Trainer 权重同步到 Rollout"]

    D --> LOOP["PPO / GRPO / REMAX 等训练控制流"]
    LOOP --> AR
    LOOP --> C
    LOOP --> R
    LOOP --> RL
    LOOP --> TL
    LOOP --> CE
```

---

## 2. 仓库总览

### 2.1 顶层目录职责

- `verl/`
  - 核心 Python 包。
- `docs/`
  - 文档，尤其是 `docs/hybrid_flow.rst`、`docs/examples/ppo_code_architecture.rst`、`docs/workers/ray_trainer.rst` 对架构解释很重要。
- `examples/`
  - 训练脚本、数据预处理、分布式部署样例、multi-turn、split placement 等。
- `recipe/`
  - 已拆到子模块仓库，放算法 recipe；主库里更多保留框架能力。
- `tests/`
  - 覆盖 checkpoint engine、worker、dataset、算法部件等。
- `scripts/`
  - 辅助脚本。

### 2.2 `verl/` 主要子目录

- `trainer/`
  - 主入口、PPO trainer、SFT trainer、算法实现与配置。
- `workers/`
  - 各种训练/推理 worker、rollout 实现、engine 抽象、config dataclass。
- `single_controller/`
  - 单控制器模式下的 Ray WorkerGroup / ResourcePool 基础设施。
- `checkpoint_engine/`
  - trainer 权重向 rollout 副本同步的抽象层。
- `experimental/`
  - `agent_loop`、`reward_loop`、`teacher_loop`、异步与实验能力。
- `utils/`
  - 数据集、配置、分布式、FSDP/Megatron 辅助、reward score、profiling、tracking 等。
- `models/`
  - HuggingFace / Megatron 等模型适配与 monkey patch。
- `protocol.py`
  - `DataProto` 和数据传输协议核心。

```mermaid
flowchart TB
    ROOT["verl-main"] --> TRAINER["verl/trainer<br/>入口、trainer、算法主循环"]
    ROOT --> WORKERS["verl/workers<br/>训练/推理 worker、rollout、engine"]
    ROOT --> SC["verl/single_controller<br/>Ray WorkerGroup / ResourcePool"]
    ROOT --> PROTO["verl/protocol.py<br/>DataProto 数据协议"]
    ROOT --> CKPT["verl/checkpoint_engine<br/>权重同步"]
    ROOT --> EXP["verl/experimental<br/>agent loop / reward loop / teacher loop"]
    ROOT --> UTILS["verl/utils<br/>dataset、distributed、profiling、reward"]
    ROOT --> MODELS["verl/models<br/>HF / Megatron 模型适配"]
    ROOT --> DOCS["docs<br/>架构与使用文档"]
    ROOT --> EXAMPLES["examples<br/>脚本与训练样例"]
    ROOT --> TESTS["tests<br/>单元与集成测试"]
```

---

## 3. 设计哲学：HybridFlow / 单控制器模型

`docs/hybrid_flow.rst` 解释了 verl 的核心取舍。

### 3.1 它解决的问题

LLM 时代的 RL 不是单纯的“数学更新规则”，而是“两层数据流”：

- 控制流：先 rollout，再算奖励/优势，再更新 actor/critic。
- 计算流：每一步其实都是多机多卡的大模型推理或训练。

传统做法容易把两者耦死：

- 如果把控制流也做成多进程并与训练进程强绑定，性能很好，但算法逻辑和底层后端绑定严重，不利于复用。
- 如果把控制流放在单进程、计算流放在分布式 worker，则会有额外通信开销，但算法实现和后端解耦，灵活性高。

verl 明确选择第二种。

### 3.2 这个选择在代码里怎么落地

- driver 端逻辑集中在 `verl/trainer/main_ppo.py` 和 `verl/trainer/ppo/ray_trainer.py`。
- 每个“角色”由一个 WorkerGroup 抽象出来。
- WorkerGroup 暴露的方法调用，看起来像单机函数调用，但底层会：
  - 拆 batch
  - 分发到多个 Ray actor
  - 收集结果并合并
- 算法主体仍然能写成接近单进程的 Python 代码。

这就是 repo 的第一性原理。后面几乎所有模块都围绕这点设计。

---

## 4. 核心抽象层

### 4.1 `DataProto`：跨模块统一批数据协议

文件：`verl/protocol.py`

这是整个仓库里最关键的基础抽象之一。它把一批数据分成三部分：

- `batch`
  - `TensorDict`，保存所有张量数据。
- `non_tensor_batch`
  - `dict[str, np.ndarray(dtype=object)]`，保存对象型逐样本数据，例如 `uid`、`raw_prompt`、`multi_modal_inputs`、`reward_extra_info` 等。
- `meta_info`
  - 批级别元信息，不要求跟 batch 长度一致。

```mermaid
flowchart TB
    DP["DataProto"] --> B["batch<br/>TensorDict"]
    DP --> NT["non_tensor_batch<br/>object ndarray"]
    DP --> MI["meta_info<br/>批级元数据"]

    B --> B1["prompts / responses / input_ids"]
    B --> B2["attention_mask / position_ids"]
    B --> B3["old_log_probs / ref_log_prob / values / rm_scores"]

    NT --> N1["uid / raw_prompt"]
    NT --> N2["multi_modal_inputs / tools_kwargs"]
    NT --> N3["reward_extra_info / data_source"]

    MI --> M1["metrics"]
    MI --> M2["reward_extra_keys"]
    MI --> M3["validate / global_steps / timing"]

    DP --> OP["常见操作"]
    OP --> O1["union: 拼接阶段结果"]
    OP --> O2["pop/select/chunk/repeat"]
    OP --> O3["pad / unpad / 序列化"]
```

#### 它提供了什么能力

- 从 dict / TensorDict 构造。
- `union` 合并不同阶段算出的字段。
- `pop` / `select` / `slice` / `chunk` / `repeat` 等批操作。
- 自动 padding / unpadding。
- 序列化与 Ray 传输。
- 能在 driver 和各 worker 之间承载张量与对象混合数据。

#### 为什么它重要

PPO 主链路的每一阶段都只是“给 DataProto 增加新字段”：

- rollout 后加 `responses`、`rollout_log_probs`
- old log prob 阶段加 `old_log_probs`
- ref 阶段加 `ref_log_prob`
- value 阶段加 `values`
- reward 阶段加 `rm_scores`
- advantage 阶段加 `advantages`、`returns`

整个框架因此非常偏“数据流拼接”风格。

#### 特殊处理

- `pad_dataproto_to_divisor` / `unpad_dataproto`
  - 保证 validation 或 rollout 时 batch 大小能整除 DP/world-size 需求。
- 支持 `DataProtoFuture`
  - 尝试减少 driver 侧同步取数。
- 支持 object ndarray 的深度一致性比较，避免 union 时对象数组误判。

### 4.2 `Worker` / `WorkerGroup` / `Dispatch`

核心目录：`verl/single_controller/`

在 verl 中，worker 是远程执行单元，worker group 是 driver 眼里的“分布式函数代理”。

#### `register(dispatch_mode=...)`

worker 方法通过 decorator 声明调用语义。例如：

- `ONE_TO_ALL`
- `DP_COMPUTE`
- `make_nd_compute_dataproto_dispatch_fn(...)`

这告诉框架：

- 输入怎么切分
- 发给哪些 rank
- 返回值怎么收集

这就是为什么 driver 可以写成：

```python
values = self.critic_wg.compute_values(batch)
```

而不是手写：

- chunk batch
- `remote()`
- `ray.get()`
- concat

### 4.3 `RayResourcePool` / `ResourcePoolManager`

文件：`verl/single_controller/ray/base.py`

资源池是 verl 放置策略的核心：

- 每个资源池定义一组节点上的 GPU 数量。
- `ResourcePoolManager.mapping` 决定每个 Role 落在哪个 pool。
- 支持：
  - 全部角色共用一个 pool
  - reward / teacher 单独 pool
  - 后续扩展到异步/分离部署

重要细节：

- placement group 会按 node IP 排序，帮助 checkpoint resume 时 rank 到节点的映射尽量稳定。
- `max_colocate_count=3` 默认允许一个资源池里 colocate 多个 WorkerGroup/角色。

### 4.4 Fused / colocated worker

`create_colocated_worker_cls` 和 fused worker 机制负责把多个角色塞进同一 Ray actor 进程里。

典型例子：

- actor + rollout colocate
- actor + ref colocate
- actor + rollout + ref 都 colocate

收益：

- 减少独立进程的 CUDA / distributed context 开销
- 更容易实现高效权重同步
- LoRA 场景中 ref 可以直接是“禁用 adapter 的 actor”

---

## 5. 配置系统

### 5.1 Hydra 入口

RL 主入口使用：

```python
@hydra.main(config_path="config", config_name="ppo_trainer")
```

配置文件主入口是：

- `verl/trainer/config/ppo_trainer.yaml`

这个 YAML 通过 defaults 拼装：

- model engine
- actor
- data
- ref
- rollout
- model
- critic
- reward
- rollout correction
- distillation

### 5.2 配置层次

重点 dataclass 分布在：

- `verl/trainer/config/*.py`
- `verl/workers/config/*.py`

这两层并存：

- `trainer/config`
  - 更偏算法/训练流程级配置。
- `workers/config`
  - 更偏具体 worker / engine / rollout 配置。

### 5.3 重要配置判断逻辑

文件：`verl/trainer/ppo/utils.py`

- `need_reference_policy(config)`
  - 当 `algorithm.use_kl_in_reward=True` 或 `actor.use_kl_loss=True` 时启用 ref。
- `need_reward_model(config)`
  - 取决于 `config.reward.reward_model.enable`。
- `need_teacher_policy(config)`
  - 取决于 distillation 是否启用。
- `need_critic(config)`
  - 如果显式设置 `critic.enable`，按显式值。
  - 否则只要 advantage estimator 是 `GAE` 就默认启用 critic。
  - 非 GAE 默认关 critic，并给 warning。

这解释了为什么同一 trainer 既能跑 PPO，也能跑 GRPO / REINFORCE++ / REMAX / GDPO 等。

### 5.4 配置校验里的关键边界

#### rollout config

文件：`verl/workers/config/rollout.py`

- `mode="sync"` 已明确移除，只支持 async。
- `expert_parallel_size`、`moe_tensor_parallel_size` 和 TRT-LLM 的关系有严格校验。
- 非 `trtllm` 时 pipeline parallel > 1 会报未实现。
- 提供 multi-turn、agent loop、checkpoint engine、prometheus、skip 等扩展配置。

#### actor / critic config

- 对 mini-batch / micro-batch / per_gpu 配置互斥做了严格检查。
- FSDP/FSDP2 + sequence parallel 时要求 `use_remove_padding=True`。
- actor 的 `router_replay` 支持 `disabled`、`R2`、`R3`。

#### distillation config

- teacher inference 的 `max_model_len` 必须容纳 student prompt + student response + 1。
- 启用 top-k distillation 时，会自动检查 teacher rollout backend 是否支持足够 `max_logprobs`。

---

## 6. 训练入口：从 `main_ppo.py` 开始

文件：`verl/trainer/main_ppo.py`

这是 RL 训练的核心入口。

### 6.1 启动流程

`main(config)` 主要做三件事：

1. `auto_set_device(config)`
   - 自动判断 CUDA / NPU。
2. `migrate_legacy_reward_impl(config)`
   - 把旧 reward 配置迁移到新结构。
3. `run_ppo(config)`

### 6.2 `run_ppo(config)` 做什么

- 如果 Ray 没初始化，就先初始化 Ray。
- 合并默认 runtime env 和用户配置。
- 如果启用 `transfer_queue`，给 runtime env 注入 `TRANSFER_QUEUE_ENABLE=1`。
- 支持 controller 侧 nsys profiling。
- 默认把 `TaskRunner` 包成一个远程 actor，避免 main task 落在 head node 上。

### 6.3 `TaskRunner` 的职责

`TaskRunner` 不是训练循环本身，而是“训练系统装配器”。

它负责：

- 选择 worker 实现
- 规划角色到资源池映射
- 初始化 tokenizer/processor
- 创建 dataset / sampler
- 实例化 `RayPPOTrainer`

这一步是“从配置到可运行训练系统”的装配层。

---

## 7. `TaskRunner`：系统装配逻辑

### 7.1 worker 实现选择：新旧两套并存

当前最重要的分支是：

- `config.trainer.use_legacy_worker_impl == "disable"`
  - 使用新实现 `verl/workers/engine_workers.py`
- `auto/enable`
  - 使用旧实现：
    - `verl/workers/fsdp_workers.py`
    - `verl/workers/megatron_workers.py`

默认配置里是：

```yaml
trainer.use_legacy_worker_impl: disable
```

说明主干已明显转向新 engine worker 体系。

### 7.2 actor / rollout / ref 的角色融合

在新实现里：

- `ActorRolloutRefWorker` 同时容纳 actor、rollout、ref 逻辑。
- 如果是 LoRA 或配置了 `lora_adapter_path`，ref 可以直接融合在 actor 里，不需要单独 ref worker。
- 因此角色可能是：
  - `ActorRollout`
  - `ActorRolloutRef`

### 7.3 critic worker 选择

- FSDP/FSDP2：
  - 旧实现时用 `fsdp_workers.CriticWorker`
  - 新实现时直接复用通用 `TrainingWorker`
- Megatron：
  - 同理，旧实现用 `megatron_workers.CriticWorker`
  - 新实现可转向 `TrainingWorker`

### 7.4 resource pool 规划

`init_resource_pool_mgr()` 默认构建：

- `global_pool`

如果需要，还会追加：

- `reward_pool`
- `teacher_pool`

这意味着 reward model 和 teacher 可以：

- 跟 trainer/rollout 共池 colocate
- 也可以走独立 GPU 资源池

### 7.5 tokenizer / processor 初始化

`TaskRunner.run()` 会：

- 先把模型 checkpoint 从远程/HDFS 风格路径拷到本地缓存：`copy_to_local`
- 用 `hf_tokenizer(local_path)`
- 用 `hf_processor(local_path, use_fast=True)`

这里的 processor 对 VLM / multimodal 至关重要。

### 7.6 dataset / sampler 初始化

- dataset 通过 `create_rl_dataset()` 调 `get_dataset_class(data_config)` 动态选择。
- 默认类是 `RLHFDataset`。
- sampler：
  - 若配置 curriculum sampler，则动态加载自定义 sampler 类。
  - 否则：
    - `shuffle=True` 用 `torchdata.stateful_dataloader.sampler.RandomSampler`
    - `shuffle=False` 用 `SequentialSampler`

这里特意没有使用普通 `torch.utils.data.RandomSampler`，原因是 stateful 恢复更稳。

---

## 8. 数据层：`RLHFDataset`

文件：`verl/utils/dataset/rl_dataset.py`

### 8.1 默认输入格式

默认从 `.parquet` / `.json` / `.jsonl` 读取 HF dataset。

关键字段通常包括：

- `prompt`
- `data_source`
- `extra_info`
- 可选 `images`
- 可选 `videos`

### 8.2 关键职责

#### 1. 本地缓存

数据文件会先通过 `copy_to_local()` 下到本地 cache dir。

#### 2. prompt 长度过滤

`maybe_filter_out_long_prompts()` 会用 tokenizer 或 processor 实际算 prompt token 长度，过滤超过 `max_prompt_length` 的样本。

这不是简单看字符串长度，而是真实 tokenized 长度。

#### 3. multi-modal prompt 构建

`_build_messages()` 会把 `<image>` / `<video>` 占位符替换成 processor 需要的结构。

#### 4. tool schema 注入

如果提供 `tool_config_path`，dataset 会初始化工具 schema，并在 apply_chat_template 时作为 `tools` 传入。

#### 5. 返回“原始 prompt 结构”，而不是提前 tokenized rollout prompt

`__getitem__()` 返回的是：

- `raw_prompt`
- `dummy_tensor`
- `index`
- `tools_kwargs`
- `interaction_kwargs`

注释明确写着：rollout 的 apply_chat_template 已移动到 agent loop，这样支持 multi-turn / tools / multimodal 的动态构建。

### 8.3 一个很关键的设计点

dataset 不再强行把 rollout 输入预先固定成静态 `input_ids`。这意味着：

- 单轮对话可以直接走
- 多轮工具调用可以动态扩展上下文
- multimodal processor 可以在 rollout 时组合真实视觉输入

这是整个新 agent loop 体系的基础。

---

## 9. `RayPPOTrainer`：真正的训练控制器

文件：`verl/trainer/ppo/ray_trainer.py`

### 9.1 初始化时做了什么

构造函数主要完成：

- 记录 tokenizer / processor / config
- 判断是否是 hybrid engine
- 判断是否需要：
  - ref
  - reward model
  - teacher
  - critic
- 判断 LoRA 场景下 ref 是否在 actor 内部
- 初始化 dataloader
- 准备 checkpoint manager / validation logger 等对象

### 9.2 dataloader

使用 `StatefulDataLoader`，这非常重要，因为：

- checkpoint resume 时可以恢复 dataloader 状态
- 比普通 dataloader 更适合长训练任务

此外 trainer 会把 `total_training_steps` 反写进 actor / critic 的 optimizer config。

---

## 10. `init_workers()`：把整个系统真正拉起来

这是训练前最重要的系统构建阶段。

### 10.1 资源池创建

先通过 `resource_pool_manager.create_resource_pool()` 创建 placement groups。

### 10.2 创建各角色 worker class

按资源池把角色映射到 `RayClassWithInitArgs`，再用 `create_colocated_worker_cls()` 把同池角色融合进一个 Ray actor class。

### 10.3 spawn 后得到的关键 worker group

- `self.actor_rollout_wg`
- `self.critic_wg`
- `self.ref_policy_wg`

如果新实现：

- critic 还会 `reset()` 并通过 `set_loss_fn()` 注入通用 value loss。

### 10.4 reward loop manager

`RewardLoopManager` 是 reward 侧控制器：

- 若启用 reward model，会再起 reward model manager / router
- 始终起若干 reward loop worker
- 可支持：
  - 规则奖励
  - 模型奖励（discriminative RM）
  - 自定义奖励函数
  - sandbox fusion

### 10.5 teacher model manager

如果 distillation 启用：

- teacher 可以单独资源池部署
- 也可以与 rollout 流式协同

### 10.6 `AgentLoopManager`

这是 rollout 系统的核心控制器：

- 管 rollout replicas
- 管 OpenAI-compatible server handles
- 管全局负载均衡
- 管多 worker agent loop
- 可与 reward loop / teacher loop 联动

### 10.7 `CheckpointEngineManager`

负责 trainer 权重同步到 rollout 副本。

初始化后立刻：

- `sleep_replicas()`

也就是先让 rollout 释放权重或 KV cache，为后续加载 checkpoint / 更新权重腾显存。

这个动作非常关键，不然 colocated 或 partial rollout 场景容易显存打满。

```mermaid
flowchart LR
    D["RayPPOTrainer.init_workers()"] --> RP["create_resource_pool()"]
    D --> CW["创建 colocated worker classes"]
    CW --> AR["actor_rollout_wg"]
    CW --> CR["critic_wg"]
    CW --> RF["ref_policy_wg"]

    D --> RLM["RewardLoopManager"]
    D --> TLM["TeacherModelManager"]
    D --> ALM["AgentLoopManager"]
    D --> CEM["CheckpointEngineManager"]

    ALM --> REP["Rollout Replicas / Server Handles"]
    RLM --> RWORK["Reward Loop Workers"]
    TLM --> TWORK["Teacher Servers / Workers"]
    CEM --> SYNC["sleep / wake / update_weights"]

    AR --> ALM
    AR --> CEM
    RLM --> ALM
    TLM --> ALM
```

---

## 11. rollout 子系统：`AgentLoopManager`

文件：`verl/experimental/agent_loop/agent_loop.py`

### 11.1 为什么 rollout 不再只是“generate()”

在 verl 里，rollout 已经不只是：

- 输入 prompt ids
- 输出 response ids

它还要支持：

- multi-turn
- tool calling
- multimodal
- streaming reward
- teacher logprob
- prefix caching / sticky session

所以引入了 agent loop 层。

### 11.2 `AgentLoopManager` 的主要职责

#### 1. 初始化 rollout replicas

根据配置计算：

- rollout world size = TP * DP * PP
- 总资源 world size
- num_replicas = 总资源 / rollout world size

每个 replica 是一个 rollout server 集合。

#### 2. hybrid / standalone 两种初始化

- 如果传入 `worker_group`，说明 rollout 跟 trainer colocate。
- 否则 standalone。

#### 3. 全局负载均衡

`GlobalRequestLoadBalancer` 提供：

- least in-flight 负载均衡
- request 级 sticky session

sticky session 的意义：

- 多轮对话尽量打到同一个 server
- 让 prefix cache 更有效

#### 4. agent loop workers

多个 `AgentLoopWorker` 在 CPU 节点 round-robin 调度，负责：

- 读取 dataset 样本的 raw prompt
- apply chat template
- 调 LLM server
- 处理工具交互
- 拼装 DataProto 输出

### 11.3 输出里包含什么

`AgentLoopOutput` / `_InternalAgentLoopOutput` 不只含 response ids，还含：

- `response_mask`
  - 区分 LLM token 和 tool response token
- `response_logprobs`
- `routed_experts`
- `multi_modal_data` / `multi_modal_inputs`
- `reward_score`
- `teacher_logprobs`
- `num_turns`
- `extra_fields`

也就是说 rollout 阶段就可能提前把奖励或 teacher 信息流式插入。

### 11.4 rollout 与 reward / teacher 的流式协同

如果满足条件：

- 无 reward model
  - 或
- reward model 在独立 resource pool

则可以把 reward loop workers 直接传给 agent loop，边 rollout 边算 reward。

teacher 也可以做类似流式处理。

这比“先全部 rollout 再统一奖励”更贴近异步或长链交互场景。

---

## 12. reward 子系统：`RewardLoopManager`

文件：`verl/experimental/reward_loop/reward_loop.py`

### 12.1 reward 的三种来源

这个仓库的 reward 设计比普通 PPO 框架明显更复杂。它可以来自：

1. 规则奖励
2. reward model
3. 用户自定义 reward function

而且允许组合。

### 12.2 旧配置迁移

`migrate_legacy_reward_impl()` 会把旧字段：

- `reward_model.*`
- `custom_reward_function.*`
- `sandbox_fusion.*`

迁移到新 `config.reward.*` 结构。

这说明 reward 子系统经历过较大重构，主线代码里还保留了兼容层。

### 12.3 `RewardLoopWorker`

每个 worker 只处理单样本 reward 计算，再由 manager 做 batch 并行。

支持逻辑：

- 如果有 `custom_reward_function.path`，直接调用用户函数。
- 否则：
  - 如果启用 reward model：
    - 默认按 discriminative RM 处理
  - 如果没启用 reward model：
    - 用 reward manager 的规则奖励。

### 12.4 RM 请求协议

当前 reward model 推理支持不同 rollout backend 风格：

- vLLM：
  - 走 `/classify`
- SGLang：
  - 走 `/v1/embeddings`
- TRT-LLM：
  - 代码里明确写了暂不支持当前 reward model 路径

### 12.5 reward 输出如何写回训练流

`compute_rm_score()` 返回 `DataProto`，里面关键字段是：

- `batch["rm_scores"]`
- `non_tensor_batch[...]` 里的 `reward_extra_info`
- `meta_info["reward_extra_keys"]`

后续 `extract_reward(batch)` 再从这些字段抽出 reward tensor 与额外信息。

这说明：

- reward model 打分只是“原始 reward 分量”
- 最终训练时如何融合，仍由 reward manager / driver 决定

---

## 13. teacher / distillation 子系统

### 13.1 触发条件

只要 `distillation.enabled=True`，trainer 就会把 teacher 侧一起拉起来。

### 13.2 两种 teacher 运行方式

- colocated / shared resource
- 独立 teacher pool 流式服务

### 13.3 训练里 teacher 参与的方式

可能发生在两个阶段：

1. rollout 后立即计算 teacher logprobs
2. agent loop 流式返回 teacher logprobs

distillation loss 最终会进入 actor 的 loss 计算，且支持：

- 作为 policy gradient reward 风格使用
- 作为 supervised distillation 风格直接回传

### 13.4 特殊校验

teacher inference 实际只生成 1 token，但其 prompt 被改写为：

- `student_prompt + student_response`

因此 config 会在 `DistillationConfig.__post_init__` 里重写：

- `teacher_model.inference.prompt_length += response_length`
- `teacher_model.inference.response_length = 1`

这是一个非常容易忽略的特殊处理。

---

## 14. checkpoint engine：trainer 权重同步到 rollout

目录：`verl/checkpoint_engine/`

这是 verl 区别于普通 RLHF 框架的另一大基础设施。

### 14.1 它解决的问题

训练侧 actor 更新后，rollout 侧需要拿到新权重。

如果 rollout 跟 trainer 完全 colocate，这件事相对简单。
但如果 rollout 独立部署、异步部署、甚至支持 partial rollout / elastic replica，就需要一个通用的权重同步层。

### 14.2 支持的 backend

从 README 和注册代码看，支持：

- `naive`
- `nccl`
- `hccl`
- `nixl`
- `kimi_checkpoint_engine`
- `mooncake`

### 14.3 `CheckpointEngineManager.update_weights()` 流程

如果 backend 是 `naive`：

- 直接让 trainer worker group 调 `update_weights()`

否则：

1. abort rollout 未完成请求
2. 把所有 rollout replica worker 拼成一个临时 WorkerGroup
3. sleep replicas，释放显存 / cache
4. 构建 trainer-rollout 通信组
5. trainer 与 rollout 侧同时执行 checkpoint engine 收发
6. finalize 通信资源
7. wake up replicas
8. resume 未完成请求

这是一条非常“系统工程化”的链路，不只是简单的 `load_state_dict`。

### 14.4 与训练循环的配合

`RayPPOTrainer.fit()` 里：

- 一开始 `_load_checkpoint()` 后就 `checkpoint_manager.update_weights(global_steps)`，确保 rollout 用当前步权重。
- 每次 actor 更新后再次 `update_weights()`。
- validation 或 colocated reward 前还会 `sleep_replicas()` 暂时让出显存。

这解释了训练与推理侧如何在同一套资源上切换。

```mermaid
flowchart LR
    TR["Trainer WorkerGroup"] --> PREP["CheckpointEngine.prepare()"]
    RO["Rollout Replicas"] --> PREP2["CheckpointEngine.prepare()"]
    PREP --> TOPO["build_topology()"]
    PREP2 --> TOPO
    TOPO --> PG["init_process_group()"]
    PG --> SEND["trainer.send_weights()"]
    SEND --> RECV["rollout.receive_weights()"]
    RECV --> UPD["server_adapter.update_weights()"]
    UPD --> FIN["finalize()"]
    FIN --> WAKE["wake_up_replicas() / resume_generation()"]
```

---

## 15. 新 worker 实现：`engine_workers.py`

这是当前主线默认实现。

### 15.1 `TrainingWorker`

定位：统一的训练/推理 worker 抽象，底层 engine 可插拔。

主要流程：

- 初始化 global process group
- 建立 NUMA 绑定
- 根据 `model_type + backend` 从 `EngineRegistry` 创建 engine
- 通过 dispatch 注册成可被 WorkerGroup 调用的远程 API

核心 API：

- `reset()`
- `set_loss_fn()`
- `train_mini_batch()`
- `train_batch()`
- `infer_batch()`
- `save_checkpoint()`
- `load_checkpoint()`

#### 它的特点

- 不直接写死 FSDP/Megatron 细节
- 把训练/推理交给 `BaseEngine` 子类
- driver 侧只看到统一接口

### 15.2 `ActorRolloutRefWorker`

这是 hybrid worker。

它内部可能持有：

- `self.actor: TrainingWorker`
- `self.ref: TrainingWorker`
- `self.rollout: BaseRollout`

根据 role 不同，决定启哪些部件。

#### 初始化逻辑

- actor:
  - 创建 `TrainingWorkerConfig`
  - 设置 engine 的 train / infer batch 限制
  - 注入 PPO loss 或 distillation PPO loss
- ref:
  - 复制 actor 相关配置，但禁用 MTP
  - 把 ref 的 log_prob batch size 映射到 infer 配置
- rollout:
  - 通过 `get_rollout_class()` 创建具体 rollout adapter

#### 一个关键设计点

新实现里 actor/ref/critic 的训练和推理统一落在 engine 抽象上，而 rollout 独立保留为 server/adapter 体系。也就是说新架构是在把“训练类 worker”做统一，而不是把 rollout 也硬并进来。

---

## 16. 旧 worker 实现：`fsdp_workers.py` 与 `megatron_workers.py`

虽然默认已切到新实现，但旧实现仍非常重要，因为：

- 代码量大
- 许多特殊逻辑还在旧实现里更直观
- 向后兼容还依赖它们

### 16.1 `fsdp_workers.py`

#### 主要职责

- 用 PyTorch FSDP/FSDP2 实现 actor/ref/critic 训练
- 管 Ulysses sequence parallel
- 管 activation offload / optimizer offload
- 管 LoRA / gradient checkpointing / remove padding
- 管 rollout 集成

#### 关键特殊逻辑

- `create_device_mesh()` / `get_sharding_strategy()`
  - 自动决定 FSDP mesh 形状。
- `ulysses_sequence_parallel_size`
  - 支持长序列 sequence parallel，但要求 remove padding。
- LoRA / merged LoRA / layered_summon
  - 为高效训练和同步提供多种路径。
- `ActorRolloutRefWorker` 同时处理 actor、rollout、ref 的初始化、offload、权重装载、rollout 权重更新。

### 16.2 `megatron_workers.py`

#### 主要职责

- 基于 Megatron-LM / Megatron-Bridge 训练 actor / critic / ref
- 管 tensor/pipeline/expert/context parallel
- 管 router replay
- 管 LoRA PEFT for Megatron

#### 关键特殊逻辑

- `set_random_seed(seed, only_rollout=False)`
  - 同时处理 Python / NumPy / torch / tensor parallel seed。
- 兼容两种 bridge 路径：
  - vanilla mbridge
  - 新 bridge provider
- 支持 QAT 但要求特定 bridge 配置。
- `RouterReplay`
  - 用于 MoE 路由重放 / 路由稳定训练。

### 16.3 为什么旧实现还值得关注

因为很多训练后端特有的边界行为最早是在旧实现中长出来的。新 `engine_workers` 更像“统一抽象层”，但 repo 的一些底层技巧和兼容性处理依然能在旧 worker 中看到最全。

---

## 17. engine 抽象层

目录：`verl/workers/engine/`

### 17.1 `BaseEngine`

这是训练引擎统一接口，要求实现：

- `initialize`
- `train_mode` / `eval_mode`
- `optimizer_zero_grad`
- `optimizer_step`
- `lr_scheduler_step`
- `forward_backward_batch`
- `save_checkpoint`
- `load_checkpoint`
- `get_per_tensor_param`
- `to`

### 17.2 为什么 engine 抽象很关键

这样 `TrainingWorker` 可以不关心：

- 是 FSDP 还是 Megatron
- 是 language model 还是 value model
- 是否启用 offload

只要 engine 实现接口，driver / trainer / worker group 的上层逻辑都不用改。

### 17.3 registry 机制

`EngineRegistry.register(model_type, backend, device)` 支持按：

- model type
- backend
- device

三维查找具体 engine class。

这为后续扩展：

- `automodel`
- `fsdp`
- `megatron`
- `mindspeed`
- `torchtitan`
- `veomni`

提供了统一入口。

---

## 18. rollout backend 体系

目录：`verl/workers/rollout/`

### 18.1 统一抽象

`BaseRollout` 统一定义：

- `resume(tags)`
- `update_weights(weights)`
- `release()`
- `generate_sequences()`

### 18.2 注册的 rollout backend

当前 registry 里主要有 async server 模式：

- `vllm`
- `vllm_omni`
- `sglang`
- `trtllm`

还有目录中可见：

- `hf_rollout`
- `naive_rollout`

### 18.3 rollout 配置的关注点

- `gpu_memory_utilization`
- `tensor_model_parallel_size`
- `data_parallel_size`
- `pipeline_model_parallel_size`
- `max_num_batched_tokens`
- `enable_prefix_caching`
- `enable_chunked_prefill`
- `free_cache_engine`
- `enable_sleep_mode`
- `enable_rollout_routing_replay`

这说明 rollout 部分不仅是“能生成”，而是高度面向吞吐、显存和大规模服务调优。

---

## 19. PPO 主训练循环：`fit()`

文件：`verl/trainer/ppo/ray_trainer.py`

这部分是整个 repo 最核心的“从入口到训练”链路。

```mermaid
sequenceDiagram
    participant DL as StatefulDataLoader
    participant DR as RayPPOTrainer Driver
    participant RO as AgentLoopManager / Rollout
    participant RW as RewardLoopManager
    participant TE as Teacher
    participant RF as Ref Policy
    participant CR as Critic
    participant AC as Actor
    participant CE as CheckpointEngine

    DL->>DR: 取一个 prompt batch
    DR->>RO: generate_sequences()
    RO-->>DR: responses / rollout_log_probs / response_mask
    DR->>CE: sleep_replicas()
    opt teacher 启用
        DR->>TE: compute teacher logprobs
        TE-->>DR: teacher 信息
    end
    opt reward model 或 reward loop
        DR->>RW: compute_rm_score()
        RW-->>DR: rm_scores / reward_extra_info
    end
    DR->>DR: extract_reward + KL + rollout correction + advantages
    opt reference policy 启用
        DR->>RF: compute_ref_log_prob()
        RF-->>DR: ref_log_prob
    end
    opt critic 启用
        DR->>CR: compute values
        CR-->>DR: values
        DR->>CR: update critic
        CR-->>DR: critic metrics
    end
    DR->>AC: update actor
    AC-->>DR: actor metrics
    DR->>CE: update_weights()
    CE-->>RO: trainer 权重同步到 rollout
    DR->>DR: logging / validation / checkpoint
```

### 19.1 前置阶段

1. 初始化 `Tracking`
2. `self.global_steps = 0`
3. `_load_checkpoint()`
4. `checkpoint_manager.update_weights(self.global_steps)`
5. 若配置 `val_before_train=True`，先做一次 `_validate()`

注意：即便刚恢复 checkpoint，也会先把 trainer 权重同步给 rollout。

### 19.2 每个训练 step 的完整链路

#### Step A. 从 dataloader 取 batch

```python
batch = DataProto.from_single_dict(batch_dict)
batch.non_tensor_batch["uid"] = uuid...
```

每个样本都会分配 `uid`，后续：

- GRPO 分组
- prefix grouper
- validation 汇总

都要用到。

#### Step B. 构建生成输入

`_get_gen_batch(batch)` 会剥离只跟 reward 相关的字段，得到 rollout 用 batch。

然后：

- `global_steps` 写入 meta info
- 按 `rollout.n` 重复生成输入

#### Step C. rollout 生成

```python
gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch_output)
```

生成结束后立刻：

- `checkpoint_manager.sleep_replicas()`

这让 rollout 把缓存/权重让出来，给后续 colocated reward 或训练留显存。

#### Step D. REMAX 特殊分支

如果 `adv_estimator == REMAX`：

- 再跑一次 `do_sample=False` 的 baseline generation
- 计算 baseline reward
- 写入 `reward_baselines`

这不是所有 PPO 框架都有的逻辑。

#### Step E. teacher 流程

如果 teacher colocated 且当前 batch 需要：

- `_compute_teacher_colocate(batch)`

#### Step F. response mask

若 rollout 没直接给，就用 `attention_mask` 截尾部构造 `response_mask`。

#### Step G. batch balancing

如果 `trainer.balance_batch=True`：

- 用序列长度做 DP rank 间负载均衡
- 如果启用 PrefixGrouper，则按 uid 分组级别平衡，保证同组样本落同 rank

这是吞吐优化中的关键一步。

#### Step H. reward

1. 如需 reward model 且 batch 里没 `rm_scores`，先算 RM
2. `extract_reward(batch)` 拿出 reward tensor 和额外信息

#### Step I. old log prob / bypass mode

这一步是 repo 里非常有特色的地方。

如果 rollout correction 配了 `bypass_mode=True`：

- 直接把 `rollout_log_probs` 当作 `old_log_probs`
- 只保留 2-policy 视角：`pi_rollout` 与 `pi_current`

否则：

- 重新计算 `old_log_probs`
- 形成 3-policy 视角：`pi_rollout`、`pi_old`、`pi_current`

这里还有一个很重要的防冲突检查：

- 若 batch 本身已有 `routed_experts`，而 old log prob 又返回 `routed_experts`，则报错
- 原因是 `router_replay.mode='R2'` 与 `enable_rollout_routing_replay=True` 不能同时开

#### Step J. ref log prob

若启用 reference policy，则算 `ref_log_prob`。

#### Step K. values

若启用 critic，则算 `values`。

#### Step L. token rewards、KL、rollout correction、advantage

这里在 driver 上完成：

1. `token_level_scores = reward_tensor`
2. 若 `use_kl_in_reward=True`
   - `apply_kl_penalty()`
   - 得到 `token_level_rewards`
3. 否则 `token_level_rewards = token_level_scores`
4. 如果存在 rollout correction 且是 decoupled mode：
   - 计算 IS 权重
   - rejection sampling
   - off-policy metrics
5. `compute_advantage(...)`

#### Step M. critic update

如果用 critic，先更新 critic。

#### Step N. critic warmup

如果还在 `critic_warmup` 步数内：

- 不更新 actor
- 只同步权重，唤醒 rollout

#### Step O. actor update

critic warmup 结束后：

- 更新 actor
- 根据 save_freq / 最后一步 / ESI 到期预估决定是否保存 checkpoint
- 然后同步 trainer 权重到 rollout

#### Step P. rollout data dump / validation / metrics / logger

支持：

- dump rollout 样本
- 周期性 validation
- throughput / timing / variance proxy / GDPO reward 维度统计
- curriculum sampler update

最后 `global_steps += 1`。

### 19.3 这条链路的本质

这不是单纯的 PPO 实现，而是一条“可插拔 rollout + reward + teacher + correction + checkpoint sync”的通用 on-policy RL orchestration pipeline。

---

## 20. advantage 与算法变体

### 20.1 `compute_advantage()`

支持：

- `GAE`
- `GRPO`
- 其他通过 `core_algos.get_adv_estimator_fn()` 分派的估计器
- `GDPO`
- `OPTIMAL_TOKEN_BASELINE`
- `TIR_OPTIMAL_TOKEN_BASELINE`

### 20.2 不同算法如何被统一到一条主循环中

核心思路是：

- rollout / reward / logprob / value 主干不变
- 差异主要通过：
  - `adv_estimator`
  - actor loss config
  - reward manager
  - rollout correction
  - distillation
  - reward extra fields

来表达

这也是为什么同一个 trainer 目录里能支持 PPO、GRPO、REMAX、RLOO、GDPO、PF-PPO 等。

---

## 21. rollout correction：训练-推理偏差校正

文件：`verl/trainer/config/algorithm.py` 与 `verl/trainer/ppo/rollout_corr_helper.py`

这是这个仓库最“研究型”的一块之一。

### 21.1 它要解决什么

rollout 数据可能跟当前训练策略不一致，来源包括：

- rollout engine 与 training engine 的数值/实现差异
- rollout 用的是旧权重
- 分布漂移

### 21.2 两种模式

#### bypass mode

- 不重算 old log prob
- `old_log_probs = rollout_log_probs`
- 2-policy

优点：

- 少一次 logprob 重算

#### decoupled mode

- 额外重算 `old_log_probs`
- 3-policy

优点：

- 更标准地处理 off-policy 偏差

### 21.3 支持的校正手段

- token / sequence importance sampling
- TIS / IcePop 风格阈值
- rejection sampling
- geometric ratio
- K3 等 divergence estimator

这块明显已经超出普通工程实现，带有很强的论文和实验系统色彩。

---

## 22. validation 链路

### 22.1 核心特点

- validation 也走 rollout
- 通常会把每个验证样本按 `val_kwargs.n` 重复采样
- 最终仍通过 reward function / reward manager 做评估

### 22.2 特殊处理

- validation batch 会 pad 到能整除 rollout worker 数量
- 如果 reward model colocated，会在验证时先 sleep rollout，再算 RM，再 wake/update rollout
- 会收集：
  - input / output / gt / score
  - `__num_turns__`
  - 各种 reward extra info

### 22.3 指标聚合

`process_validation_metrics()` 会按：

- `data_source`
- 变量名（reward / acc 等）
- 不同 n 的统计方式

输出结构化指标。

多轮任务还会额外记录：

- turn 数的 min/max/mean

---

## 23. checkpoint / resume 逻辑

### 23.1 保存

`_save_checkpoint()` 会保存：

- actor checkpoint
- critic checkpoint（若存在）
- dataloader state 到 `data.pt`
- `latest_checkpointed_iteration.txt`

### 23.2 恢复

`_load_checkpoint()` 支持：

- `resume_mode=disable`
- `resume_mode=auto`
- `resume_mode=resume_path`

### 23.3 一个容易漏掉的细节

如果恢复点正好在 epoch 边界：

- dataloader state 会被跳过恢复

原因是 stateful dataloader 的保存状态此时可能标记为 exhausted，直接恢复会影响下一 epoch 正常从头迭代。

这是一个非常细致的恢复逻辑保护。

---

## 24. 性能与可扩展性设计

### 24.1 显存管理

常见手段包括：

- rollout `sleep` / `wake_up`
- free cache engine
- param / optimizer offload
- activation checkpointing
- remove padding
- chunked prefill
- prefix caching

### 24.2 负载均衡

- 训练阶段序列长度平衡
- PrefixGrouper 组级平衡
- rollout 侧 least in-flight 负载均衡
- sticky session 提升 cache 命中

### 24.3 profiling

配置中可选：

- `nsys`
- `npu`
- `torch`
- `torch_memory`
- `precision_debugger`

并且支持：

- controller 侧 profile
- worker 侧 profile
- continuous / discrete steps

### 24.4 ESI/training plan 到期保护

`should_save_ckpt_esi()` 用历史最大 step 时长和 checkpoint 时长来预测实例快到期时是否应提前保存 checkpoint。

这很明显是为云上受时长约束资源准备的生产级逻辑。

---

## 25. 关键特殊处理与边界逻辑汇总

下面这些都是仓库里“很容易被浅读时漏掉”的点。

### 25.1 新旧 worker 双栈并存

- 默认新实现 `engine_workers`
- 旧实现仍完整保留并参与部分后端逻辑

### 25.2 ref in actor

LoRA 场景下 ref 不一定单独存在，而可能通过 actor 禁用 adapter 获得。

### 25.3 validation/rollout 的 padding 与 unpadding

为满足 DP/worker 数整除要求会临时 padding，之后再 unpad。

### 25.4 PrefixGrouper 约束

如果启用 prefix grouper + batch balance：

- `num_uid_groups % dp_size == 0`

否则直接报错。

### 25.5 router replay 冲突保护

- `router_replay.mode='R2'`
- `enable_rollout_routing_replay=True`

不能同时开。

### 25.6 reward model 不总是单独 worker

当前主路径中 reward model 更多通过 reward loop + server/router 方式使用，而不是传统“RewardModelWorkerGroup”形态。

### 25.7 tool / multimodal prompt 不是 dataset 预 tokenization

rollout 前才做最终 chat template 和视觉处理，这保证了动态多轮交互能力。

### 25.8 distillation teacher 会改写自身 rollout config

teacher 的 prompt/response length 在 `__post_init__` 中会被重新解释。

### 25.9 dataloader 恢复是 stateful 的

但 epoch 边界会故意跳过 state 恢复。

### 25.10 rollout 复制数来自总资源与 TP/DP/PP 的比值

不是简单按 `num_workers` 决定。

---

## 26. 整体架构总结

如果从“系统分层”角度总结整个仓库，可以分成 7 层：

### 26.1 配置与入口层

- Hydra configs
- `main_ppo.py`
- `TaskRunner`

负责把静态配置转成一个可运行训练实例。

### 26.2 控制器层

- `RayPPOTrainer`

负责：

- dataloader
- 主训练循环
- validation
- checkpoint 调度
- logging

### 26.3 分布式代理层

- `Worker`
- `WorkerGroup`
- `Dispatch`
- `RayResourcePool`

负责让 driver 像调用本地函数一样调用分布式角色。

### 26.4 训练/推理角色层

- actor
- critic
- ref
- rollout
- reward
- teacher

由 worker + worker group 承载。

### 26.5 训练引擎层

- FSDP/FSDP2
- Megatron
- TorchTitan
- VeOmni
- MindSpeed

通过 `BaseEngine` / `EngineRegistry` 抽象统一。

### 26.6 rollout 服务层

- vLLM
- SGLang
- TRT-LLM

通过 `BaseRollout` 与 agent loop 体系接入。

### 26.7 系统增强层

- reward loop
- teacher loop
- checkpoint engine
- profiling
- seqlen balance
- router replay
- curriculum sampler

负责把这个框架从“能跑”推到“能研究、能扩展、能大规模生产运行”。

---

## 27. 我对这个仓库的最终判断

### 27.1 它不是一个“只实现 PPO 的项目”

它更准确地说是：

- 面向 LLM/VLM 后训练的单控制器分布式 RL runtime

PPO/GRPO 只是最显眼的上层算法外壳。

### 27.2 它的核心竞争力不在某个 loss，而在系统结构

核心价值在于：

- 控制流与计算流解耦
- 后端可插拔
- placement 可变
- rollout / reward / teacher 可分离或流式协同
- 具备强工程化显存与权重同步设计

### 27.3 代码库演进方向也很明显

从代码状态看，主线正在从：

- 旧的 backend-specific worker

向：

- `TrainingWorker + BaseEngine`
- `AgentLoopManager`
- `RewardLoopManager`
- 更统一的 engine/rollout/checkpoint 体系

迁移。

也就是说，这个 repo 仍在“统一抽象、减少历史分叉”的演进过程中，而不是一个已经完全冻结的稳定内核。

---

## 28. 训练链路一图流文字版

最后给出一版压缩后的“从入口到训练”的全链路：

1. 用户执行 examples/recipe 脚本，最终进入 `verl/trainer/main_ppo.py`。
2. Hydra 组装 `ppo_trainer.yaml` 及其子配置。
3. `main()` 自动选择设备，迁移旧 reward 配置。
4. `run_ppo()` 初始化 Ray，远程启动 `TaskRunner`。
5. `TaskRunner`：
   - 选择 worker 实现
   - 规划 resource pool
   - 下载模型到本地缓存
   - 初始化 tokenizer / processor
   - 创建 dataset / sampler
   - 构造 `RayPPOTrainer`
6. `RayPPOTrainer.init_workers()`：
   - 创建 actor/critic/ref worker groups
   - 初始化 reward loop / teacher loop
   - 初始化 rollout replicas 与 agent loop workers
   - 初始化 checkpoint engine manager
7. `RayPPOTrainer.fit()`：
   - 恢复 checkpoint
   - 同步 trainer 权重给 rollout
   - 可选先 validation
   - 进入 step loop
8. 每个 step：
   - dataloader 取 prompt batch
   - rollout 生成 response
   - 可选 teacher / reward model
   - 计算 old/ref/value
   - driver 上算 token reward、KL、rollout correction、advantage
   - 更新 critic
   - 更新 actor
   - 保存 checkpoint
   - 再次同步 trainer 权重给 rollout
   - 记录 metrics / validation / dump 数据
9. 达到最后一步后：
   - 等待异步 finalize
   - 输出最终 validation metrics

这就是 verl-main 的核心工作原理。

```mermaid
flowchart TD
    A["用户运行训练脚本"] --> B["Hydra 组装 ppo_trainer.yaml"]
    B --> C["main_ppo.py"]
    C --> D["run_ppo()"]
    D --> E["Ray 远程启动 TaskRunner"]
    E --> F["初始化 tokenizer / processor / dataset / sampler"]
    E --> G["构造 RayPPOTrainer"]
    G --> H["init_workers()"]
    H --> I["Actor / Critic / Ref WorkerGroups"]
    H --> J["AgentLoopManager"]
    H --> K["RewardLoopManager"]
    H --> L["CheckpointEngineManager"]
    G --> M["fit() 主训练循环"]
    M --> N["rollout 生成"]
    M --> O["reward / teacher / old-ref-value 计算"]
    M --> P["driver 上算 rewards / advantages / correction"]
    M --> Q["critic update"]
    M --> R["actor update"]
    M --> S["checkpoint + rollout 权重同步"]
    M --> T["validation / logging"]
```
