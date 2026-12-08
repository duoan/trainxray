# trainxray 架构演进 RFC：懂训练语义的全天候 GPU 诊断（P0–P6）

- **状态**：Draft v2（待评审）
- **基线版本**：`trainxray 0.1.0`（commit `e8f8230`）
- **v2 变更摘要**（相对 v1）：
  - 定位从“集齐 ARGUS + LMTracer + Nsight 全部能力”收敛为 **“懂训练语义的 GPU 诊断层，其余接入现有生态”**（§2）。
  - 默认形态从“退出时导出”改为 **常驻 Processor + 窗口化流式聚合**（P0）。
  - 新增 **零代码接入 / 自动训练语义**（P1）与 **CPU→GPU 因果 Profile 层**（P2，CUPTI launch 回调进程内 Python 栈）。
  - 修正 v1 P1 的 py-spy 方案（`--native` 与 `--nonblocking` 互斥、`-f raw` 无逐样本时间戳，已实测）。
  - 删除 v1 P4（LMTracer probe kernel），替换为 **编译缓存兼容的静态 provenance**（P4）；probe 降级为研究备选。
  - 自研 eBPF unwinder 改为 **集成 OTel eBPF profiler**（P6）；补充 NCCL profiler plugin、DCGM 共存、显存剖析、开销基准 CI。
- **参考系统与论文**：
  - **ARGUS**：*Production-Scale Tracing and Performance Diagnosis for over 10,000-GPU Clusters* ([papers/2606.20374v2.pdf](../papers/2606.20374v2.pdf))
  - **LMTracer**：*Fine-Grained and Real-Time Performance Profiling for Production LLM Systems* ([papers/3830418.3843871.pdf](../papers/3830418.3843871.pdf))
  - **Plenty of Room in the Middle**：*Revealing Opportunities on a GPU Cluster via Fine-Grained Monitoring* ([papers/2610.36329v1.pdf](../papers/2610.36329v1.pdf))
  - **Zymtrace / Parca / Pyroscope**：eBPF + CUPTI 全天候持续剖析路线
  - **Meta Dynolog + Kineto + HTA**、**NVIDIA Nsight Systems / Nsight Perf SDK**

---

## 1. 背景与现状基线

### 1.1 当前架构概览

`trainxray` 当前约 **9,630 行**（26 个文件），具备单机单卡研发诊断闭环：

| 层次 | 关键模块 | 当前实现 |
| --- | --- | --- |
| 原生 GPU 采集 | [collector.cpp](../src/trainxray/cupti_native/collector.cpp) | `CUDA_INJECTION64_PATH` 注入；8×2 MiB 预分配缓冲池；后台线程解析并写明文 JSONL；`--flight` 100k 事件环形缓冲 |
| 框架语义边界 | [semantics.py](../src/trainxray/semantics.py) | `TrainingTimeline` 需用户手动调用，在 `torch.cuda.current_stream(device)` 插入 CUDA Event；`--flight` 下本地 MAD 异常步触发转储 |
| 外部 CPU 栈 | [cpu.py](../src/trainxray/cpu.py) | 线程循环 fork `py-spy dump`（默认 10 Hz） |
| 深度归因与血缘 | [operators.py](../src/trainxray/operators.py) / [compiler.py](../src/trainxray/compiler.py) / [codegen_provenance.py](../src/trainxray/codegen_provenance.py) / [host_ops.py](../src/trainxray/host_ops.py) | `--operators`（Eager `TorchDispatchMode` + autograd hooks）；`--provenance`（FX/Inductor 血缘 + CUPTI `RESOURCE_GRAPHNODE`，需禁编译缓存） |
| 统计与导出 | [distributions.py](../src/trainxray/distributions.py) / [cupti_report.py](../src/trainxray/cupti_report.py) / [perfetto_export.py](../src/trainxray/perfetto_export.py) | 进程退出后 Python 单线程解析 JSONL，单模态 `p50/p99` 与前后半程 $W_1$ |
| 离线工作台 | [timeline.py](../src/trainxray/timeline.py) / [flamegraph_ui.py](../src/trainxray/flamegraph_ui.py) | 单文件 HTML（GPU/CPU 双火焰图、Step Diff、时间线、Perfetto 跳转） |

### 1.2 RTX 5070 Ti 实测基线

`MiniGPT` 23.6M 参数，`batch=16×256`，`bfloat16` AMP，CUDA 13.0，PyTorch 2.14.1+cu130：

- **Compiled 稳态**（`reduce-overhead`，90 步，Baseline `9.364 ms/step`，RSS `1,447 MB`）：
  - 默认 CUPTI：`+0.90%`，RSS `+30 MB`，退出导出 `5.72 s`
  - `--layers --flight`：`+1.05%`，RSS `+38 MB`，导出 `4.97 s`
  - `--layers --cpu-rate 10`：`+1.19%`，导出 `11.51 s`（`trace.json` 64.57 MB → `trace.pftrace.gz` 2.28 MB）
  - `--provenance --cpu-rate 10`：`+1.51%`，RSS `+80 MB`，冷启动编译 `7.31 s`，导出 `40.09 s`
  - 对照 `torch.profiler`（shapes+mem+stack）：`+1.06%`，但峰值 RSS `+2,100 MB`
- **Eager**（20 步，Baseline `12.014 ms/step`）：`--layers` `+1.53%`；`--operators` `+474.55%`

> ⚠️ 以上仅为单模型、单卡、未报告方差的数据。规模越大、kernel 越密集，结论可能不同（LMTracer 报告 70B 训练下 CUPTI/Nsight 有显著退化）。建立可复现的开销基准是 **横切工作项 X1**（§4）。

### 1.3 核心差距

| # | 差距 | 证据 / 说明 |
| --- | --- | --- |
| G1 | **形态是一次性 capture，而非常驻 agent** | `trainxray capture -- python train.py`，退出时导出 5–40 s；无窗口化在线聚合，无法 always-on。Zymtrace/Parca/Pyroscope 与 ARGUS（§5.1 per-host Processor）均为常驻 + 持续聚合 |
| G2 | **只有事件 trace，没有聚合型 profile 数据模型** | 无法按时间/版本/rank/标签查询与对比；无法接入 Pyroscope/Parca/Grafana |
| G3 | **接入必须改用户代码** | `TrainingTimeline.begin_step/phase` 需手动插入，阻碍开源采用 |
| G4 | **CPU→GPU 因果靠时间近似或重度 Eager 模式** | py-spy 采样只能按时间对齐；`--operators` +474%；fork `py-spy dump` 采样错误率约 11–14%，只有 Python 帧 |
| G5 | **单卡视野** | 无 `torchrun` 统筹、无跨 rank 时钟对齐与慢卡定位；通信 kernel 耗时 = 等待 + 传输，无法拆分 |
| G6 | **编译态模块归因必须禁缓存** | `--provenance` 依赖 `force_disable_caches=True`，冷启动慢、导出 40 s |
| G7 | **硬件微架构黑盒** | 无 Warp Stall、SM/HBM/Tensor 利用率；集群级 DCGM 指标层缺失 |
| G8 | **显存不可见** | 无 caching allocator 时间线、碎片、OOM 现场——训练用户最高频痛点之一 |

---

## 2. 定位与竞品对标

### 2.1 竞品地图

| 系统 | 强项 | 与 trainxray 的关系 |
| --- | --- | --- |
| **Zymtrace / Parca (Polar Signals)** | 成熟 eBPF 混合栈展开（Kernel/Native/Python）、持续聚合存储、CUDA 侧正在补齐（PC sampling stall 叠到 CPU 栈） | 通用火焰图赛道它们占优；trainxray **输出 pprof/OTel Profiles 接入**，不重复造存储 |
| **Pyroscope** | 开源持续剖析存储与查询、Grafana 集成 | 作为 profile 层后端 |
| **Meta Dynolog + Kineto + HTA** | 常驻 daemon、集群按需触发 Kineto trace、多 rank trace 分析 | **最直接的竞品**，与 v1 P0–P2 高度重合；差异化必须在“自动诊断结论”与编译态归因 |
| **Nsight Systems / Nsight Perf SDK** | 官方、全面、硬件计数器 | 离线深挖工具；trainxray 可导入 `.nvtsf`，但不追求功能对等 |
| **ARGUS**（论文） | 三层解耦采集、KDE 在线压缩、L1–L5 渐进诊断 | 采集与诊断方法论的主要参考；未开源 |
| **LMTracer**（论文） | probe kernel 免 CUPTI、doorbell 双缓冲 | 其前提是“CUPTI 太重”；在 trainxray CUPTI 稳态 ~1% 的前提下边际收益有限（见 P4） |

### 2.2 定位

**trainxray = 懂训练语义的 GPU 诊断层。** 护城河：

1. **训练语义**：零代码识别 step / phase / rank / 并行角色。
2. **自动诊断结论**：ARGUS 式 L1–L4 渐进诊断，直接回答“哪个时间窗、哪个 rank、哪个 phase、哪个 kernel、哪行代码”。
3. **编译态归因**：`torch.compile` / CUDA Graph 下仍能还原到模块与代码行。

**不做**（接入生态）：通用 eBPF 栈展开（用 OTel eBPF profiler）、profile 存储查询（Pyroscope/Parca）、指标存储告警（Prometheus/Grafana）、trace 查看器（Perfetto，保留自有轻量 HTML 工作台）。

### 2.3 不变量

1. **默认零侵入 & 免特权**：普通容器、非 root、`perf_event_paranoid` 受限下开箱可用；eBPF / 硬件计数器为自动探测、显式降级的增强后端。
2. **未启用零开销**：未注入时所有 Python 钩子为 O(1) 空操作。
3. **诚实健康账本**：丢弃、采样失败、权限受限、因果不可判定一律写入健康字段，不伪造归因。

### 2.4 目标架构

```mermaid
flowchart TD
    subgraph Proc["训练进程（每 rank）"]
        INJ["sitecustomize/.pth 注入：自动 step/phase/rank 语义"]
        CUPTI["CUPTI Activity + Launch 回调（进程内 Python 栈 / Graph capture 栈）"]
        NCCLP["NCCL profiler plugin"]
        HW["可选：PC Sampling（占空比）/ PM Sampling"]
        MEM["可选：显存事件（caching allocator）"]
    end

    subgraph Host["常驻 Processor（每 host，默认）"]
        UDS["Unix Domain Socket 接收定长二进制记录"]
        WIN["窗口化聚合：log-KDE 摘要 · 栈→GPU 时间 profile · 语义指标"]
        TRIG["触发式 trace 保留（flight ring + 异常触发）"]
        PYS["常驻 Python 栈采样器（py-spy crate，流式带时间戳）"]
        EBPF["可选：OTel eBPF profiler（native/off-CPU）"]
        DCGM["可选：DCGM 100 ms 设备指标"]
    end

    subgraph Diag["诊断层"]
        ALIGN["跨 rank 时钟对齐"]
        L["L1 时间窗 · L2 慢 rank/phase · L3 kernel W1 · L4 关键路径/气泡率"]
    end

    subgraph Out["生态输出"]
        PPROF["pprof / OTel Profiles → Pyroscope / Parca"]
        PROM["Prometheus → Grafana"]
        PF["Perfetto trace（按需窗口）"]
        HTML["timeline.html 工作台"]
    end

    INJ --> UDS
    CUPTI --> UDS
    NCCLP --> UDS
    HW --> UDS
    MEM --> UDS
    PYS --> WIN
    EBPF --> WIN
    DCGM --> WIN
    UDS --> WIN
    UDS --> TRIG
    WIN --> ALIGN --> L
    WIN --> PPROF
    WIN --> PROM
    TRIG --> PF
    TRIG --> HTML
    L --> HTML
    L --> PROM
```

---

## 3. 分阶段设计

### P0：常驻 Processor + 窗口化流式聚合（解决 G1、G2）

#### 目标
从“退出时导出”改为“边跑边聚合”。退出导出耗时问题随之消失，而非单独优化。

#### 设计
1. **进程内采集只做最轻的事**（对齐 ARGUS §4.3 三路解耦）：CUPTI 缓冲回调只交接 buffer；worker 线程把 activity 解析为现有 `RingEvent` 定长结构，通过 UDS 推给 Processor。字符串（kernel 名）增量 intern，首次出现时发送 `STRING_DEF`。
2. **Processor 默认常驻**：`trainxray agent`（每 host 一个，可由 `capture` 自动拉起并在作业结束时退出；生产环境以 DaemonSet/systemd 部署）。UDS 不可用或 Processor 不在时，进程内回退为本地文件落盘并在健康账本中标注。
3. **窗口化聚合**（默认 10 s / 60 s 两级窗口）：
   - **kernel 摘要**：ARGUS §5.2 log-KDE valley clustering，键 `(rank, device, stream, kernel)`，每簇 `(count, p50, p99)`；Scott 带宽、64 点网格、两级噪声过滤（每侧 ≥ max(5, 3%n)）。参考实现先放 `distributions.py`，再下沉 C++/Rust。
   - **语义指标**：step 时长、phase GPU 时长、GPU busy/idle union、同步等待 → Prometheus。
   - **profile**：CPU 栈 → GPU kernel 时间（见 P2）→ pprof / OTel Profiles。
4. **触发式 trace 保留**：Processor 维护最近 N 秒原始事件环；L1 异常、手动信号（`trainxray trigger`）、或 `--layers` 显式全量模式时，落盘 Perfetto 窗口。Perfetto 由 Processor 直接流式写 TracePacket，不再经 `trace.json` 中转。
5. **文件格式**：线上传输使用定长记录；落盘只保留 Perfetto + 摘要 JSON + pprof，**不新增第三种自定义持久化格式**。旧版 JSONL 读取器保留用于兼容。

#### 验收
- 90 步 `--layers`：作业结束到产物可用 `< 1.5 s`；`--provenance` `< 5 s`。
- 编译态稳态 overhead `≤ 1.0%`，训练进程 RSS 增量 `≤ 40 MB`。
- 窗口 kernel 摘要相对原始事件压缩比 `≥ 1,000×`；双峰合成数据自动拆簇正确。
- 强杀 Processor 时训练不受影响，健康账本正确记录丢失窗口。

#### 进展：P0-a（2026-12-07）
- **导出性能剖析**（eager 45 步，163k 事件，导出约 11 s）：`timeline.html` 约 5.6 s（其中约 3.8 s 是 674k 次 JSON 签名编码），Perfetto 编码约 3.6 s，JSONL 解析约 1.5 s。采集本身不是瓶颈。
  - 已做：Perfetto varint 查表，编码 2.9 s → 2.2 s，输出逐字节一致。
  - 已试并回退：timeline 编码改为 tuple 签名（反而更慢，5.0 s）、复用 JSONEncoder（无收益）。纯 Python 已到底，全量 trace 导出的根治方案留给 P0-b（原生 Processor 流式写 Perfetto）。
- **窗口化 log-KDE（已实现）**：`windows.py` 为参考实现（valley 聚类、`(count, p50, p99)` 三元组、对数正态混合重建 + W1、仅标记变慢、按超额 GPU 时间排序窗口、首尾窗口排除），`collector.cpp` 在 flight 模式下在线实现同一聚类（`--window-ms`，默认 10 s），输出 `windows-PID.jsonl`。41 组随机输入下原生与 Python 结果完全一致（计数相同，分位数相对误差 ≤ 1e-12）。
- **故障注入验证**：第一次注入用 side-stream GEMM，发现它与训练 kernel 串行执行，kernel 时长几乎不变（只表现为吞吐下降，属于 L1 信号）。改为用 16 个单 block spin kernel 并发占用 SM 后，排名第一的窗口（15.9 ms 超额，5 个 kernel 组）落在真值窗口内；另有一个较弱误报（3.45 ms，1 个组）。
- **压缩**：128,739 个 kernel 事件 → 1,014 条聚类记录（206 KB，13 个 250 ms 窗口），约 130×。每个窗口的摘要大小取决于 kernel 组数而非窗口时长，因此默认 10 s 窗口下压缩比约按窗口长度线性增长；`≥ 1,000×` 的验收需在默认窗口的长跑中实测确认。
- **开销与退出等待（X1，n=5）**：flight + 在线窗口：compiled +0.81%（CUPTI +0.84%），eager +1.19%（CUPTI +1.21%），RSS +37 MB。端到端 wall（含导出）：eager **2.4 s vs 14.6 s**（baseline 2.2 s），compiled 3.9 s vs 8.7 s。**always-on 路径的退出等待已基本消除**。
- 剩余（P0-b）：UDS 常驻 Processor、多进程汇聚、触发式 Perfetto 窗口、全量模式原生导出。

#### 进展：P0-b 第一部分（2026-12-07）
- `trainxray agent`：每主机常驻，asyncio + 标准库实现，Unix socket（含 Linux 抽象命名空间）。collector worker 线程以非阻塞方式发送，outbox 上限 4 MB，满了就丢弃整条消息并计数，断线每 2 s 重连，每次连接先发 hello（pid/host/RANK/LOCAL_RANK/WORLD_SIZE）。`TrainingTimeline` 也会推送 step 记录。本地 `windows-PID.jsonl` 仍是权威数据。
- 在线检测：
  - 时间维：基线取最近窗口 typical 值的中位数。这是一次真实误报修出来的：一个变快的窗口把均值拉低，导致下一个正常窗口被误判为变慢。只报变慢，且要求 ≥5%，fence 取自本组历史 score 的 Tukey 上界。
  - 跨进程：同一 kernel ≥3 个进程时比较近期混合分布（ARGUS L3 的单机版本）。
- Prometheus `/metrics` + `/status`；`agent-anomalies.jsonl`；退出时写 `agent-summary.json`，并入 `summary.json["agent"]`。
- 实测：contention demo 中 7 条实时异常全部落在被争用的窗口，738 条消息 0 丢失；agent 无监听时 collector 正常降级（GPU 测试覆盖）。开销（n=5）：compiled +0.87% vs flight +0.85%，eager +1.22% vs +1.21%，在噪声内。
- **触发式 Perfetto 窗口（2026-12-08）**：agent 链路改为双向，collector 的 worker 非阻塞读取 agent 指令。
  - 触发方式：L1 时间维异常自动触发（每进程 30 s 冷却、最多 3 次，仍受 `TRAINXRAY_MAX_DUMPS` 约束），或手动 `trainxray trigger`（可按 pid）。
  - 实测：contention demo 中异常触发的 dump（100k 事件，2.2 s）完全覆盖两个被标记窗口，并包含全部 480 个注入的 spin kernel；手动触发 dump 17,858 条事件。
  - 调试记录：Python `json.dumps` 默认带空格，与 C++ 端的紧凑匹配不一致。现在两端都已兼容，并有端到端 GPU 测试覆盖。
- 未完成：
  - 跨进程检测缺少多 GPU 实机验证（单卡上 SM 争用会同时拖慢所有进程，无法验证）。
  - 全量模式的原生 Perfetto 导出（Processor 流式写 TracePacket）仍待做。

---

### P1：零代码接入与自动训练语义（解决 G3）

#### 目标
`trainxray capture -- torchrun ... train.py` 即可得到 step/phase/rank 语义，无需改训练代码；`TrainingTimeline` 保留为可选的精确标注 API。

#### 设计
1. **Python 侧注入**：与 `CUDA_INJECTION64_PATH` 同思路，通过 `PYTHONPATH` 注入 `sitecustomize`（或 `.pth`），在 `torch` 被导入后挂钩；未启用时不注入。
2. **自动 step 识别**：`torch.optim.Optimizer` 全局 step hook（`register_optimizer_step_pre/post_hook`）为主；回退到 `loss.backward()` 周期或 CUDA Graph replay 周期检测。
3. **自动 phase**：forward（顶层 module forward hook）、backward（autograd 首/末节点）、optimizer、data（迭代器 `__next__` 耗时）、通信（NCCL kernel / plugin 事件）。
4. **多 stream 标记**：phase marker 不只打在 `current_stream`；通信 phase 由 NCCL kernel 所在真实 stream 推导（ARGUS §4.2 问题的低成本解法）。
5. **框架适配器**：FSDP2、DeepSpeed、Megatron-LM、HF Trainer/Accelerate 的现成 hook 点，提供并行角色坐标 `{"dp","tp","pp","ep"}`；无法识别时归入默认组并在报告说明。

#### 验收
- `examples/train_transformer.py` 删除全部 `TrainingTimeline` 调用后，自动识别的 step 边界与手动标注误差 `< 1%` step 时长。
- HF Trainer 与纯 PyTorch 循环各一个示例零修改跑通。

#### 进展：P1 第一部分（2026-12-07）
- 已实现设计 1–3：`--auto-steps` 通过 `PYTHONPATH` 注入 `sitecustomize`，用 meta-path finder 等待 `import torch` 完成后再挂钩，会链式执行被遮蔽的原 sitecustomize，任何异常都不会影响训练脚本。
  - 挂钩点：optimizer 全局 pre/post hook（leader optimizer 定义 step）、`torch.autograd.backward` 包装（支持嵌套）、一次性 module forward pre-hook（触发即移除，`is_compiling()` / `no_grad` 时保持挂起）。
  - 输出直接复用 `TrainingTimeline`（`auto=True`；脚本若手动创建 timeline，则自动模式让位）。
- 验收：
  - `train_transformer.py --no-timeline`（编译态）：稳态 step 中位数自动 9.360 ms vs 手动 9.291 ms（0.74%，两次独立运行），注入的 80 ms stall 均归入 data 并触发 straggler dump，0 次 recompile。
  - 纯 PyTorch 示例 `examples/plain_train.py`（含梯度累积、no_grad eval）零修改跑通，60/60 step。
  - 开销与 flight 持平（compiled +0.81% vs +0.87%，eager +1.19% vs +1.19%）。
- 限制与未完成：
  - phase 时长是 host 侧区间，CUDA 队列满时的阻塞会落在恰好撞上的 phase。
  - 已查明：benchmark 中 compiled 模式 auto-steps 端到端 6.1 s vs flight 3.9 s，差值来自 step 语义触发的 baseline flight dump 及其导出，并非 hook 开销；单独复现时两者都是 4.1 s。
  - HF Trainer 未验证（环境未安装 transformers）。
  - 设计 4 / 5 已补齐（2026-12-07，P1 第二部分）：
    - 多 stream：GPU step 区间改为“本 step 起始 marker 到下一 step 起始 marker”，side-stream（NCCL、拷贝）超出 end marker 的工作也计入，不重复计数。
    - 并行坐标：零代码 hook `DeviceMesh.__init__`，在创建时读取坐标（mesh 常是临时对象，最初用 weakref 时取到空值，因此改为创建时读取），首个 step 写 `parallel-PID.json`，诊断里显示为 `culprit rank 2 (dp=1, tp=0)`。
    - 未覆盖：Megatron `parallel_state` / DeepSpeed，环境未安装。

---

### P2：CPU→GPU 因果 Profile 层（解决 G4）

#### 目标
不开 `--operators`、不需 root，得到“哪行 Python 代码发射了哪个 kernel、花了多少 GPU 时间”的聚合火焰图——对标 Zymtrace 的 CPU 栈 + GPU 时间合并视图。

#### 设计
1. **Launch 回调进程内取栈**：
   - 订阅 CUPTI runtime/driver launch 回调（`cudaLaunchKernel` / `cuLaunchKernel` / `cudaGraphLaunch` 等）。回调运行在发射线程上，该线程此刻停在 native 代码中，其 Python 帧链稳定。
   - 通过 `PyGILState_GetThisThreadState()`（`dlsym` 获取，无需持有 GIL）拿到当前线程 `PyThreadState`，按 CPython 版本结构偏移遍历帧（与 py-spy 同源的版本表，覆盖 3.10–3.14）。PyTorch 绑定在 dispatch 时通常已释放 GIL，因此不能依赖需要 GIL 的公开 API。
   - 栈帧序列哈希去重，仅首次出现时发送完整栈；每次 launch 只发送 `(correlation_id, stack_id)`。
   - 支持采样率（`--launch-stack-sample 1/N`）与按调用点首次缓存，以控制开销；回调本身的固定成本须在 X1 基准中单独测量。
2. **CUDA Graph 零成本路径**：在 stream capture / graph 构建期间抓栈并绑定 graph node id；replay 时通过已有 `RESOURCE_GRAPHNODE` 映射复用，稳态成本近零。compiled `reduce-overhead` 模式直接受益。
3. **Backward 映射**：autograd 引擎线程发射的 kernel 没有 Python 栈。通过 forward 期记录的 autograd 节点 sequence number 将 backward kernel 映射回 forward 调用点（标注为 `[backward of] <forward stack>`）；不可判定时显式标注 `unattributed_backward`。
4. **常驻时间线采样器（替代 fork `py-spy dump`）**：
   - 已实测 py-spy 0.4.3：`--native` 与 `--nonblocking` **互斥**（报错 `Can't get native stack traces with the --nonblocking option.`）；`-f raw` 为聚合 folded 格式、无逐样本时间戳；`record` 结束时才写文件。因此不能直接用 `py-spy record` 作为流式后端。
   - 方案：基于 py-spy Rust crate（`PythonSpy::get_stack_traces()`）构建常驻采样器 `trainxray-pysample`，nonblocking 模式、50 Hz、逐样本单调时钟时间戳、流式写入 Processor。这与 ARGUS §8.1 “streaming adaptation of py-spy” 一致。
   - native 帧与 off-CPU 由 P6 提供，不在此后端实现。
5. **输出**：Processor 将 `stack_id → Σ GPU kernel 时间 / launch 次数` 按窗口聚合为 pprof（sample type: `gpu_time_ns`, `launches`, 可选 `cpu_samples`），标签含 `rank`、`step_range`、`phase`、`device`、`stream`；同时在 HTML 工作台的 GPU 火焰图中以代码行为根。

#### 验收
- compiled 稳态下开启 launch 栈：额外 overhead `≤ 0.3%`；eager 下 `1/16` 采样额外 overhead `≤ 2%`（以 X1 实测为准再定）。
- `MiniGPT` 上 GPU 时间 `≥ 95%` 可归因到 Python 代码行（forward 直接、backward 经 sequence 映射）。
- 常驻采样器 50 Hz 下采样错误率 `< 1%`（当前 fork 方案约 14%）。
- 生成的 pprof 可直接导入 Pyroscope 并正确显示。

#### 原型状态（2026-12-07，`--launch-stacks`）
- 已实现：`cupti_native/pystack.hpp`（CPython 3.10 帧遍历，dlsym 解析符号，不持有 GIL，不创建/修改任何 Python 对象）、`collector.cpp` 统一 CUPTI subscriber（RESOURCE + RUNTIME/DRIVER launch cbid）、`launch_profile.py`（关联 → `gpu_launch.folded` / `gpu_launch.pb.gz` / `summary.json["launch_stacks"]`）、`benchmarks/overhead.py`（X1 雏形）。
- MiniGPT 实测归因：compiled（reduce-overhead）**100%** GPU 时间可归因（约 80% 经 graph capture 栈，约 20% 经 launch correlation）；eager **100%** 可归因，`[no Python frames]` 从 61% 降至 **0.5%**（见下方 backward 关联）。
- 实测发现：CUDA Graph 首次 `cudaGraphLaunch` 时的惰性实例化同样会触发 `GRAPHNODE_CREATED`，若直接采用当时的栈，会把约 54% 的 GPU 时间误归到 cudagraph_trees 的 replay 调用点。修正：只有 kernel launch 内部（stream capture）创建的节点标为 `captured`；其余节点优先沿 clone 边回溯到 captured 节点，回溯不到时才使用弱证据。
- Compiled 下 Python 栈止于 Inductor 生成的 wrapper（`torchinductor_*/xx.py:行号`），报告已从其上方 `# Topologically Sorted Source Nodes ... Original ATen: [...]` 注释取出 ATen 算子；进一步映射到 `nn.Module` 需要 P4 的静态映射。
- **Eager backward 关联（已实现）**：`cupti_native/torchseq.cpp` 针对本机 PyTorch 头文件编译为独立 helper（约 3 s，带缓存），通过 C ABI 暴露 libtorch 的 `at::sequence_number::peek()`、`torch::autograd::get_current_node()`、`RecordFunction::currentThreadId()`，不依赖任何对象布局。forward launch 记录 `(forward 线程, peek()-1) → stack`，以首次出现为准；backward launch 记录当前 node 的 `(thread_id, sequence_nr)`；报告据此把 backward kernel 挂到对应 forward 代码行（`[backward] file:line`）。collector 在 libtorch 加载后才惰性 `dlopen` helper，构建或加载失败只会关闭 backward 关联。抽查结果：SDPA 行对应 `flash_bwd`，MLP 行的 backward GEMM 约为 forward 的 2×（dgrad + wgrad），RMSNorm 行对应 elementwise kernel，均符合预期。
- **开销（X1，RTX 5070 Ti，n=5，95% CI ≈ ±0.2%）**：compiled：CUPTI +0.86%，`--launch-stacks` +0.83%；eager：CUPTI +1.22%，`--launch-stacks`（含 backward 关联）+1.19%。launch 栈相对 CUPTI 本身**没有可测出的额外开销**，因此 `--launch-sample` 默认保持 1，采样没有收益。原始数据：`benchmarks/results/rtx5070ti.json`；注意其中 eager `launch-stacks` 行在测量途中换过一次 collector 代码，以 `rtx5070ti-eager-autograd.json` 为准。
- 由此修订 P2 原验收中的“eager 默认 1/16 采样”：默认全量。

#### 风险
- CPython 内部结构随版本变化：沿用 py-spy 版本表并对每个支持版本加 CI；遇未知版本自动关闭 launch 栈并写入健康账本。原型目前仅支持 3.10，3.11+ 需改为遍历 `_PyInterpreterFrame`。
- 回调固定成本在 kernel 密集的 eager 场景可能偏高：采样 + 调用点缓存 + 可整体关闭。

---

### P3：多卡分布式诊断（解决 G5）

#### 设计
1. **启动与目录**：`trainxray capture -- torchrun ...` 自动识别 launcher，仅在 GPU worker 中激活注入；产物写入 `trainxray_runs/<job_id>/rank-<RANK>/`；Processor 每 host 一个，汇总本机所有 rank。
2. **时钟对齐**：主路径为 NTP/PTP 对齐的 `CLOCK_REALTIME` 锚点 + 每进程 `cuptiGetTimestamp()` 括号校准；高精度可选路径为初始化后一次 `all_gather` 交换 GPU 时钟偏移（LMTracer §5.3）。
3. **通信拆分：NCCL profiler plugin**：通过 `NCCL_PROFILER_PLUGIN` 加载 trainxray 插件，获取每个 collective / p2p 的组、大小、算法、proxy 网络事件，从而把通信 kernel 时长拆为 **等待对端** 与 **实际传输**，并与框架无关（PyTorch / JAX 通用）。插件不可用时回退到 CUPTI NCCL kernel + 组内比较。
4. **渐进诊断引擎**（`src/trainxray/distributed.py`，ARGUS §6 / Table 2）：
   - **L1** 迭代时序：滑窗比值抖动检测 + 变点回归，区分瞬时毛刺与持续退化。
   - **L2** 并行组路由：组内 $\text{CV} = \sigma_G/\mu_G$（`<0.02` 均衡、`0.02–0.05` 轻度、`≥0.05` 严重）+ rank $z$-score；结合 P3.3 的等待/传输拆分区分“自身慢”与“等慢同伴”。
   - **L3** 跨 rank kernel：基于 P0 的 `(count, p50, p99)` 混合对数正态 CDF 计算 $W_1$ 矩阵，IQR 上界 `Q3 + α(Q3−Q1)` 检出退化 kernel。
   - **L4** 关键路径与气泡率：重构跨 rank wait-for 依赖，输出 `BubbleFraction` 与计算–通信重叠率；按需拉取触发窗口 trace 做确认。
5. **呈现**：`trainxray merge` 产出多 rank Perfetto（rank 有序 track 树）、Rank×Step 热力图、Cross-Rank $W_1$ 异常面板；L1–L3 结论作为 Prometheus 指标与告警。

#### 验收
- `torchrun --nproc_per_node=2`（及合成多 rank 单测）跑通；在 rank 1 注入 50 ms 计算延迟或通信延迟时，L1–L3 `< 2 s` 定位异常 rank、phase、kernel，且正确区分计算慢 vs 通信慢。

#### 进展：P3 第一部分（2026-12-07）
- **launcher 模式**（设计 1）：识别 torchrun / `torch.distributed.run` / deepspeed / accelerate 后只注入 rank 进程（带 `RANK` 且是 launcher 的后代）。rank 激活时写 `identity-PID.json` 作为认领，子孙进程（Inductor 编译 worker、DataLoader）看到祖先已认领就跳过；launcher 本身不采集。status 写入 host/rank/local_rank/world_size/job_id，trace 进程按 rank 标注并排序。
- **`--auto-steps` 现在带 GPU marker**：新增 `TRAINXRAY_MARKERS`，不必开 `--layers` 也能得到 GPU step 边界。修复前 auto 模式的 marker 全是 null。
- **诊断引擎 `distributed.py`**（设计 4）：
  - L1：滚动中位数 spike + 最小二乘单变点（≥10% 且 t≥6）。滚动基线会在水平偏移后自适应、导致 spike 中断，所以变点后的尾段整体合并为 persistent episode。
  - L2：把每个 rank 的 excess 拆成 GPU 计算 busy、NCCL kernel 时间、host input，用跨 rank 的鲁棒 z 找出 culprit，并以计算时间 CV 分级。
  - L3：只在部分 rank 出现的 kernel，以及全 rank 共有 kernel 的 W1 + IQR 比较。
  - L4：bubble 比例、通信/计算重叠率、critical-rank 估计。
- **实测**（4 rank DDP，gloo，共享单卡）：计算、输入、全员通信、持续退化四类故障全部判定正确（见 README 表）。flight 模式（无 GPU 边界）也能定位 input culprit，此时措辞会明确“无法区分通信与共享资源”。另外 `trainxray diagnose` 支持多目录（多 host）合并。
- **未完成**：
  - 跨 host 时钟 all_gather 校准（设计 2 高精度路径）。
  - 设计 3 已实现（2026-12-08，`--nccl`）：
    - **实现：** 自研 NCCL profiler 插件（ABI v5），只 vendored NVIDIA/nccl v2.30.7 的 Apache-2.0 头文件，不链接 NCCL。逐 op 记录 func / bytes / algo / proto / channels / seq、host 起止与入队时间，以及 kernel channel 的 GPU timer。
    - **对端等待：** 按 (comm, seq) 对齐各 rank 的到达时间，给出最晚到达的 rank（所有人在等它）。
    - **生命周期：** 参照官方示例，collective 的 stop 仅表示已入队，子事件稍后才到。最初的 refcount 设计会让子事件访问已释放的父对象，因此改为固定 slot ring，finalize 前不释放；ASan/UBSan 回放测试覆盖这一调用顺序。
    - **开销：** 每个 collective（8 channel）0.74 µs。
    - **验证范围：** 真实 NCCL 2.30.7 上已验证插件加载和 send/recv 端到端记录。单卡环境下 NCCL 会短路单 rank collective，也不允许两个 rank 共用一张卡，因此 collective / kernelCh 计时和到达顺序只有合成测试覆盖。
    - **未做：** proxy / net 事件拆分（“等待对端 vs 实际传输”的网络层细分）。
  - 真实 NCCL 多卡验证：单卡上 NCCL 不允许多个 rank 共用一张卡，只能用合成数据测试。
  - L4 的 wait-for 关键路径重构依赖 plugin，目前用“每 step 计算最多的 rank”近似。
- 已知问题：4 rank 全量导出约 15 s，属于 P0-b 原生导出的范围。

---

### P4：编译缓存兼容的静态 provenance（解决 G6；替代 v1 的 probe kernel 方案）

#### 为什么不做 LMTracer probe
- LMTracer 用 probe kernel 的前提是“CUPTI 太重”。trainxray 实测 CUPTI 稳态约 +0.9%，**每个 kernel 的耗时已经拿到**。
- 编译态真正缺的是 **kernel → 模块/代码行的映射**，它在编译期就是确定的，无需运行时探针计时。
- 跨模块超融合 kernel，probe 同样无法切分（LMTracer 自述）。
- 结论：probe 方案降级为研究备选，仅在 X1 证明大规模下 CUPTI 开销不可接受时重新评估。

#### 设计
1. **映射来源**：Inductor 生成 kernel 时的 FX 节点元数据（`nn_module_stack`、`stack_trace`、origins），以及 Inductor 自带的 provenance tracking / 结构化日志（`TORCH_TRACE`，具体配置项以目标 PyTorch 版本为准）。
2. **缓存兼容**：映射以 **kernel 名 + 生成源码哈希** 为键持久化到旁路缓存目录；命中 Inductor/FX 缓存时直接读取旁路映射，**不再需要 `force_disable_caches=True`**。旁路映射缺失（如首次升级）时标注 `provenance_missing`，下一次编译自动补齐。
3. **运行时合成**：CUPTI kernel 时间 × 静态映射 → 编译态 `GPU Model → Module → Kernel` 火焰图；融合跨模块的 kernel 按“最近公共模块”归属并标注 `fused_boundary`。
4. **推理引擎**：vLLM / SGLang 同样基于 `torch.compile` + CUDA Graph，复用同一映射机制。

#### 验收
- 二次启动命中编译缓存时模块级归因覆盖率与冷启动一致（`≥ 99%` GPU 时间）。
- 稳态 overhead 等同默认 CUPTI（`≤ 1.0%`），CUDA Graph 完整保留。

#### 进展：P4（2026-12-07）
- **实现比设计 2 更简单**：不需要旁路缓存。Inductor 在 wrapper 里每个 kernel 调用点上方都会写 `Source Nodes … Original ATen` 注释（由 `get_kernel_metadata` 生成）。我们包装这个函数，追加一行 `trainxray-origin` JSON（module 路径+类、最内层用户代码帧、ATen、fwd/bwd；bwd 取自 AOTAutograd 的 `fwd_nn_module_stack`）。注释是生成代码的一部分，会随 FX graph cache 一起存储，缓存命中时原样复用。它不进入 cache key，因此不会引发重编译。
- **注入方式**：复用 P1 的 sitecustomize，新增通用 post-import hook 机制。因为 `get_kernel_metadata` 被 `ir` / `codegen.triton` 以名字直接导入，所以要在这些模块导入后分别替换。另外 `PyCodeCache.load_by_key_path` 会记录本进程加载的生成模块，冷热路径都会经过。报告端只把这些文件当文本解析，从不导入执行。
- **运行时合成**：triton kernel 按 CUPTI 名字匹配；extern kernel（cuBLAS / flash 等）对 CUPTI 是匿名的，只能经 P2 launch stack 定位到生成文件中的行号来解析。跨模块融合时取最近公共模块。
- **开销**：默认开启后稳态开销不变（n=5：CUPTI compiled +0.86%、eager +1.23%；launch-stacks +0.90% / +1.19%）。
- **验收**：train_transformer 编译态，新 cache 冷启动 / 热启动，编译代码 GPU 时间归因覆盖率分别为 99.98% / 99.96%，且 cache 全程开启。生成代码以外的时间（eager optimizer、梯度裁剪）单独列出，由 P2 按代码行归因。
- **限制**：
  - 不开 `--launch-stacks` 时只能归因 triton kernel，此时报告不给出“编译代码覆盖率”，避免分母失真。
  - trainxray 安装之前编译进缓存的代码不含注释，要等下次重编译才会有。
  - 设计 4（vLLM / SGLang）未验证。

---

### P5：硬件层与集群指标层（解决 G7）

#### 设计
1. **权限与共存探测**：启动时非破坏性探测驱动权限（`NVreg_RestrictProfilingToAdminUsers`）、MIG/vGPU 限制，以及 **DCGM profiling 是否占用计数器**（生产集群通常运行 dcgm-exporter，CUPTI profiling 类 API 需其 pause）。冲突时：可配置自动 `pause/resume` DCGM profiling，否则降级并写入 `summary.json["hardware_profiling"]`。
2. **PC Sampling（`--pc-sampling`）**：`cupti_pcsampling.h` + `libpcsamplingutil.so`（`dlopen`，不影响默认路径）。**占空比模式**：默认每 60 s 开启 1 s 窗口，而非全程低频；stall reason 按 kernel 聚合，并叠加到 P2 的代码行 profile 上（CPU 栈 → kernel → stall reason）。
3. **PM Sampling（`--pm-sampling`）**：SM throughput、warps active、DRAM throughput、Tensor 管线活跃度 → Perfetto Counter Track 与窗口指标；同样受 DCGM 共存规则约束。
4. **DCGM 设备指标层（新增，参考 *Plenty of Room in the Middle*）**：Processor 以 100 ms 拉取 DCGM profiling 指标（SM active、SM occupancy、tensor active、DRAM active、NVLink/PCIe 带宽）与显存占用，作为成本最低的全天候集群层；聚合出作业级利用率画像（论文发现约 50% 作业平均 SM 利用率 < 5%），服务平台团队。
5. **Nsight Perf SDK 适配**（可选）：导入 `.nvtsf`，复用 trainxray 的语义对齐与诊断。

#### 验收
- 有权限的 RTX 5070 Ti 上采到非零 stall 分布与 SM/HBM 曲线，占空比模式稳态额外开销 `≤ 1%`；有 DCGM 运行与无权限两种环境均能优雅降级并准确报告。

#### 进展：P5 第一部分（2026-12-07）
- **设计 1 已完成**：非破坏性探测。读取 `/proc/driver/nvidia/params` 的 `RmProfilingAdminOnly`，检查 uid / `CAP_SYS_ADMIN`，扫描 DCGM 进程（`nv-hostengine` / `dcgm-exporter`），给出 PC / PM sampling 是否可用及具体阻塞原因。本机结果：`RmProfilingAdminOnly=1`、非 admin、无 DCGM，两者均不可用。
- **设计 4 的无权限版本**：本机是 GeForce，DCGM profiling 指标不可用，因此改用 NVML（ctypes，无新依赖）。采样在 capture 父进程中进行，不进入训练进程，单次采样 0.02 ms。
  - 采集项：utilization、SM / 显存时钟、功耗、温度、显存占用、clock-event（throttle）原因。
  - 输出：`device-metrics.jsonl`、Perfetto counter 轨与降频原因轨、`summary.json["device"]`（各原因累计秒数、繁忙时降频比例、降频 episode）。
  - agent 增加 `--nvml-period`，导出 Prometheus gauge。
- **开销**：采样默认开启，稳态开销不变（n=5：flight compiled +0.84%、eager +1.13%；CUPTI +0.90% / +1.21%）。
- **与检测器联动**：kernel 窗口排名与分布式 episode 都附带 `device_condition`（是否降频、原因占比、时钟、功耗），明确为状态而非因果。
  - 实测：同卡 GEMM 烧机时，被标记窗口 100% 处于 `sw_power_cap`（300 W）；SM spin 争用时，被标记窗口无任何降频原因。两类情况能区分开。
  - 持续 GEMM 负载下复现了功耗墙：SM 时钟从繁忙中位数 2617 MHz 降到最低 1770 MHz。
- **未完成**：
  - 设计 2 / 3（PC / PM sampling）：本机无计数器权限，无法运行和验证，暂不提交未经验证的原生代码。
  - 设计 4 的 DCGM 版本（数据中心卡上的 SM active / tensor active / NVLink）。
  - 设计 5（Nsight Perf SDK）。

---

### P6：eBPF 增强后端（集成而非自研）

#### 设计
- **不自研 eBPF unwinder / CPython 解释器状态解析**。集成 **OTel eBPF profiler**（混合 Kernel/Native/Python 栈展开，开源），以 `--cpu-backend auto|pysample|ebpf` 选择；`auto` 在无 `CAP_BPF`/`CAP_PERFMON` 或 `perf_event_paranoid` 受限时回退到 P2 的常驻采样器。
- 增量能力：native 帧（libtorch / libcudart / NCCL）、off-CPU（`sched_switch`：DataLoader IO、锁争用、GC 停顿）。
- trainxray 只负责把 eBPF 样本按 tid + 时间关联到 step/phase/rank 标签，并与 P2 的 GPU profile 合并。

#### 验收
- 有权限节点上捕获 off-CPU IO 阻塞与 native 帧；无权限时 `auto` 静默回退且健康账本标注 `backend="pysample"`。

#### 进展（2026-12-07）
- 已实现能力探测与选择：`--cpu-backend auto|pysample|ebpf`，检查 CAP_BPF+CAP_PERFMON / root、`perf_event_paranoid` 和 OTel profiler 可执行文件。`auto` 不满足条件时回退到 pysample，并把每个缺失项写入 `summary.json["cpu_backend"]`；显式 `ebpf` 不满足时直接报错，绝不静默回退。
- 未完成：eBPF profiler 的运行与样本合并（按 tid + 时间关联 step / phase / rank）。本机 `perf_event_paranoid=4` 且无 capability，无法验证，因此不提交未经验证的 runner；当前 `auto` 一律解析为 pysample 并说明原因。

---

## 4. 横切工作项

| ID | 工作项 | 说明 |
| --- | --- | --- |
| **X1** | **可复现开销基准 + CI 回归门槛** | 矩阵：模型规模（23M / ~1B / 多卡 7B 级）× eager / compiled / CUDA Graph × 单卡 / 多卡；每配置多次独立进程交替运行，报告均值、置信区间、RSS。每个阶段的验收数字以此为准，并公开在 README——对开源项目这是最有说服力的材料 |
| **X2** | **显存剖析**（G8） | 接入 caching allocator 事件（分配/释放/段、碎片率、峰值调用点），OOM 时自动转储最近窗口；调用点复用 P2 的栈 id。先作为 opt-in `--memory` |
| **X3** | **CUPTI 单订阅冲突处理** | 用户同时启用 `torch.profiler`/Kineto/Nsight 时检测冲突并明确降级，而不是静默缺数据 |
| **X4** | **CUDA Graph 采集成本** | 评估 graph 级 activity 记录（如 `CUPTI_ACTIVITY_KIND_GRAPH_TRACE`，待验证可用版本）作为 replay 稳态的低成本模式，按需切换逐 kernel 记录 |
| **X5** | **ROCm**（远期） | 采集层抽象为后端接口，预留 rocprofiler-sdk 适配 |

#### 横切进展（2026-12-07）
- **X1 CI 门槛（2026-12-08）**：
  - **门槛：** `benchmarks/gate.py` 加 `benchmarks/budgets.json`，按 RFC 验收值检查均值开销，只有统计显著的回归（95% CI 下界超预算）才失败，均值超预算只警告。
  - **CI：** `.github/workflows/ci.yml` 包含 CPU 托管 job（lint、单测、NCCL 插件 ASan 回放、对已提交结果过门槛）和可选的 self-hosted GPU job（slow 套件、新跑 benchmark 后过门槛）。
  - **发现的问题：** 门槛首次运行就查出一项真实超标：compiled 下手写 `TrainingTimeline` marker 为 +1.15% ± 0.07。它属于 opt-in 埋点，单独给 1.3% 预算并写明理由；零代码 auto-steps 为 +0.89%。
  - **仍缺：** 矩阵中 1B / 多卡 7B 规模没有硬件，未覆盖；hosted CI 也尚未在 GitHub 上实际跑过。
- **X4 已完成**（`--graph-trace`）：启用 `CUPTI_ACTIVITY_KIND_GRAPH_TRACE`（CUPTI 13 可用），每次 graph launch 产出一条 span，复用现有 kernel 管线。编译态 Transformer 上 15,163 条图内 kernel 记录合并为 118 条 graph span，开销从 +0.89% 降到 **+0.11%**（n=5），端到端 9.0 s → 5.3 s。代价是图内 kernel 不再逐条展开，因此与 launch-stacks / provenance 互斥。适合作为常驻模式，需要深入时再切回逐 kernel 记录。
- **X2 已完成**（`--memory`，opt-in）：通过注入开启 allocator history（只记 Python 栈，有界环），在退出时和 OOM 发生的瞬间（OOM observer）各存一份快照。报告从快照末态反向重建分配曲线（环被截断也能得到正确的绝对值），给出峰值、碎片、峰值时刻按代码行聚合的存活分配，以及 OOM 的请求大小和调用点。step 耗时开销无变化，RSS 增加 6–29 MB。
- **X3 已完成**：实测发现 `torch.profiler`（CUDA activity）在采集期间会重新注册 CUPTI activity 回调。结果是 trainxray 整次运行的 kernel 记录全部丢失（0/101），Kineto 自己也拿不到 GPU 事件。现在注入的 guard 会去掉 profiler 会话中的 CUDA activity（CPU 部分保留），并记录调用位置；可以用 `TRAINXRAY_ALLOW_KINETO_CUDA=1` 让位给 torch.profiler。另外检测到外部 `CUDA_INJECTION64_PATH`（如 Nsight）时拒绝启动。


---

## 5. 里程碑与依赖

```mermaid
flowchart LR
    X1["X1 开销基准（先行）"] --> P0
    P0["P0 常驻 Processor + 窗口聚合"] --> P1["P1 零代码语义"]
    P0 --> P2["P2 CPU→GPU 因果 Profile"]
    P1 --> P3["P3 多卡诊断"]
    P2 --> P3
    P0 --> P4["P4 缓存兼容 provenance"]
    P2 --> P5["P5 硬件 + DCGM 层"]
    P2 --> P6["P6 eBPF 集成"]
```

| 里程碑 | 依赖 | 交付物 | 关键门槛 |
| --- | --- | --- | --- |
| **M0** | — | X1 基准套件 | 基线数字带置信区间，进入 CI |
| **M1 (P0)** | M0 | `trainxray agent`、UDS 流、窗口 log-KDE、触发式 trace | 结束到产物 `< 1.5 s`；overhead `≤ 1.0%` |
| **M2 (P1)** | M1 | sitecustomize 注入、自动 step/phase | 零代码示例跑通，step 边界误差 `< 1%` |
| **M3 (P2)** | M1 | launch 回调栈、graph capture 栈、常驻 pysample、pprof 输出 | 代码行归因 `≥ 95%` GPU 时间；额外 overhead `≤ 0.3%`（compiled） |
| **M4 (P3)** | M2, M3 | torchrun、时钟对齐、NCCL plugin、L1–L4 | 注入慢节点 100% 检出，计算/通信慢区分正确 |
| **M5 (P4)** | M1 | 旁路 provenance 缓存 | 缓存命中下归因覆盖率不降 |
| **M6 (P5/P6)** | M3 | 占空比 PC sampling、DCGM 层、OTel eBPF 集成 | 各环境优雅降级 |

## 6. 待确认的设计决策

1. **Processor 实现语言**：C++（与 `collector.cpp` 共享结构）还是 Rust（可直接复用 py-spy crate 实现 P2 采样器，并与 OTel eBPF profiler 生态更近）？建议 **Rust**，collector 保持 C++。
2. **profile 输出协议**：pprof（生态最广）与 OTel Profiles（新标准、仍在演进）先做哪个？建议 **先 pprof，接口预留 OTel**。
3. **P2 launch 栈默认开关**：compiled/CUDA Graph 下默认开启（成本近零），eager 下默认 `1/16` 采样还是默认关闭？取决于 X1 对回调固定成本的实测。
4. **P3 与 P4 优先级**：若近期主要用户是单卡编译态调优，可将 P4 提前到 P3 之前。
