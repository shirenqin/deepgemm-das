# MegaMoE 自动调优（Tune）使用说明

这套工具用来给 MegaMoE 自动挑选不同 Token 数量下最快的内核配置：先在多卡上跑一遍候选内核测速，把比默认逻辑更快、且精度达标的结果保存成 JSON 配置表；线上推理时直接按表选核，找不到合适配置就自动退回原来的 C++ 默认逻辑。

> **当前状态说明**
> - **WFP4A8 Push Decode** 在 gfx938 上从 10 个已编译 tile 中选核。CTA 数由各 tile 固定，原 Pull 的 `overlap_threshold` 和 `pull_blocks` 已退役。配置表位于 `deepgemm/mega/configs/gfx938/wfp4a8/ipc/hipc_n32_tile256_bf8/decode_phased/`。
> - **现有的 FP8、INT8、W4A8 及 WFP4A8 Prefill 完全沿用原来的代码路径**，不会受到任何影响，也不需要额外配置环境变量。
> - 如果要把其他精度接入这套调优流程，请看 [**接入指南（ADAPTATION_GUIDE.md）**](ADAPTATION_GUIDE.md)。

---

## 一、文件都在哪、各自干什么

| 路径 | 作用 |
| :--- | :--- |
| `csrc/megamoe/core/` | C++ 内核登记表、自动命名与启动参数定义 |
| `csrc/megamoe/codegen_aot_whitelist.py` | 打包发版时，根据 JSON 配置表自动过滤掉没用到的核，减小安装包体积 |
| `deepgemm/mega/tune/` | Python 运行时查表器、初始化布局策略、以及命令行查看工具 `inspect` |
| `op_test/mega_tune/runners.py` | 各精度的测速适配器（负责建 Buffer、造权重、算标准参考值、启动算子） |
| `op_test/mega_tune/driver.py` | **调优总入口**：检查卡是否空闲、拉起多卡测速、防卡死自动重启、最后自动生成配置表 |
| `op_test/mega_tune/worker_bench.py` | 实际跑多卡测速的工作进程（自动做精度校验和冷缓存测速） |
| `op_test/mega_tune/aggregate_configs.py` | 把测速结果 CSV 汇总成三级 JSON 配置表，并生成对比报告 |
| `op_test/mega_tune/tests/` | 框架自检测试（改代码后跑一遍确认没改坏） |

---

## 二、标准调优流程（4 步走）

1. **全量编译**：用默认的 `DG_MEGA_BUILD_MODE=tune_full` 编译，把所有候选核都编进去。
2. **多卡跑测速**：用 `driver.py` 跑指定的场景 YAML。脚本会自动检查 GPU 是否空闲，自动把原来的 C++ 默认核（`__cpp_heuristic__`）一起拉进来当基准，按不同 Token 数测精度和耗时，结果实时追加到 `raw_results.csv`。
3. **自动出配置表**：测速结束后，`driver.py` 会自动调用 `aggregate_configs.py`：
   - 过滤掉精度不达标、负载不均时退化严重、或者比 C++ 默认还慢的候选；
   - 如果某个 Token 档位没有任何候选比默认快，会明确记录“回退到 C++ 默认”，运行时绝不会乱借用相邻档位的核；
   - 最终在 `deepgemm/mega/configs/<架构>/<精度>/<通信方式>/<权重布局>/` 下生成 **精确形状表（Exact）**、**通用形状表（Shape）** 和 **兜底表（DEFAULT）** 三级 JSON。
4. **验证与精简打包**：用 `inspect` 检查查表结果；确认无误后，发版时加上 `DG_MEGA_BUILD_MODE=release_pruned`，只编译配置表里用到的核，大幅减小编译时间和 `.so` 体积。

WFP4A8 Decode 需要在创建 SymmBuffer 时启用。使用 `wfp4a8_decode=True` 或 `DG_MEGA_WFP4A8_DECODE=1` 前，确认 TopK/H/IH 为 6/5120/2304，EP ≤ 8，每 rank 的专家数 ≤ 128，且对齐后的 token 容量 ≤ 512。超出 Decode shape 或容量时，调用方可通过 `wfp4a8_decode=False` 创建 Prefill buffer。运行期配置缺失或失效时，dispatcher 回退到同一 Push 布局的 C++ 启发式。

同一 EP 组须使用一致的 buffer 容量和调用顺序，空 rank 也须参与每次调用。一个 buffer 上的 preprocess、forward 和 graph replay 应在同一 stream 顺序执行，或用 event 建立依赖。Push 依赖 IPC 远端原子计数及常驻网格同步，共享设备上的其他 kernel 可能影响 CTA 驻留和计时。

IPC 按每个专家最多接收 `EP × capacity` 个 token 预分配输入和路由元数据。E384、H5120、IH2304 下，EP4 和 EP8 的 IPC 都约为 496 MiB/rank（容量 256）或 992 MiB/rank（容量 512）。部署时按 graph 桶所需的容量分配，并重新编译扩展以使用 Push 的 buffer 布局和 tactic registry。

---

## 三、常用命令速查

### 1. 查看当前已登记的候选核和查表结果（`inspect`）

不需要起多卡进程，单卡甚至指定参数就能直接看当前有哪些核、占多少寄存器、各 Token 数会选中哪个核：

```bash
# 直接查本机设备
python3 -m deepgemm.mega.tune inspect \
  --mode wfp4a8 --shape 6,5120,2304 --experts 384 --ep 8 \
  --tokens 1,4,16,32,64,128,256,512

# 不探测 GPU，手动指定架构和 CU 数（跳过硬件属性查询）
python3 -m deepgemm.mega.tune inspect \
  --mode wfp4a8 --arch gfx938 --num-cus 72 \
  --shape 6,5120,2304 --experts 384 --ep 8 --no-hw-query
```

> 提示：如果只编了 MegaMoE（`DG_BUILD_ONLY_MEGAMOE=1`）而没有编 `deepgemm.op`，直接运行 `python3 -m deepgemm.mega.tune` 可能会提示缺少 `deepgemm.op`，请确保环境中已安装完整 `deepgemm` 或先编出 `deepgemm.op`。

### 2. 启动多卡离线调优（`driver.py`）

等某个精度按 [ADAPTATION_GUIDE.md](ADAPTATION_GUIDE.md) 接入后，用下面命令跑调优：

```bash
# 标准跑法（默认冷 L2 缓存测速，贴近真实推理场景）
python3 op_test/mega_tune/driver.py \
  --cases op_test/mega_tune/cases/wfp4a8_decode_cases.yml \
  --output-dir /tmp/mega_tune_out \
  --cache-mode cold \
  --warmup 5 --iters 20 --repeats 5

# 如果卡正忙，让脚本自动等待卡空闲后再开始
python3 op_test/mega_tune/driver.py \
  --cases op_test/mega_tune/cases/wfp4a8_decode_cases.yml \
  --output-dir /tmp/mega_tune_out \
  --wait-gpu-idle

# 中途中断或超时后接着跑（会自动核对构建版本、硬件和测速参数，防止混入旧数据）
python3 op_test/mega_tune/driver.py \
  --cases op_test/mega_tune/cases/wfp4a8_decode_cases.yml \
  --output-dir /tmp/mega_tune_out \
  --resume
```

常用开关一览：
- `--only-cases name1,name2`：只跑 YAML 里指定的几个用例。
- `--adaptive-anchors`：Token 档位很多时开启，先测几个关键点，只有发现换核拐点时才加密测试中间档位，省时间。
- `--check-rank-imbalance`：顺便测一下“某张卡分到 0 个 Token”的极端情况，确保不会卡死或出 NaN。
- `--candidate-timeout 60`：单个候选超过 60 秒没动静就自动杀掉记为超时，然后继续测下一个。
- `--emit-only`：不跑 GPU，直接用目录里已有的 `raw_results.csv` 重新生成 JSON 和报告。
- `--no-prune`：关闭预筛选，把所有候选都完整测一遍。

### 3. 多机调优（`torchrun` + HIP Fabric）

`worker_bench.py` 会自动识别 `RANK` / `WORLD_SIZE`，多机直接用 `torchrun` 拉起并加上 `--transport fabric` 即可：

```bash
torchrun --nnodes=2 --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=<主节点IP>:29561 \
  op_test/mega_tune/worker_bench.py \
  --case-name ep16_case \
  --quant-mode <已接入的精度> --transport fabric \
  --num-experts 384 --num-ranks 16 --num-topk 6 --hidden 5120 --intermediate-hidden 2304 \
  --tokens 1,4,16,64,256 \
  --cache-mode cold --output-csv /tmp/mega_tune_ep16/raw_results.csv
```

> 注意：具体能跑多大 EP 取决于该精度内核本身支持的卡数上限。

### 4. 单独把 CSV 汇总成 JSON 配置表（`aggregate_configs.py`）

```bash
python3 op_test/mega_tune/aggregate_configs.py \
  --input-csv /tmp/mega_tune_out/raw_results.csv \
  --config-root deepgemm/mega/configs \
  --report-md /tmp/mega_tune_report.md
```

默认门禁：
- 每个档位必须有有效的 `__cpp_heuristic__` 基准成绩（否则该档位自动回退 C++ 默认，防止盲目发布）；
- 候选在热点专家偏斜场景下不能比基准慢超过 3%（`--skew-guard-ratio 1.03`）；
- 主选和备选都不能比基准慢超过 0.5%（`--max-regression 0.005`）；
- 相邻档位收益不到 1.5%（`--min-gain 0.015`）时不频繁换核，避免噪声抖动。

### 5. 编译开关（调优包 vs 发版精简包）

```bash
# 调优编译（默认）：编进所有已登记的候选核
DG_MEGA_BUILD_MODE=tune_full python3 setup.py build_ext --inplace

# 发版精简编译：只编译配置表里实际用到的核 + 安全兜底核
DG_MEGA_BUILD_MODE=release_pruned python3 setup.py build_ext --inplace
```

### 6. 线上排障与强制指定内核（环境变量）

| 环境变量 | 用途 | 示例 |
| :--- | :--- | :--- |
| `DG_MEGA_LOG_TACTIC=1` | 打印初始化和每个档位首次选中的核，方便确认线上有没有命中表 | `DG_MEGA_LOG_TACTIC=1 python3 ...` |
| `DG_MEGA_TACTIC` | 调试时强制指定某个核（支持完整名字、JSON 条件、或通配符） | `DG_MEGA_TACTIC="*m16k128_n512x256_w8_s2_c2"` |
| `DG_MEGA_CONFIG` | 临时指定一个外部 JSON 配置文件，不走默认目录查找 | `DG_MEGA_CONFIG=/tmp/my.json` |

> 注意：跑离线调优时**不要**设置 `DG_MEGA_TACTIC` / `DG_MEGA_CONFIG`，脚本检测到后会主动报错拦住，防止污染测速数据。

### 7. 运行框架回归测试

```bash
# 1. C++ 命名与哈希唯一性测试（不需要 GPU）
g++ -std=c++17 -O2 -DDG_MEGA_STANDALONE_TEST -Icsrc/megamoe \
  csrc/megamoe/core/mega_moe_registry.cpp \
  op_test/mega_tune/tests/test_kernel_descriptor_bijection.cpp \
  -o /tmp/test_megamoe_kernel_descriptor
/tmp/test_megamoe_kernel_descriptor

# 2. Python 框架功能测试（查表、回退、聚合、续跑、白名单生成）
python3 op_test/mega_tune/tests/test_tune_framework.py
```
