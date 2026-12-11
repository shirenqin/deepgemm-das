# MegaMoE 新精度接入自动调优指南

这份文档写给需要把 **WFP4A8、W8A8（FP8/INT8）、W4A8** 或其他新精度内核接入 MegaMoE 自动调优（Tune）框架的同学。

接入时只需要改 **4 个地方**，**不需要改现有的设备端 `.cuh` 算子代码**。在某个精度没有完成接入前，它仍走原来的老路径，完全不受影响。

---

## 整体要改哪 4 步？

1. **C++ 侧登记候选核**：告诉框架“这个精度有哪些分块版本的核、各自怎么启动”。
2. **Python 侧接上查表器**：在建 `SymmBuffer` 时建一个查表器，推理时按 Token 数查出该跑哪个核传给 C++。
3. **写一个离线测速适配器**：在 `op_test/mega_tune/runners.py` 里补 6 个函数，告诉测速脚本怎么造数据、算参考答案和调你的算子。
4. **加上精简编译开关并自测**：给模板包一层开关（方便发版时裁掉没用到的核），然后跑一遍测试确认无误。

下面按步骤给出具体做法。

---

## 第 1 步：在 C++ 里把候选核登记到注册表

### 1.1 描述你的核（不用手写名字）

打开 `csrc/megamoe/core/mega_moe_contract.h`，里面已经把常见的类型和分块结构准备好了：
- **输入输出与布局**：`QuantContract<激活类型, 权重类型, 权重排布, Scale方式, Buffer排布>`
- **模型形状**：`ProblemSpec<TopK, Hidden, IntermediateHidden>`（如果核不限卡数和每卡专家数，后两项默认填 `0, 0`）
- **分块参数**：直接用现成的 `W8a8DecodeTileSpec` / `W8a8UnifiedTileSpec` / `W4a8TileSpec`，或者照着新增一个子类（里面填好 `BM/BK/L1_BN/L2_BN/Warp数/流水级数/每CU驻留CTA数`）。

> **重点**：不要自己手写核的名字字符串！调用 `make_kernel_meta<Contract, Problem, Tile>(...)` 时，框架会自动根据参数生成唯一名字（例如 `decode_phased.m16k128_n128x256_w4_s2_c4`）和 64 位哈希编号，绝对不会拼错或重名。

### 1.2 为候选核写一个包装结构并登记

WFP4A8 decode 的绑定和启动入口在 `csrc/megamoe/mega_moe_wfp4a8.cu`，模板包装、实例化和登记在 `csrc/megamoe/inst/inst_wfp4a8_decode.cu`。两份源码各自由 hipify 生成对应的 `.hip` 编译产物。

每个候选核需要给注册表提供最多 4 个小函数：
1. **`query_hw_attrs`（必填）**：查一下这个核占多少寄存器、有没有寄存器溢出（spill）、每个 CU 最多能同时驻留几个块，以及默认启动时的 `grid_size` / `num_dispatch_ctas`。
2. **`supports_runtime`（建议填）**：检查传入的启动参数合不合法（比如 `grid_size` 会不会导致显存越界、`num_dispatch_ctas` 支不支持），不合法直接返回 `false`。
3. **`suggest_launch_axes`（可选）**：如果这个核在运行期还有额外可调参数（比如 W8A8 的 `num_dispatch_ctas`，或者 W4A8 的 `prepull_experts` / `pull_ctas`），在这里把要试的几组值列出来；如果没有运行期参数，直接填 `nullptr`。
4. **`launch`（必填）**：真正执行 `kernel<<<...>>>(...)`。

登记模板大概长这样：

```cpp
#include "core/mega_moe_aot.h"
#include "core/mega_moe_registry.h"

namespace deep_gemm::mega {

template <typename Problem, typename Tile>
void register_one_tile(KernelRegistry& reg) {
    // 发版精简模式下，不在配置表里的核会自动跳过编译
    if constexpr (aot_kernel_enabled(
                      Tile::kSpecHash, Problem::kTopK, Problem::kHidden, Problem::kIH)) {
        using Wrapper = MyKernelWrapper<Problem, Tile>;
        auto meta = make_kernel_meta<MyContract, Problem, Tile>(kCuMaskAny);
        meta.query_hw_attrs      = &Wrapper::query_hw_attrs;
        meta.suggest_launch_axes = nullptr;  // 有运行期参数时填 &Wrapper::suggest_launch_axes
        meta.supports_runtime    = &Wrapper::supports_runtime;
        meta.launch              = &Wrapper::launch;
        reg.register_kernel(std::move(meta));
    }
}

void register_my_kernels(KernelRegistry& reg) {
    register_one_tile<ProblemSpec<6, 5120, 2304>, MyTileSpec<16, 128, 128>>(reg);
    // ...把其他候选分块也列在这里
}

}  // namespace deep_gemm::mega
```

### 1.3 接到总注册表、启动入口和 `setup.py`

1. **在 `csrc/megamoe/core/mega_moe_registry.cpp` 里调一次注册**：在 `KernelRegistry::instance()` 初始化时调用你的 `register_my_kernels(registry)`，保证程序一启动就能查到这些核。
2. **让原来的 C++ 启动入口支持可选的 `(kernel_handle, launch_config)` 参数**：
   - 如果 Python 传进来的 `kernel_handle >= 0`：直接调 `KernelRegistry::instance().launch(kernel_handle, args, launch_config, num_sms, stream)`；
   - 如果 `kernel_handle == -1`（没命中表，或者离线调优正在测基准）：**照旧走你原来的 C++ 默认选核逻辑**（也可以用 `registry.resolve_by_hash(DefaultTile::kSpecHash, ...)` 查默认核）。
3. **把新 `.cu` 文件加到 `setup.py`**：在 `_get_megamoe_extension()` 里把新文件加进 `mega_sources`（按现有的 `DG_MEGA_BUILD_*` 开关控制）。

---

## 第 2 步：在 Python 里接上查表器

修改 `deepgemm/mega/mega_moe.py` 中对应精度的 3 处代码（注意只改你自己的精度分支，不要动其它精度）：

### 2.1 权重打包时打上布局标签（防止权重和 Buffer 不配套）

```python
from .tune import resolve_init_contract, stamp_weight_layout, verify_weight_layout

contract = resolve_init_contract(quant_mode="你的精度", num_max_tokens_per_rank=...)
# 打包完权重后，给张量贴个小标签
stamp_weight_layout(l1_packed, contract.weight_layout)
stamp_weight_layout(l2_packed, contract.weight_layout)
```

### 2.2 在 `SymmBuffer.__init__` 里建一次查表器

只在初始化时查一次磁盘 JSON 并把结果缓存到内存里，后面每次推理都是纯内存查表，几乎零开销：

```python
if mode == "你的精度" and hasattr(_C, "list_mega_moe_kernels"):
    arch, num_cus = detect_device_arch_and_cus()
    contract = resolve_init_contract(
        quant_mode="你的精度",
        transport=peer_memory_mode,
        arch=arch,
        num_cus=num_cus,
        num_topk=num_topk,
        hidden=hidden,
        intermediate_hidden=intermediate_hidden,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
    )
    kernel_metas = _C.list_mega_moe_kernels(
        act_dtype, weight_dtype, contract.weight_layout, contract.buffer_layout,
        num_topk, hidden, intermediate_hidden, epr, num_ranks, num_cus,
    )
    self.dispatcher = MegaMoeDispatcher(
        arch=arch,
        num_cus=num_cus,
        contract=contract,
        num_experts=num_experts,
        num_ranks=num_ranks,
        num_topk=num_topk,
        hidden=hidden,
        intermediate_hidden=intermediate_hidden,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        pool_tokens=pool_tokens,           # 如果你的核对 pool_tokens 整除 BM 有要求，把实际值传进来
        ring_pool_tokens=ring_pool_tokens,
        kernel_metas=kernel_metas,
        build_launch_config=_C.build_mega_moe_launch_config,
        rank_idx=group.rank(),
    )
```

> 顺手检查一下 `deepgemm/mega/tune/dispatcher.py` 里的 `_launch_is_supported`：如果你的核对运行期参数有特殊限制，在这里加一条判断，避免配置文件里的非法参数把备选核挡住。

### 2.3 在 Forward 入口按优先级选核

给你的 Python 启动函数加一个可选参数 `tactic: Optional[MoeTactic] = None`（默认 `None`，不影响现有调用方）：

```python
dispatcher = getattr(sym_buffer, "dispatcher", None)
if dispatcher is not None:
    verify_weight_layout(l1_weights, dispatcher.contract.weight_layout, "l1_weights")
    verify_weight_layout(l2_weights, dispatcher.contract.weight_layout, "l2_weights")

# 优先级：环境变量强制指定 > 外部显式传入的 tactic（离线调优用） > 查配置表 > C++ 默认
if dispatcher is not None and dispatcher.has_env_override:
    selected = dispatcher.select(num_tokens, tokens_all_ranks)
elif tactic is not None:
    selected = tactic
elif dispatcher is not None:
    selected = dispatcher.select(num_tokens, tokens_all_ranks)
else:
    selected = None

if selected is not None and selected.kernel_handle >= 0:
    _C.my_mega_moe(..., selected.kernel_handle, selected.launch_config)
else:
    _C.my_mega_moe(...)  # 走原来的 C++ 默认逻辑
```

另外，如果你希望 `python3 -m deepgemm.mega.tune inspect --mode 你的精度` 也能用，在 `deepgemm/mega/tune/__main__.py` 的 `_DEFAULT_CONTRACTS` 里加一行默认映射即可。

---

## 第 3 步：写一个离线测速适配器

### 3.1 在 `op_test/mega_tune/runners.py` 里补一个 Runner 类

继承 `MegaMoeRunner`，实现 6 个方法，最后注册到 `RUNNER_TYPES["你的精度"] = MyRunner`：

- `contract_meta(transport)`：返回当前精度的 `quant_mode`、`transport`、`weight_layout`、`buffer_layout` 字典。
- `build_symm_buffer(...)`：调用 `megamoe.get_symm_buffer_for_mega_moe(...)` 创建 Buffer。
- `alloc_and_pack_weights(...)`：用固定随机种子生成测试权重并打包，返回 `(原始权重, 打包后权重)`。
- `compute_reference(...)`：用纯 PyTorch（`dist.all_gather` + 本地专家计算 + `dist.reduce_scatter`）算出标准参考输出，**不要依赖 `deep_ep` 或 `rocshmem`**，省显存且多卡更稳。
- `preprocess(...)`：调用你的预处理函数。
- `launch(..., tactic)`：把 `tactic` 透传给你的算子（当 `tactic.kernel_handle == -1` 时会自动跑你的 C++ 默认逻辑，作为测速对比基准）。

### 3.2 在 `op_test/mega_tune/cases/` 里写一个场景 YAML

例如 `op_test/mega_tune/cases/my_cases.yml`：

```yaml
quant_mode: w8a8_fp8
transport: ipc
cases:
  - name: v41_ep8
    num_experts: 384
    num_ranks: 8
    num_topk: 6
    hidden: 5120
    intermediate_hidden: 2304
    tokens: [1, 2, 4, 8, 16, 32, 64, 128, 256]
```

写完这两步，就可以直接用 [README.md](README.md) 里的 `driver.py` 跑全套测速并自动生成 JSON 配置表了。

> **如果同一个精度有多种内存/权重布局**（比如小 Token 用 Decode 布局、大 Token 用 Unified 布局）：把不同布局的测速结果写进同一份 CSV，跑 `aggregate_configs.py` 时会自动算出切换拐点并生成 `init_policy_CU<cu>.json`，线上 `resolve_init_contract` 会自动读取。

---

## 第 4 步：发版精简编译配置与自测清单

1. **保护默认兜底核不被裁掉**：把你 C++ 默认兜底核的名字（用 `inspect` 看到的 `Kernel ID`）加到 `csrc/megamoe/codegen_aot_whitelist.py` 的 `BUILTIN_SAFE_FALLBACK_IDS` 元组里。
2. **如果新增了新的命名规则/枚举**：同步更新 `csrc/megamoe/codegen_aot_whitelist.py` 里的解析表，并在 `op_test/mega_tune/tests/test_kernel_descriptor_bijection.cpp` 里加上对应规格，保证 Python 和 C++ 算出的 64 位哈希完全一致。

### 提交前按这 5 条检查一遍

1. **老路径零影响**：未接入调优的其他精度原有测试照常通过。
2. **框架单测全绿**：跑通 [README.md](README.md) 里的 C++ 命名单测和 `test_tune_framework.py`。
3. **`inspect` 正常**：`python3 -m deepgemm.mega.tune inspect --mode 你的精度 ...` 能看到你登记的所有候选核和查表结果。
4. **调优报告合理**：用 `driver.py` 跑完后看 `tune_report.md`，确认没有精度报错，选出来的核确实不比 C++ 默认慢。
5. **两种编译模式都通过**：分别用 `DG_MEGA_BUILD_MODE=tune_full` 和 `DG_MEGA_BUILD_MODE=release_pruned` 编译，确认精简模式下没用到的核确实被裁掉了，且你的端到端精度测试依然通过。
