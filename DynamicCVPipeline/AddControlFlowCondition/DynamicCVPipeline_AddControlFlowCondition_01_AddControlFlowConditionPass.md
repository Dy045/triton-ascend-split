# DynamicCVPipeline 主 Pass 专题：控制流条件注入（01）

> 覆盖 `AddControlFlowConditionPass`（[AddDynamicCVPipeline.cpp](../../../third_party/ascend/lib/DynamicCVPipeline/AddDynamicCVPipeline.cpp) L83）
>
> 源码文件：
> - [`AddControlFlowCondition.cpp`](../../../third_party/ascend/lib/DynamicCVPipeline/AddControlFlowCondition.cpp)（编排主 Pass）
> - [`CloneOps.cpp`](../../../third_party/ascend/lib/DynamicCVPipeline/AddControlFlowCondition/CloneOps.cpp)（Step 0：块内 op 去共享）
> - [`ProcessArgs.cpp`](../../../third_party/ascend/lib/DynamicCVPipeline/AddControlFlowCondition/ProcessArgs.cpp)（Step 1：共享 iter_arg 拆分）
> - [`CreateIfOps.cpp`](../../../third_party/ascend/lib/DynamicCVPipeline/AddControlFlowCondition/CreateIfOps.cpp)（Step 2：每 block 建 if）
> - [`InitDependentMap.cpp`](../../../third_party/ascend/lib/DynamicCVPipeline/AddControlFlowCondition/InitDependentMap.cpp)（Step 3：依赖映射 + if DAG）
> - [`UpdateLoopOps.cpp`](../../../third_party/ascend/lib/DynamicCVPipeline/AddControlFlowCondition/UpdateLoopOps.cpp)（Step 4：扩展循环 iter_arg）
> - [`UpdateConditionInfo.cpp`](../../../third_party/ascend/lib/DynamicCVPipeline/AddControlFlowCondition/UpdateConditionInfo.cpp)（Step 5：构造 if 条件，main-dev 新 preload 方案）
> - [`UpdateLoopIterTimes.cpp`](../../../third_party/ascend/lib/DynamicCVPipeline/AddControlFlowCondition/UpdateLoopIterTimes.cpp)（Step 6：扩展迭代次数）
> - [`SplittedIfWrapSsbufIf.cpp`](../../../third_party/ascend/lib/DynamicCVPipeline/AddControlFlowCondition/SplittedIfWrapSsbufIf.cpp)（Step 7：用 splitted_if 条件包装 ssbuffer.if）
> - [`ProcessLoopInvariantRead.cpp`](../../../third_party/ascend/lib/DynamicCVPipeline/AddControlFlowCondition/ProcessLoopInvariantRead.cpp)（Step 8，main-dev 新增：循环不变量 V→C 读等待下沉）
> - `CrossCorePattern.cpp` / `OuterEventSchedule.cpp`（main-dev 新增：跨核模式分析与外层事件调度后处理）
> - `UpdateConditionInfoLegacy.cpp` / `UpdateLoopIterTimesLegacy.cpp` / `UpdateLoopOpsLegacy.cpp`（main-dev：上游旧实现原样保留，供 legacy kernel 使用）
>
> 流水线位置：`AllocMultiCache`（L82）之后、`SeparateMemoryFromCompute`（L84）之前。此时多缓冲已分配、轮询结构已注入，本 Pass 把"缓冲是否可用"的**轮询条件**真正落地为 `scf.if` 上的可执行表达式，并打通 CUBE/Vector 两侧的流水线握手。

---

## 一、这个专题在做什么

`AllocMultiCache` 分配了 N 块缓冲、在每个 block 的运算外包了一层 `scf.if %true`（恒真占位），但此刻**所有 if 的条件都还是 `true`**，多缓冲轮换只是"形式上"的——producer 不会因为缓冲满而等待，consumer 也不会因为数据未到而阻塞。整个流水线随时可能踩踏缓冲。

`AddControlFlowCondition` 的职责就是**把占位 if 变成真正的同步控制流**：

1. **去共享**：保证每个 block 拥有独立的 op 和独立的状态变量（不共享），这是"每个 block 单独控流"的前提；
2. **建 if**：每个 block 一个 `scf.if`，全部运算包进 then 分支，else 分支用 loop iter_arg 作默认值兜底；
3. **建依赖**：从 `ssbuffer.cross_deps` / `ssbuffer.intra_deps` 属性还原依赖图，构建 if 块 DAG，检测循环，收集 `flowOpt` 流水线重叠候选；
4. **扩展循环**：给主循环追加三类 extra iter_arg——**block 计数器**（跟踪每 block 当前迭代）、**核内依赖计数**（跟踪每依赖组缓冲占用）、**tensor iter_arg 计数**（跟踪跨迭代张量依赖）；`PIPE_S` 核间同步（flag 15）在 main-dev 移入新 `UpdateConditionInfo` 的 preload 方案中统一插入；
5. **算条件**：main-dev 分两条路径——
   - **新 preload 方案**（默认）：以**计算块**为粒度分配 SSBuffer 计数槽（`BlockCounterSlot`，base 24B、stride 8B，Vector 侧双份 +1024），构建块级跨核边（`CrossCoreBlockEdge`），并给出 preload 就绪条件（同核更高层块之间的计数比较）；
   - **Legacy 方案**（黑名单 kernel / outer main loop 模式）：复用上游旧实现（`UpdateConditionInfoLegacy.cpp`），逐依赖边计数 + `flowOpt` 放松；
6. **扩迭代**：按依赖距离计算所需缓冲数，扩展 for 循环迭代次数（新实现 735 行，旧实现保留为 `UpdateLoopIterTimesLegacy.cpp`）；
7. **包装 splitted_if**：把 splitted_if 的条件提升、用它的条件新建外层 if 把 ssbuffer.if 包进 then 分支（outer 事件循环内跳过——空事件也必须走一遍 ready/credit 协议）；
8. **不变量读下沉（Step 8，main-dev 新增）**：`ProcessLoopInvariantReadPass` 把循环不变的 Vector→Cube 读等待下沉到循环内第一个消费点，减少每轮无谓等待；
9. **outer 模式后处理**：成功后依次执行 `issueOuterProducerBeforeWait`、`sinkOuterScoreMultiplication`、`selectOuterRowSeeds`、`sinkOuterTilePublication`（见 10 篇）。

**方案选择**（main-dev）：

```cpp
const bool useLegacyConditions =
    !enableNormalPreload || CVPipeline::hasOuterMainLoop(module);
// enableNormalPreload = !blacklisted（14 个 legacy kernel 见 3.3）
```

即：黑名单 kernel 或 outer main loop 模式 → Legacy 三件套（`UpdateLoopOpsPassLegacy` + `UpdateConditionInfoPassLegacy` + `UpdateLoopIterTimesPassLegacy`）；其余 kernel → 新三件套。任意失败统一 fallback（`ERRCODE_FAILED`）。

---

## 二、关键背景概念

| 概念 | 说明 |
|---|---|
| `ControlFlowConditionInfo` | 全局共享状态（`AddControlFlowCondition.h`）：跨核/核内依赖映射、块计数索引、条件索引、if DAG、flowOpt 对、tensor 迭代依赖等，由主 Pass 创建并指针传给各子 Pass |
| `kIf`（`ssbuffer.if`） | `CreateIfOps` 给每个 block_id 生成的 if 标记，值为 block_id；此后所有依赖分析都以"if 块"为单位 |
| `kBlockId`（`ssbuffer.block_id`） | 块 id，标明每个 op 属于哪个 compute block，是块归属的权威属性 |
| `kClone`（`ssbuffer.clone`） | 克隆 op 标记，值为被克隆的原始 block_id，供 `cleanupClonedOps` 识别克隆产生的冗余 op |
| `kArg`（`ssbuffer.arg`）/ `kWhileArg` | 标记由共享 arg 克隆而来的计算链，标明源 arg 索引，供调试与一致性校验 |
| `IfBlockDAG` | 块级有向无环图：`producerIf -> consumerIf`，边带 `IfBlockDepKind`（CrossCore/IntraCore），用于检测循环与收集 flowOpt 候选 |
| `FlowOpt` | DAG 深度遍历：起点（入度 0）出发 DFS，深度为 3 的节点与起点构成 `flowOptIfOpPairs[target]=source` 重叠对；只有 `crossCoreBufferCount > CROSS_CORE_BUFFER_COUNT_THRESHOLD` 且 `intraCoreBufferCount > INTRA_CORE_BUFFER_COUNT_THRESHOLD` 才启用 |
| `PIPE_S` / `kPipeSFlagId=15` | 流水线预留同步 flag id（15），`UpdateLoopOps` 给主循环插入 `sync_block_wait/set` 对，保证 CUBE/Vector 流水线启动前对齐 |
| `kVectorFirst` | 主循环上的属性，决定 PIPE_S 的 wait/set 位置：vector_first 时 Vector 侧先启动，CUBE 侧循环外 SET、循环内 WAIT/SET |
| `BlockCounter` | 每个 block_id 对应一个 loop iter_arg（for 用 lowerBound 初值，while 用独立 `constant 0`），跟踪本 block 当前迭代次数 |
| `blockCounters` / `cntArgs` | `info->blockCounters[loopOp]` = 计数器在 iter_arg 中的索引列表；`info->cntArgs[ifOp]` = 该 if 用到的计数器 iter_arg |
| `innerDepConds` | 核内依赖计数变量索引列表，`UpdateConditionInfo` 据此把依赖组映射到 loop iter_arg |
| `tensorIterArgDepsMap` | 记录 tensor 型 iter_arg 的跨迭代依赖：`TensorIterArgIfOpRelation{iterArg, producer, consumers}` |
| `tensorIterArgIndicesMap` | 每个 tensor iter_arg 消费 if 对应的新 iter_arg 索引列表（一 consumer 一计数变量） |
| `VarUpdateType` | 控制变量更新类型：`DEC`（输入消费后 -1）、`INC`（输出生产后 +1），then 分支 yield 前施加 |
| `whileBlockArgMap` | while 专用：`whileOp -> block_id -> {new_arg_idx: old_arg_idx}`，把 before 区 condition 依赖的 per-block 参数映射到 after 区新 arg |
| `SSBuffer` | 核间共享内存缓冲（地址空间基址 + 偏移）：Vector 0 从地址 0 开始、Vector 1 从 1024 开始，每组间隔 4 字节存 i32 计数 |
| `VECTOR_SSBUF_OFFSET=1024` / `VALUE_SSBUF_OFFSET=4` | Vector 1 的 SSBuffer 基址偏移 1024；每个计数槽间隔 4 字节 |
| 缓冲因子 | `requiredBuffers = consumer_idx - producer_idx + 1`（跨核 runFirst 时再 -1）；最终 `new_iter = ceil(iter * requiredBuffers / x) + ifCount`，其中 `x = producerOps.size()` |
| 分数交叉相乘 | 比较 `requiredBuffers/x` 与 `max/maxX` 用 `requiredBuffers * maxX > max * x`，避免浮点精度问题 |
| `CROSS_CORE_BUFFER_COUNT_THRESHOLD` / `INTRA_CORE_BUFFER_COUNT_THRESHOLD` | 缓冲数阈值，超过才收集 flowOpt 对（InitDependentMap L749-L750） |
| `ERRCODE_FAILED` / `ERRCODE_IGNORED` | fallback 错误码：条件构造失败 → FAILED；DAG 有环（如 flowOpt 与跨核依赖成环）→ IGNORED |

---

## 三、逐行讲解

### 3.1 前置校验：verifyControlFlowPrerequisites（AddControlFlowCondition.cpp L48-L66）

```cpp
static LogicalResult verifyControlFlowPrerequisites(ModuleOp module) {
  // Check if scopeOp has ssbuffer.skip
  bool hasSkipAttr = false;
  module.walk([&](Operation *op) {
    auto scopeOp = dyn_cast<scope::ScopeOp>(op);
    if (!scopeOp) return;
    if (scopeOp->hasAttr("ssbuffer.skip")) {
      hasSkipAttr = true;
    }
  });
  if (hasSkipAttr) {
    LDBG("scopeOp has ssbuffer.skip, skip processing.");
    return failure();
  }
  return success();
}
```

**要点**：遍历 module 找 `scope::ScopeOp`，只要任意 scope 打了 `ssbuffer.skip` 就整体跳过。这是与 `AnalyzeDataFlow` 类似的"能力检查"入口——某些 kernel 由前序 Pass 判定不适合 CV 流水线。

### 3.2 主编排：runOnOperation（L68-L146）

```cpp
void AddControlFlowConditionPass::runOnOperation() {
  ModuleOp module = getOperation();

  if (CVPipeline::hasFallbackAttr(module)) {
    return;
  }
  ...
  if (failed(verifyControlFlowPrerequisites(module))) {
    return;
  }

  PassManager pm(&getContext(), module.getOperationName());
  ControlFlowConditionInfo info;

  // Step0: Clone ops in vector/cube to ensure that each block_id has its own
  // ops without sharing
  pm.addPass(createCloneOpsPass());
  // Step1: Process shared iter_args in for ops to eliminate arg sharing across
  // block_ids
  std::unique_ptr<ProcessArgsPass> processArgsPass(new ProcessArgsPass());
  processArgsPass->setConditionInfo(&info);
  pm.addPass(std::move(processArgsPass));
  // Step2: Create if ops based on block_id
  ...
  // === main-dev：方案选择 ===
  constexpr llvm::StringLiteral legacyKernel[] = {
      "_sdpa_infer_kernel", "fwd_kernel", "parallel_nsa_compression_bwd_kernel_dkv",
      "kernel_sda_bwd_q_up", "itc07_tp7_iterarg_c_user_v", "chunkwise_bwd_kernel_dhg",
      "chunk_kda_bwd_kernel_intra", "paged_decode_fd_kernel",
      "chunk_gated_delta_rule_fwd_kernel_h_blockdim64", "merge_fwd_bwd_kernel",
      "_swa_bwd_dq_kernel", "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64",
      "chunk_gated_delta_rule_fwd_h_blockdim128_fused", "_swa_bwd_dkdv_kernel",
  };
  bool blacklisted = /* 扫描 func 名是否命中 legacyKernel */;
  unsigned mainLoopCount = 0;
  const bool corePairMainLoop = hasCorePairMainLoop(module, mainLoopCount);
  const unsigned mainLoopPairs = countCorePairMainLoops(module);
  const CrossCorePattern pattern = analyzeCrossCorePattern(module);   // 仅报告，不再门控
  const bool enableNormalPreload = !blacklisted;
  const bool useLegacyConditions =
      !enableNormalPreload || CVPipeline::hasOuterMainLoop(module);

  if (useLegacyConditions) {
    // Step4/5/6：上游旧实现（逐依赖边计数 + flowOpt）
    pm.addPass(UpdateLoopOpsPassLegacy);
    pm.addPass(UpdateConditionInfoPassLegacy);
    pm.addPass(UpdateLoopIterTimesPassLegacy);
  } else {
    // Step4/5/6：新实现（块级计数 + preload 方案）
    pm.addPass(UpdateLoopOpsPass);              // 扩展循环 iter_arg（不再插 PIPE_S）
    pm.addPass(UpdateConditionInfoPass);        // 块级 SSBuffer 计数槽 + preload 条件 + PIPE_S
    pm.addPass(UpdateLoopIterTimesPass);        // 迭代次数扩展（新实现）
  }

  // Step7: Use the splitted_if condition to wrap each ssbuffer.if.
  pm.addPass(SplittedIfWrapSsbufIfPass);

  // Step8（main-dev 新增）：循环不变量 V→C 读等待下沉到首个循环内消费点
  pm.addPass(createProcessLoopInvariantReadPass());

  if (failed(runPipeline(pm, module))) {
    CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_FAILED);
  } else if (CVPipeline::hasOuterMainLoop(module)) {
    // outer 模式后处理
    issueOuterProducerBeforeWait(module);
    sinkOuterScoreMultiplication(module);
    selectOuterRowSeeds(module);
    sinkOuterTilePublication(module);
  }
}
```

**要点**：
- **`ControlFlowConditionInfo info` 是跨子 Pass 的共享内存**：主 Pass 创建局部对象，用 `setConditionInfo(&info)` 指针传给需要它的子 Pass（`CloneOps` 不需要）。所有依赖映射、计数器索引在子 Pass 之间流动；main-dev 新增 `blockCounterSlots` / `crossCoreBlockEdges` / `preloadVectorBlocks` / `preloadCubeBlocks` 等字段（见 07 篇）；
- **先检查 fallback 短路**：上游已回退则直接 return，避免在坏 IR 上继续改；
- **统一兜底**：任意子 Pass 失败，`runPipeline` 返回 failure，置 `ERRCODE_FAILED`；
- **`hasCorePairMainLoop` / `countCorePairMainLoops`**：新 preload 方案要求"每核一个 main loop、成对同 id"（CUBE/Vector 锁步）；`analyzeCrossCorePattern` 只用于诊断打印（`pattern.shape`/`pipelines`/`entries`），不再决定方案选择。

### 3.3 legacyKernel 特判与方案选择（AddControlFlowCondition.cpp L388-L500）

```cpp
constexpr llvm::StringLiteral legacyKernel[] = {
    "_sdpa_infer_kernel",
    "fwd_kernel",
    "parallel_nsa_compression_bwd_kernel_dkv",
    "kernel_sda_bwd_q_up",
    "itc07_tp7_iterarg_c_user_v",
    "chunkwise_bwd_kernel_dhg",
    "chunk_kda_bwd_kernel_intra",
    "paged_decode_fd_kernel",
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
    "merge_fwd_bwd_kernel",
    "_swa_bwd_dq_kernel",
    "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64",
    "chunk_gated_delta_rule_fwd_h_blockdim128_fused",
    "_swa_bwd_dkdv_kernel",
};
```

**要点**：

- 黑名单由 1 个扩到 **14 个**：这些都是"上游旧实现验证过、新 preload 方案尚未覆盖"的 kernel 形态；
- `useLegacyConditions = !enableNormalPreload || hasOuterMainLoop(module)`：outer main loop 调度建立在旧条件方案（静态序号调度 + 原生 credit 握手）之上，新 preload 方案不建模它，因此 outer 模式一律走 Legacy；
- **Legacy 三件套是旧实现原样搬迁**（`UpdateLoopOpsLegacy.cpp` 743 行 / `UpdateConditionInfoLegacy.cpp` 2129 行 / `UpdateLoopIterTimesLegacy.cpp` 1388 行），保证黑名单 kernel 行为与上游完全一致；新实现独立演进，互不影响。

---

## 四、流程总结

### 4.1 子 Pass 的流水（main-dev：方案选择 + Step8）

```
AddControlFlowConditionPass
  ├─ 预分析：verifyControlFlowPrerequisites / legacyKernel 黑名单（14 个）
  │         / hasCorePairMainLoop / countCorePairMainLoops / analyzeCrossCorePattern（仅诊断）
  ├─ 方案选择：useLegacyConditions = 黑名单 || hasOuterMainLoop(module)
  │
  ├─► Step0: CloneOps               每个 block 克隆先前 block 的 op（反向遍历）
  │         ├─► validateBlockIdsConsecutive   校验 block_id 连续无交错
  │         ├─► cloneOpsInMainLoop            反向克隆 + 拓扑排序
  │         ├─► cleanupClonedOpsInMainLoop    删除克隆产生的冗余 op（CUBE 走 memgraph 规则）
  │         └─► validateClonedOpsInVector     Vector 主循环禁止残留 tensor 型克隆
  ├─► Step1: ProcessArgs            拆分跨 block 共享的 iter_arg
  │         ├─► updateIndependentCondsInWhileBlocks  while 的 condition 依赖链按 block 克隆
  │         ├─► processSharedIterArgs         共享 arg → 每个非 owner block 一个独立新 arg
  │         └─► processOuterEventControl（main-dev）outer 事件状态机整体克隆（不逐 arg 克隆）
  ├─► Step2: CreateIfOps            每个 block 一个 scf.if（%true 占位）
  ├─► Step3: InitDependentMap       kCrossCoreDeps/kIntraDeps 属性 → 依赖映射 + DAG
  │         └─► detectCycle 有环 → ERRCODE_IGNORED；collectFlowOptIfOpPairs 深度=3
  ├─► Step4/5/6：二选一
  │    ├─ 新方案（默认）
  │    │   ├─ UpdateLoopOps：追加 block 计数器 / 核内依赖计数 / tensor iter_arg（不再插 PIPE_S）
  │    │   ├─ UpdateConditionInfo：块级 SSBuffer 计数槽（base 24/stride 8/Vector 双份）
  │    │   │     + CrossCoreBlockEdge 块级跨核边 + preload 就绪条件 + PIPE_S（flag 15）
  │    │   └─ UpdateLoopIterTimes：迭代次数扩展（新实现 735 行）
  │    └─ Legacy 方案（黑名单 / outer 模式）
  │        ├─ UpdateLoopOpsLegacy：旧扩展 + PIPE_S 插入
  │        ├─ UpdateConditionInfoLegacy：逐依赖边计数 + flowOpt
  │        └─ UpdateLoopIterTimesLegacy：旧迭代扩展
  ├─► Step7: SplittedIfWrapSsbufIf   用 splitted_if 条件包装 ssbuffer.if
  │         └─ outer 事件循环内跳过（空事件也要走 ready/credit 协议）
  └─► Step8: ProcessLoopInvariantRead（main-dev 新增）
            └─ 循环不变 Vector→Cube 读等待下沉到循环内第一个消费点
  └─ outer 模式后处理（成功后）：issueOuterProducerBeforeWait → sinkOuterScoreMultiplication
            → selectOuterRowSeeds → sinkOuterTilePublication
```

### 4.2 与前后 Pass 的协作

- **前置依赖**：`AllocMultiCache`（L82）注入的 `kCrossCoreDeps`/`kIntraDeps`/`kIntraBuffer`、`ComputeBlockOpt` 打的 `kMainLoop`/`kBlockId`、`SplitDataflow` 打的传输与 flag；
- **产出**：每个 if 带真实同步条件（SSBuffer/iter_arg 计数）、主循环带 block 计数器与 PIPE_S 同步、迭代次数已扩展、for/while 的 yield/condition 已更新；
- **后置**：`SeparateMemoryFromCompute`（L84）分离访存计算，`RemoveSsbufAttr`（L85）清理所有 `ssbuffer.*` 属性（包括本 Pass 打的 `kIf`/`kArg`/`kClone` 等）。

---

## 五、面试要点

1. **AddControlFlowCondition 的目标是什么？** `AllocMultiCache` 只分配了多缓冲、打了占位 `if %true`；本 Pass 把这些占位 if 变成可执行的同步条件（基于计数），并保证 CUBE/Vector 两侧流水线启动对齐（PIPE_S），最后按依赖距离扩展迭代次数，使依赖有足够缓冲空间。

2. **为什么拆成 7 个子 Pass？** 依赖链严格线性：先**去共享**（CloneOps）才能安全地按 block 拆分状态；再**拆 arg**（ProcessArgs）让每个 block 状态独立；再**建 if 骨架**（CreateIfOps）提供块级控制点；再**建依赖图**（InitDependentMap）指导后续；再**扩展循环**（UpdateLoopOps）提供计数器变量；再**算条件**（UpdateConditionInfo）真正落表达式；再**扩迭代**（UpdateLoopIterTimes）保证缓冲充足；最后**包装 splitted_if**（SplittedIfWrapSsbufIf）把分裂块与多缓冲轮询合并为一个迭代分派 if。每个子 Pass 职责单一，失败可独立 fallback。

3. **为什么必须先 CloneOps 去共享？** 多缓冲轮换的前提是"每个 block 看到的是自己那份数据"。如果 op 被多个 block 共享，同一 op 的结果被多个 if 复用，计数器增减就会互相污染。反向克隆（从最后一个 block 开始）后每个 block 有独立 op 副本，才能独立控流。

4. **for 和 while 的处理差异在哪？** for 有归纳变量且循环次数静态已知：计数器初值用 lowerBound，条件用 `counter < upperBound`，迭代扩展直接改 upperBound；while 无归纳变量：计数器用独立 `constant 0`，condition 依赖的 iter_arg 要按 block 克隆到 after 区（`whileBlockArgMap`），条件表达式用 `buildWhileCounterCondition` 从 before 区 def-chain 克隆重映射。**for 是"静态扩展"，while 是"动态条件重写"**。

5. **核间 vs 核内条件为什么用不同计数器？** 核间依赖跨 CUBE/Vector 两个核，无法共享同一 loop 的 iter_arg，所以用**共享内存 SSBuffer 计数槽**（每依赖组一个，Vector 0/1 不同地址段，volatile load/store）；核内依赖在同一 loop 内，直接用 **loop iter_arg** 计数即可，省去访存。tensor 迭代依赖介于两者之间——同 loop 内但跨迭代，用一个 iter_arg 标记该迭代是否已消费/生产。

6. **SSBuffer 计数怎么保证线程安全/可见性？** load/store 都打 `kMemrefExtVolatile`（volatile）标记，防止编译器重排；两个 Vector 核用不同地址段（0- vs 1024+）天然隔离；每次迭代 then 分支末尾统一更新（输入 -1、输出 +1），保证"读时是旧值、写后是新值"。

7. **为什么需要 if DAG 和 flowOpt？** 依赖图能检测非法循环（producer 在 consumer 之后则无法排流水 → IGNORED）；flowOpt 在缓冲充足时把距离为 3 的 producer→consumer 对开启**更深的重叠**（`counter >= upperBound || counter >= lower + step*opt_num` 条件），进一步压缩流水线气泡。

8. **迭代次数为什么是 `ceil(iter * requiredBuffers / x) + ifCount`？** producer 有 `x` 个缓冲（producerOps.size()），依赖距离需要 `requiredBuffers = consumer_idx - producer_idx + 1` 块缓冲；迭代数放大 `requiredBuffers/x` 倍并向上取整，最后 `+ifCount` 是给每个 block 的 if 占用一拍的缓冲余量。用分数交叉相乘比较 `requiredBuffers/x` 避免浮点精度。

9. **整个 Pass 的 fallback 策略？** 每个子 Pass 内部失败即 `setFallbackAttr(ERRCODE_FAILED)`；DAG 有环置 `ERRCODE_IGNORED`（与 FAILED 区分：IGNORED 表示"不做流水线也正确，只是没优化"）。主 Pass 入口与子 Pass 都先检查 `hasFallbackAttr` 短路，保证幂等。

10. **为什么需要 SplittedIfWrapSsbufIf（Step7）？** `SplitIfByBlockId` 依据 block_id 把 if 拆成多个 `kSplittedIf`（分裂块），而 `AllocMultiCache` 又为每个传输依赖注入 `ssbuffer.if`（多缓冲轮询）。两者本是一体却被拆成了**两个独立 if**，导致同一个块内既有"分裂分派"又有"缓冲轮询"两层条件。本 Step 用 splitted_if 的条件新建外层 if 把 ssbuffer.if 包进 then，再展开原 splitted_if——最终一个块只剩**一个**迭代分派 if（外层分裂条件）+ 内部多缓冲轮询，语义对齐"分裂后的块共享同一循环迭代条件"。

11. **main-dev 为什么同时保留两套 Step4/5/6 实现？**
    新 preload 方案（块级 SSBuffer 计数槽 + 块级跨核边 + preload 就绪条件 + PIPE_S 内聚）在多数 kernel 上同步更少、握手更轻；但 14 个 legacy kernel 与 outer main loop 模式依赖旧方案的逐依赖边计数与静态序号语义。整套旧实现原样搬到 `*Legacy.cpp`，按 kernel 黑名单 / outer 标志严格二选一：新方案独立演进不影响存量，旧方案行为与上游逐位一致，出问题可灰度回退。

12. **Step8 `ProcessLoopInvariantRead` 为什么要专门做？**
    循环不变量（每轮相同的 Vector→Cube 读）如果在循环前就 wait 一次，看似"提前"，实际会让 CUBE 在每轮都重复等待一个本可只等一次的数据；若等待放在循环体开头，又会阻塞后续本可并行的块。该 Step 把这类等待**下沉到循环内第一个真正消费它的点**：既保留"只等一次"的语义（值已在循环外就绪），又不在循环入口制造无谓的同步屏障。
