# DynamicCVPipeline 主 Pass 专题：ComputeBlockOpt 子专题 08 —— MergeParallelVectorBlock / MergeOuterVectorBlock（新增合并 Pass）

> 覆盖 main-dev 新增的两个合并子 Pass 及配套的 `ReorderOuterEventCarryPass`
>
> 源码文件：
> - [`MergeParallelVectorBlockPass.cpp`](../../../third_party/ascend/lib/DynamicCVPipeline/ComputeBlockOpt/MergeParallelVectorBlockPass.cpp)（251 行）
> - [`MergeOuterVectorBlockPass.cpp`](../../../third_party/ascend/lib/DynamicCVPipeline/ComputeBlockOpt/MergeOuterVectorBlockPass.cpp)（692 行，含 `ReorderOuterEventCarryPass` 实现）
>
> 流水线位置：`ComputeBlockOptPass` —— `MergeParallelVectorBlock` 紧随 `MergeComputeBlock`；`MergeOuterVectorBlock` 在 `SplitIfByBlockId` 之后、`RelocateMemrefDecl` 之前（仅 `hasOuterMainLoop(module)` 时插入）。
>
> 姐妹篇：[`ComputeBlockOptPass（01）`](./DynamicCVPipeline_ComputeBlockOpt_01_ComputeBlockOptPass.md)、[`BlockMerge 总览（04）`](./DynamicCVPipeline_ComputeBlockOpt_04_BlockMerge.md)

---

## 一、MergeParallelVectorBlockPass：并行前驱并入 elementwise 块

### 1.1 解决什么问题

典型注意力/归一化 kernel 在 `scf.for` 体里会出现这样的分块形态：

```
A（独立 VECTOR 块，无前驱）──┐
C（独立 CUBE 块，无前驱） ───┴→ B（纯 elementwise VECTOR 块，只依赖 A、C）
```

`A` 只是为 `B` 准备一个向量操作数（如 scale/掩码/常量派生）。若 `A` 与 `B` 分属两个流水级，`A` 的结果要跨块传输（多一次 UB 往返 + 一个流水级气泡）。把 `A` 并入 `B` 后，两者同块同流水级，结果不落地。

### 1.2 匹配：`findStagePairs`

```cpp
// B 的判定：
//   1. VECTOR_ONLY 且所有 op 都是 isTensorComputeOp + Elementwise trait
//   2. getSsaBlockDeps(B) 恰好 2 个块依赖
//   3. 依赖恰为一个 VECTOR_ONLY（A）+ 一个 CUBE_ONLY（C），多一个/类型重复都不匹配
//   4. A、C 自身无块内前驱（getSsaBlockDeps 为空）
//   5. A、C 的块消费者只有 B（isOnlyUsedBy；自身内部使用与 loop yield 忽略）
llvm::SmallVector<StagePair> findStagePairs(Block *body);
// 返回 {A, B} 对（producerId = A，elementwiseId = B）
```

`collectBodyBlocks` 只收集**顶层 op**（嵌套 region op 归到其外层顶层 op），跨层引用通过 `getAncestorInBlock` 归位——保证块依赖是"顶层粒度"的，不会被 region 内部细节干扰。

### 1.3 合并：`processFor`

```cpp
if (pairs.size() != 1) return;                    // 多个 stage pair 时保守放弃
auto opsToUnify = bm.getOpsByBlockId(bId);
if (willCreateCycle(opsToUnify, memGraph, vectorProducer, bm)) return;
for (Operation *op : opsToUnify)
  bm.updateBlockId(op, vectorProducer);           // B 并入 A
```

**设计取舍**：

- **只改 block_id、不动物理顺序**：合并后由外层编排的 `ReorderOpsByBlockIdPass` 统一重排；
- **"每循环恰一个 stage pair"**：多个 pair 同时合并会改变块间拓扑（A1→B1、A2→B2 合并后可能形成新的交叉依赖），保守限制为单对，保证一次合并只影响局部；
- **不合并 C**：C 是 CUBE 块，与 VECTOR 块合并跨核，语义不同（CUBE 块作为 B 的前驱保留，继续承担 matmul）。

---

## 二、MergeOuterVectorBlockPass：外层事件循环的 VECTOR 块合并

### 2.1 适用前提

仅在 `hasOuterMainLoop(module)`（模块带 `ssbuffer.outer_main_loop`）时由 `ComputeBlockOptPass` 插入。作用对象是**显式事件循环**（`scf.for` 带 `ssbuffer.outer_event_control_count`，或零 iter_arg 的循环），把在事件循环体内**无环**的 VECTOR 张量依赖链合并成更少的调度组。

普通循环携带域不参与（`getNumRegionIterArgs() != 0 && !hasAttr(kOuterEventControlCount)` 直接返回），循环体内含嵌套循环也跳过（point-wise 化简只对单层循环体成立）。

### 2.2 块图构建：`buildGraph`

- **Group**：按 `ssbuffer.block_id` 聚合顶层 op（同 id 归一组），记录 `roots` 与 `vector` 标志；
- **vector 标志的判定（保守）**：组内每个 root 必须同时满足
  - `getOpBlockId(id) > 0`；
  - 不是围栏（`containsFence`：未知内存效果、嵌套未知效果、显式同步 op 都是围栏）；
  - `isVectorBlockRoot`：VECTOR_ONLY 的简单 op / 控制流；或者是一个"纯 VECTOR 守卫 if"（结果全 VECTOR、内部只有 label/占位/标量读、无 CUBE 嵌套）；
  - 没有混合 id 的嵌套 op（`SplitIfByBlockId` 已保证 region 同质，若发现不一致则整组降级为不可并）。
- **边**：`DependencyHelper::forEachSource` 沿 SSA + 别名内存依赖找源，映射到源 op 所在组；**围栏 op 额外与全组建立顺序边**（fence 之后的组都依赖它、它依赖之前的所有组）——保证保守顺序不被合并破坏。

### 2.3 候选与合并：`collectCandidates` / `mergeLoop`

```cpp
// 候选：source 组 → target 组，要求
//   1. target 也是 vector 组；
//   2. 边元素多者优先（按 tensor 元素数 stable_sort）；
//   3. 合并 source→target 后全图仍无环（Graph::acyclic 做"收缩后"整图拓扑验证）
while (true) {
  Graph graph = buildGraph(loop, memory);
  if (!graph.acyclic(0, 0)) return;                 // 原图已有环：放弃
  for (edge : collectCandidates(loop, graph)) {
    if (!graph.acyclic(edge.source, edge.target)) continue;  // 收缩会成环，跳过
    if (任一 side op 在循环外) continue;             // 手写/复用 id 的防御
    合并：bm.updateBlockId(sourceOps, target);
    break;                                          // 一次一对，重建图再试
  }
  if (!merged) {
    if (changed) 按 graph.topologicalOrder 重排循环体内 op;  // 仅合并过才重排
    return;
  }
}
```

**关键设计**：

1. **"收缩后整图验证"**：`Graph::topologicalOrder(source, target)` 先把 source 组代表映射到 target，再对**全图**（包括未标记的标量/内存 op）做拓扑，确保不会出现 `VECTOR → CUBE → VECTOR` 这种"经过第三组形成的隐性环"；
2. **围栏语义**：`containsFence` 识别未知效果与显式同步，围栏组不参与合并，且与前后组保留顺序边；
3. **只在确实发生合并后重排**本循环体（保持每组原 op 顺序、region 结构不动），避免影响无关循环。

### 2.4 事件 recurrence seed 下沉：`sinkEventRecurrenceSeeds`

外层事件循环中，每个任务入口是一个 `scf.if`（条件带 `ssbuffer.outer_event_control`）。它会把"上一任务的 recurrence 值"（如 running max）通过结果转发给后续阶段。如果每个任务都从入口阶段转发旧值，会：

- 占用一个 ring 槽位（多缓冲槽被旧值占住）；
- 让下一任务的前置准备**绑定到上一任务的最终阶段**（串行化）。

`sinkEventRecurrenceSeeds` 在**真正读写 recurrence 的 writer 阶段**重建一个局部 select：

```cpp
// 对 entry if 的每个 VECTOR 张量结果：
//   1. old = else 分支 yield 的循环携带 block arg；
//   2. writer = getLoopCarriedDefOp(old) 的更新 op，其 block 必须是 vector root；
//   3. result 的所有用户都必须落在 writer 的块内；
//   4. 在 writer 块首个用户前插入 scf.if(entry.condition)：
//        then  → 首次执行：yield 局部 fill/empty 克隆的 seed（若 seed 是私有 fill）
//        else  → 非首次：yield old（上一轮值）
//   5. 原 entry 的 else yield 改成 seed（不再读取旧 recurrence）
```

**收益**：旧值不再经过入口阶段转发，入口只负责"分发 seed"；recurrence 的读取和更新都收敛在 writer 阶段，减少一个 ring 槽位与一次跨阶段依赖。

### 2.5 把 task-local GM load 留在 VECTOR：`isTaskLocalGMLoad` / `keepTaskLoadWithMatmul`

外层事件任务里有一种特殊 GM 加载形态：入口 `scf.if` 内 `memref.alloc` + `memref.copy`（源是未注解的 func 参数，即 GM）+ `to_tensor`。若这种加载被合进 CUBE 组，会破坏"每个任务自己的私有加载缓冲"的语义（加载属于任务本地，不属于 CUBE 的共享流水）。

- `isTaskLocalGMLoad`：识别"可选 zero padding + 一次 copy 进私有 alloc + to_tensor"的形态（内存空间尚未分配，只能靠"未注解的 func 参数"判定 GM 源）；
- `keepTaskLoadWithMatmul`：当任务同时包含 matmul 时，把 task-local GM load 的根 op 固定在 VECTOR 组，不参与 VECTOR 合并（保留其任务本地性）。

### 2.6 配套：`ReorderOuterEventCarryPass`

定义在 `ReorderOpsByBlockId.h`、实现在本文件末尾，由 `SplitDataflow` 与 `AnalyzeDataFlow` 的子 pipeline 在 outer 模式下追加调用：

```cpp
void ReorderOuterEventCarryPass::runOnOperation() {
  // 最终、保守的顺序修正：
  // 一个"读旧 carry 值"的 op 必须排在"写事件"的 op 之前。
  // 只在本 pass 的调度域内调整，保证事件循环的 carry 语义不因重排而改变。
}
```

**定位**：`MergeOuterVectorBlockPass` 的合并会改变块内 op 的相对顺序；而外层事件循环对"旧 carry 读取 → 事件写入"的顺序敏感（读旧值必须在写事件前发生）。该 Pass 作为最终防线，在 SplitDataflow / AnalyzeDataFlow 阶段结束前再校正一次顺序。

---

## 三、算法流程总结

```
MergeParallelVectorBlockPass
└─ walk scf.for
   └─ processFor
      ├─ collectBodyBlocks：顶层 op 按 block id 分组
      ├─ findStagePairs：B=纯 elementwise VECTOR，依赖恰为 {A:VECTOR, C:CUBE}
      │                   A/C 无块内前驱、A/C 的块消费者只有 B
      ├─ pairs.size() == 1 才继续
      ├─ willCreateCycle 检查
      └─ B 的 op 全部 updateBlockId → A（只改 id，不动物理顺序）

MergeOuterVectorBlockPass（仅 outer 模式）
└─ walk 显式事件循环（有 kOuterEventControlCount 或零 iter_arg）
   ├─ mergeLoop：循环携带域不参与，嵌套循环跳过
   │  ├─ buildGraph：按 block id 聚合 Group；fence/vector 判定；SSA+内存边 + 围栏顺序边
   │  ├─ collectCandidates：vector→vector 边，按元素数降序
   │  ├─ acyclic(source→target)：收缩后整图拓扑验证（防 V→C→V 隐性环）
   │  ├─ 合并（只改 block id），一次一对，重建图
   │  └─ 无候选时：若合并过，按拓扑序重排循环体
   ├─ sinkEventRecurrenceSeeds：recurrence 旧值读取下沉到 writer 阶段
   └─ keepTaskLoadWithMatmul / isTaskLocalGMLoad：任务本地 GM load 固定 VECTOR

ReorderOuterEventCarryPass（SplitDataflow / AnalyzeDataFlow 子 pipeline 内调用）
└─ 保守修正：读旧 carry 的 op 排在写事件的 op 之前
```

---

## 四、面试要点

1. **`MergeParallelVectorBlock` 与 `MergeComputeBlock` 的定位区别？**
   `MergeComputeBlock` 合并的是"相邻（predV→succV）且贴 CUBE 的 VECTOR 块"，目标是减少 CUBE 周边碎片；`MergeParallelVectorBlock` 处理的是"**并行前驱** A 只喂 B"的场景——A 与 B 在依赖图上不是相邻关系，而是 B 有两个独立前驱（A、CUBE C），把 A 并入 B 减少一条跨块边。前者是"纵向串行合并"，后者是"横向扇入合并"。

2. **为什么要求 B 的依赖恰为 {一个 VECTOR, 一个 CUBE}，且每循环只允许一个 stage pair？**
   依赖恰为两项保证 A 是 B 的**唯一** VECTOR 操作数来源，合并后不会引入第二条跨块数据流；每循环单 pair 限制是因为多对同时合并会改变块间拓扑（A1/B1 合并可能新增 A2→B1 边），可能破坏无环性——保守起见一轮只做一对，交给后续 Reorder + 再分析。

3. **`MergeOuterVectorBlock` 的"收缩后整图验证"解决什么？**
   合并 source→target 等价于把两个节点收缩成一个。只看这两个节点之间的边是不够的：可能存在 `VECTOR(A) → CUBE(C) → VECTOR(B)` 的路径，A 与 B 之间没有直接边，但合并 A、B 后会形成 `C` 的双向依赖（A→C 和 C→B 变成 C→[AB]→C）——隐性成环。`topologicalOrder(source, target)` 在收缩映射下对全图重跑拓扑，能把这种跨组环查出来。

4. **为什么围栏（fence）要单独建顺序边？**
   未知内存效果 op 和显式同步 op 的语义是"必须保持 IR 顺序"。`MemoryDependenceGraph` 只覆盖别名已知的访问，无法表达"未知效果"的排序。把围栏与它之前的所有组、之后的组都连顺序边，等价于把围栏作为全序分割点，合并只能发生在围栏分隔的区间内。

5. **`sinkEventRecurrenceSeeds` 的收益和代价？**
   收益：旧 recurrence 不再经过任务入口转发，少占一个 ring 槽位，下一任务准备不再依赖上一任务末阶段（解串行化）；代价：在 writer 阶段多插入一个带条件的小 `scf.if`（分支内 yield 私有 fill 克隆/旧值），引入少量控制流开销，但被多缓冲的重叠收益覆盖。

6. **为什么 task-local GM load 不能并入 CUBE？**
   这类 load 是任务入口为**本任务私有**分配缓冲并一次性拷贝 GM 数据（后续 to_tensor 供该任务使用）。它没有跨任务复用语义，若并入 CUBE 组，会被 CUBE 的共享缓冲/多缓冲规划当成可复用资源，导致不同任务的数据相互踩踏。固定留在 VECTOR 组，保证"任务本地缓冲"边界。

7. **两个新 Pass 都"只改 block_id、不改物理顺序"，这样安全吗？**
   安全的前提是下游消费者全部按 block id 做依赖分析与调度（不是按 IR 顺序）。`MergeOuterVectorBlock` 在循环内确需顺序时自己调用 `topologicalOrder` 重排；`ReorderOuterEventCarryPass` 则在最末端修正事件 carry 顺序。物理顺序统一交给 `ReorderOpsByBlockIdPass` 收口，避免多个 Pass 各自移动 op 造成属性/顺序不一致。
