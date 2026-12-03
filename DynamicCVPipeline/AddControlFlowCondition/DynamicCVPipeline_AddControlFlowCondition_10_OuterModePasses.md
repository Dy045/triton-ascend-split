# DynamicCVPipeline 主 Pass 专题：AddControlFlowCondition 子专题 10 —— Outer 模式新增 Pass（CrossCorePattern / ProcessLoopInvariantRead / OuterEventSchedule）

> 覆盖 main-dev 新增的三个组件（前两个为 Pass/分析，第三个同时是 Pass 后处理入口）
>
> 源码文件：
> - [`CrossCorePattern.cpp`](../../../third_party/ascend/lib/DynamicCVPipeline/AddControlFlowCondition/CrossCorePattern.cpp)（755 行，分析）
> - [`ProcessLoopInvariantRead.cpp`](../../../third_party/ascend/lib/DynamicCVPipeline/AddControlFlowCondition/ProcessLoopInvariantRead.cpp)（393 行，Step 8 Pass）
> - [`OuterEventSchedule.cpp`](../../../third_party/ascend/lib/DynamicCVPipeline/AddControlFlowCondition/OuterEventSchedule.cpp)（688 行，outer 事件静态调度 + 后处理）
>
> 流水线位置：
> - `CrossCorePattern`：`AddControlFlowConditionPass::runOnOperation` 预分析阶段（仅诊断/报告，不再门控方案选择）；
> - `ProcessLoopInvariantRead`：Step 8（Step7 SplittedIfWrapSsbufIf 之后、所有模式都执行）；
> - `OuterEventSchedule`：outer 模式成功后处理（`issueOuterProducerBeforeWait`）。

---

## 一、CrossCorePattern：跨核依赖图形状分析

### 1.1 目的

把 module 中所有 `ssbuffer.crossCoreDeps` 属性还原成"**计算块级**的跨核依赖图"，并归类成若干已知形状。它回答："这个 kernel 的流水线长什么样？有几条独立流水线？入口块几个？"

```cpp
enum class CrossCoreShape {
  None,             // 未建模的形状
  LinearChain,      // 4~5 块线性链：mla / paged decode
  TwoChains,        // 两条 4 块链，无共享块/缓冲
  ShortChain,       // 3 块线性链：hstu attention
  Tree,             // 6~7 块树（可分叉/汇合）：nsa compression backward
  ShortChainForest, // 4 条 3 块链的森林：flex attention backward
};

struct CrossCorePattern {
  unsigned pipelines = 0;  // 独立流水线数
  unsigned entries = 0;    // 入口块数（无上游的块；merge 有两个入口）
  CrossCoreShape shape = CrossCoreShape::None;
};

CrossCorePattern analyzeCrossCorePattern(ModuleOp module, unsigned chainLength = 4);
```

### 1.2 实现要点

| 概念 | 说明 |
|---|---|
| `BlockNode`（scope + block_id） | 块身份 = 所在 scope + block_id（block id 只在 scope 内唯一） |
| `collectCrossCoreGroups` | 解析 `[group, role, group, role, ...]` 扁平属性（role 1=producer、0=consumer），一个 op 可属多组 |
| `collectMainLoopBlocks` | 只分析主循环体内、参与条件计算的块（与 `CreateIfOps` 一一对应） |
| 边与链 | 跨核边 = (消费方向, 紧耦合缓冲集合)；链 = 块序列 + 沿途缓冲；**双缓冲**链 `chainLength` 个块对应 `2*(chainLength-1)` 个 TCB |
| 形状校验 | 线性链长度、树的边数/块数上界、森林的链数/缓冲数都有硬性校验（如树 `n` 块最多 `n-1` 个方向、每方向至少一个 transfer） |

### 1.3 使用方式（main-dev 变化）

```cpp
const CrossCorePattern pattern = analyzeCrossCorePattern(module);
const bool patternMatched = pattern.shape != CrossCoreShape::None;
// The pattern is only reported below, it does not gate the choice of the
// control flow scheme any more.
```

- 旧版（`main` 分支）曾用 pattern 决定是否启用新方案；main-dev 改为**只诊断打印**（`pipelines`/`entries`/`shape`），方案选择只由 legacy 黑名单与 outer 标志决定；
- `mainLoopsMatched` 保留：`LinearChain/ShortChain/Tree` 要求"每核一对 main loop"（`corePairMainLoop`），`TwoChains/ShortChainForest` 要求 `mainLoopPairs == 2`——这是 preload 方案的**适用性自检**（不满足时新方案内部会保守处理/回退），但与方案选择解耦。

---

## 二、ProcessLoopInvariantRead：循环不变量 V→C 读等待下沉（Step 8）

### 2.1 问题

Vector→Cube 的读（cbuf copy + `sync_block_set`）如果是**循环不变量**（每轮读同一份数据），会产生这样的 IR：

```
loop 外： producer(copy) + sync_block_set
loop 头：  sync_block_wait        ← 等一次即可
loop 内：  ... 第一次真正消费 receive 值的 op ...
```

旧版 wait 放在循环头（block head）：每轮迭代都执行 wait。虽然 flag 已经 set、wait 立即返回，但它仍是**同步屏障**：wait 之后的块在流水线调度上被视为"依赖同步点"，阻塞了本可与循环前段并行的其它块。

### 2.2 做法

头文件注释已给出完整规则：

```
Pattern:  VECTOR producer 的 cbuf copy 与 sync_block_set 在循环外；
          匹配的 sync_block_wait 也在循环外（block head）；
          consumer（第一个真正读接收值的 op）在循环内。
移动条件：接收链每一步都恰好一个 user；否则插入点有歧义，保持原位。
单 producer token 必须恰好消费一次 → wait 重新发两份：
  1. 零迭代兜底：循环前，条件为"循环入口条件取反"；
  2. 真实 wait：consumer 之前，条件为 blockCounter == blockCounterInit
     （即该消费块第一次执行）。
```

关键函数：

| 函数 | 作用 |
|---|---|
| `getMainLoop(scopeOp)` | 从 scope 找到所属主循环（`scf.while`） |
| `findReceiveTensor(anchor)` / `findConsumerInLoop(receive, loop)` | 沿接收链找到循环内第一个真正消费的 op |
| `getBlockCounter(ifOp, ...)` | 取消费块的 block 计数器（判断"第一次执行"） |
| `buildLoopIsEmptyCondition` | 构造"循环零迭代"条件（入口条件取反） |
| `findMatchingSet(sets, ...)` | 配对同一 flag 的 set（保证 wait 仍对应原 producer token） |
| `processCubeScope` | 单个 CUBE scope 的改写主流程（wait 拆两份 + 条件构造） |

### 2.3 收益

- **循环入口不再有同步屏障**：wait 只在真正需要值的消费点前生效（且仅首轮），流水线前段可以提前执行；
- **零迭代不变式**：循环一次都不执行时，循环前的兜底 wait 仍消费 producer token，flag 计数不会泄漏；
- **语义等价**：只有"接收链全单 user"才移动，否则保持原位——不猜插入点。

---

## 三、OuterEventSchedule：外层事件静态调度与后处理

### 3.1 静态调度证明：`inferOuterEventStaticSchedule`

```cpp
// Prove a one-event-per-sweep schedule before adding scalar readiness checks.
FailureOr<OuterEventStaticSchedule>
inferOuterEventStaticSchedule(ArrayRef<Operation *> loops,
                              const ControlFlowConditionInfo &info);
```

- **Side / Edge / offset 求解**：把每个 scope 侧的"生产者/消费者事件"建成有向边；`solveOffsets(count, edges)` 求解每个 actor 在 sweep 中的发射序号 k（`II*k + offset`）——PIPE_S 顺序中靠前的 actor 在本 sweep 发布，靠后的推到下一 sweep；
- **`addCarryEdges`**：补充跨 sweep 的 carry 边（事件序号回绕）；
- **`hasNativeCreditProtocol`**：校验每条跨核边都有 transfer pass 生成的原生协议（每槽一个 data signal + 一个 reverse credit，一个 seed + 一个 drain）——**只有所有边都满足**才把标量 sweep grants 合并成组，否则逐事件发 grant（保守）。

### 3.2 信用分发：`groupOuterEventSweepGrants`

```cpp
LogicalResult groupOuterEventSweepGrants(scf::ForOp loop);
```

把同一 sweep 内需要发放的标量 grant 合并成组（减少标量事件数量），前提是 `inferOuterEventStaticSchedule` 已证明"一 sweep 一事件"的静态调度成立。

### 3.3 生产者提前发射：`issueOuterProducerBeforeWait`

```cpp
bool canIssueProducerBeforeWait(scf::IfOp stage);
bool collectProducerControl(Value value, scf::ForOp loop, Operation *wait, ...);
void issueOuterProducerBeforeWait(ModuleOp module);
```

- **机会**：事件守卫 `scf.if` 里的生产者若其输入在 wait 之前就已就绪（`canIssueProducerBeforeWait` 校验控制链：只依赖标量、不越过同步），可以**把生产者的发射提前到 wait 之前**，把"等 token → 生产"变成"先生产 → 再等 token"，隐藏同步延迟；
- **安全**：`collectProducerControl` 收集生产者的控制依赖，确认不依赖 wait 之后的状态；不满足就保持原顺序。

### 3.4 三个后处理辅助（在 `AddControlFlowCondition` 成功后执行）

| 函数 | 作用 |
|---|---|
| `sinkOuterScoreMultiplication` | 外层 VECTOR payload 里的整块 `mulf`（score 缩放，rank-2、结果非空）若同时喂给 then/else 两个互斥分支且其中一个分支有 reduction，则**分别克隆到两个分支开头**并删除原 op——让后端把 score 缩放与 mask/select/reduce 融合 |
| `selectOuterRowSeeds` | 行 recurrence 初始化（then 分支只含 empty/constant/fill 的纯初始化 if）改写成 `select(splat(condition), seed, previous)`——避免每次事件都做 tensor 存储汇合，select 保持位精确 |
| `sinkOuterTilePublication` | 分支结果只被"wait → copy(L1) → set"三件套消费时，把三件套**克隆进分支内部**（then/else 各一份）——省掉一次 UB→UB 的 if 存储汇合拷贝，直接从生产分支发布 packed tile |

三者都只在 `isOuterVectorPayload`（outer 事件循环内、VECTOR scope）成立时动作，且要求"分支互斥、结果单链消费、无其它结果引用"等严格前提。

---

## 四、算法流程总结

```
CrossCorePattern（预分析，只报告）
└─ analyzeCrossCorePattern
   ├─ collectCrossCoreGroups：属性 → 组（producer/consumer）
   ├─ collectMainLoopBlocks：只取主循环体内块
   ├─ 建块级边（消费方向 + TCB 集合）→ 链/树/森林识别
   └─ 输出 {pipelines, entries, shape}；shape 不参与方案选择

ProcessLoopInvariantRead（Step 8，所有模式）
└─ 对每个 CUBE scope：
   ├─ 找"循环外 producer+set / 循环头 wait / 循环内首消费"模式
   ├─ 接收链每步必须单 user，否则跳过
   ├─ wait 拆两份：零迭代兜底（循环前，入口条件取反）
   │               + 真实 wait（消费点前，blockCounter == init）
   └─ 不改 producer token 数量（仍恰好消费一次）

OuterEventSchedule（outer 模式）
├─ inferOuterEventStaticSchedule：Side/Edge + solveOffsets + carry 边
├─ groupOuterEventSweepGrants：原生 credit 协议齐全才合并 grant
├─ issueOuterProducerBeforeWait：生产者发射可提前的移到 wait 前
└─ 后处理：sinkOuterScoreMultiplication / selectOuterRowSeeds / sinkOuterTilePublication
```

---

## 五、面试要点

1. **CrossCorePattern 为什么从"方案门控"退化为"只诊断"？**
   pattern 只描述**图拓扑**，而方案适用性还取决于 main loop 是否成对、block id 是否合法、标量依赖是否可重物化等众多结构条件。用 pattern 直接决定方案会在"形状匹配但细节不满足"时误判；main-dev 改为 pattern 只打印、新方案内部自行校验与回退，决策更稳。

2. **`ProcessLoopInvariantRead` 为什么要把 wait 拆成两份？**
   同步 token（set 产生的 credit）必须**恰好消费一次**。wait 从循环头移到循环内后：循环执行至少一次时，真实 wait 在首轮消费；循环零迭代时，谁消费？因此额外在循环前放一个"入口条件取反"的兜底 wait——两个分支互斥，合计恰好一次。

3. **真实 wait 为什么用 `blockCounter == blockCounterInit` 作为条件？**
   wait 移到消费点前不能每轮都执行（每轮执行就会多消费 token）。消费块的 block 计数器在首次执行时等于初值；以它为条件，保证 wait 只在该块**第一次**执行时发生——既消费了 token，又不重复等待。

4. **`issueOuterProducerBeforeWait` 的合法性依据是什么？**
   生产者的控制依赖必须全部在 wait 之前可满足（纯标量、不读取 wait 之后才更新的状态）。`canIssueProducerBeforeWait` / `collectProducerControl` 收集并检查这条链；任何一环依赖 wait 后的数据就放弃提前——提前发射只是调度机会，不能改变数据依赖语义。

5. **`sinkOuterTilePublication` 省掉的是哪一次拷贝？**
   `scf.if` 的结果在循环里被 wait/copy(L1)/set 三件套消费时，IR 默认要在 if 出口做一次"UB 存储汇合"（then/else 各自 yield，结果落到同一 buffer），再 copy 到 L1——多一次 UB→UB 拷贝。把三件套克隆进两个分支后，packed tile 直接从生产分支 copy 到 L1，汇合拷贝消失；代价是代码体积（三件套两份），但前提是结果只被这三件套消费，不会复制真实计算。

6. **为什么这些 outer 后处理都要求"分支互斥 + 单链消费"？**
   它们本质都是"把 op 搬进/搬出 `scf.if` 分支"的改写。只有保证结果的所有使用者都在各自分支内（互斥）、且没有其它结果被引用，才能保证搬运后语义等价；否则一个使用者在分支外，就不得不保留汇合值，改写反而引入额外拷贝或类型不一致。
