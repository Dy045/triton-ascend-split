# DynamicCVPipeline 新增顶层 Pass 专题：Outer Main Loop 调度链与 TCB 复用保护

> 覆盖 main-dev 新增的 4 个顶层组件及其支撑文件：
>
> - [`NormalizeOuterLoop.cpp`](../../third_party/ascend/lib/DynamicCVPipeline/NormalizeOuterLoop.cpp)（175 行）＋ [`OuterEventLoop.cpp`](../../third_party/ascend/lib/DynamicCVPipeline/OuterEventLoop.cpp)（593 行）
> - [`JointOuterInnerLoops.cpp`](../../third_party/ascend/lib/DynamicCVPipeline/JointOuterInnerLoops.cpp)（850 行）
> - [`ProtectTcbReuse.cpp`](../../third_party/ascend/lib/DynamicCVPipeline/ProtectTcbReuse.cpp)＋ `ProtectTcbReuse/{ProtectVFtcbResuse, ProtectSTtcbResuse, Utils}.cpp`（约 480 行）
> - [`Common/TcbPoolUtils.cpp`](../../third_party/ascend/lib/DynamicCVPipeline/Common/TcbPoolUtils.cpp)（179 行）
>
> 流水线位置：
> - `NormalizeOuterLoop`：`addPasses` 中 StandardizeOp 之后（仅 `ssbuffer.enable_outer_main_loop` 请求时）；
> - `ProtectTcbReuse`：`AnalyzeDataFlow` 之后、`AllocMultiCache` 之前（所有模式）；
> - `OuterEventLoop` / `JointOuterInnerLoops`：被 `NormalizeOuterLoop` 与 `AddControlFlowCondition` 阶段调用（库函数，非独立注册 Pass）。

---

## 一、NormalizeOuterLoop：把用户指定的外层循环规范化为调度域

### 1.1 请求与发现

用户通过模块属性 `ssbuffer.enable_outer_main_loop` 请求外层流水化。`AddDynamicCVPipeline` 读取后（`removeAttr` 消费），在 StandardizeOp 之后插入 `NormalizeOuterLoopPass(discoverMainLoop=true)`。

`discoverMainLoop` 分支（`selectOuterLoops`）：**在 module 的克隆副本上跑一遍 `OpClassifier`**，用 `SplitIf::walkMainLoop` 找出"含 matmul 的最内层循环"，再取其**直接父循环**作为外层候选；用 `IRMapping` 把身份映射回原 module，打 `ssbuffer.outer_main_loop`（`kOuterMainLoopHint`）提示属性。-- 在克隆副本上跑分类器，避免污染真实 IR，也避免"为找循环而改写 IR"。

### 1.2 适用性筛选

```cpp
// 只有"内部嵌套循环同时含 CUBE 与 Vector 计算"的外层循环才值得走外层流水：
// 单层循环 / 纯 CUBE / 纯 VECTOR 的外层循环保持普通 DynamicCV 实现。
static bool hasMixedCVInnerLoop(scf::ForOp outer);
```

命中提示属性的外层循环逐个 `analyzeNest(outer)`：

- 直接内层 `scf.for` **最多两个**，不允许更深的嵌套循环；
- 内层循环不允许再带 `kOuterMainLoopHint`（禁止嵌套外层请求）；
- 内层循环必须 `lower = 0`、`step = 1`（可静态展开的规整循环）。

任一条件不满足 → `emitError` + `ERRCODE_IGNORED`（**显式请求不能静默降级**）。

### 1.3 计划生成与改写

```cpp
struct OuterEventLoopPlan {
  scf::ForOp outer;
  SmallVector<scf::ForOp, 2> inner;
  SmallVector<SmallVector<Operation *>, 3> segments;   // 事件分段
  SmallVector<SmallVector<Operation *>, 2> boundSlices; // 边界切片
  SmallVector<Value> carried;                          // 事件间携带值
  OwningOpRef<scf::ForOp> serialFallback;              // 无法成对时保留的串行嵌套
  static FailureOr<OuterEventLoopPlan> analyze(scf::ForOp outer, ArrayRef<scf::ForOp> inner);
  void rewrite();
};
```

- **两个内层循环**时先尝试事务性合并 `tryJoinSparseInnerLoops`（见第三节），失败则回退为普通嵌套（移除 hint，不破坏原 body）；
- **`serialFallback`（串行兜底）**：当 CUBE 累加器必须"每个任务只在一个事件内"完成时，保留原嵌套作为兜底；此时把 `BufferCountManager` 的**跨核缓冲数强制设为 1**（合并后的 CUBE 阶段会让多个 matmul 的输出同时存活，必须收紧跨核槽位）；
- 成功改写后给 module 打 `ssbuffer.outer_main_loop`（无值 UnitAttr）——后续 `MarkMainLoop` / `SeparateCVScope` / `SplitDataflow` / `ComputeBlockOpt` / `AddControlFlowCondition` 全部据此切换 outer 分支。

### 1.4 事件循环基础设施：`OuterEventLoop.cpp`

| 函数 | 作用 |
|---|---|
| `createOuterEventGuard(builder, loc, condition, previous, emit)` | 构造外层事件守卫 `scf.if`：条件为 true 时执行 `emit`（真实事件），否则 yield `previous`（空事件保持状态） |
| `isOuterEventScalarControl(root, readsMemory, allowLoops)` | 判定"标量事件控制"：只允许纯标量 op 与**只读元数据 load**，禁止读 payload 存储 / volatile flag；计数预扫允许带结构化循环 |
| `OuterEventLoopPlan::analyze` / `rewrite` | 分段、绑定切片、携带值分析与最终 IR 改写 |

**事件循环语义**：外层循环的每次迭代是一个"逻辑事件"，事件可以是"空"（不执行载荷）但**必须推进状态与信用**——这也是 `SplittedIfWrapSsbufIf` 在 outer 模式跳过包装的原因。

---

## 二、JointOuterInnerLoops：内外层联动与安全合并

### 2.1 事务性合并：`tryJoinSparseInnerLoops`

当一个外层循环下有**两个**内层循环（典型：partial/full 两路 attention），若二者可以安全合并为一个，则外层每个事件内只跑一个合并循环，减少事件粒度与跨核交互。合并是**事务性**的：任何一步失败都保留原始 body。

### 2.2 关键安全检查

| 函数 | 作用 |
|---|---|
| `canCrossBranch(type)` / `isScalarOrAddress(type)` | 判断类型能否跨分支携带（标量/地址允许，张量不行） |
| `analyzeScalarPrefix(suffix, ...)` | 只允许拆分**连续的前缀标量段**；不允许为了合并把元数据读提升到 mask copy / 张量 op 之前 |
| `isClosedLoadSuffix(ops, body)` | load 后缀留在原位置的前提：所有写都落在后缀内分配的 scratch、scratch（含别名）不外逃、只有 tensor 结果可以外逃 |
| `analyzeSharedInit(lhs, rhs, ...)` | 共享 matmul 的 C（累加器）分析：**matmul 的 C 不允许进入 VECTOR scf.if 结果**；外部已有相同 SSA 值则无需 select，否则只允许"等价、私有、纯零 fill"在共享 CUBE matmul 旁物化一次 |
| `sameMappedPureOp(lhs, rhs, ...)` | 两个分支的 op 只有在其分支局部操作数已成**相同 SSA 值**时才可共享；比较用临时映射，失败不污染真实映射 |
| `sinkPairedAccumulatorScale(loops)` | 把行 scale 跨 PV 下沉（携带"未缩放累加器"而非完整缩放结果），保持两个 FP op 及其操作数顺序，对称应用到两个循环 |
| `hoistReadyMatmuls(loop)` | 把**独立的 tensor matmul** 按源序前移聚到一起，使其 VECTOR 消费者落在同一阶段；只移动纯 SSA 生产者 |

### 2.3 合并的收益

- 外层事件从"两个循环两次交互"变成"一个循环一次交互"，事件开销减半；
- 两个内层循环的 matmul 聚在一起后，VECTOR 消费者同阶段，L0C→UB 的中间结果可复用；
- scale 下沉后跨 PV 携带的数据量从"完整缩放累加器"降为"行 scale"，减少跨阶段搬运。

---

## 三、ProtectTcbReuse：TCB 复用保护

### 3.1 问题

紧耦合缓冲（TCB，`hivm.tightly_coupled_buffer<N>` 标记的 UB alloc）会被多个 useState 复用。在 CV 流水线里存在两个危险窗口：

1. **Vector 计算之后**：主循环前的 VF（Vector 计算）产出的数据还在 TCB 里，而循环内的首次 TCB 复用可能立即覆盖它；
2. **输出 store 之后**：主循环后的输出 store 从 TCB 读数据写 GM，若后续 TCB 复用先发生，store 读到被覆盖的数据。

### 3.2 结构

```cpp
// ProtectTcbReusePass 主编排：依次跑两个子 Pass
pipeline.addPass(createProtectVFtcbResusePass());   // protect-vf-tcb-reuse
pipeline.addPass(createProtectSTtcbResusePass());   // protect-st-tcb-reuse
if (failed(runPipeline(...))) { /* 只打日志，不 fallback */ }
```

两个子 Pass 共用 `ProtectTcbReuse/Utils.cpp` 的 `protectTcbReuse(module, protectionName, pipe, predicate)`：

| 步骤（Utils） | 作用 |
|---|---|
| `getCore(mainLoop)` | 读主循环所在 scope 的核型 |
| `findCandidateMainLoop` / `findCandidateMainLoops` | 找"有前置计算/后置 store 窗口"的主循环对 |
| `computeOffsets`（`FailureOr<SmallVector<int64_t>>`） | 计算保护同步所需的偏移（TCB 大小/对齐相关） |
| `insertSynchronization(module, plans, ...)` | 在危险窗口插入 PIPE_V / PIPE_S 同步，阻止 TCB 提前复用 |
| `skipProtection(module, name, ...)` | **保护是可选的**：不满足条件时保持 IR 不变，让动态 CV 继续（打印跳过原因） |

- `ProtectVFtcbResusePass`：`hasVFBeforeMainLoop(outerLoop, firstMainLoop)` —— 外层循环体内、第一个主循环之前存在 `isTensorComputeOp`（VF 计算）才需要保护；
- `ProtectSTtcbResusePass`：`isGM` / `isOutputStore`（限定本流水阶段支持的写回形态，未知 store 形态不建立候选）/ `hasTwoStoresAfterMainLoops` —— 主循环之后有两个输出 store 才需要保护。

### 3.3 设计取舍

- **失败不 fallback**：保护是"性能正确性的补丁"，插入失败只意味着少一层保护（动态 CV 仍会保守同步），不应让整条流水线回退；`skipProtection` 明确记录跳过原因；
- **两个子 Pass 分开**：VF 窗口与 ST 窗口的同步 pipe / 偏移计算不同，分开便于独立调试与灰度。

---

## 四、TcbPoolUtils：下游能力开关

流水线成功后，`AddDynamicCVPipeline` 用两个静态校验决定下游属性：

```cpp
// 全模块恰有一对 CUBE/Vector scope，各带两条匹配的 ping-pong UB TCB 队列
// （同一调度 if、同一调度循环、两条队列的 id 集合相同）→ hivm.dynamic_plan
bool canEnableDynamicPlan(ModuleOp module);

// CUBE scope 内同一循环的两个 GM load 任务，其条件互为"任务计数器"判据
// （一个测另一个的调度 if 最后一个结果：更新后的迭代计数器）→ hivm.load_buffer_pool
bool canEnableLoadBufferPool(ModuleOp module);
```

- `getTcbSchedulingIf(buffer, scopeOp)`：沿别名链（view-like / memory_space_cast / to_tensor）找到拥有该 TCB 全部使用的**唯一** ssbuffer.if；
- `canEnableDynamicPlan` 还要求：每个 scope 恰好 4 个 UB TCB、分属 2 个调度组、每组恰好 2 个、两 queue 集合一致且同属一个调度循环；
- `canEnableLoadBufferPool` 用 `testsTaskCounter`：条件为 `sge(counter, ...)` 且比较的是调度 if 的**最后一个结果**（更新后的迭代计数器），或 And/Or 组合中任一分支满足。

**意义**：把"多缓冲流水已成立且有 ping-pong 队列"这一事实显式传给后端——后端可放心启用 TCB ping-pong 与 GM 加载缓冲池；任一校验不满足就不置位，保守走普通路径。

---

## 五、面试要点

1. **为什么外层流水化要用"克隆 module 跑 OpClassifier"来发现主循环？**
   主循环的定义依赖 OpClassifier 的分类结果（哪些 op 是 CUBE/VECTOR、哪层循环含 matmul），而 NormalizeOuterLoop 在真实 IR 上运行时分类还没发生。在克隆副本上跑一遍分类器 + `walkMainLoop`，只把"选中的外层循环身份"经 IRMapping 带回，既拿到准确选择，又不在真实 IR 上留下分类副产物。

2. **`hasMixedCVInnerLoop` 为什么是外层流水的必要条件？**
   外层流水化的收益来自"外层每轮之间也有 CUBE/Vector 交互可重叠"。如果内层循环只有单一核型（纯 CUBE/纯 VECTOR），外层流水化只会增加空事件开销而没有跨核重叠空间——这类 kernel 用普通 DynamicCV（内层流水）更优。

3. **"显式请求不能静默降级"体现在哪？**
   三处：`MarkMainLoop` 发现残留 `outer_main_loop` 提示未规范化 → 报错 IGNORED；`NormalizeOuterLoop` 嵌套不满足约束 → 报错 IGNORED；`SplittedIfWrapSsbufIf` 在 outer 事件循环内跳过包装而不是"假装包装"。用户显式开了 outer 模式，任何不满足都应暴露而不是悄悄退回内层语义。

4. **`tryJoinSparseInnerLoops` 为什么必须事务性？**
   合并会改动两个内层循环的 body（前缀标量拆分、共享 matmul 的 C 物化、scale 下沉）。任何一步的安全性证明失败，都必须回到原始 body——半合并状态既不能跑合并语义，也不满足原嵌套语义。事务性保证"合并要么完整成立、要么零改动"。

5. **为什么 matmul 的 C 不能作为 VECTOR scf.if 的结果？**
   C 是 CUBE 的 L0C 累加器语义载体；若通过 VECTOR 分支的 scf.if 结果携带，会引入一次 VECTOR 侧的存储汇合（L0C→UB），既多余又可能打断 FIXPIPE 通路。`analyzeSharedInit` 只允许"外部已有相同值（无需 select）"或"等价私有纯零 fill 在共享 CUBE matmul 旁物化一次"。

6. **TCB 复用保护的同步是在防什么具体时序？**
   防"消费者还没读完 TCB，生产者已经把它复用为下一轮输出"。两个窗口分别对应：主循环前的 VF 计算（cycle 内首次分配 TCB 前必须等 VF 完成）、主循环后的输出 store（store 完成前不能复用该 TCB）。插入的同步把"TCB 生命周期"从隐式约定变成显式顺序。

7. **为什么 TCB 保护失败不 fallback？**
   保护本身是保守增强：即使不插同步，动态 CV 的运行时同步（SSBuffer 计数/flag）仍能保证正确性，只是可能多等或少重叠。让"保护插入失败"直接回退整条流水线是过度惩罚；`skipProtection` 记录原因、继续调度是更合理的取舍。

8. **`canEnableDynamicPlan` 为什么要求"两个 scope 的 TCB 队列集合完全相同"？**
   ping-pong 队列的配对前提是 CUBE 与 Vector 两侧对同一组 TCB id 做轮换——一侧写第 k 份、另一侧读第 k 份。若两边的 id 集合不一致（多一个/少一个/不同 id），轮换语义就无法对齐，动态 plan 会踩踏。这一校验把"配对正确"静态证明后才把开关交给后端。
