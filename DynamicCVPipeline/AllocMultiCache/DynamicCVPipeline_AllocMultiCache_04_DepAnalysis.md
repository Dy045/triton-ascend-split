# DynamicCVPipeline 主 Pass 专题：AllocMultiCache 子专题 04 —— AddMultiBufferInnerScopeDepAnalysis（依赖分析层）

> 覆盖 main-dev 新增的依赖分析模块：核内多缓冲的"依赖发现与预处理"层
>
> 源码文件：
> - 实现：[`AddMultiBufferInnerScopeDepAnalysis.cpp`](../../../third_party/ascend/lib/DynamicCVPipeline/AllocMultiCache/AddMultiBufferInnerScopeDepAnalysis.cpp)（672 行）
> - 头文件：[`AddMultiBufferInnerScopeDepAnalysis.h`](../../../third_party/ascend/include/DynamicCVPipeline/AllocMultiCache/AddMultiBufferInnerScopeDepAnalysis.h)
>
> 流水线位置：`AllocMultiCachePass` → `AddMultiBufferInnerScopePass` 内部，Phase-1/Phase-2 依赖分析的全部实现。
>
> 姐妹篇：[`AllocMultiCachePass（01）`](./DynamicCVPipeline_AllocMultiCache_01_AllocMultiCachePass.md)、[`AddMultiBufferInnerScope（02）`](./DynamicCVPipeline_AllocMultiCache_02_AddMultiBufferInnerScope.md)、[`AddMultiBufferOuterScope（03）`](./DynamicCVPipeline_AllocMultiCache_03_AddMultiBufferOuterScope.md)

---

## 一、这个模块在做什么

`AddMultiBufferInnerScope` 的职责是"给核内跨块 tensor 依赖建多缓冲"。但"哪些值算跨块依赖、依赖的消费方是谁、依赖链是否需要先做局部化改写"这些**分析问题**与"插 alloc / scf.if / 更新 intra_deps"这些**变换问题**耦合在一起时，主文件膨胀到 3000 行、无法独立测试。

main-dev 把分析层抽出为本模块，提供 4 个数据结构与 5 个接口：

| 接口 | 一句话职责 |
|---|---|
| `collectNestedOps(Block*, ops)` | 递归收集 block 及其嵌套 region 的全部 op（pre-order） |
| `getOutermostSsbufferId(op)` | 沿祖先链取最外层 `ssbuffer.id`（同块判定用），无则 -1 |
| `collectInnerBlockInfo(loop, blocks, depValueMap, allOps, i1Found)` | 按 block id 分组 + 收集跨块 tensor 依赖；i1 置位、负 id 返回错误 |
| `buildDepUserMap(blocks, allOps, depValueMap)` | 依赖值 → 消费 op 列表（含多 region op 的 yield 隐式使用） |
| `cloneAllocTensorsInBlocks(...)` | 把 `bufferization.alloc_tensor` 依赖克隆进消费块 |
| `runDepAnalysisAndClone(...)` | Phase-1 总驱动：收集 → fallback 判定 → user map → empty/fill 克隆 → 标量链重物化 |

`InnerBlockInfo{ Value blockId; SmallVector<Operation*> ops; }`：一个块的"身份值"（block id 常量）与该块内的全部 op。

---

## 二、关键算法

### 2.1 跨块 tensor 依赖收集：`collectInnerBlockInfo`

```
输入：主循环（for/while），输出：
  blocks       : blockId Value → InnerBlockInfo{ops}
  depValueMap  : consumer blockId Value → [dep 值]
  allOps       : 全部收集到的 op（pre-order）
  i1Found      : 是否遇到 i1 tensor 依赖（触发上层 fallback）

流程：
1. collectNestedOps(body) 递归收集；
2. 每个 op 取 getOutermostSsbufferId(op)：
   - 负数 → 上游非法，返回 -1；
   - 空（无 id）→ 不属于任何块，跳过；
3. 依据 op 的 block id 归组；
4. 对每个 op 的 operand（及嵌套 region 捕获值）：若定义 op 的块与当前块不同，
   且是 RankedTensorType → 记入 depValueMap[currentBlock]；
   若是 i1 tensor → i1Found = true（值仍不入 map）；
5. 多 region op（scf.if / scf.while / 自定义 region）：额外扫描各 region 的
   scf.yield 操作数，把"yield 里传的跨块 tensor"也记为该 op 的依赖
   （依赖不一定以 operand 形式出现）。
```

**要点**：

- **同块判定用最外层 id**：`scf.if` 的 subview 在 region 内可能带内层 id，但其归属应是 if 本身的块——用祖先链最外层 id 避免误判"跨块"；
- **i1 依赖只标记不收集**：i1 掩码走多缓冲与后端 i1 表达冲突，收集即意味着回退；
- **多 region 支持**：旧版只按直接 operand 收集，`scf.if` 里"yield 传值"的依赖会被漏掉，导致后续 Phase 2 不知道要为它建缓冲。

### 2.2 依赖用户索引：`buildDepUserMap`

```cpp
DenseMap<Value, SmallVector<Operation*>>
buildDepUserMap(blocks, allOps, depValueMap);
```

对 `depValueMap` 中每个依赖值，找出**所有消费它的 op**：

1. 直接 operand 使用；
2. 多 region op 的 yield 使用（依赖值通过 yield 传给 if/while 结果，真正消费在 region 内部或结果用户侧）。

返回的 map 是 Phase-2 `processTensorDependencies` 的"消费者清单"——每个依赖值要按消费者所在块插入各自的 scf.if 保护与索引切换。

### 2.3 tensor 根标量链的重物化：`rematerializeTensorRootedScalarDeps`

**问题场景**（Phase-1 克隆 empty+fill 之后）：

```
块 A： %t = ... tensor 计算 ...
块 B： %s = tensor.extract %t[...]        // 标量依赖，根在张量
       %f = arith.extf %s : f16 -> f32
       %fill = linalg.fill(%f) …           // 消费标量
```

`%s`/`%f` 是**跨块标量依赖**（标量不走 tensor yield 链，无法多缓冲）。若不做处理，Phase-2 会把它当普通 SSA 依赖，导致块 B 的 fill 必须等块 A 的 tensor 完全就绪——多缓冲被标量依赖"短路"。

**做法**：

1. `buildScalarSlice`：从根值出发做 DFS，把"纯标量 op 切片"收集出来（递归遇到 tensor 操作数停止）；
2. 对每个**跨块消费块**，用 `OpBuilder` 在消费块内**重建**该标量切片（`tensor.extract` / `arith.extf` 等在本地重新生成），并把消费者操作数改指向本地副本；
3. 被重建的 tensor 根（`%t`）因此变成消费块的**直接 tensor 依赖**，走正常多缓冲通道。

**收益**：标量依赖被"局部化 + 张量化"，多缓冲能覆盖到根 tensor，同时消费块不再被迫等待整个生产者块。

### 2.4 alloc_tensor 依赖的块内克隆：`cloneAllocTensorsInBlocks`

`bufferization.alloc_tensor` 产出的 tensor 没有 SSA 生产者块归属（它是"分配"而非"计算"），直接当依赖值处理会让缓冲插入点难以确定。做法：把 alloc_tensor **克隆进每个消费块**（`IRMapping` 复制 op），消费块用本地 alloc_tensor 结果——此后它成为块内局部值，正常参与多缓冲包装。

### 2.5 Phase-1 驱动：`runDepAnalysisAndClone`

```cpp
int runDepAnalysisAndClone(MainLoop &mainLoop, OpBuilder &globalBuilder,
                           bool &i1Found, bool &memrefFound,
                           DenseMap<Value, InnerBlockInfo> &blocks,
                           DenseMap<Value, SmallVector<Value>> &depValueMap,
                           SmallVector<Operation *> &allOps,
                           DenseSet<Value> &phase1ClonedDepVals);
```

顺序（每一步失败都返回 -1，由上层统一 fallback）：

1. `collectInnerBlockInfo`（首次）；
2. **memref fallback**：若依赖中出现 memref 类型（Phase-1 的 empty/fill 克隆不处理 memref），置 `memrefFound` 并返回失败；
3. `buildDepUserMap`（首次）；
4. **empty+fill 模式克隆**：对 `isEmptyFillPattern` 命中的依赖（`tensor.empty + linalg.fill` 链，代表"生产者只是初始化一个缓冲"），把 empty/fill 克隆进消费块——消费者本地初始化，避免为"仅初始化"的跨块值建多缓冲；
5. **标量链重物化**（2.3）；
6. 记录 `phase1ClonedDepVal`（被克隆的依赖值），供 Phase-2 `collectBufferValues` 跳过重复插入。

---

## 三、算法流程总结

```
runDepAnalysisAndClone（Phase 1）
├─ collectInnerBlockInfo
│  ├─ collectNestedOps（递归全 op）
│  ├─ getOutermostSsbufferId 归组（负数 → -1）
│  ├─ operand 跨块 tensor → depValueMap
│  ├─ 多 region yield 跨块 tensor → depValueMap
│  └─ i1 tensor → i1Found
├─ memref 依赖 → memrefFound → 失败
├─ buildDepUserMap
├─ empty+fill 模式克隆进消费块 → phase1ClonedDepVals
└─ rematerializeTensorRootedScalarDeps
   ├─ buildScalarSlice（纯标量 DFS，遇 tensor 停）
   └─ 每个跨块消费块重建标量切片 → 根 tensor 变直接依赖

Phase 2（主文件）：
├─ collectInnerBlockInfo（重新收集，含 Phase-1 改写引入的新依赖）
├─ i1Found → 失败；blocks 空 → 失败
├─ 丢弃 clone 引入的 memref 依赖
├─ buildDepUserMap
├─ cloneAllocTensorsInBlocks
├─ insertBuffersBeforeLoop
└─ processTensorDependencies
```

复杂度：`collectNestedOps` 与 `rematerialize` 都是 O(主循环 op 数 × 依赖深度)；`buildDepUserMap` O(依赖值 × 用户数)；重复两遍（Phase-1/Phase-2）是为了让 Phase-1 改写引入的新依赖也被纳入缓冲规划。

---

## 四、面试要点

1. **为什么要把依赖分析拆成独立模块？**
   分析逻辑（收集、归组、用户索引、预处理改写）与变换逻辑（插 alloc/scf.if/更新属性）混在一起时，主文件 3000 行且无法单测。拆分后分析层有 5 个纯接口，输入/输出全部显式（blocks/depValueMap/depUserMap），主文件只按接口消费，改动隔离。

2. **为什么 `getOutermostSsbufferId` 要用"最外层"id 而不是最近 id？**
   多 region op（`scf.if`/`scf.while`）内部 op 可能由 `ScalarClosure` 等改写带上了**内层/别的块的 id**。若按最近 id 判定，if 内部的 op 会被误认为属于另一个块，把"同块内依赖"错判成"跨块依赖"，导致多缓冲被滥建。用祖先链最外层 id，归属与 `SplitIfByBlockId` 的块定义一致。

3. **为什么 i1 tensor 依赖要整体回退？**
   i1（谓词掩码）在后端的表达与 tensor 多缓冲不兼容（i1 通常 packing 到 i8/位域，多缓冲索引切换会破坏谓词语义）。与其在 IR 里做特殊处理，不如在分析到 i1 依赖时直接 `ERRCODE_IGNORED` 回退到标准编译，保证正确性优先。

4. **`rematerializeTensorRootedScalarDeps` 解决什么"短路"问题？**
   标量依赖不能走 tensor yield 链，多缓冲只覆盖 tensor。若跨块消费方直接用生产者的标量（如 `tensor.extract` 的结果），消费块必须等生产块完全执行完——多缓冲的重叠被标量依赖"短路"。把标量切片在消费块本地重建后，依赖退化为"消费块读取根 tensor"，多缓冲即可覆盖，同时消费块内部提前开始计算。

5. **empty+fill 模式克隆的动机？**
   `tensor.empty + linalg.fill` 的依赖本质是"生产者只是初始化一块张量"，没有计算内容。为它建多缓冲/跨块传输是浪费。把 empty/fill 克隆进消费块，消费块自己初始化，省掉一次跨块依赖与缓冲组；同时 `phase1ClonedDepVals` 记录这些值，Phase-2 不会重复为它们插缓冲。

6. **为什么依赖收集要做两遍（Phase-1/Phase-2）？**
   Phase-1 的克隆（empty/fill）、标量重物化会**引入新的跨块引用**（如克隆 fill 的 `ins` 链引用了生产者侧 tensor）。第一遍收集看不到这些新引用；必须重新收集，才能让 Phase-2 的多缓冲规划覆盖它们。主文件在两次收集之间清空 blocks/depValueMap/allOps，保证第二遍是从头重新发现。
