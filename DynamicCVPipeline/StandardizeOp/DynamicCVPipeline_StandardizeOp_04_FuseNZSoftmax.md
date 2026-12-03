# DynamicCVPipeline 主 Pass 专题：StandardizeOp 子专题 04 —— FuseNZSoftmaxPass（NZ 在线 Softmax 融合）

> 覆盖 `StandardizeOp` 的**第 0 个子 Pass：FuseNZSoftmaxPass**（main-dev 新增）
>
> 源码文件：[`FuseNZSoftmax.cpp`](../../../third_party/ascend/lib/DynamicCVPipeline/StandardizeOp/FuseNZSoftmax.cpp)
>
> 流水线位置：`StandardizeOpPass::runOnOperation` 子 pipeline **第一个**（`PatternMatchRewrite` 之前）。
>
> 姐妹篇：[`StandardizeOpPass 主文档（01）`](./DynamicCVPipeline_StandardizeOp_01_StandardizeOpPass.md)、[`SplitMatmulPass（02）`](./DynamicCVPipeline_StandardizeOp_02_SplitMatmulPass.md)、[`PackMemrefPass（03）`](./DynamicCVPipeline_StandardizeOp_03_PackMemrefPass.md)

---

## 一、这个子 Pass 在做什么

**把一整条 online-softmax 计算链替换成一个内联的 VECTOR custom op。**

典型 attention kernel 里，matmul（CUBE）输出 f16 的 NZ 布局结果后，VECTOR 侧要做：

```
convert_layout(Fractal) → trunc f16 → transpose → reshape → ext f32        // 反解 score
  → sub(score - broadcast(rowMax)) → exp → [NaN clamp] → trunc fp8         // 概率
  → reshape → transpose                                                   // 装回 NZ 概率
  → reduce(max) 更新 running max / reduce(add) 求行和                      // state 更新
```

这串 op 跨多个布局转换、逐元素 op 与归约，是 CV 拆分后 VECTOR 侧的大头。`FuseNZSoftmax` 在 950 上识别这一整条"黄金链"，直接替换为：

```mlir
%p, %state, %sum = hivm.hir.custom "online_softmax_nz"(%scoreNZ, %oldMax, %lut[, %limits[, %required]])
    {core_type = VECTOR, pipe = PIPE_V, vf_mode = SIMD, inline = always_inline, ...}
    : (f16, f16, i8[256], ...) -> (fp8[16,b,16,32], f16[32,b,16,16], f32[rows])
```

**收益**：

1. **布局不再来回转换**：score 以 NZ（f16）直接进 custom，概率以 NZ（fp8）直接出——省掉 `convert_layout → transpose → reshape → ext → ... → reshape → transpose` 全部搬运；
2. **状态更新同 op 完成**：running max（f16）与行和（f32）作为额外结果一并产出，reduce 不再单独出现；
3. **对下游规划友好**：一个 VECTOR op + 两个小 state，`OpClassifier`/`SplitDataflow` 看到的 op 数大幅减少，跨核传输边界变短。

**适用门槛**（`FuseNZSoftmaxPass::runOnOperation` 开头）：

- `hasStridedInplaceOutputs<hivm::CustomOp>`：当前 NPUIR 的 `CustomOp` 支持 `getInplaceInputIndexForOutput`（即支持 strided `inplace_outs` 绑定）——老版本 NPUIR 只认整数绑定，直接跳过；
- `hacc::utils::isAscend950(module)`：仅 950 架构。

---

## 二、关键背景概念

| 概念 | 说明 |
|---|---|
| `hivm::ConvertLayoutOp`（Fractal） | CUBE 输出后的布局转换。`Fractal` 即 NZ（分形）布局，本 Pass 的匹配起点 |
| `matchFixpipeOutputCast` | Common 新增工具：匹配 `f32 matmul → [NZ16 layout/scalar scale] → f16 cast`，返回 `{matmulOp, foldedOps, quantScale, preQuantMode, writesNZ}` |
| `kBuiltinOnlineSoftmaxNZName` | custom op 符号：内联的 NZ 在线 softmax 实现名 |
| `inplace_outs` 绑定 | `{输入索引, view AffineMap}`：`inplace_outs[0] = {0, (n1,m1,m0,n0) → (n1*2,m1,m0,n0)}`——score 输入被原地改写为概率输出（fp8 占用 f16 空间的一半，按视图映射） |
| NZ 形状约定 | score：`{32, blocks, 16, 16}` f16（NZ 反解前）；概率：`{16, blocks, 16, 32}` fp8；state：`{32, blocks, 16, 16}` f16；`blocks ∈ {2,4,8}`，`rows = blocks*16` |
| `packLUT` | 256 字节的 i8 置换查找表：`i/32*32 + (i%16)*2 + (i%32)/16`，供 op 内做 NZ 重排。**必须在函数入口构造**（VF 不能加载全局常量张量） |
| `SoftmaxMask` | `{score, limits, required}`：可选 mask。`limits` 是 i32 逐行上界（cmp 的 broadcast 右操作数），`required` 是 i1 标量（`AndI` 的另一操作数 fill(1)） |
| `matchProbabilityExp` | 概率 exp 的两种形态：裸 `math.exp`，或带 NaN 保护的 `select` 夹钳（上下界 ±448，fp8 极值） |
| `isRowReduction<Combiner>` | 行归约模板校验：单输入、`dimensions={1}`、init 是 fill（0 或 -inf）、combiner 与 yield 严格相邻且无 fastmath |
| `hasStridedInplaceOutputs` | SFINAE 探测：`CustomOp` 是否支持 strided `inplace_outs`（新 NPUIR 才有） |
| `LayoutWorklist` | `RewriterBase::Listener`：`notifyOperationErased` 时把死 op 从待处理集合移除，避免悬挂指针 |

---

## 三、匹配链逐段讲解

### 3.1 入口与 worklist（L561-L583）

```cpp
void FuseNZSoftmaxPass::runOnOperation() {
  ModuleOp module = getOperation();
  if (!hasStridedInplaceOutputs<hivm::CustomOp> || !hacc::utils::isAscend950(module))
    return;

  struct LayoutWorklist : RewriterBase::Listener {
    llvm::SmallSetVector<Operation *, 16> pending;
    void notifyOperationErased(Operation *op) override { pending.remove(op); }
  } layouts;

  module.walk([&](hivm::ConvertLayoutOp layout) {
    if (layout.getDstLayout().getDataLayout() == hivm::DataLayout::Fractal)
      layouts.pending.insert(layout);
  });

  IRRewriter rewriter(module.getContext(), &layouts);
  while (!layouts.pending.empty()) {
    auto layout = cast<hivm::ConvertLayoutOp>(layouts.pending.pop_back_val());
    while (succeeded(matchFractalOutput(layout, rewriter)))   // 一个 layout 可能连续融合多次
      continue;
  }
}
```

**要点**：

- 只有 `dst layout = Fractal` 的 convert_layout 才作为种子——它就是"CUBE 输出（NZ）"的位置；
- 用 `Listener` 注册 `notifyOperationErased`：融合会 erase 大量 op，若它们恰好也在 `pending` 中必须摘除，否则 pop 出的是悬挂指针；
- 内层 `while (succeeded(...))`：同一 layout 可能有多个 softmax 消费者（如多次采样），每次融合消耗一组，循环直至不再匹配。

### 3.2 起点：`matchFractalOutput`（L519-L533）

```cpp
for (Operation *user : layout.getResult().getUsers()) {
  if (auto half = dyn_cast<arith::TruncFOp>(user)) {
    if (succeeded(matchScore(layout, half, rewriter))) return success();
  } else if (auto scale = dyn_cast<arith::MulFOp>(user)) {
    // 带量化 scale 的变体：layout → mulf(scale) → trunc
    for (Operation *consumer : scale->getUsers())
      if (auto half = dyn_cast<arith::TruncFOp>(consumer);
          half && succeeded(matchScore(layout, half, rewriter)))
        return success();
  }
}
```

两种 fixpipe 输出形态：

1. `layout → TruncF`（无 scale）；
2. `layout → MulF(quantScale) → TruncF`（带量化 scale，scale 必须先被 `ScalarizeFixpipeScale` 标量化，见 01 篇 3.2）。

### 3.3 score 反解：`matchScore`（L485-L517）

前置校验（全部满足才继续）：

- `matchFixpipeOutputCast(half)` 成功，且 `writesNZ == true`、`layout` 在 `foldedOps` 中、matmul 与 half 同 block；
- `half → transpose(perm {1,2,0,3}) → reshape({rows,512}, f16) → ExtF(f32)`，且各步单 use、无 fastmath——这就是"CUBE 的 f16 累加器 → f32 score"的标准反解。

得到 `score = ext.getResult()` 后分两路匹配 softmax：

```cpp
if (succeeded(matchSoftmaxUsers(score, half, score, rewriter))) return success();
// 带 mask 的变体：score 先经过 select(-inf) 掩码
for (Operation *user : score.getUsers())
  if (auto mask = dyn_cast<arith::SelectOp>(user);
      mask && succeeded(matchSoftmaxUsers(mask.getResult(), half, score, rewriter)))
    return success();
```

### 3.4 softmax 消费者遍历：`matchSoftmaxUsers`（L453-L483）

```cpp
for (Operation *user : score.getUsers()) {
  auto sub = dyn_cast<arith::SubFOp>(user);
  if (!sub || sub.getLhs() != score) continue;          // 只认 score - x
  auto exp = getSingleUser<math::ExpOp>(sub.getResult());   // exp 唯一消费者
  for (Operation *user : exp->getUsers()) {
    if (auto trunc = dyn_cast<arith::TruncFOp>(user)) {      // 形态 A：exp → trunc(fp8)
      if (succeeded(matchProbabilityPack(trunc, nz, unpackedScore, rewriter)))
        return success();
    }
    auto upper = dyn_cast<arith::SelectOp>(user);            // 形态 B：NaN 夹钳
    if (!upper || upper.getFalseValue() != exp.getResult()) continue;
    for (Operation *consumer : upper->getUsers()) {
      auto lower = dyn_cast<arith::SelectOp>(consumer);
      if (!lower || lower.getFalseValue() != upper.getResult()) continue;
      auto trunc = getSingleUser<arith::TruncFOp>(lower.getResult());
      if (trunc && succeeded(matchProbabilityPack(...))) return success();
    }
  }
}
```

`matchProbabilityExp`（L287-L317）负责严格校验夹钳形态：`select(exp>448, 448, exp)` 外套 `select(upper< -448, -448, upper)`，两个 `CmpF`（OGT/OLT）、边界常量必须按位等于 ±448（fp8 E4M3 极值）、各值 use 数严格匹配（`hasNItems`）——任何一条不满足都放弃融合，"宁可少融，不可错融"。

### 3.5 概率打包：`matchProbabilityPack` → `fuseNZSoftmax`（L445-L451 / L319-L437）

`matchProbabilityPack` 要求 `trunc → reshape → transpose` 全部单 use，然后进入核心 `fuseNZSoftmax`：

**形状校验**：

- `pack(transpose)` perm `{2,0,1,3}`，结果 `{16, blocks, 16, 32}` fp8，`blocks ∈ {2,4,8}`；
- `reshape({blocks,16,16,32}, fp8)` 单 use，源 `{rows,512}` fp8；
- fp8 cast 必须是 `round_mode = RINT` 且无 fastmath、单 use。

**state 链校验**（running max）：

```cpp
// next = TruncF(MaximumF(max, old))：本轮 new max
auto nextExt = sub.getRhs() 的 broadcast 输入 → ExtF(f32) → 其 in 是 TruncF
auto maximum = next.getIn() 的 MaximumFOp
// maximum 的两个操作数：一个是 score 的 rowMax 归约，另一个是上一轮 old
auto rowMax = maximum.getRhs() 的 linalg.reduce(MaxF)
if (!isRowReduction(rowMax, score, -inf)) {      // 变体：old 本身是 reduce
  rowMax = old.getDefiningOp<linalg::ReduceOp>();
  ...
}
```

**mask 校验**：`matchSoftmaxMask(score)`（L127-L166）：

- `select(isNegInf(tv) 或 fv, ...)`；
- 谓词 `sgt`（选 hidden）或 `sle`；
- cmp 左操作数必须是 `broadcast(dim 0)` 的 **列区间**（`isColumnRange`：`{512}` i32 的 `linalg.generic(index → index_cast(i32))`）；
- cmp 右操作数 `broadcast(dim 1)` 是逐行 `limits`；
- 若外层还有 `AndI(x, fill(1))`，那个 `fill(1)` 即 `required` 标量。

**支配性校验**：`nz`、`limits`、`required` 必须支配 `maximum`（`DominanceInfo`）——它们要被搬进 custom op 在 `maximum` 处使用，不支配就无法合法引用。

**替换**：

```cpp
rewriter.setInsertionPoint(maximum);
auto custom = createNZSoftmax(rewriter, pack.getLoc(), nz, oldExt.getIn(),
                              mask->limits, mask->required, probability);
replace(pack, custom->getResult(0));   // 概率（NZ fp8）
replace(next, custom->getResult(1));   // 新 running max（f16）
replace(sum,  custom->getResult(2));   // 行和（f32）
// 递归清理整条链上的死 op（isOpTriviallyDead → erase）
```

### 3.6 构造 custom op：`createNZSoftmax`（L202-L272）

输入输出与索引映射：

| 角色 | 值 | 映射 |
|---|---|---|
| input0 | `score`（NZ f16） | `{n1, m1, m0, n0}`，同时 `inplace_outs = {0, (n1,m1,m0,n0)→(n1*2,m1,m0,n0)}` |
| input1 | `oldMax`（f16） | `{m1*16 + m0}` |
| input2 | `packLUT`（i8[256]） | `{lut}` |
| input3（可选） | `limits`（i32[rows]） | `{m1*16 + m0}` |
| input4（可选） | `required`（i1 标量） | `{}`（标量广播） |
| output0 | 概率 fp8 `{16,blocks,16,32}` | `{n1.floorDiv(2), m1, m0, n1%2*16 + n0}` |
| output1 | state f16 `{32,blocks,16,16}` | `{m1*16+m0}` |
| output2 | 行和 f32 `{rows}` | `{m1*16+m0}` |

```cpp
auto custom = rewriter.create<hivm::CustomOp>(
    loc, ValueRange(outputs).getTypes(), symbol.getValue(), inputs, outputs, ValueRange{});
custom.setNoSideEffect(true);
custom.setCoreType(hivm::TCoreType::VECTOR);
custom.setPipe(hivm::PIPE::PIPE_V);
custom.setVFMode(hivm::VFMode::SIMD);
custom.setInlineMode(hivm::InlineMode::AlwaysInline);
custom.setGMAddrArgsIndices({});                       // 无 GM 地址参数：全内联
custom->setAttr(kIndexingMapName, maps);
custom->setAttr(kIteratorTypesName, {opaque, parallel, opaque, opaque, opaque});
```

**`createPackLUT`（L168-L200）**：在**函数入口块**构造 `i8[256]` 置换表：

```cpp
Value i = range;  group = 32;  half = 16;
high = (i / 32) * 32;
lane = (i % 16) * 2;
low  = (i % 32) / 16;
index = trunc_i8(high + lane + low);
```

构造点必须 `setInsertionPointToStart(func body)`：VF 内联代码**不能加载全局常量张量**，LUT 必须在 UB 上物化并支配所有使用点。

### 3.7 判定要点小结

| 检查 | 目的 |
|---|---|
| `writesNZ` + layout 在 `foldedOps` | 确认 score 来自 fixpipe 的 NZ 输出，而不是任意 f16 张量 |
| 全链 `hasOneUse` / `hasNItems` | 保证融合后不会破坏其他消费者（只替换唯一使用者） |
| `round_mode = RINT`、无 fastmath | 保证数值语义与原链逐位一致 |
| ±448 边界按位匹配 | 识别 fp8 夹钳 NaN 语义，换 op 后语义不变 |
| `DominanceInfo` 支配检查 | 搬动 `nz/limits/required` 到 `maximum` 处合法性 |
| `blocks ∈ {2,4,8}`、`512`、`16` | 硬编码 CUBE 分形块形状，只融合已知合法几何 |

---

## 四、算法流程总结

```
FuseNZSoftmaxPass::runOnOperation
├─ 门槛：CustomOp 支持 strided inplace_outs && isAscend950
├─ worklist：收集 dst=Fractal 的 convert_layout（Listener 自动摘除被 erase 的）
└─ 逐个 layout：while (matchFractalOutput(layout))
    ├─ layout → TruncF                         （无 scale）
    ├─ layout → MulF(scale) → TruncF           （量化变体，需先 ScalarizeFixpipeScale）
    └─ matchScore(layout, half)
        ├─ matchFixpipeOutputCast(half)：writesNZ、layout ∈ foldedOps、matmul 同 block
        ├─ half → transpose{1,2,0,3} → reshape{rows,512} → ExtF = score
        ├─ matchSoftmaxUsers(score 或 select掩码score)
        │   └─ sub(score - bcast(max)) → exp → [±448 夹钳] → trunc fp8
        │       → reshape{blocks,16,16,32} → transpose{2,0,1,3} = probability
        ├─ fuseNZSoftmax：形状/round/state/mask/dominance 全量校验
        └─ createNZSoftmax：score + oldMax + LUT [+ limits [+ required]]
            → custom "online_softmax_nz" → {probability(fp8 NZ), state(f16), sum(f32)}
            替换 pack/next/sum，递归清理死 op
```

复杂度：每个 layout 的匹配是沿 use-def 链的常数深度遍历（链长固定约 10 个 op），整体线性于 layout 数量。

---

## 五、面试要点

1. **为什么要把 online softmax 融成一个 custom op？**
   原链的主要开销不在算术而在**布局搬运**：CUBE 出 NZ → 反解到 2D f32 → 算完概率再装回 NZ fp8。融合后 score 以 NZ f16 直接进 VF、概率以 NZ fp8 直接出，同时把 running max / 行和作为附属结果一并产出，彻底消除中间的 transpose/reshape/ext 链，VECTOR 侧 op 数从十几个降到 1 个。

2. **为什么门槛是"950 + 支持 strided inplace_outs"？**
   该 custom op 的核心技巧是 `inplace_outs[0] = {0, view}`：score 输入缓冲原地改写为 fp8 概率（fp8 只占 f16 的一半，用 `n1*2` 视图错开），省一块概率缓冲。老 NPUIR 的 `CustomOp` 只接受整数绑定，无法表达这个视图映射，因此用 SFINAE 探测 `getInplaceInputIndexForOutput`，不支持就整体跳过。

3. **Worklist 为什么要带 `RewriterBase::Listener`？**
   融合是一次性 erase 整条链（十多个 op），这些 op 可能也以 Fractal layout 的形式在 `pending` 里。若不监听 erase，后续 pop 会访问已释放的 Operation。`notifyOperationErased` 同步摘除，是最轻量的防悬挂方案。

4. **`packLUT` 为什么必须在函数入口构造，而不能用全局常量？**
   custom op 是 `AlwaysInline + SIMD` 的 VF 代码，VF 的寻址受限，不能直接 load 全局（GM）张量常量；LUT 必须先物化成 UB 上的 `linalg.generic + fill` 链，再作为普通输入传入。插入点选函数入口块起始，保证支配所有使用点。

5. **为什么 `rowMax` 有两个匹配变体（`maximum.rhs` 的 reduce 或 `old` 的 reduce）？**
   `new_max = max(row_max(score), old_max)` 在不同的 Triton 前端写法里，行归约可能挂在 `maximum` 的 RHS（本轮新算），也可能 `old` 本身就是 reduce 结果（上一轮已归约、本轮复用）。两个变体覆盖后，只要 `old` 追溯到 `ExtF(f16 TruncF)` 且形状 `{rows}` 一致即可。

6. **±448 的夹钳为什么必须按位匹配？**
   exp 的结果在 fp8 E4M3 上界 448 之外会溢出成 inf/NaN；原链用 `select` 把结果夹到 ±448 是 NaN 保护语义。换 op 后若边界常量有任何偏差（比如 448.0 vs 448.0001），会改变溢出边界上的数值行为。所以用 `bitwiseIsEqual` 严格比对。

7. **`DominanceInfo` 检查在这里防什么？**
   custom op 插在 `maximum` 处，但 `nz`（CUBE 输出）、`limits`、`required` 可能定义在更晚的位置（如循环内某个条件分支）。若它们不支配 `maximum`，搬过来就是非法 SSA 引用。支配检查是"融合后 IR 合法"的必要条件。

8. **这个 Pass 为什么放在 StandardizeOp 的最前面？**
   softmax 链上游就是 matmul。若先跑 `PatternMatchRewrite`/`SplitMatmulPass`，matmul 会被拆成 `mul + add` 或链式拆分，`matchFixpipeOutputCast`/`matchScore` 依赖的 `matmul → layout → trunc` 结构就被破坏，融合匹配失效。先融合、后拆 matmul，顺序不可颠倒。
