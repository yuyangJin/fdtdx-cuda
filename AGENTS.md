# fdtdx-cuda 协作开发规范

本文件根据项目上级目录中的 `HOLO/协作开发文档.md` 整理，作为
`fdtdx-cuda` 仓库的项目级开发规则。后续所有 fdtdx C++/CUDA 移植和优化
都在本仓库中进行。

## 目标和基本要求

- 保持 fdtdx 的离散方程、边界条件、source、detector 和材料定义数学等价。
- 最终运行实现和发布二进制必须是纯 C++/CUDA，不得依赖 JAX、Python 或
  Python runtime。测试目录可以使用未修改 fdtdx 的 Python/JAX reference，
  但 reference 生成器不能进入 CUDA binary 的运行路径。
- 50–100 倍性能提升是长期目标，不是默认结论。每次报告都必须从当前
  baseline 开始列出已经完成的移植、优化、bugfix 和回退实验，并明确哪些
  结果仍是探索性的。
- 每个移植或优化都必须有独立的 Git 分支、提交和验证记录。
- 性能结果必须区分完整端到端时间、GPU kernel 时间、编译时间和 I/O 时间。
- 精度结果必须记录 `array_equal`、最大绝对误差、相对误差和测试输入规模。
- 没有验证的结果不能写成“完全无损”或正式加速比。

## 用户确认的通用工作原则

这些原则适用于本仓库的所有后续任务。它们描述的是工作方法，不是某个
单一测例的调参要求。

### 先解释算法，再解释优化

- 面向没有接触过 fdtdx 的读者写报告。先说明 FDTD/Yee 网格更新的物理量、
  时间推进方式、空间分区和 halo 通信，再介绍优化改变了哪一部分。
- overview 表格必须统一说明优化对象、原始 baseline、输入规模、时间步数、
  硬件、测量层级、结果和精度状态。kernel、通信和端到端不得混在同一列
  解释或互相替代。
- 图应当对应真实的物理或计算关系，例如 Yee 网格上的 E/H 位置、curl 的
  邻居访问、z 分区的 halo、数据布局和内存读写。抽象流程框图不能代替
  这些示意图。

### 优化必须可推广且有证据

- 优化前先用 profiling 定位瓶颈，再选择算法、数据布局、通信、同步或
  GPU 体系结构适配方案。只凭直觉或只在一个输入上变快的改动不能计入
  正式收益。
- 同一优化至少在小、中、大三种规模和零场、随机非零场等输入上测量。
  可以按规模选择参数，但不能把固定网格、固定材料、固定 source、固定
  坐标或单个输入文件的常量写成通用假设。
- 所有性能结论必须使用相同输入、步数、GPU、编译选项和计时口径，并注明
  是 kernel、代码区域、通信、初始化、I/O 还是端到端结果。报告均值或
  稳定范围，并记录测量噪声和未覆盖的范围。

### 精度以原始 fdtdx 为唯一基准

- 精度对比对象是未修改的原始 fdtdx。任何优化后的 JAX 图、旧 CUDA kernel
  或中间版本都只能作为辅助诊断，不能替代原始 reference。
- 根据修改范围采用最小化但足够的验证。kernel 或代码区域改动先做局部
  bitwise/数值回归，布局、边界、接口或浮点运算顺序改变时升级到单步、短
  序列或端到端验证，不要求每个小改动都重复完整程序。
- 测例要覆盖不同规模、随机非零状态、零状态、材料、边界、source 和
  detector。每次记录 dtype、`array_equal`、最大绝对误差、最大相对误差、
  差异元素数和 reference 固定信息。

### 运行环境和移植边界

- 最终移植目标是纯 C++/CUDA。Python/JAX 只用于独立 reference 生成和离线
  校验，不能被最终二进制动态加载。
- GPU 实验只提交到 `octave` 上的 A100。提交前查看 `sinfo` 中的
  `NODELIST`、`TIMELIMIT`、状态和 GRES，先用短时 `hostname` 验证分区和账户，
  再提交正式实验。不得把 GPU 实验提交到 `ja`。
- 性能报告必须写明任务实际使用的分区、GPU 型号、CUDA/编译环境和作业
  限制。GPU “运行成功”只能依据可复现的作业和输出确认，不能根据提交成功
  或排队状态推断。

### Git 和进展记录

- 每个移植、优化、bugfix 和回退实验都单独分支或提交，保留可运行的
  baseline，不覆盖已验证路径而不留下回退点。
- 进展总结按时间顺序从 baseline 展开，逐项写清做了什么、为什么做、如何
  验证、在相同比较场景下的效果、精度状态和当前阻塞。失败或回退的方案也
  要记录实测原因，不能只保留成功结果。

## 分支模型

仓库使用简化 Git Flow。允许使用以下分支类型。

- `main` 是稳定发布分支。禁止直接提交，只能通过合并更新。
- `dev` 是开发主线。功能完成并通过验证后合并到这里。
- `feat#<issue>` 用于新功能或新的移植阶段。必须从 `dev` 创建。
- `release-<version>` 用于发布前测试和修复。必须从 `dev` 创建。
- `bug#<issue>` 用于 bug 修复。若 bug 在 `main`，修复后合并回 `main` 和 `dev`。若 bug 在 `dev`，合并回 `dev`。若 bug 在 release，合并回对应 release。若 bug 只在 feature 分支出现，可以直接在该 feature 分支提交，并在提交信息中说明。

分支示例：

```bash
git fetch origin --prune
git switch dev
git pull --ff-only origin dev
git switch -c 'feat#12-cuda-state-layout'
```

如果远程还没有 `dev`，由管理者从 `main` 创建并推送。新功能完成后，开发者推送 feature 分支并创建 Pull Request，目标分支为 `dev`。管理者审核后使用 `--no-ff` 合并。

## 每项工作如何独立管理

每个移植阶段或优化必须单独管理，不能把多个未经独立验证的改动揉成一个提交。

建议每项工作包含以下内容：

1. 一个对应 issue 的分支，例如 `feat#12-cpml-kernel`。
2. 一个或多个聚焦的提交。一个提交只表达一个逻辑变化。
3. 一个验证脚本或测试命令。
4. 性能前后数据和精度比较结果。
5. Pull Request 描述中的输入规模、GPU 型号、编译参数和已知限制。

如果一个优化依赖另一个优化，先合并前置分支，或在 PR 中明确依赖关系。不得直接覆盖已经通过验证的 kernel，必须保留可回退版本。

## 提交信息和 Pull Request

提交信息和 Pull Request 标题使用：

```text
<type>(<scope>): <subject>
```

`type` 只使用以下类型：

- `[Bugfix]` 修复错误
- `[CI/Build]` 构建或持续集成
- `[Docs]` 文档
- `[Feat]` 新功能或新的移植模块
- `[Perf]` 性能优化
- `[Refactor]` 不改变功能的重构
- `[Style]` 格式调整
- `[Test]` 测试新增或修改
- `[Misc]` 其他情况，尽量少用

`scope` 写 issue 编号或模块名，`subject` 使用英文并控制在 50 个字符以内。

示例：

```text
[Feat](#12): add CUDA Yee state kernel
[Perf](#18): skip zero interior CPML states
[Bugfix](#21): fix detector x-neighbor indexing
[Test](#24): add bitwise source regression
```

## 开发者工作流

```bash
# 1. 同步主线
git fetch origin --prune
git switch dev
git pull --ff-only origin dev

# 2. 创建独立任务分支
git switch -c 'feat#<issue>-<short-name>'

# 3. 开发、测试、检查
git status
git diff --check
# 运行对应 build、功能测试、精度测试和 profiling

# 4. 提交
git add -A
git commit -m '[Feat](#<issue>): <English subject>'

# 5. 让分支基于最新 dev
git fetch origin
git rebase origin/dev

# 6. 推送并创建 Pull Request
git push -u origin 'feat#<issue>-<short-name>'
```

rebase 产生新的提交历史后，如果分支之前已经推送，使用：

```bash
git push --force-with-lease origin '<branch-name>'
```

禁止使用无保护的 `--force` 覆盖他人分支。

## 合并和发布

管理者审核 Pull Request 时至少检查以下项目：

- 构建命令可以在项目环境中复现。
- 功能测试覆盖修改的边界和失败回退路径。
- 数学等价性有明确 reference。
- 性能比较使用相同输入、相同 GPU 和相同计时口径。
- 文档记录了精度差异、编译时间、I/O 和未完成事项。

发布流程如下：

```bash
git switch dev
git pull --ff-only origin dev
git switch -c release-0.1.0
# 在 release 分支测试和修复
git switch main
git merge --no-ff release-0.1.0 -m '[Feat](release): prepare 0.1.0'
git tag 0.1.0
git push origin main --tags
git switch dev
git merge --no-ff release-0.1.0 -m '[Feat](release): merge 0.1.0 back to dev'
git push origin dev
```

## FDTD 专用验收要求

### GPU 资源

所有 GPU 作业通过 `srun -N1 -n1 -p octave --gres=gpu:a100:1` 申请 A100。按需调整卡数和内存，禁止向 ja 提交 GPU 作业。

提交作业前先检查集群真实状态，不要只根据历史命令猜测分区。推荐执行：

```bash
sinfo -o '%P %.12a %.12l %.20F %.20N'
scontrol show partition <partition>
```

重点确认 `NODELIST`、`TIMELIMIT`、可用账户和 GRES 配置。发现某个分区的
`NODELIST` 是 `octave` 后，先提交一个最小 `hostname` 作业验证账户和分区组合：

```bash
srun -p <partition> -N1 -n1 --time=00:02:00 hostname
```

只有最小任务成功后，才在该分区提交 GPU 测试。当前观察到 `octave` 分区的默认
最长时间是 10 分钟，`a100` 分区虽然节点也是 `octave`，账户权限和 GRES 配置
仍需单独验证。作业因为时间限制取消时，必须记录实际分区、时限和取消原因。

### 纯 C++/CUDA 边界

- `src/` 和 `Makefile` 中不得引入 JAX、Python 或 fdtdx Python 包。
- 每次涉及构建或运行入口的修改都必须通过
  `tests/check_pure_cuda_runtime.sh`。
- `tests/` 中的 JAX 代码只能生成独立 reference，不能被描述为最终移植
  实现的一部分。

### 正确性

- 精度的唯一基准是**没有修改过的原始 fdtdx**。任何优化后的 JAX 图、CUDA
  中间版本或另一个 CUDA kernel 都不能替代原始 fdtdx reference。
- 测例必须覆盖随机初始状态、零场、周期边界、CPML 边界、lossless 材料、
  有损材料、source 注入和 detector。单一 M 档端到端输入不足以证明精度。
- 精度验证分三层。第一层验证单个 curl、CPML auxiliary、材料更新等代码区域。
  第二层验证单步和短序列完整状态。第三层才验证完整端到端 source 和 detector。
- 每个层级都必须报告输入、原始 fdtdx reference、CUDA 输出、`array_equal`、
  最大绝对误差、最大相对误差和非零差异数量。
- kernel 或代码区域验证通过后，后续同一代码区域的每个优化不必重复完整端到端
  仿真，但必须重跑对应的最小回归测试。改变接口、边界、数据布局或浮点顺序时，
  必须升级到短序列或端到端验证。
- detector 并行归约若改变加法顺序，必须单独标记 phasor 精度影响。状态和
  detector 结果不能只用一个总误差代替。
- 原始 fdtdx reference 必须固定版本、配置、dtype、随机种子和输出文件，避免
  reference 自身随优化变化。

### 性能

- 报告完整端到端时间和 kernel-only 时间，不能互相替代。
- 记录网格大小、时间步数、材料类型、线程块大小、GPU 型号和编译参数。
- profiling 优先使用 CUDA event。硬件计数器不可用时必须明确说明权限限制。
- 任何 50–100 倍结论都必须给出显存流量、通信和理论下界分析。

优化必须由性能证据驱动。先用 CUDA event、wall time、`ptxas -v` 或可用的
系统 profiling 找到瓶颈，再选择算法优化、数据布局优化、通信优化或 GPU
体系结构适配。只有“理论上应该更快”而没有同场景测量的改动不能计入正式收益。

性能比较必须保持同一输入、同一时间步数、同一 GPU、同一编译参数和同一计时
口径。需要区分 kernel、初始化、通信、输出和完整 wall time。新优化至少要有
优化前后的重复测量、均值或稳定范围，以及说明测量噪声的记录。

优化必须面向通用算法条件，不能把固定网格尺寸、固定材料、固定 source 或
单个 M 文件的特殊常量当成通用优化依据。可以针对小、中、大规模分别选择不同
的合理 kernel 参数，但每个参数选择都要经过跨规模测量。任何只对单一输入有效
的特化路径必须显式标记为实验路径，不能纳入总体 speedup。

### 多 GPU

多 GPU 版本必须说明 z 方向或其他分区方式、halo 数据范围、通信时机、通信后同步点和 detector 汇总顺序。没有通信和精度验证的多 GPU 结果只能作为探索性结果，不能计入正式 speedup。

多 GPU 优化必须覆盖至少小、中、大三种网格，并包含零场、非零随机初始场、
CPML 位于分区内部和 CPML 位于分区边界的测例。通信裁剪只能依赖运行时可验证
的状态属性，例如边界 CPML 系数和初始辅助状态，不能写死某个网格或某个输入
文件的 z 坐标。

### 通用性验收

- 优化前先写出适用条件和不适用条件。
- 小规模测例用于快速发现索引、边界和浮点顺序错误。
- 中规模测例用于观察真实 kernel 和通信行为。
- 大规模测例用于确认端到端收益。
- 随机初始场必须覆盖非零路径，不能只使用全零场验证。
- 若优化改变浮点表达式顺序，即使数学公式等价，也必须按 bitwise 精度变更
  处理并重新验证。`(a*b)*c` 与 `a*(b*c)` 不能直接视作相同实现。
- 未通过跨规模和跨输入验证前，代码只能保留在实验分支，不能写入正式性能
  基线或宣称通用加速。

## 管理者和开发者职责

- 管理者负责 issue 分解、分支审核、Pull Request 合并和 release tag。
- 开发者负责对应 issue 的实现、测试、性能数据、文档和 Pull Request。
- 任何人发现会影响稳定分支的问题，都应创建对应 issue 或 bug 分支，避免直接修改 `main`。

## 用户约束沉淀和执行清单

以下条款把本项目已经确认的通用经验固定下来。它们适用于后续所有移植、
优化、profiling 和精度回归任务，不因某个当前测例方便而放宽。

### 先定义基线，再谈收益

1. **精度基线固定为未修改的原始 fdtdx。** 先锁定原始仓库版本、输入文件、
   dtype、随机种子、时间步数和输出文件。移植中间版本、优化后的 JAX 图或另一个
   CUDA 实现只能作为调试参照，不能替代原始 fdtdx。
2. **性能基线固定为同一场景的可运行版本。** 比较前固定网格、材料、边界、
   source、detector、步数、GPU 型号、编译选项和计时口径。报告中必须同时列出
   kernel、通信、初始化、I/O 和端到端 wall time，不能把其中一项冒充整体性能。
3. 每项工作开始时先写清楚假设、适用条件、不适用条件、预期瓶颈和验证命令。
   结果要记录在对应 branch 的文档或 PR 中，避免只留下口头结论。

### 采用最小验证闭环

1. 优先为修改的 kernel 或代码区域构造小输入，比较中间状态，而不是每次都先
   跑完整大程序。至少覆盖随机非零输入，必要时再补全零输入和边界输入。
2. 通过代码区域级验证后，仍需在短时间序列上验证状态递推。只要修改数据布局、
   halo、同步点、浮点表达式顺序或 detector 归约，就必须重新升级验证层级。
3. 端到端测试用于确认 source、边界、材料和 detector 的组合行为。小、中、大
   三种规模都要有代表性测例，不能用一个 M 文件推断通用性。
4. 结果至少记录 bitwise `array_equal`、最大绝对误差、最大相对误差和非零差异
   数量。数学等价不自动等于浮点 bitwise 等价，任何运算重排都要显式说明。

### 优化必须通用且有证据

1. 先用 CUDA event、wall time、`ptxas -v`、Nsight 或可用的系统工具定位瓶颈，
   再决定使用算法、数据布局、kernel、通信或硬件适配优化。没有同场景测量的
   “理论加速”不计入正式收益。
2. 优化不得依赖固定网格、固定材料、固定 source、固定 z 坐标或单个输入文件的
   特殊常量。可以按小、中、大规模选择不同的通用参数，但必须跨规模测量并保留
   回退路径。只适合某个输入的代码必须标记为实验路径。
3. 多 GPU 优化要说明分区方向、halo 范围、通信时机、同步点和 detector 汇总顺序，
   并覆盖至少小、中、大网格、零场和非零随机初始场，以及 CPML 在分区内部和边界
   的情况。通信裁剪只能依据运行时状态，不能写死测例坐标。
4. “50–100 倍”只能在相同场景和完整测量数据支持时报告，并同时给出显存流量、
   通信开销和理论下界。单 kernel 的加速不能直接写成端到端加速。

### 纯 C++/CUDA 和资源使用

- 最终运行路径必须是纯 C++/CUDA，不得依赖 JAX、Python 或 Python runtime。Python
  只允许作为独立的原始 fdtdx reference 生成器和测试驱动。
- GPU 任务先通过 `sinfo`/`scontrol` 检查真实分区、`NODELIST`、`TIMELIMIT`、账户和
  GRES。看到 `NODELIST=octave` 后先用短时 `hostname` 验证分区，再提交 A100 作业。
  不要把 ja 分区当作 A100 资源，也不要把历史队列名当作当前可用性证明。
- 每项移植或优化都使用独立 branch 和聚焦 commit。提交前运行 `git diff --check`、
  对应精度回归和性能测量，并在文档中注明已知限制。未通过跨输入、跨规模验证的
  代码只能保留在实验 branch，不能进入正式基线或发布说明。

### 报告、图示和进度汇报

- 性能报告开头先说明 fdtdx 求解的物理问题、离散计算方式、数据如何在 GPU
  上分区，以及多 GPU 之间何时交换 halo。读者不应需要先读源码才能理解表格。
- overview 表格中的“优化对象”和“效果”必须使用同一层级的术语。算子、单步
  kernel、通信、初始化、I/O 和端到端 wall time 分列填写，不能把 kernel 加速
  直接写成程序整体加速，也不能把不同层级的数字放在同一列比较。
- 每个性能数字都注明 baseline、输入规模、步数、GPU、编译选项和计时范围。
  没有数据的项目写“未测量”或“不可用”，不得用推测值补齐表格。测量噪声、
  首轮开销和失败实验要保留在记录中。
- 示意图优先表达物理量和计算关系，例如 Yee 网格中的 E/H 交错位置、curl
  邻域、z 方向分区、halo 面和通信同步点。只有软件调用顺序的流程图不能替代
  这些图。图中标注数组、方向、边界和数据流，避免只画抽象方框。
- 进度总结按“起始 baseline → 独立改动 → 验证 → 同场景效果 → 当前限制”的顺序
  撰写。明确哪些方案已合入、哪些实验已撤回、哪些问题仍阻塞，不能把计划或
  理论预期写成已完成结果。

### 每次改动的执行清单

开始前记录以下信息：

1. 对应 issue、分支名、原始 fdtdx reference 版本和待验证的适用条件。
2. 预期瓶颈及其证据来源，例如 CUDA event、wall time、`ptxas -v` 或 Nsight。
3. 小规模 kernel/代码区域回归、中规模行为测试和大规模端到端测试命令。

结束前确认以下信息：

1. `git diff --check`、纯 CUDA 运行检查和对应精度回归均通过，或明确记录失败原因。
2. 性能数据来自相同场景的重复测量，分别列出 kernel、通信、初始化、I/O 和端到端。
3. 代码、测试、性能记录和已知限制在同一独立提交链中，失败方案已撤回或明确标记
   为实验路径。

