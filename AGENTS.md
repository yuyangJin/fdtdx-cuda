# fdtdx-cuda 协作开发规范

本文件根据项目上级目录中的 `HOLO/协作开发文档.md` 整理，作为
`fdtdx-cuda` 仓库的项目级开发规则。后续所有 fdtdx C++/CUDA 移植和优化
都在本仓库中进行。

## 目标和基本要求

- 保持 fdtdx 的离散方程、边界条件、source、detector 和材料定义数学等价。
- 最终运行实现和发布二进制必须是纯 C++/CUDA，不得依赖 JAX、Python 或
  Python runtime。测试目录可以使用未修改 fdtdx 的 Python/JAX reference，
  但 reference 生成器不能进入 CUDA binary 的运行路径。
- 每个移植或优化都必须有独立的 Git 分支、提交和验证记录。
- 性能结果必须区分完整端到端时间、GPU kernel 时间、编译时间和 I/O 时间。
- 精度结果必须记录 `array_equal`、最大绝对误差、相对误差和测试输入规模。
- 没有验证的结果不能写成“完全无损”或正式加速比。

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

### 多 GPU

多 GPU 版本必须说明 z 方向或其他分区方式、halo 数据范围、通信时机、通信后同步点和 detector 汇总顺序。没有通信和精度验证的多 GPU 结果只能作为探索性结果，不能计入正式 speedup。

## 管理者和开发者职责

- 管理者负责 issue 分解、分支审核、Pull Request 合并和 release tag。
- 开发者负责对应 issue 的实现、测试、性能数据、文档和 Pull Request。
- 任何人发现会影响稳定分支的问题，都应创建对应 issue 或 bug 分支，避免直接修改 `main`。

