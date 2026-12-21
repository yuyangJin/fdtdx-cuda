# FDTD 精度验证策略

## 基准定义

所有精度比较都以**没有修改过的原始 fdtdx**为 reference。reference 需要
固定 fdtdx 版本、SimulationConfig、网格、材料、边界、source waveform、
detector 配置、dtype 和随机种子。优化后的 JAX 版本可以用于性能对照，不能
替代原始 reference。

## 三层测试结构

### 第一层，kernel 或代码区域测试

这些测试只检查一个局部公式，执行速度快，适合每次提交运行。

| 测试 | 检查内容 | 典型输入 |
|---|---|---|
| curl-E | 六个 E curl 差分和边界邻居 | 周期、z 零填充、随机 float32 |
| curl-H | 六个 H curl 差分和边界邻居 | 周期、z 零填充、随机 float32 |

当前仓库用短步长结构化输入把这些局部区域覆盖落到可执行回归中。`zero` 检查零输入和 CPML 不会凭空产生场，`impulse` 检查单个网格点向相邻点传播，`extreme` 检查很小和很大的 float32 数值同时存在时的更新顺序。每个输入都由未修改 fdtdx 的 `curl_E` 和 `curl_H` 生成 reference，再比较 CUDA 输出中的 E、H、`psi_E`、`psi_H` 全部元素。它们是 kernel 局部行为的短序列代理，执行成本比完整应用低很多。

修改单个 kernel 后可以先运行结构化子集，减少反馈时间：

```bash
STRUCTURED_ONLY=1 tests/run_precision_suite.sh
```

该选项仍会重新生成原始 fdtdx reference，只跳过随机长序列和项目级样例。提交前应继续运行不设置该变量的完整回归。
| CPML-E | 六组 `psi_E` 更新 | 零 psi 和随机非零 psi |
| CPML-H | 六组 `psi_H` 更新 | 零 psi 和随机非零 psi |
| material-E/H | 电导率、逆介电率、逆磁导率更新 | lossless 和有损材料 |
| source | 单个 source plane 的加法注入 | 脉冲、恒定值、零 source |
| detector | 插值项和归约顺序 | 小平面、强抵消数据 |

### 第二层，单步和短序列状态测试

将原始 fdtdx 的初始 `E`、`H`、`psi_E`、`psi_H` 和系数导出，比较 CUDA
执行 1、2、4、8、16 步后的四组状态。此层用于发现时间步之间的状态交换、
双缓冲和舍入顺序问题，成本远小于完整 M forward。

CUDA 程序支持 `--checkpoint-prefix PREFIX`。开启后每个时间步都会写出完整
状态文件，逐步脚本用同一初始状态的一次 CUDA 运行与各个时间前缀的原始
fdtdx reference 比较，从而报告首次出现差异的时间步。

要追踪单个网格点而避免写出完整三维状态，可以使用：

```bash
build/fdtd_step_kernel CASE OUT STEPS SOURCE \
  --trace-cell I J K --trace-output cell_trace.bin
```

trace 文件按时间步保存该点的 3 个 E 分量、3 个 H 分量、6 个 `psi_E`
分量和 6 个 `psi_H` 分量。`tests/compare_trace.py` 可以逐元素比较两个
trace 文件。这个接口用于定位首次差异属于 curl、CPML recurrence、材料更新
还是 source 注入，默认运行路径不会分配 trace 缓冲区。

`tests/generate_original_fdtdx_case.py --input CASE` 可以直接读取纯 C++
生成的 case。它只复用输入数组，时间推进仍调用未修改 fdtdx 的
`curl_E` 和 `curl_H`，并通过 `tests/check_reference_binary_input.sh` 检查
二进制布局没有被 Python reference 工具重新解释或改写。当前 case 格式保存的是
CPML 的 `a/b/invk`，而原始 fdtdx 接口需要 `alpha/kappa/sigma`，因此该工具会做
一次反推。对于严格长序列 bitwise 验证，推荐额外保存原始 CPML 参数，避免把
系数反推的舍入误差混入移植误差。

同一个 reference 工具通过 `--source SOURCE` 读取 C++ 生成的 plane source，
在原始 fdtdx 的 E/H 更新后执行 source 注入。对应的二进制路径由
`tests/check_reference_source_binary.sh` 检查，并加入 GPU 精度套件。

建议至少包含以下测例：

1. 全零场加随机 CPML 系数
2. 随机 E/H 和随机非零 psi
3. lossless、无 source
4. 有损材料、无 source
5. 周期 x/y 加 z 边界
6. 两端 CPML
7. 单平面 E source
8. 单平面 H source
9. source 加 detector
10. 非 2 的尺寸，例如 17×13×23，用于检查 block 尾部线程

### 第三层，完整端到端测试

只在接口、数据布局、边界条件或浮点策略改变时运行完整端到端测试。至少
包含 S 和 M 两档，并比较原始 fdtdx 的最终场、detector phasor、T_rel 和
phase。完整测试记录 GPU 型号、编译参数、kernel 时间、I/O 时间和总时间。

## 误差报告格式

每个测试都输出如下字段：

```text
case=
reference=unmodified-fdtdx
shape=
steps=
array_equal_E=
array_equal_H=
array_equal_psi_E=
array_equal_psi_H=
max_abs_E=
max_abs_H=
max_rel_E=
max_rel_H=
nonzero_E=
nonzero_H=
```

对于要求完全无损的路径，`array_equal` 必须为 true。只有最大误差很小而
`array_equal=false` 时，不能写成完全无损。

## 运行分层原则

局部 kernel 公式未改变时，优先运行第一层和第二层。只有以下情况才强制
运行第三层：

- 修改了数据布局或双缓冲交换
- 修改了 source 或 detector 接口
- 修改了 CPML 边界或周期邻居
- 修改了浮点类型、编译选项或运算顺序
- 修改影响多个 kernel 的融合、通信或时间步调度

需要定位误差首次出现的时间步时，可运行逐步前缀验证：

```bash
tests/run_stepwise_precision.sh
```

该脚本对多个网格和初态分别运行前缀，每个前缀都重新由未修改 fdtdx 生成对应
reference，再比较四组状态数组。此前 GPU 验证覆盖 32 个前缀且全部逐元素一致。
这个结果只说明已执行输入在对应时间步中没有差异，不能外推到未执行的物理配置。

当前 manifest 只登记 `run_precision_suite.sh` 实际执行的 15 个 kernel 层测例、8
个短序列测例和 2 个端到端测例。概念性的 curl 或 CPML 检查名称不会单独计数，除非
脚本有对应的可执行输入。
