# 精度回归结果

## 对比对象

reference 由未修改的原始 `fdtdx.core.physics.curl.curl_E` 和
`curl_H` 生成。所有场和材料数组均使用 `float32`，边界条件、随机种子、
网格尺寸和步数写入生成命令。CUDA 输出按 E、H、`psi_E`、`psi_H` 四类
数组逐元素比较。

## 当前通过的测例

| 测例 | 网格 | 步数 | 材料 | 结果 |
|---|---:|---:|---|---|
| random_17x13x23_s1 | 17×13×23 | 1 | 有损 | bitwise 一致 |
| random_17x13x23_s16 | 17×13×23 | 16 | 有损 | bitwise 一致 |
| lossless_19x11x17_s16 | 19×11×17 | 16 | 无损 | bitwise 一致 |
| random_23x17x31_s4 | 23×17×31 | 4 | 有损 | bitwise 一致 |
| lossless_11x9x15_s2 | 11×9×15 | 2 | 无损 | bitwise 一致 |
| seed_3_13x15x19_s3 | 13×15×19 | 3 | 有损 | bitwise 一致 |
| seed_41_15x10x21_s5 | 15×10×21 | 5 | 有损 | bitwise 一致 |
| seed_777_9x14x17_s2 | 9×14×17 | 2 | 无损 | bitwise 一致 |
| long_13x11x17_s100 | 13×11×17 | 100 | 有损 | bitwise 一致 |
| zero_8x7x9_s3 | 8×7×9 | 3 | 有损 | bitwise 一致 |
| impulse_9x8x11_s4 | 9×8×11 | 4 | 有损 | bitwise 一致 |
| extreme_7x10x13_s2 | 7×10×13 | 2 | 有损 | bitwise 一致 |
| impulse_lossless_12x9x14_s8 | 12×9×14 | 8 | 无损 | bitwise 一致 |
| zero_lossy_10x12x8_s5 | 10×12×8 | 5 | 有损 | bitwise 一致 |
| degenerate_x1_1x7x9_s3 | 1×7×9 | 3 | 有损 | bitwise 一致 |
| degenerate_y1_8x1x9_s3 | 8×1×9 | 3 | 有损 | bitwise 一致 |
| thin_z_7x9x2_s4 | 7×9×2 | 4 | 有损 | bitwise 一致 |
| checkerboard_10x9x8_s3 | 10×9×8 | 3 | 有损 | bitwise 一致 |
| sparse_12x10x9_s6 | 12×10×9 | 6 | 有损 | bitwise 一致 |
| checkerboard_lossless_9x8x7_s4 | 9×8×7 | 4 | 无损 | bitwise 一致 |
| ramp_11x10x9_s3 | 11×10×9 | 3 | 有损 | bitwise 一致 |
| sinusoid_12x9x10_s4 | 12×9×10 | 4 | 有损 | bitwise 一致 |
| constant_8x7x9_s3 | 8×7×9 | 3 | 有损 | bitwise 一致 |
| subnormal_9x8x11_s4 | 9×8×11 | 4 | 有损 | bitwise 一致（A100） |
| degenerate_z_8x7x1_s3 | 8×7×1 | 3 | 有损 | bitwise 一致 |
| cpp_cpml_7x6x8_s3 | 7×6×8 | 3 | C++ 生成 CPML | bitwise 一致 |
| cpp_source_cpml_7x6x8_s3 | 7×6×8 | 3 | C++ CPML + plane source | bitwise 一致 |
| cpp_gaussian_uniform_source_cpml_7x6x8_s8 | 7×6×8 | 8 | C++ uniform Gaussian source + CPML | bitwise 一致 |
| cpp_sinusoid_point_source_cpml_7x6x8_s8 | 7×6×8 | 8 | C++ point sinusoid source + CPML | bitwise 一致 |

每个通过测例的四类数组均满足 `array_equal=True`、最大绝对误差为 0、
最大相对误差为 0、差异元素数量为 0。

`tests/compare_state.py` 在发现任意数组不一致时返回非零退出码，因此套件的
成功状态不会只依赖日志文本。

新增 detector 回归使用 17×13×23、8 步、CPML、plane source 和 detector。
serial、fast、record 三条路径的 E/H/`psi_E`/`psi_H` 状态均与原始 fdtdx
逐元素一致。record 路径和 fast 路径的 phasor 也与 serial 路径逐元素一致。
fast detector 保留了字段更新的并行执行，并使用与 reference 相同的
float32 累加顺序，避免并行归约带来的舍入差异。

2026-12-21 在 NVIDIA A100-PCIE-40GB 上运行精度套件。17 个 kernel cases 和
8 个 short-sequence cases 全部通过。每个 case 的 E、H、`psi_E`、`psi_H` 都是
`array_equal=True`，最大绝对误差和最大相对误差均为 0。新增 C++ CPML 和 C++
plane source case 也包含在这次运行中。manifest 中的 2 个端到端条目仍未在这次
套件命令中执行，不能把它们写成已通过。

随后单独运行了真实 M 档端到端 source + detector 输入。该任务使用
80×80×600、16,784 步、A100 和 `--record-detector`，CUDA kernel 时间为
`13.945555687 s`，主机 detector 归约为 `0.350477785 s`，wall time 为
`46.79 s`。与完整 reference 比较的结果如下。

| 状态 | array_equal | max_abs | nonzero |
|---|---|---:|---:|
| E | false | 2.09020072e-08 | 11,518,010 |
| H | false | 2.81775101e-08 | 11,519,572 |
| psi_E | false | 3.69100093e-08 | 2,534,375 |
| psi_H | false | 2.79673475e-08 | 2,534,393 |

因此完整 M source 长序列仍未达到 bitwise 等价。该结果是失败证据，不能用
短序列的逐元素一致替代。

随后在同一 A100 上执行 `tests/run_stepwise_precision.sh`，6 个输入族、32 个
时间前缀全部通过。该运行使用 `--checkpoint-prefix` 导出的每步完整状态，且
比较器在任意数组不一致时返回非零退出码。

2026-12-22 在 `octave` 分区的 NVIDIA A100-PCIE-40GB 上重新复核了完整 M 网格的
Python eager reference 前缀。任务显式使用原始 fdtdx 导出的
`fdtd_M_profile_gpu.npz`，避免从二进制 `a/b/invk` 反推 CPML profile。1、2、4、8、
16、32、64、128、256、512 和 1024 步的 E、H、`psi_E`、`psi_H` 均为
`array_equal=True`，最大绝对误差、最大相对误差和差异元素数量均为 0。该结果
验证的是 eager 更新路径，不能扩展为 JAX `lax.scan` 或 16,784 步端到端通过。

另外执行了 C++ plane source 专用的 32 步 checkpoint 测试，32 个时间前缀全部
逐元素一致。完整 M 的差异只在长时间传播后出现，短 source checkpoint 不能
替代 16,784 步端到端验证。

在 A100 上新增 `tests/generate_fdtdx_original_scan.py`，它在导入
`bench_fdtdx_optimized.py` 后恢复 `fdtdx.core.physics.curl.curl_E` 和
`curl_H`，再执行原始 fdtdx 的 `jax.lax.scan`。这样可以把 JAX scan 执行图
和 Python eager reference 分开测量。128 步真实 M 前缀的 scan 结果与 CUDA
相比为：

| 状态 | array_equal | max_abs | nonzero |
|---|---|---:|---:|
| E | false | `1.9064611e-15` | 1,192,226 |
| H | false | `3.5527137e-15` | 1,217,119 |
| psi_E | false | `1.0360272e-19` | 281,600 |
| psi_H | false | `1.2975486e-19` | 268,800 |

同一 case 通过 eager reference 时在已验证的 1 到 1024 步保持逐元素一致。
两种 reference 都调用未修改 fdtdx，区别来自 JAX 的编译执行图。单点 trace
显示，scan 路径在 `(17,25,355)` 第 90 步首先出现差异，首个差异约为
`4.2e-45`，处于 float32 非规格化数范围。`--ftz=true` 的 A/B 没有改善结果，
正式构建继续使用 `--fmad=false`。

这里还存在一个 reference 输入格式限制。二进制 case 保存的是 `a/b/invk`，
reference 工具为了调用未修改的 fdtdx `curl_E` 和 `curl_H`，会先反推出
`alpha/kappa/sigma`，再由 fdtdx 重算 `a/b`。这个逆变换本身会有 float32 舍入，
所以当前长序列差异同时包含物理场传播的舍入效应和 CPML 系数重建误差。新增的
`tests/diagnose_stored_coefficients.py` 只用于隔离这个因素，直接使用序列化的
`a/b/invk`，不能替代未修改 fdtdx reference。要把完整 M 测例提升到严格 bitwise
结论，还需要保存原始 `alpha/kappa/sigma` 或从原始 fdtdx 对象重新导出它们。

针对 128 步首次差异还做了 `--fmad=true` A/B 编译，E/H 最大绝对误差分别变为
`2.64697796e-23` 和 `1.05879118e-22`，非零差异超过 21 万个，明显劣于
`--fmad=false`。正式构建继续保留 `--fmad=false`。

2026-12-22 新增原始 scan 的局部项诊断。A100 上第 82 步、单元 `(17,25,355)`
的 `curl_H` 和 E 更新与 CUDA 逐元素一致。差异出现在 `curl_E` 的 `dzEx`，其
数值为一个最小的非规格化 float32。继续检查 z 邻居 `(17,25,356)` 后发现该邻居
的 `curl_H.x` 已先出现同量级差异。诊断脚本现在可以逐项输出六个有限差分项，
但这类差异仍来自原始 JAX scan 的执行图舍入，尚未形成可用于正式 runtime 的修复。

为排除 CPML 序列化舍入，另用原始 profile 在 A100 上通过 JAX 重新计算 `a/b/invk`
并替换 CUDA case 后再次运行 128 步 trace。结果仍为 `max_abs=2.06147321e-14`、
`nonzero=251`，和直接使用原 case 的结果相同。因此 profile 重建差异不是当前
scan mismatch 的唯一来源。

## 重现

在 GPU 计算节点执行：

```bash
source scripts/load_env.sh
make CUDA_ARCH=sm_80
srun -p octave --gres=gpu:a100:1 bash -lc \
  'source scripts/load_env.sh && bash tests/run_precision_suite.sh'
```

脚本会重新用原始 fdtdx 生成 reference，然后运行 CUDA binary 并打印每类
数组的误差统计。`tests/data/` 是生成文件，不作为人工修改的 reference
提交到 Git。

也可以在已经分配好的 GPU 节点直接运行架构感知入口。它会读取 GPU 的
compute capability，自动选择对应的 `sm_XX` 目标后重新编译并执行完整回归：

```bash
scripts/run_gpu_precision.sh
```

本次实测使用 A100 和 `sm_80`。V100 运行时应使用 `sm_70`，避免使用不匹配的
GPU 二进制。

## 当前精度边界

无损专用 kernel 会改变浮点运算顺序。它曾在随机场测试中产生明显差异，
所以当前自动路径使用保持 reference 运算顺序的通用 kernel。专用 kernel
只有在通过同样的 bitwise 回归后才能重新启用。

## 2026-12-22 coefficient diagnostic platform guard

`tests/diagnose_stored_coefficients.py` 现在要求通过
`FDTD_REFERENCE_PLATFORM=cpu` 或 `FDTD_REFERENCE_PLATFORM=cuda` 明确选择 JAX
reference backend，并在输出中打印所选平台。项目的 `scripts/load_env.sh` 默认
把 JAX 设为 CPU，这是为了保证生产运行不依赖 JAX。此前该诊断脚本使用
`setdefault("cuda")`，在加载统一环境入口后可能实际运行在 CPU，不能作为 A100
reference 证据。#103 修复了这个验证工具问题，未改变生产 C++/CUDA 代码。

同一单点 trace 还分别使用未修改 fdtdx 的 JAX CPU 和 JAX GPU `lax.scan` 做了
对照，网格为 `80×80×600`、128 步、单元 `(17,25,355)`。CUDA 使用
`--fmad=false`。JAX GPU reference 在第 81 步首先产生 `-1e-45` 的非规格化值，
JAX CPU reference 到第 89 步才产生第一个非零差异，CUDA 与 CPU reference 也在
第 89 步才开始分歧。

| 对比 | 首次差异 | 最大绝对误差 | 差异元素数 |
|---|---:|---:|---:|
| JAX CPU scan vs CUDA | 89 | `2.0614729e-14` | 202 |
| JAX GPU scan vs CUDA | 81 | `2.0614732e-14` | 251 |
| JAX CPU scan vs JAX GPU scan | 81 | `3.3881318e-21` | 242 |

这项结果说明第 81 步的非规格化差异首先由 JAX CPU/GPU scan 后端的浮点执行差异
触发。它不能证明完整长序列已经 bitwise 一致。严格精度结论仍以未修改 fdtdx
的 eager reference 和逐步 checkpoint 为准，JAX scan 结果单独记录为后端敏感的
诊断口径。

`tests/compare_scan_backends.py`（#104）现在可以对同一 metadata 下的 CUDA、JAX
CPU scan 和 JAX GPU scan trace 做成对比较，并同时报告 trace index、对应更新步、
分量编号、最大绝对误差和非零差异数。这样后续新增 reference backend 时可以
复用同一比较器，避免只看汇总误差而遗漏首次分歧位置。

`tests/run_scan_backend_matrix.sh`（#105）把这项诊断固化为 octave/A100 入口。
它会在同一个作业内生成 JAX CPU reference、JAX GPU reference 和 CUDA trace，
随后调用统一比较器。脚本会检查 Slurm 分区和 GPU 型号，避免在错误节点上产生
不可比较的结果。脚本已完成 shell 语法检查，并在后续资源窗口取得了下面的
实际 A100 输出。

2026-12-22 在 octave 的 NVIDIA A100 上实际运行了 #105，使用完整 M 网格、128
步和 trace cell `(17,25,355)`。结果为：

```text
cpu_vs_cuda array_equal=False max_abs=2.06147287e-14 nonzero=202
  first_trace_index=89 first_update=90 first_component=4
gpu_vs_cuda array_equal=False max_abs=2.06147321e-14 nonzero=251
  first_trace_index=81 first_update=82 first_component=4
cpu_vs_gpu array_equal=False max_abs=3.38813179e-21 nonzero=242
  first_trace_index=81 first_update=82 first_component=4
```

这项运行确认了 #104 的已有结果来自真实 A100，而不是离线文件或 CPU 伪装。

同一 A100 上运行新增的 `subnormal_9x8x11_s4`，z-profile 自动回退到 dense
CPML，4 步结果与未修改 fdtdx 的 CPU 和 GPU reference 均为：

```text
E/H/psi_E/psi_H array_equal=True max_abs=0 max_rel=0 nonzero=0
```

同一资源窗口还重新运行了 `tests/run_detector_precision.sh`，包含 random、zero、
degenerate grid、sparse CPML 和 detector serial/fast/record 路径，最终输出为：

```text
detector_precision_passed=true
```

为避免逐前缀脚本重复编译造成 octave 10 分钟时限超时，#107 新增
`tests/run_full_source_state_precision.sh`。该入口使用原始
`fdtd_M_profile_gpu.npz`，一次性比较完整 M 网格的最终状态。A100 上执行 1,024
步的结果为：

```text
E/H/psi_E/psi_H array_equal=True max_abs=0 max_rel=0 nonzero=0
full_source_state_1024_passed=true
```

此前不带 `--profile` 的逐前缀命令在 128 步以后出现差异，是因为工具从序列化
`a/b/invk` 逆推 CPML profile。该差异属于 reference 重建误差，不能作为 CUDA
kernel 误差。使用原始 profile 后，1、2、4、8、16、32、64、128、256 步逐前缀
结果以及一次性 1,024 步完整状态均逐字节一致。

随后在同一 octave/A100 作业中运行了：

```bash
STRUCTURED_ONLY=1 bash tests/run_precision_suite.sh
```

本次结构化 suite 覆盖 subnormal、zero、impulse、extreme、lossless、degenerate
grid、thin-z、checkerboard、sparse、ramp、sinusoid、C++ source waveform、对象
API、CUDA Graph、detector 和 M 档 128 步 guard。所有状态数组比较均为
`array_equal=True max_abs=0 max_rel=0 nonzero=0`，关键汇总输出为：

```text
detector_precision_passed=true
m_case_bitwise_equal=true steps=128
source_guard_passed=true
```

## 2026-12-22 纯 C++ setup API

`feat#31` 到 `feat#35` 将 case、source、detector、waveform、CPML 和材料
参数的 binary 边界逐步抽成纯 C++ API。host smoke tests 检查了数组大小、元数据
和 writer/reader 往返。`feat#35` 还用同一随机种子、同一输入参数，把 API 版本
和拆分前的 generator 逐字节比较，case、source、detector 三个文件均为
`cmp` 一致。这个结果验证 setup 层没有改变输入数据，不能替代 CUDA kernel
在 A100 上的端到端精度回归。

同一输入的三个 generator 文件还固定了 SHA-256 回归值，见
`tests/check_generator_hash.sh`。这可以捕获随机序列、CPML 公式或 source/detector
phase 生成顺序的意外改变。

## 2026-12-22 可复用 C++ CUDA stepper API

`feat#38-cpp-cuda-stepper-api` 新增 `fdtdx_cuda::CudaStepper`。它直接在 C++
进程内分配 CUDA 状态、执行 E/H 时间步，并可绑定已有的 `SourceData` 和
`DetectorData`。kernel 定义从 CLI 文件抽到共享 CUDA 头，CLI 和对象 API 使用
同一组更新 kernel。

在 `octave` 分区 NVIDIA A100-PCIE-40GB 上，使用 9×8×11 网格、CPML、8 步
Gaussian uniform `Ey` source 和 detector，`tests/cuda_stepper_smoke.cpp` 将
对象 API 输出与现有 CLI 输出逐字节比较，结果为：

```text
cpp_stepper_smoke_passed=true steps=8
cpp_stepper_source_detector_bitwise_equal=true
```

比较覆盖完整 E、H、`psi_E`、`psi_H` state binary 和四个 detector phasor
float32。这个工作证明了可复用 C++ runtime 接口的数学路径与已有 CLI 等价，
没有把接口调用的结果写成新的性能提升。

## 2026-12-22 C++ stepper CUDA Graph 调度

`feat#39-cpp-stepper-cuda-graph` 为 `StepperOptions::enable_cuda_graph` 增加了
对象 API 的 Graph 路径。没有 source 或 detector 时，`run` 捕获两个 E/H 时间步
并对奇数步提交一个 tail Graph。source/detector 仍走普通 stream，因为它们的
样本索引必须随时间步变化。若同一个对象先调用 `step` 再调用 Graph 批次，
Graph 指针方向会被标记为失效，后续自动回退普通 stream。

A100 回归结果如下：

```text
cpp_stepper_graph_bitwise_equal=true
mixed_graph_fallback_bitwise_equal=true
```

两项比较分别覆盖 7 步纯传播 Graph，以及先单步再批量运行的混合调用。状态
文件与现有 CLI 逐字节一致。该项验证了调度接口等价，当前没有单独报告对象
API 的 speedup。

## #41 和 #42 原版完整 M 对照与探测器插值修复

使用 HOLO 指定的 fdtdx 0.6.2，校验安装记录中的 Python 文件后调用
原版 run_fdtd，JAX 0.7.2，float32，随机键 0，x 偏振，5 nm，
80×80×600，16,784 步。作业 333994 在 octave A100 导出
tests/data/upstream_m.bin，SHA256 为
`e3bad8336d0d9570676c1ad9e1556e9a1d190f6f7f965b72fda3b1396d860c68`。
历史 fdtd_M_full_expected.bin 的四组场均与它不同，后续以原版直接输出为准。
原版编译 2.432 秒，执行 49.149 秒，未计文件读写。CUDA 使用已有输入文件，
其生成过程与原版内部输入的逐位等价性仍待核实。

作业 333995 和 333996 使用 --record-detector。原代码用 q+nz 读取下一层，
实际跨到了 y 邻居，行末还会越过平面。修复后读 q+1，顶层用零填充。
三条路径共享此插值。CUDA 程序耗时从 9.249 秒到 9.172 秒，单次测量，
不据此认定加速。下表与原版直接比较，所有行 array_equal=False。

|量|最大绝对误差|最大相对误差|差异数量|
|---|---:|---:|---:|
|探测器修复前|0.08205104|0.035998736|2|
|探测器修复后|8.734267e-6|3.8320363e-6|2|
|E 前后相同|2.1668825e-8|292948.188|11518089|
|H 前后相同|2.98077794e-8|168995.438|11519608|
|psi_E 前后相同|3.69894053e-8|217518|2534384|
|psi_H 前后相同|2.66046207e-8|311201.844|2534396|

作业 333998 对 4×2×5、1×4×3、2×1×1 的单步线性场测试共七个位置，
串行、并行和记录后归约均与原版 interpolate_fields 的平面均值相同，
array_equal=True，最大绝对误差、相对误差和差异数量均为零。
此测试只隔离插值，完整仿真仍未通过。

```bash
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=8G tests/run_detector_precision.sh
srun -N1 -n1 -p octave --gres=gpu:a100:1 -c8 --mem=32G tests/run_original_m.sh
```

## #43、#44 完整 M 场量逐字节一致，探测器未通过

A100-PCIE-40GB，fdtdx 0.6.2，JAX 0.7.2，float32，键 0，x 偏振，
80×80×600，16,784 步。参考来自 #41 的 run_fdtd，SHA256 同上。
测试输入导出只用原版光源及旋度函数，未从最终参考场提取数据。

1. 作业 333999 的第 2 步电场在 z=437 有 6400 点不同。原版光源直接计算
   与历史表的完整序列相比，Ex 有 2075 个时间样本不同，Hy 有 2036 个。
   改用直接采样后，作业 334003 的第 2、4、16、32、64、65、66 步全部一致。
2. 对吸收层递推 ψ'=bψ+aΔ，用单位差分配零初值测 a，再用零差分配单位初值测 b。
   两条 z 剖面的 a 各有 183 项与旧输入不同，最大绝对差 4.47e-8，b 全相同。
   更新测试输入后，作业 334004 的第 72、80 步四组场一致。128 步辅助场
   一致，电磁场仍有 289826、301919 个差异。
3. CLI 的 --material-first 先用 float32 算 c×逆介电常数，再乘旋度。
   默认保留逐步运行的顺序。作业 334007 实验版本的第 128、1024 步全部一致。
   正式构建 nvcc -O3 --fmad=false -arch=sm_80，作业 334010 的结果如下。

|量|array_equal|最大绝对误差|最大相对误差|差异数|
|---|---|---:|---:|---:|
|E、H、psi_E、psi_H 各自|True|0|0|0|
|探测器两个复数|False|1.0464816e-5|4.5912902e-6|2|

状态文件前 276480012 字节通过 cmp。探测器使用历史相位表及 --record-detector，
脚本仍返回 1。时间推进 4.552 秒，探测器归约 0.357 秒，CLI 共 11.214 秒，
不含测试输入生成。纯 CUDA 运行时检查通过。光源和吸收层输入的独立 C++ 生成
尚待验证，此结论仅适用于指定输入与 CLI 选项，不延伸到对象 API。

按 #41 的完整命令运行 tests/run_original_m.sh 会重新生成参考及输入。
若已有 upstream_m.bin、direct_cpml.bin 和 direct_source_16784.bin，
可追加 --reuse。短序列诊断在同一 octave A100 分配内执行以下命令。

```bash
source scripts/load_env.sh
python tests/check_upstream_source.py
python tests/probe_upstream_cpml.py
FDTD_PREFIX_CASE=tests/data/direct_cpml.bin FDTD_PREFIX_SOURCE=tests/data/direct_source_1024.bin \
  python tests/upstream_prefix.py 72 80
```

## #45 完整 M 的场量和探测器均与原版逐字节一致

2026-12-22，octave A100-PCIE-40GB，nvcc -O3 --fmad=false -arch=sm_80。
沿用 #41 的 fdtdx 0.6.2、JAX 0.7.2 和 #44 的输入生成方法。
x 偏振，5 nm，80×80×600，16,784 步。作业 334012 复用输入，334013
重新运行未修改的 run_fdtd 并重新生成输入。两次参考哈希均与 #41 一致。

| 输出 | array_equal | 最大绝对误差 | 最大相对误差 | 差异数 |
|---|---|---:|---:|---:|
| E、H、psi_E、psi_H 各自 | True | 0 | 0 | 0 |
| Ex、Ey 两个复振幅 | True | 0 | 0 | 0 |

状态文件和探测器另做字节比较。此前 #44 的探测器最大绝对误差为 1.0464816e-5。
探测器测量通过平面的光波强度和相位所需的复振幅。每步先把电场插值到同一位置，
每个点乘以该时刻的复相位，再求空间平均，最后按时间累加。
--detector-clock 使用秒和弧度每秒，覆盖文件中的相位表。先将步数乘以时间间隔并舍入，
再乘角频率。角频率来自 float32(2π) 乘 float32(c/633 nm)。
--plane-detector 每个偏振使用一个 416 线程块，每线程跨 416 点累加，
13 个 warp 各自按 16、8、4、2、1 的距离成对求和，首个 warp 再合并 13 项。
这与原版在此网格的求和顺序一致。其他网格及其他编译器仍需独立验证。
保留原串行及记录路径。无需把每步两张平面拷回 CPU，节省 859340800 字节记录空间。

作业 334013 原版编译 2.339 秒、编译后执行 49.155 秒。CUDA event 4.732 秒，
CLI 含输入输出 8.984 秒，未含输入生成。两者计时边界不同，不作为端到端加速比。
作业 334014 用原版 PhasorDetector.update 独立验证 80×80×2 随机场，种子及步数
分别为 (17,1)、(23,19)、(89,257)，三组复数均逐字节相同，误差及差异数均为零。
另通过七个插值位置的检查。当前仅验证 CLI 的选定选项。原版生成测试输入，
独立 C++ 输入生成和对象接口的等价性仍需验证。

```bash
source scripts/load_env.sh
make -j2
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G bash -lc 'source scripts/load_env.sh && python tests/check_plane_detector.py'
srun -N1 -n1 -p octave --gres=gpu:a100:1 -c8 --mem=32G tests/run_original_m.sh
```

## #48 独立 S 与 M 双偏振回归

作业 334026 使用未修改 fdtdx 0.6.2、JAX 0.7.2、float32、随机键 0 生成 S 参考。
40×40×300 网格的吸收层每侧 50 格，光源和探测器 z 坐标分别为 218 和 96。
探测器对 1600 点按每偏振 128 线程跨步累加，再归并四个 warp。
作业 334031 以 40×40×2 随机场单独核对探测器，种子和步数分别为
(17,1)、(23,19)、(89,257)，三组均逐字节一致。
作业 334032 在 octave A100-PCIE-40GB 上运行独立二进制，
nvcc -O3 --fmad=false -arch=sm_80，场更新每块 128 线程。四次运行均对
E、H、psi_E、psi_H 和两个复振幅整体执行 cmp，array_equal=True，
最大绝对误差、相对误差、差异数均为零。以下均为单次时间，不用于推断偏振间性能差异。

|网格|偏振|步数|GPU 推进含探测器 (s)|CLI 含初始化和文件输出 (s)|
|---|---|---:|---:|---:|
|40×40×300|x|8392|0.484|0.889|
|40×40×300|y|8392|0.375|0.708|
|80×80×600|x|16784|4.659|5.447|
|80×80×600|y|16784|4.657|5.443|

S 参考的 SHA256 分别为
`41dbb32762a20ec6c7666862c97d5f1e0f95a7cb614fb87fc5687c71246fd8aa` 和
`4c8771c2c9198b0b230bc3607cdceaccac8544a6a5487c64d1f72d2d8fc969d5`。
复现命令见 README。两种规格均为同一对齐网格的矩形柱。

## #53 跨作业保存原版参考

octave 单作业上限 10 分钟。测试工具用未修改的 fdtdx 0.6.2 自带的
custom_fdtd_forward 按绝对步数推进。介质柱材料无色散，恢复 18 个场分量
和两路探测器的复数累加值即可。输出写完才更名，分段文件与 run_fdtd
一次完成的参考文件分开保存。仅适用于此处固定的材料和探测器配置。

S，x 偏振，40×40×300，float32，随机键 0。作业 334048 保存第 4173 步，
首次恢复因嵌套字段赋值错误失败。改用原版容器 aset 后，334049 恢复至
8392 步，完整状态和探测器分别与未分段 upstream_s.bin 逐字节一致，
array_equal=True，最大绝对误差、最大相对误差和非零差异均为 0。
分段执行时间为 1.608 和 1.692 s，编译为 2.295 和 2.307 s，均不含 I/O。
该测试验证参考恢复机制，不计入加速比。

```bash
source scripts/load_env.sh
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=24G -c4 tests/run_reference_interval.sh s x 0 4173
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=24G -c4 tests/run_reference_interval.sh s x 4173 8392
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=2G cmp tests/data/segment_s_8392.bin tests/data/upstream_s.bin
```

## #54 L 网格和探测面归约

原生 L 使用 2.5 nm 网格，160×160×1200，200 层上下吸收边界，光源
z=874，探测器 z=382。x 偏振第 4096 步原版参考由作业 334050 使用
未修改的 fdtdx 0.6.2 生成，编译 2.189 s，执行 92.578 s。文件原子更名后，
外层脚本发生 stale file handle，Slurm 标记失败。已独立核实文件尺寸
2,211,840,028 字节以及全部内容。作业 334057 证明沿用 M 的探测器时，
18 个场分量完全一致，但探测器的最后一个 float32 存在差异。

160×160 平面上原版先求 128 组连续 200 点的和，每组以 32 为步长，
随后按间距 32 累加四组，再用 warp 归约。作业 334053 旧算法在随机种子
17、1 步时最大绝对误差 4.656613e-10，最大相对误差 1.10871085e-7，
有 1 个复数值不同。作业 334056 新实现对 160×160×2 冻结场的
(种子, 步数) = (17,1)、(23,19)、(89,257) 均通过。L 第 4096 步也通过
完整比对，场与探测器各自 array_equal=True，最大绝对误差、最大相对
误差及非零差异数均为 0。

单次 A100 PCIe 40GB，128 线程更新场，探测器每分量 1024 线程。
nvcc -O3 --fmad=false -arch=sm_80 增量构建 4.932 s。4096 步 CUDA
完整程序 10.065 s，GPU event 8.232 s，状态回传 0.263 s、写入 1.235 s。
参考与 CUDA 分属两个作业，此处不据此计算正式加速比。复测命令见 README。

## #55 同一 GPU 上两个 C++ 仿真实例互相覆盖系数

CudaStepper 的材料表和吸收层系数原先放在模块共享的常量内存。
先初始化 A，再初始化 B，会让 A 读到 B 的材料或边界。改为每个实例持有
独立的深度系数数组与材料表。CUDA Graph 捕获这些独立的地址。
仅在各项简化条件通过检查后，才省去全网格的单位系数和零电导率数组。
命令行的原生网格仍按 #52 读取系数，通用文件路径保留原实现。

作业 334066 在 A100 PCIe 40GB 上用 9×8×11 随机场和非零吸收层历史量
复现故障。种子 55，每组 3 步。变更第 4 至 6 层的逆介电常数或前两层的
历史量衰减系数，交换初始化顺序，并分别使用普通流、CUDA Graph。
8 组中每组第一个对象均出错。改变材料时，电场和磁场分别有 1440 和
1656 个数不同，最大绝对误差分别为 0.132491276 和 0.345056623。
改变边界时，两组历史量各有 288 个数不同。

修复后作业 334067 和 334069 分别测试 9×8×11 和 9×8×1200，
16 组共 32 份状态全部逐字节相同。E、H、ψ_E、ψ_H 各自 array_equal=True，
最大绝对误差、最大相对误差和非零差异数均为 0。短序列参考由
generate_original_fdtdx_case.py 调用未修改的 fdtdx curl_E、curl_H 并按
材料更新式组合产生，属于代码区域验证。非分层随机系数另以 4 步验证普通
执行与 Graph 回退。该修复不主张加速比。节点本地 make 构建 7.114 s，
另用 CMake 构建 8.270 s，nvcc 12.4，sm_80，--fmad=false。

```bash
source scripts/load_env.sh
cmake -S . -B build-a100 -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release
cmake --build build-a100 -j2
for nz in 11 1200; do
  FDTD_BUILD_DIR=build-a100 ISOLATION_NZ=$nz srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=12G tests/check_stepper_isolation.sh
done
```

## L 全部 33,568 步的最终验收

原始 fdtdx 0.6.2，JAX 0.7.2，float32，键 0。x 偏振从 0、4096、
18832 步开始三个区间，作业 334050、334055、334064。y 偏振从 0、
16784 步开始两个区间，作业 334054、334065。首段作业 334050 的退出异常
及文件检查见 #54。其余分段均成功。每个最终参考含 12 字节网格头、
2,211,840,000 字节场数据与 16 字节探测器。

- 334071 对比 #54 作业 334061 保存的完整结果，两种偏振均通过。
- 334070 使用 #55 CMake 产物核对 x 第 18832 步、y 第 16784 步。
- 334068 使用 #55 Make 产物分别核对两种偏振的最终场和探测器，并重测
  XL 双偏振。所有比较逐字节通过，场和探测器的 array_equal=True，
  最大绝对误差、最大相对误差与非零差异数量均为 0。

| #55 L 单次计时，秒 | 完整 CUDA 程序 | GPU event | 场回传 | 场写入 | 原版分段执行合计 | 原版分段编译合计 |
|---|---:|---:|---:|---:|---:|---:|
| x | 69.444 | 67.518 | 0.276 | 1.243 | 758.774 | 6.867 |
| y | 69.529 | 67.509 | 0.239 | 1.436 | 758.604 | 4.922 |

原版分段计时不含恢复和输出，不能与 CUDA 进程时间直接计算加速比。
所有 GPU 作业均在 octave 的 A100 PCIe 40GB 上执行。

## #57 时间分块

334078 使用随机种子 57 和 157，在 9×8×97 小网格中把非零吸收层历史量
放在 z 两端和块交界前后，连续推进 3 步，核对未修改 fdtdx 旋度函数组成
的逐步参考。334076 对比未修改 fdtdx 0.6.2 完整仿真参考，S 双偏振分别用
32 层 × 15 步和 128 层 × 63 步，XL y 偏振用 64 层 × 7 步，M 双偏振用
默认 64 层 × 24 步，L x 偏振前 4096 步也测了 64 层 × 24 步。覆盖短尾块、
最后一个不完整批次、两端吸收层、光源和探测面。所有场与探测器逐字节相等，
array_equal=True，最大绝对和相对误差、非零差异数均为 0。无效宽度、深度、
缺参数、双缓冲冲突和超出仿真步数均被拒绝。

```bash
source scripts/load_env.sh
make -j2 all build/fdtd_cpp_stepper_smoke && tests/check_pure_cuda_runtime.sh
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=8G tests/check_time_region.sh
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=12G tests/check_time_blocks.sh
```

作业 334077 在 octave A100 运行 tests/run_precision_suite.sh，全套用时
5 分 45 秒，37 组场比对通过，包含随机、零场、极值、薄网格、有损和无损
材料、CPML、光源、探测器、C++ 接口和原有 CUDA Graph 路径。
该回归使用 #57 编译产物，执行开始时工作树尚未提交，因此脚本记录的
HEAD 是父提交 35f734b。另用 334076 和 334078 验证新增的原生分块路径。

## #58 重放含光源和探测器的时间块

原生 64 层 × 24 步的 M 默认重放 699 次，余下 8 步按全局步号直接执行。
作业 334081 对 M 两个偏振完整推进，另测 S x 偏振 32 层 × 8 步（无尾步）、
S y 偏振 64 层 × 13 步（余 7 步）、XL x 偏振 128 层 × 24 步和 L x
偏振前 4096 步 128 层 × 24 步。拒绝互斥选项。作业 334083 单独生成
原始 fdtdx 0.6.2 的 M x 偏振第 49 步参考，测试 24 步块（重放两次余
一步）和 25 步块（不足两批，直接执行）。全部比较中，完整状态和探测器
各自逐字节相同，array_equal=True，最大绝对误差、最大相对误差及非零
差异数均为 0。长序列测试命令见 README。短序列复现如下。

```bash
source scripts/load_env.sh
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=24G -c4 tests/run_reference_interval.sh m x 0 49
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=12G bash -ec '
  dir=$(mktemp -d)
  for d in 24 25; do
    build/fdtd_step_kernel --pillar-m "$dir/state" x --steps 49 --time-block 64 "$d" --block-graph
    cat "$dir/state" "$dir/state.phasor" | cmp - tests/data/segment_m_49.bin
  done
  rm -rf "$dir"
'
```

## #59 矩形柱的亚网格覆盖率

在 octave 的 A100 PCIe 40GB 上对比未修改 fdtdx 0.6.2，float32，
key=0。只调整 HOLO 输入的柱宽。原版按每格 64 点生成掩膜，CUDA
在每轴分别数 8 个点再相乘。所有数值检查均 array_equal=True，
max_abs=0，max_rel=0，并额外比较原始字节。

| 作业 | 网格与输入 | 验证内容 |
|---|---|---|
| 334087 | S、M、L 每种 32 组 | 柱底和柱顶各取相邻两层，比较逆介电常数 |
| 334085 | S 40×40×300，8392 步，x/y，4 种尺寸 | 8 次完整仿真 |
| 334086 | M 80×80×600，16784 步，x/y，203.75 × 117.5 nm | 2 次完整仿真 |
| 334084 | 默认尺寸 S、M、XL 双偏振全程，L x 前 4096 步 | 7 次已有原版参考文件回归 |

完整仿真比较 E、H、两组吸收层辅助场和两路复振幅。S 的四种尺寸为
203.75 × 117.5、0 × 120、400 × 400、201.249999 × 118.75 nm。
局部测试每种网格使用 20 组固定种子随机宽度、3 组默认或极端宽度，
以及边界值和两侧相邻双精度浮点数的 3 × 3 组合。另有 9 组非法参数均拒绝。
变宽后的 L、XL 还没有做全程验证。复现命令见 README。

## #60 M 的横截面连续布局

octave A100 PCIe 40GB，float32，--fmad=false。以下与未修改 fdtdx
的检查均逐字节相同，array_equal=True，max_abs=0，max_rel=0。

- 334094，tests/check_time_region.sh。原版 CPU 参考和 GPU 实现各推进三步。
  9×8×97 深度布局种子 57、157，8×80×97 横截面布局种子 60、160。
  随机初始场，分块边缘和两端设置非零吸收历史量，核对全部 18 分量。
- 334091、334092，原版 GPU 参考。S 的 x 偏振 8392 步和 M 的 x、y
  偏振 16784 步，所有场与两路复振幅一致。M 的 y 偏振还关闭了图重放复测。
- 334093，M 的 y 偏振 203.75 × 117.5 nm，16784 步，
  tests/check_pillar_widths.py 直接与原版 GPU 结果比较。
- 334090，M 的 y 偏振六种时间分块参数全程均与原版文件一致。
  另在 334092 对比两种 CUDA 布局的第 1、47、48、49、811 步。
  后五项仅作回归补充，未单独生成原版参考。

## #61 高分辨率 L 的横截面布局和时间分块

参考为未修改 fdtdx 0.6.2，float32。完整场和探测器分别做逐字节检查，
通过的场（E、H、ψ_E、ψ_H）和两路 complex64 复振幅均为
array_equal=True、max_abs=0、max_rel=0、nonzero=0。

- 334096，tests/check_time_region.sh，原版 CPU 局部参考，3 步。
  9×8×97 旧布局、8×80×97 M 布局、8×160×97 L 布局，
  各两个随机种子。L 在第 24、48、72 层附近覆盖非零吸收历史量，
  包含两个 z 端点及 x/y 周期边界。6 组全部 18 分量一致。
- 334099，tests/check_large_planes.sh prefix。L 的 x 偏振 4096 步，
  比对 tests/data/segment_l_4096.bin。横截面布局 16×7、24×11、
  32×15、40×19、48×23、64×24、128×24，旧深度布局 32×15，
  关闭图重放的默认块，9 组全部一致。随后 tests/check_plane_layout.sh
  对 M 的 x/y 全程 8 次与原版文件核对通过。另有 5 组短步数布局互比通过。
- 334098，tests/check_large_planes.sh checkpoints。L 的 x 第 18832 步、
  y 第 16784 步和第 33568 步分别对照 segment_l_18832.bin、
  segment_l_y_16784.bin、segment_l_y_33568.bin。每份比较 2,211,840,012
  字节场文件和 16 字节复振幅，全部一致。原版 GPU 分段参考沿用 #54。
- 334097，tests/check_large_planes.sh full。L 的 x 偏振 33568 步，
  旧版整网格双缓冲和新默认各三次，六份状态和探测器全部与
  segment_l_33568.bin 一致。

## #63 双介质条的 351 波长探测器

作业 334104、334107，octave A100 PCIe 40GB，nvcc -O3 --fmad=false
-arch=sm_80。S 与 M 各取相邻两个深度的随机电场，40×40×2、80×80×2，
种子为 63 + 起始步 + 步数。原版 fdtdx 0.6.2 的 interpolate_fields 和
PhasorDetector.update 给出参考。按 [x,y,z] 和 [z,x,y] 两种布局分别测试。
步号 0 和 1 单步，从 0 起 19 步、从 937 起 257 步，另在 S 的第 104800
步和 M 的第 209700 步起测 17 步。每次先将累计值清零。

20 组角频率（351 个 float32）及 20 组复振幅（351×2 个 complex64）
分别 array_equal=True、max_abs=0、max_rel=0、nonzero=0，字节完全相同。
每个频率和分量独占一个线程块，S 每块 128 线程，M 每块 416 线程。
每个采样点先乘相位再按原版次序相加。测试使用固定电场，未计完整传播时间。

```bash
source scripts/load_env.sh
make build/bic_detector
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=32G -c6 python tests/check_bic_detector.py
```

## #64 双介质条传播与完整探测

octave A100 PCIe 40GB。未改动的 fdtdx 0.6.2，key=0，float32，
x 偏振。以下场与复振幅分别 array_equal=True、max_abs=0、max_rel=0、
nonzero=0，逐字节一致。

- 334110，S 第 1025 步、M 第 2049 步。空基底、12°、0°、−9.5°，
  共 8 组场 E、H、ψ_E、ψ_H 和全部 351×2 复振幅。直接使用原版
  custom_fdtd_forward 在相同步数停止，检查了分块和尾部的累计相位。
- 334112，S 的 12° 默认结构，完整 104900 步。原版 run_fdtd
  和 CUDA 的 18 分量状态与 702 个复振幅全部相同。
- 334103、334108、334109，S 的空基底和 12° 结构全程复振幅，
  与 HOLO 原始 bench_bic_fdtdx.build 返回值逐字节相同。
- 334111，原单柱 S/M 的 x、y 偏振 4 份状态和单波长输出回归通过。

## #65 相对透射率

作业 334113，A100 计算节点，C++ 后处理采用 GCC 12.2，-O3 -std=c++17
-ffp-contract=off，Make 增量编译 0.699 秒。原版 HOLO 以 complex64
执行 np.abs(e1[:, i] / e0[:, i]) ** 2。C++ 保留复数除法中对缩放后分母
先取倒数再相乘的顺序。模长按较大分量缩放，在根号内显式调用一次
std::fma(t,t,1.f) 以匹配当前环境 NumPy 的向量运算。这是独立的主机端
后处理，场更新和相位累加继续禁用乘加融合。更换 NumPy 版本、CPU 向量
指令集或编译选项后应重跑对照。

16 组随机复数（种子 65–80）各取两个分量，另含等幅实虚部、纯实、纯虚、
零分子。S 的 351 点真实 x 偏振透射率从两份 CUDA 输出生成，对照两份
原始 fdtdx 复振幅计算出的透射率。CSV 读回 float32 后，上述 33 组均
array_equal=True、max_abs=0、max_rel=0、nonzero=0，字节相同。拒绝了
全零分母、截断、额外字节和非有限分母。作业 334114 使用另一套 CMake
Release 构建（配置和构建 11.848 秒），S 两份光谱与原版相同，CSV 与
Make 结果逐字节一致。

作业 334105 和 334106 分别完成原版 M 双条和空基底 209800 步。
作业 334119 用 tests/run_bic.sh m compare 核对 334109 保存的两份 CUDA
输出，均与原版逐字节相同。用 tests/check_bic_transmission.py 80
检查 CSV 的 351 点透射率，同样 array_equal=True，max_abs=0，
max_rel=0，nonzero=0。M 的完整参考只有探测值，18 个场分量目前核对到
2049 步。作业 334116 还在同一张卡上重跑 S 原版和 CUDA，核对两份复振幅
以及 CSV 文本。

## #66 多波长分段参考

为接近 600 秒时限的原版仿真提供分段校验方式。测试脚本调用原始
fdtdx 0.6.2 的 custom_fdtd_forward，使用绝对步号，将 E、H、ψ_E、ψ_H
和 351×2 个 complex64 累加器保存在同一个 NPZ 中。后续段恢复全部数组，
只在起始步为 0 时重置容器。仅用于参考生成，CUDA 可执行程序始终从零场运行。

作业 334117，octave A100 PCIe 40GB。默认 12° 双条，x 偏振，S
40×40×270，float32。原版两段各 52450 步，分别 JIT 2.336、2.333 秒，
执行 17.401、18.352 秒。最终探测结果与作业 334103 的单次原版输出
逐字节一致。作业 334118、334120 对照 CUDA 连续运行到两个端点的结果，
场和探测器均为 array_equal=True、max_abs=0、max_rel=0、nonzero=0。
此处未测量分段保存与恢复开销，不能用两段执行时间代替端到端时间。
M 的全程复振幅来自单次原版作业，尚未使用分段方式验证 M 全程场。

```bash
source scripts/load_env.sh
make -j2
for pair in "0 52450" "52450 104900"; do
  read -r begin end <<<"$pair"
  srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=32G -c6 python tests/bic_interval.py 40 bars "$begin" "$end"
  srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=12G python tests/check_bic_interval.py 40 bars "$end"
done
```

如需直接比较一次运行和分段运行，先运行 tests/original_bic.py 40 bars。
已有完整 .bin 时末段自动比对。缺少完整 .bin 时末段将写出分段生成的光谱。

## #67 空基底单列传播

A100 PCIe 40GB，未修改 fdtdx 0.6.2，float32，key=0。下列原版数值
检查均为 array_equal=True，max_abs=0，max_rel=0，nonzero=0，
并逐字节比较。

- 334126，tests/check_bic_detector.py --uniform。每种网格取 5 组
  横向相同、分量和深度随机的电场，步数和种子见 #63。10 组角频率和
  351×2 个复振幅与原版插值及探测器一致。
- 334125，tests/check_bic_fields.py empty。x 和 y 偏振分别对照 S 全程
  104900 步、M 第 4097 步（跨越 4096 步的探测分块），E、H、ψ_E、
  ψ_H 和所有复振幅均相同。
- 334124，S 和 M 各三次新旧 CUDA 交替，x 偏振全程。12 份光谱均与
  原版文件相同。全量状态另与旧 CUDA 交叉检查，不能单独代替原版验证。
- 334127、334128，S 与 M 两次仿真后导出的 CSV 均与原版结果相同。
- 334121、334122 生成 M 的 x 偏振第 104900 步空基底和双条参考，334131 对照两个几何的完整场与探测器，全部相同。

## #68 S 网格和 M 光谱终点

参考为未修改 fdtdx 0.6.2，float32，单卡 A100 PCIe 40GB。场验证逐项
检查 E、H、ψ_E、ψ_H，探测器另行检查 complex64 复振幅。下列通过的
原版数值对比均为 array_equal=True，max_abs=0，max_rel=0，nonzero=0，
并检查字节一致性。

- 334136，tests/check_time_region.sh。原版 CPU 和 CUDA 区域更新 3 步，
  8×40×97 随机场种子 68、168，另有 6 个旧形状回归。仅比对场。
- 334135 暴露单柱错误。40×40×300，8392 步，y 偏振，宽 203.75×117.5 nm，
  全场相同但一个复振幅不同，最大绝对和相对误差分别为 2.3283064e-10
  和 6.135736e-8。416 个线程改变了累加顺序。现按探测面面积选择线程数，
  两种布局的 1600 点单频平面均用 128 线程。未放宽误差要求。
- 334140，tests/check_pillar_widths.py，x、y 偏振各检查上述宽度、
  0×120、400×400、201.249999×118.75 nm 的全程场和复振幅。
- 334134，S 双条与空基底，40×40×270，各 104900 步，x 偏振。
  三次运行的两个 351×2 光谱及透射率 CSV 均与原版逐字节相同。
- 334129、334130 从 #67 的原版中点继续到第 209800 步，分别与
  一次运行的原版光谱逐字节相同。334142 在 80×80×540、x 偏振上
  从零推进空基底和双条，最终场和全部 351×2 个复振幅均与分段原版相同。
- 334140 另核对 S 双条倾角 12°、x 偏振、104900 步的最终场和复振幅。
  334141 核对默认柱 x 偏振，S 全程和 M 80×80×600、16784 步的场和
  复振幅。334144 验证 M 两种布局与选项回退，334145 验证 S 新旧路径，
  含非对称柱 y 偏振。布局互比仅作补充。

## #69 单进程光谱

- 作业 334146，在 A100 PCIe 40GB 对照未修改 fdtdx 0.6.2 的 HOLO
  光谱入口，40×40×270，104900 步，x 偏振，12°。三次单进程的
  双条与空基底两份 351×2 complex64 光谱和透射率 CSV 均逐字节相同。
- 作业 334147，80×80×540，209800 步，x 偏振，12°。两个算例的
  E、H、ψ_E、ψ_H 与 #68 的原版分段终点逐字节一致，array_equal=True，
  max_abs=0，max_rel=0，nonzero=0。复振幅与原版终点和单次光谱一致。
- 作业 334147、334148 还对比了新旧 CUDA 的两份状态、两份光谱及 CSV。
  S 额外覆盖 y 偏振和 −9.5°。错误偏振、非有限倾角、缺少角度及
  不支持的开关均被拒绝。旧 CUDA 互比只作回归。
- 作业 334151，独立 CSV 工具复测种子 65–80 的两种偏振，以及 S、M
  实测光谱，同 HOLO complex64 表达式逐位一致。CMake 生成的单进程
  程序也通过 S 的 CSV 比对，Make 生成的 S 单柱 x、y 结果仍与原版一致。
- 作业 334149、334150，tests/check_pair_fields.py 对照未修改的
  fdtdx 0.6.2，S 全程 x 偏振 12° 和 y 偏振 −9.5°。两种偏振各自
  的空基底和双条 E、H、ψ_E、ψ_H、复振幅以及最终波长和透射率
  均 array_equal=True，max_abs=0，max_rel=0，nonzero=0，字节一致。

## #70 三波长探测器

- 作业 334155，原始 fdtdx 0.6.2 的 interpolate_fields 和探测器更新，
  对照 40×40×2 与 80×80×2 的随机 float32 电场。种子为 63 加
  起始步和步数。各取 (0,1)、(1,1)、(0,19)、(937,257)，另加
  S (104800,17)、M (209700,17)。每个输入比较原有两种布局和新实现
  的 1、3、9 波长分组，50 组的 351 个角频率、702 个 complex64
  复振幅全部 array_equal=True，max_abs=0，max_rel=0，nonzero=0，
  且逐字节相同。257 步固定输入的重复计时后先清零再单独重放一次核验。
- 作业 334154，S 40×40×270，104900 步，y 偏振，倾角 −9.5°。
  两个几何的 E、H、ψ_E、ψ_H、复振幅以及波长、透射率均对照未修改
  fdtdx 和 HOLO 表达式。array_equal=True，max_abs=0，max_rel=0，
  nonzero=0，逐字节相同。
- 作业 334153，S 的 x 偏振和 12°，两份复振幅及完整 351 行 CSV
  连续三次与本次生成的 HOLO 原版结果逐字节一致。
- 作业 334158，S 双条 x 偏振 12°。旧版和分组版各三次，完整场相同，
  光谱与原版文件逐字节相同。末次分组结果与未修改 fdtdx 的第 104900 步
  E、H、ψ_E、ψ_H 和复振幅比较，array_equal=True，max_abs=0，
  max_rel=0，nonzero=0。作业 334159，M 双条和空基底的单进程完整任务
  三次复振幅及 CSV 均与原版逐字节一致。
- 作业 334156 的末尾检查因共享脚本句柄失效未执行。作业 334160 用
  tests/check_bic_interval.py 80 bars 209800 从零重跑 M 双条 x 偏振
  12°，80×80×540。与未修改 fdtdx 的第 209800 步终点逐字节比较，
  E、H、ψ_E、ψ_H、复振幅均 array_equal=True，max_abs=0，
  max_rel=0，nonzero=0。

## #71 横截面线程块大小

- 334168，tests/check_time_region.sh，未修改 fdtdx 的 CPU 参考，
  随机场和非零吸收层历史，3 步。S 形状 8×40×97、种子 68/168，
  每块 160 线程。M 形状 8×80×97、种子 60/160，每块 640 线程。
  另测 8×160×97、9×8×97 各两组。逐项核对 E、H、ψ_E、ψ_H，
  array_equal=True，max_abs=0，max_rel=0，nonzero=0，逐字节相同。
- 334166、334169，S 40×40×300，8392 步，M 80×80×600，16784 步。
  默认 y 偏振及交替测试新旧线程块的 x 偏振，全场和复振幅均与原版
  fdtdx 0.6.2 文件逐字节相同。另验证零值、负载无法均分、非整 warp、
  超限、尾随字符、重复设置和不适用布局均拒绝执行。
- 334170，M 双条和空基底 x 偏振，12°，80×80×540，209800 步，
  与原版终点的 E、H、ψ_E、ψ_H 逐字节一致，array_equal=True，
  max_abs=0，max_rel=0，nonzero=0。复振幅和透射率 CSV 逐字节一致。
- 334167、334171 再生成原版参考。默认 S、M 单柱的全部场和复振幅，
  S 双条和空基底的两个光谱及完整 CSV 均连续三次与原版逐字节一致。

## #72 双偏振单柱响应

- 作业 334178、334173 在 octave A100 上运行原样复制的 HOLO
  bench_fdtdx.py、common.py 及配置。S 40×40×300、8392 步和 M
  80×80×600、16784 步。CUDA 每档三次的 x、y 偏振 T_rel、phase_rad、
  cross_rel 均与原版 JSON 解析出的值逐位一致。array_equal=True，
  max_abs=0，max_rel=0，nonzero=0。
- 作业 334179、334180 用未修改 fdtdx 0.6.2（检查安装文件 SHA256，
  key=0、float32）生成 S 默认 200×120 nm 和 203.75×117.5 nm 的有柱、
  空基底和两种偏振参考。E、H、ψ_E、ψ_H、复振幅和六项响应逐一检查，
  array_equal=True，max_abs=0，max_rel=0，nonzero=0，逐字节一致。
- 作业 334184 以种子 72 生成 100000 组复数输入，覆盖两个偏振、零信号、
  纯实数和纯虚数分母及实虚部等幅。按原脚本用 complex64 求比值，
  同偏振取模前提升精度，正交偏振用单精度。直接相乘代替幂函数在
  首批 10000 组中产生 20 个同偏振和 18 个正交偏振差异。修正后全部
  600000 个值 array_equal=True，max_abs=0，max_rel=0，nonzero=0。
  同时验证零分母和无效宽度会被拒绝。
- 334181 对 M 的两种偏振和两种几何逐一核验全部 18 个场分量、复振幅及
  六个输出，array_equal=True，max_abs=0，max_rel=0，nonzero=0。
- 334182、334183 的 L、XL 两种偏振有柱全场和复振幅与本机原版终点
  逐字节一致。tests/compare_archived_response.sh 进一步对照 HOLO
  11 月 29 日的旧 JSON，在 x 偏振首组数值即失败。L 最大绝对差
  3.809e-7，XL 为 1.818e-7。旧文件来自 admin-pro6000-G7666-X6，
  使用 3.12.3 解释器。尚未定位跨环境差异，不能把这项比较列为通过。
  本机 A100 上的原版空基底参考正独立生成。

### #72 XL 同卡型号的原版复核

作业 334186、334187 用未修改的 fdtdx 0.6.2 在 A100 上重新生成两种
偏振的 XL 空基底，320×320×300、8392 步。作业 334189 对比有柱和
空基底各两份全场、复振幅及双偏振六个指标。全部逐字节一致，
array_equal=True，max_abs=0，max_rel=0，nonzero=0。x 偏振
T_rel 为 1.023664164460194，匹配本机原版。上述 11 月跨机差异仍存在。

## #73 单柱空基底的平移对称性

- 作业 334194，S 和 M 的 x、y 偏振空基底，分别核对 1、65、1025、
  4097 步，16 组与三维零宽柱的场和探测器文件逐字节一致。4097 步另对照
  --empty --full-grid 路径。非法组合、重复选项、超出支持范围的布局入口拒绝。
  这些是 CUDA 互比，仅用于定位问题。
- 作业 334195、334196，新旧版双偏振运行的九个输出文件逐字节一致。
  作业 334197 另核对 S 和 M 的 351 波长空基底复振幅，与原版逐字节相同。
- 作业 334191，未修改 fdtdx 0.6.2，key=0，S 40×40×300、8392 步，
  x、y 偏振的有柱与空基底，E、H、ψ_E、ψ_H、复振幅和最终指标均
  array_equal=True，max_abs=0，max_rel=0，nonzero=0。334190、334198
  独立对照原版 bench_fdtdx.py，六项指标均逐位一致。
- 作业 334193，M 80×80×600、16784 步，完整有柱及空基底的双偏振
  E、H、ψ_E、ψ_H、复振幅和六项结果全部与原版逐位一致，
  array_equal=True，max_abs=0，max_rel=0，nonzero=0。作业 334192
  对照原版 bench_fdtdx.py，三次均通过全部六项结果检查。

## #74 · 大网格单列传播

参考环境为 octave A100 PCIe 40 GB、原版 fdtdx 0.6.2、JAX 0.7.2。
CUDA 编译使用 sm_80、-O3、--fmad=false。以下通过的逐字节检查均为
array_equal=True，max_abs=0，max_rel=0，nonzero=0。

- 334205、334207 分别对比 L 160×160×1200 的第 16784 步和 XL
  320×320×300 的第 8392 步。x、y 两种偏振分别检查单列和三维计算，
  E、H、两套吸收层辅助场和复振幅全部与原版相同，包括 L 的第 599、600 层。
- 334203 对比 XL 有柱及空基底的完整双偏振输出，四份状态和复振幅、
  六项指标均通过。334209 交替复测，九份文件与 #72 逐字节一致。
- 334208 对 L、XL 各取三个随机种子和累计步数 (17,1)、(23,19)、
  (89,257)。每组在两层相邻平面放置横向均匀的随机电场，分别对照
  原版插值和探测器累积后的两个复数分量，六组通过。
- 334202 回归 S、M 的 x、y 偏振，各取 1、65、1025、4097 步，
  单列与三维的 16 组状态和探测器结果相同。334206 双条空基底回归通过。
- 334204 在 L 第 33568 步比对两种偏振的有柱和空基底。四组全场、
  复振幅和六项指标均与原版相同。空基底参考由 334188、334199 和
  334185、334200 分两段生成，未将分段计时用作原版端到端基线。

## #75 · 跳过全场输出

octave A100 PCIe 40 GB，sm_80，-O3 --fmad=false。334212、334215
使用 S 40×40×300、8392 步，334210 使用 M 80×80×600、16784 步。
每个作业独立运行未修改的 bench_fdtdx.py，三次 CUDA 的六项双偏振
结果均与原版相同，array_equal=True，max_abs=0，max_rel=0，nonzero=0。

334213 S 自定义柱宽 203.75×117.5 nm，334216 M、334214 L
160×160×1200、33568 步，334211 XL 320×320×300、8392 步。
逐字节对比默认模式和 --no-fields 的四个复振幅文件及 JSON，
array_equal=True，max_abs=0，max_rel=0，nonzero=0。
同时验证只有默认模式生成四个全场文件。L 和 XL 默认模式的原版
全场对照见 #74。这里检验的是省略输出后的结果一致性。
334217 按 Makefile 重新编译后再对比 S 默认输入，两种模式的五个输出文件逐字节相同。

## #76 · 双卡分别计算两个偏振

octave，两张 A100 PCIe 40 GB，sm_80，-O3 --fmad=false，主机关闭
浮点收缩。单卡原版使用未改动的 fdtdx 0.6.2。以下通过的数组和文件
均逐字节一致，array_equal=True，max_abs=0，max_rel=0，nonzero=0。

首轮 334219、334220、334221 在一条主机线程捕获 CUDA Graph 时，另一条
线程在独立设备上分配或复制数据，触发全局捕获限制。已把时间分块的
捕获作用域改为当前线程。334218 在原版运行阶段完成了二进制更新，
第一次执行 CUDA 就使用修复版。未采纳失败作业的计时。

- 334223 S 40×40×300、8392 步，334218 M 80×80×600、16784 步。
  单卡和双卡分别三次，六项指标与原版相同，四份复振幅和 JSON 在
  两种模式下逐字节相同。
- 334222 L 160×160×1200、33568 步和 334226 XL 320×320×300、
  8392 步。双卡两种偏振、有柱及空基底的 E、H、两套吸收层辅助场、
  复振幅和六项指标与原版参考均相同。
- 334225 使用 CMake 生成的程序，S 的柱宽取 200×120、203.75×117.5、
  0×120 和 400×400 nm。两种模式的九个文件逐字节相同。仅一张卡时
  拒绝双卡请求。模拟 y 偏振写文件失败时 x 正常结束，程序返回错误且未生成 JSON。
- 334224 M 默认输入、334233 S 柱宽 201.249999×118.75 nm。各自重新
  调用单卡原版生成两种偏振的有柱、空基底参考，全场、复振幅和六项指标
  全部通过。334228、334229 的 L、XL 单卡和双卡复振幅及 JSON 一致。

## #77 · 单柱 M，80 层、32 步

octave A100 PCIe 40 GB，sm_80，-O3 --fmad=false。334232、334236
使用 80×80×600 网格，x、y 偏振均运行 16784 步，E、H、两套辅助场、
复振幅逐字节匹配未改动 fdtdx 的终点文件。另取柱宽 203.75×117.5 nm，
y 偏振第 31、32、63、64、65、4097 步，分别对比旧分块路径和新路径，
覆盖图捕获前后及最后不足整批的步数。全场和复振幅一致。
334231、334237 的新旧版本和 334235 的单双卡结果中，双偏振任务的
四份复振幅和 JSON 逐字节一致。以上比较均为 array_equal=True，
max_abs=0，max_rel=0，nonzero=0。自定义宽度的六个中间状态只做了
CUDA 路径间对照。

## #78 · 双条光谱按时间分批计算

octave A100 PCIe 40 GB，sm_80，-O3 --fmad=false。未改动的 fdtdx
0.6.2 由测试端校验源码后加载。下述逐字节匹配均为 array_equal=True，
max_abs=0，max_rel=0，nonzero=0。

- 334244 每步输入独立随机电场，原版执行四点插值和完整探测器更新。
  S 40×40×2 取 1、31、32、33、64、71 步，M 80×80×2 取
  1、23、24、25、48、55 步。各自前三组从 937 起算，后三组结束在
  完整仿真的末步。每组 351 个波长、两个分量共 702 个复振幅均匹配。
- 334247 双条倾角 −9.5°、y 偏振。每种网格在批长 d 的 d−1、d、
  2d−1、2d、2d+1 和 4097 步，对比启用和关闭 CUDA Graph 后的
  输出与 CUDA 逐波长实现，24 组复振幅一致。
- 334241 在同卡重新生成原版 S 40×40×270、104900 步的双条和空基底
  复振幅，三次 CUDA 与原版光谱和 351 行透射率 CSV 一致。
  334242 对 M 80×80×540、209800 步两种结构的原版终点，验证
  E、H、两套吸收层历史、复振幅及透射率。334243 的 S 新旧版全场一致。

## #79 · 探测面采样并入磁场半步

octave 单张 A100 PCIe 40 GB，sm_80，-O3 --fmad=false，原版 fdtdx 0.6.2。
以下匹配均为 array_equal=True，max_abs=0，max_rel=0，nonzero=0。

- 334254 在双层随机电场上直接执行新的 H 更新，关闭吸收层和光源，
  每步更新输入。复用 #78 的 12 组批次边界和高步号输入，702 个复振幅
  逐字节匹配原版探测器。334250、334255 的 24 组 y 偏振、−9.5° 双条
  对照均匹配 CUDA 逐波长路径。
- 334248 S 40×40×270、104900 步，三次完整光谱都与同卡原版重新生成的
  两份复振幅及透射率一致。334251 的 S 双条最终场和 334252 的 M
  80×80×540、209800 步双条、空基底最终场均逐字节匹配原版 E、H、
  两套吸收层辅助场。两种网格、两种结构的复振幅和 CSV 也均通过。
- 334249、334253 的 S 新旧 CUDA 最终场一致，334246 的 M 双条
  16385 步中间状态和复振幅一致。

## #80 · 六分量场探测

作业 334256，octave A100 PCIe 40 GB，sm_80，-O3 --fmad=false。原版
fdtdx 0.6.2 经包哈希检查，调用 curl_H、curl_E、pad_fields 和
interpolate_fields。输入为随机初场，x、y 周期，z 补零，无源、无损，
网格 1×1×1、3×7×11、17×5×19、40×40×300、80×80×17，覆盖材料表
和逐点对角材料路径。逐步提交和 CUDA Graph 各跑一次。第 2、3、5 步
检查顶层三分量、全域六分量、角点三分量和无插值全域六分量。
120 组全部逐字节匹配，array_equal=True，max_abs=0，max_rel=0，
nonzero=0。另检查初始化前、零步、非法范围和非法掩码的错误返回。
未覆盖空间归约、自动记录历史和复数场。

## #81 · 实数电磁能量密度和坡印廷矢量

作业 334257 在 3×7×11 网格发现能量密度 27 点不同，最大绝对误差
9.536743e-7。334258、334259 排除了三项相加顺序和乘加融合。334260
比较了主机材料数组和设备材料数组。334261 从编译后的原版 PTX 确认
设备端材料倒数使用 rcp.approx.f32，获取目标指令后停止额外的编译转储。
334262 单独检查了 1615 个随机系数，使用相同指令后零差异。334263
确认了逐条执行时也要使用 GPU 材料数组。倒数指令只用于能量计算。

最终作业 334265 在 octave A100 PCIe 40 GB 上以 -O3 --fmad=false、
sm_80 构建。沿用 #80 的五种网格、两种调度和三个采样时刻，增加
全域能量与三分量能流、负方向顶面通量、原始场与指标混合采样、单独取
能量共四类输出。对照未修改 fdtdx 0.6.2 的 compute_energy 和
compute_poynting_flux。逐条执行和即时编译的 GPU 能量结果逐字节一致。
含 #80 回归共 240 组，array_equal=True，max_abs=0，max_rel=0，
nonzero=0。未验证复数场、全张量材料、总功率归约或其他 GPU 架构。

## #82 · 在探测区域求平均场、总能量和能流

基于 #81。原版 fdtdx 0.6.2 的 Python 文件逐个校验安装包哈希。
用固定种子 80 加三个维度之和生成输入，以 A100 上独立编译的
FieldDetector、EnergyDetector 和 PoyntingFluxDetector.update 为基准。
直接调用原方法，测试代入切片、方向等属性，未经过探测器构造和布局校验。
比较十个全域统计量与顶面沿负 z 方向的单一能流。非平面三分量能流只用于
检验运算，原版布置物理通量探测器时要求平面。

作业 334271 将三个原版结果额外拼入一个编译图，在 3×7×11 第 2 步
出现能量和差异 0.00024414062。334272 的 231 点编译转储显示能量求和
被并入输出拼接，6 个线程处理拼接，而独立求和使用线程束。取得该样本后
停止转储。回归逐个调用原版方法，返回后才在主机整理结果。此验证只覆盖
这些独立方法，不保证任意编译图中的浮点顺序一致。

- 334274 沿用 #81 的 5 种网格，300 组。
- 334275 使用 1×N×1 随机对角材料，N 为 2、4、15、32、34、62、64、
  512、513、16384、16385、16386、65537，780 组。覆盖多组求和与尾部补零。
- 两种调度各取第 2、3、5 步。1080 组中新增区域统计 216 组，其余为逐点
  回归。全部 array_equal=True，max_abs=0，max_rel=0，nonzero=0，
  并通过逐字节检查。334276 通过运行时依赖和多实例隔离检查。

复现命令见 README 的局部采样和区域统计章节。尚未验证超大多级归约、
复数场及其他 GPU 架构。

## #83 · 按时间步批量采样

作业 334277 在 octave A100 上重跑 #82 的 18 个网格。基准仍为哈希校验过的
fdtdx 0.6.2。每种调度按第 2、3、5 步记录顶面场、全域统计、反向顶面能流
和未插值场，共 144 组历史数组。加上原有 1080 组，1224 组全部逐字节相同，
array_equal=True、max_abs=0、max_rel=0、nonzero=0。运行时依赖检查通过。
另外检查空列表、重复步、倒序步、无效区域、跨批续算和缓冲区重用。

334278 在下述性能输入中还检查 64 帧以及附带光源时的四个频域累加值。
逐步与批量 CUDA 输出逐字节一致。该项仅用于验证调度未改变结果。

## #84 · C++ 接口的单频脉冲探测器

作业 334283，octave A100 PCIe 40 GB。测试脚本通过 original_m 校验
未修改的 fdtdx 0.6.2。直接调用 interpolate_fields 和 PhasorDetector.update，
代入 Ex、Ey、pulse、reduce_volume=True、complex64 和单一角频率。
不经过完整的探测器放置流程。334279 的测试夹具漏传 dtype，已修正并重跑。

- 边长 N 取 40、80、160。N×N×2 上固定原有电场的旋度更新为零，
  每步注入随机电场，分别测试 z=0、19 步、780 nm 和 z=1、67 步、
  550 nm。另测 40×40×2、257 步以跨越相位表线程块边界。
- N×N×7 上使用随机初场与对角介电参数，调用原版 curl_H、curl_E
  逐步传播，z=3 注入并测量，11 步、550 nm。种子均为 84+N+z。
- 在第 1、3、末步分别读取 Ex 和 Ey 的复数累加量，10 组共 60 个复数。
  array_equal=True，max_abs=0，max_rel=0，nonzero=0，逐字节相同。
  非法时间间隔、负频率、超出指定步数的请求被拒绝。334280 通过多实例
  隔离测试。没有测试连续波、多频率、其他截面尺寸及任意时间长度。

本次移植在 CudaStepper 中复用了命令行已有的平面归约。串行版本先把场值
逐个相加，再乘相位。原版先乘相位，再并行求空间均值。二者实数算术等价，
浮点结果可能不同。旧入口保留原行为，精度以原版方法为准。

## #85 · 多频脉冲探测器

334284，octave A100。沿用 #84 的 10 组单频测试，再对 40×40×7、80×80×7、
160×160×7 运行 11 步传播。每种尺寸各测 2、5、351 个频率。5 频率测试将
输入打乱并重复首尾，351 频率对应 615 至 650 nm，间距 0.1 nm。对照文件
哈希校验通过的 fdtdx 0.6.2 的 PhasorDetector.update，比较第 1、3、末步
所有频率的 Ex、Ey。19 组共 6504 个 complex64 结果全部逐字节相同，
array_equal=True、max_abs=0、max_rel=0、nonzero=0。验证空表、负值、
超出 CUDA 网格 y 维上限、重置回单频和运行时依赖。未穷举所有频率数。
334286 对共用求和代码的命令行 L 档重跑原版已放置探测器测试，
1、19、257 步的复数结果均逐字节一致。

## #86 · 复用探测面空间插值

作业 334288 在 octave A100 上重跑 #85 的全部 19 组原版对照。另在
80×80×2 检查 63、64、65 个频率，在 160×160×2 检查 31、32、33 个
频率，使用第 1 层顶面、13 步随机注入和第 1、3、13 步的输出。25 组
共 8232 个 complex64 结果对照未修改 fdtdx 0.6.2 的插值和探测器方法，
array_equal=True、max_abs=0、max_rel=0、nonzero=0，全部逐字节一致。
运行时依赖和多实例隔离检查通过。

334288 和 334290 还在 18 个浅网格配置、2 个深网格配置比较两套 CUDA
实现的 128 步结果，全部逐字节相同。低于阈值的配置走同一条路径。
这部分只核对路径切换，不替代前述原版对照。

334289 对共用模板的旧入口回归。双条探测器 40 和 80 两种尺寸，
5 种布局或分组、5 组时间区间，频率和复振幅分别与已保存的原版数据
对比，100 项均相同。命令行 L 档重新生成 1、19、257 步原版对照，
三项也全部相同。

## #87 · 连续波归一化与反向累加

334291，octave A100。与 #86 的 25 组脉冲回归一起运行 15 组新测例。
新测例使用经哈希检查的 fdtdx 0.6.2 构造 PhasorDetector，调用
place_on_grid，再逐步调用原版的插值和 update。以原版时间步长、
角频率和计划记录数为准。连续波归一化在逐点乘复相位之后、空间求和
之前完成，反向累加在空间平均后减去该步贡献。

- 边长 40、80、160 各在 7 层随机介质中传播 11 步，测 1、5、351 个频率。
- 各在 2 层网格测连续波反向累加 13 步、2 个频率，以及脉冲反向累加
  19 步、1 个频率。种子沿用 #84。
- 第 1、3、末步均读取结果。40 组共 14712 个 complex64 结果全部逐字节
  匹配，array_equal=True、max_abs=0、max_rel=0、nonzero=0。运行时
  依赖检查通过。本次验证覆盖探测器更新和短序列传播，未验证逆时间求解。

334292 通过多实例隔离回归。334293 对共用 CUDA 模板的命令行脉冲入口，
在 S、M、L 三种尺寸各测 1、19、257 步，9 项均与原版逐字节一致。

## #88 · 定时开关与实际记录数

作业 334295 将 C++ OnOffSwitch::calculate_on_list 与哈希核验过的原版
fdtdx 0.6.2 对照。每个输入有 23 个时间步，dt 为 1.372168761e-17 秒。
时间、周期、时长和起止位置选项组合为 128 种，分别测试 10 种间隔、
关闭和固定列表配置。590 个有效配置逐位相同，690 个无效配置双方均拒绝，
未比较异常文本。

334294 在 octave A100 上复测 #87 和 12 组带时间开关的原版已放置探测器。
边长 40、80、160，各运行 13 步。7 层传播测 351 频率连续波时间窗口、
单频反向连续波周期窗口、5 频率脉冲固定列表。2 层测全程关闭。
保留绝对时间索引，第 1、3、末步分别读取复数结果。52 组共 21174 个
complex64 值全部逐字节一致，array_equal=True、max_abs=0、max_rel=0、
nonzero=0。334296 通过纯运行时依赖检查与多实例隔离测试。Make 与
CMake 均可构建开关、频域探测测试和性能测试。未覆盖逆向求解器与
非平面探测器。

## #89 · 逐点复振幅

334298，octave A100。使用哈希校验的 fdtdx 0.6.2 构造、放置并初始化
PhasorDetector，分别调用原版 curl_H、curl_E、插值和探测器更新。
种子为 89 加三个网格维度和分量掩码。1×1×1 至 80×80×7 共八种网格，
包括偏移子域、顶面、单点、六分量、仅磁场及混合掩码。每种测脉冲、
连续波与每隔两步反向累加的未插值场，1 至 351 个频率。随机材料或
分层介质，第 1、3、7 步检查。24 组共 7893063 个 complex64 输出
逐字节相同，array_equal=True、max_abs=0、max_rel=0、nonzero=0。
另检查越界、错误掩码、步数上限和同步场采样交错使用。334297 的
340 组场探测、52 组原有频域探测回归及运行时依赖检查通过。

## #90 · 复振幅区域平均

作业 334300，octave A100。沿用 #89 原版已放置探测器和随机输入生成
方法，设置 reduce_volume=True。九种三维区域各测三种模式，另加
1×N×1 的 15 个长度，覆盖 3、4、7、16、31、32、33、64、511、512、
513、16384、16385、16386、65537。第 1、3、7 步读取六种或部分场分量，
测试单频、351 个频率、连续波、脉冲与间隔反向累加。42 组共 21915 个
complex64 结果与未修改 fdtdx 0.6.2 逐字节相同，array_equal=True、
max_abs=0、max_rel=0、nonzero=0。作业 334301 重跑 #89 的全部 24 组
逐点输出及纯运行时检查，均通过。Make 和 CMake 构建通过。未验证超过
两级的复数求和或其他架构。

## #91 · sparse CPML 精度回归

作业 334346 在 octave A100 上运行 isolation 回归，stream 与 CUDA graph
路径均通过。作业 334347 的完整套件以未修改 fdtdx 0.6.2 为唯一 reference，
覆盖随机、零场、退化网格、lossless/lossy、CPML、source、detector、短序列
以及 128 步 M 案例。所有 E、H、psi_E、psi_H 和 detector 结果均为
`array_equal=True`、`max_abs=0`、`max_rel=0`、`nonzero=0`。M 案例还将
sparse 和强制 dense Stepper 输出逐字节比较，结果相同。

## #92 · 各向同性材料系数缓存回归

作业 58428 在 octave A100 上执行完整精度套件。随机、lossless/lossy、CPML、
source、detector、退化网格、stream/graph 和 128 步 M 案例均以未修改 fdtdx
0.6.2 为 reference。所有 E、H、psi_E、psi_H 与 detector 结果均为
`array_equal=True`、`max_abs=0`、`max_rel=0`、`nonzero=0`。M 案例的 sparse
路径与强制 dense 路径也逐字节相同。非 z-profile 输入仍走原 dense 路径。

## #93 · 并行 detector 精度回归

新的 fast detector 采用并行插值和串行有序归约。本次 A100 作业的
`tests/run_detector_precision.sh` 通过，随机 CPML/source 输入和多个退化网格
均为 `array_equal=True`、`max_abs=0`、`max_rel=0`、`nonzero=0`。完整 M
案例 257 步中，serial 与 fast detector 的 E、H、psi_E、psi_H 状态和复数
phasor 文件均 `cmp` 逐字节相同。reference 仍是未修改 fdtdx 0.6.2。

## #94 · detector read-only cache 精度回归

`__ldg` 只改变 detector 全局内存的缓存策略，不改变插值公式和累加顺序。
A100 上的 detector precision suite 全部通过，随机 CPML、source 和退化网格
结果均为 `array_equal=True`、`max_abs=0`、`max_rel=0`、`nonzero=0`。

## #96 · detector 线程块大小回归

将 detector 插值线程块从 256 调整到 512，只改变线程调度，不改变每点插值和
最终有序 float32 累加。A100 上 `tests/run_detector_precision.sh` 通过，随机
CPML、source 和退化网格均为 `array_equal=True`、`max_abs=0`、`max_rel=0`、
`nonzero=0`。

## #101 · 自适应 detector 历史模式精度回归

自动模式只改变 detector 的采样时机，不改变插值和归约顺序。小网格
`tests/run_detector_precision.sh` 全部通过。完整 M 输入 257 步中，默认
serial detector 与 `--fast-detector` 自动 record 路径的状态文件和 phasor
文件均逐字节相同。结果为 `array_equal=True`、`max_abs=0`、`max_rel=0`、
`nonzero=0`。

## #151 · native M 线程块调优后的结构化回归

在提交 `3ab3aa6` 将 native M plane 线程块从 640 调为 320 后，使用 octave
A100 运行 `STRUCTURED_ONLY=1 tests/run_precision_suite.sh`。该子集覆盖零场、
冲击、极端值、有损和无损材料、x/y/z 退化网格、薄 z、checkerboard、稀疏场、
ramp、sinusoid、C++ 生成的 CPML、point/uniform source、detector 和 CUDA Graph。

所有状态比较都以未修改 fdtdx 0.6.2 为 reference。每个通过测例的 E、H、
psi_E、psi_H 均为 `array_equal=True`，`max_abs=0`、`max_rel=0`、`nonzero=0`。
source+detector 对象 API、7 步 CUDA Graph odd-tail、detector serial/fast/record
路径也逐字节通过。该回归证明线程分组改变没有引入边界、source、CPML 或 detector
精度差异。

## #153 · temporal halo batching 精度回归

提交 `527d399` 为双 GPU z 域 CLI 增加默认深度 16 的批量 halo 路径。每个域
保留 17 层重叠区域，每 16 步交换一次 E、H、psi_E、psi_H。A100 双卡上的
16784 步 source、16784 步 no-source 和 1023 步非整批尾部测试均与单 GPU
CUDA 输出逐元素一致。E、H、psi_E、psi_H 均为 `array_equal=True`，
`max_abs=0`、`max_rel=0`、`nonzero=0`。

此外，`FDTD_BATCH_DEPTH=16 MULTI_GPU_STEPS="1024"`
直接调用未修改 fdtdx 0.6.2 生成 reference，再比较双 GPU 输出，四类状态同样
全部通过。`FDTD_BATCH_DEPTH=1` 的旧逐步 halo 路径也重新通过 1024 步回归。
另外构造了 source plane 位于 z 分区边界的输入，并将批量路径和逐步路径直接比较。
1024 步的 E、H、psi_E、psi_H 仍全部逐元素一致，说明重叠区域中的 source 注入
没有重复或遗漏。
进一步使用 source plane 位于分区边界的非均匀 point source，将深度 16 与旧逐步
路径直接比较。1024 步的四类状态仍为 `array_equal=True`，`max_abs=0`、
`max_rel=0`、`nonzero=0`。


## 2026-12-23 多 GPU 非零 CPML 初始状态回归

之前的 plane-major z 域 kernel 只递推 z 方向两组 `psi`，隐含了其余四组
初始值为零的假设。原始 fdtdx 会保留并递推六组辅助量，因此这不满足通用
输入要求。

提交 `9e0f71f` 修复了该问题。kernel 现在会递推并写回 E/H 的六组 `psi`，
curl 的三个分量分别使用 `(psi0, psi1)`、`(psi2, psi3)` 和 `(psi4, psi5)`。
新增 `tests/check_multi_gpu_nonzero_psi.sh` 和
`tests/generate_multi_size_case.py`，专门生成随机非零 E、H、`psi_E`、`psi_H`
以及 z-profile CPML 输入，并和单 GPU 的 dense-psi reference 比较。

在 octave 分区两张 NVIDIA A100 上的结果如下。

| 输入 | 步数 | batch depth | E/H/psi_E/psi_H | 最大绝对误差 |
|---|---:|---:|---|---:|
| 11×9×15，随机非零 CPML | 4 | 1 | 全部 `array_equal=True` | 0 |
| 11×9×15，随机非零 CPML | 4 | 2 | 全部 `array_equal=True` | 0 |
| 9×8×63，随机非零 CPML | 20 | 16 | 全部 `array_equal=True` | 0 |

该回归同时覆盖了分区边界的 psi halo 开启路径。它证明修复后的多 GPU 状态
递推对任意非零初始辅助量保持逐位一致，但不代表多 GPU CLI 已经达到 50--100
倍端到端加速。
