# 当前性能基线

## 测试条件

- GPU：NVIDIA A100
- 输入：HOLO 中的完整 M 规模输入 `fdtd_M_full_case.bin`
- 网格单元：3,840,000
- 时间步：16,784
- 编译：`nvcc -O3 --fmad=false -arch=sm_80`
- detector：未启用

## 结果

重复测量命令：

```bash
scripts/benchmark_m_repeated.sh
```

脚本默认执行 3 次 M 规模 kernel 计时并计算平均值，也支持传入输入文件、步数
和重复次数。

| 路径 | 精度状态 | kernel 时间 | wall time |
|---|---|---:|---:|
| 当前通用 kernel | 通过原始 fdtdx bitwise 回归 | 14.01 s | 23.37 s |
| 旧无损专用 kernel | 精度不通过，不能作为正式结果 | 约 8.49 s | 约 8.49 s |

通用 kernel 的结果与未修改原始 fdtdx 保持逐元素一致。旧无损专用 kernel
改变了浮点运算顺序，在随机场无损测例中出现最大约 2.5 的场误差，因此
目前禁用自动选择。后续优化必须在性能提升的同时通过
`tests/run_precision_suite.sh`，否则不能计入正式 speedup。

本基线只包含 CUDA binary 的计算和文件读写时间。kernel 时间来自 CUDA
event，wall time 由 `/usr/bin/time` 测量，两者不能混为同一指标。

## FMA 开关评估

曾单独编译 `nvcc -O3 -arch=sm_80` 版本进行测试。13×11×17 网格传播 100
步时，E 最大绝对误差约 `4.33e-7`，H 最大绝对误差约 `6.68e-6`，并且
存在非零差异元素。因此 FMA 融合不能用于当前的 bitwise 精度目标，正式
基线继续使用 `--fmad=false`。

## 线程块大小实测

在同一 M 输入上运行 1,000 步，四个版本使用完全相同的代码和算术顺序。

| threads/block | kernel 时间 |
|---:|---:|
| 64 | 0.8453 s |
| 128 | **0.8375 s** |
| 256 | 0.8395 s |
| 512 | 0.8444 s |

128 threads/block 当前为实测最优配置，因此保留正式代码中的设置。差异很
小，后续若改变数据布局或寄存器占用，需要重新测量。

## z 方向 shared-memory 原型

在每个 block 内缓存 z 连续方向的 E/H 当前值和相邻值，x/y 邻居仍按原路径
读取。M 输入 1,000 步的 kernel 时间从 `0.8375 s` 降到 `0.8314 s`，约
提升 `0.7%`。该版本已通过全部 9 组 bitwise 精度回归。收益目前较小，后续
需要继续评估更完整的三维 tile 和 halo 复用。

完整 M 输入、16,784 步的复测结果为 kernel `13.898 s`，本次 wall time
`15.09 s`。wall time 会受节点文件缓存和分配状态影响，因此跨运行比较时
以 CUDA event 的 kernel 时间为主。

2026-12-21 在同一 M 输入上再次运行当前 binary，得到 kernel `13.8929 s`、
wall time `22.74 s`。这次 wall time 与此前结果差异较大，继续表明文件 I/O、
节点状态和缓存会显著影响端到端时间。该单次复测不作为新的 speedup 声明，
正式比较仍采用重复测量后的 kernel 时间。

随后连续 3 次只记录 kernel event，结果为 `13.8965/13.8885/13.8884 s`，
平均约 `13.8911 s`。三次结果的极差约 `0.0081 s`，约占平均值 `0.06%`。

使用 `scripts/benchmark_m_repeated.sh` 的默认参数再次复核得到
`13.8901/13.8884/13.8886 s`，平均 `13.8890 s`。两次三重复测的均值差约
`0.0021 s`，仍在测量波动范围内。

2026-12-21 在 NVIDIA A100-PCIE-40GB（compute capability 8.0）上重新执行
三次 M 规模 profiling，编译使用 `nvcc -O3 --fmad=false -arch=sm_80`，结果为
`13.993384361/13.989660263/13.990970612 s`，平均
`13.9913384 s`。这些数值来自 CUDA event 的 kernel 时间，未包含输入文件读取
和结果写回时间。

随后使用同时记录 wall time 的 profiling 脚本复测三次，kernel 时间为
`14.001725197/13.990559578/13.989692688 s`，均值 `13.9939925 s`。
对应的端到端 wall time 为 `15.249772288/15.152855808/15.162216960 s`，
均值 `15.1882817 s`。`wall - kernel` 约为 `1.16–1.25 s`，包含文件 I/O、
内存分配和进程启动开销，不能当成纯 I/O 的精确测量。

完整 M source + detector 端到端复核使用同一 A100 和 16,784 步输入，采用
`--record-detector`。本次 kernel event 为 `13.945555687 s`，主机 detector
归约为 `0.350477785 s`，wall time 为 `46.79 s`。wall time 较短 benchmark
更高，主要因为完整 source 和 detector 文件读写没有在 kernel-only benchmark
中计入。

shared-memory 版本重新 sweep 后，1,000 步 kernel 时间分别为 64/128/256/512
线程块的 `0.8423/0.8296/0.8305/0.8387 s`。128 线程块仍然最优。

当前脚本在 M 输入上重新测得 `0.8360/0.8287/0.8358/0.8441 s`，对应
64/128/256/512 线程块。排序没有改变，128 线程块仍为当前配置。

## 编译资源报告

`ptxas -v` 报告当前通用 E/H kernel 分别使用 32 和 40 个寄存器，没有
spill。z staging 每个 block 动态使用 `3 × threads × 4` 字节 shared memory，
128 线程时为 1,536 字节。资源占用较低，下一阶段可以尝试更大的三维 tile，
但必须重新测量 occupancy 和精度。

固定 128 线程块重复运行 3 次得到 `0.8351/0.8282/0.8281 s`，平均
`0.8304 s`。首次运行包含较多波动，后两次结果稳定，shared-memory 版本
相对旧基线的约 `0.8%` 改善仍然可观察。

2026-12-22 在 NVIDIA A100-PCIE-40GB 上重新构建加入单点 trace 诊断后的
默认 binary，使用同一 M 输入和 `nvcc -O3 --fmad=false -arch=sm_80`。
三次重复测量的 kernel 时间为 `13.845491409/13.844223976/13.843840599 s`，
平均 `13.8445187 s`。对应 wall time 为
`15.189626368/15.101868544/15.102375424 s`，平均 `15.1312901 s`。
这次默认运行没有启用 trace，因此新增诊断缓冲区不计入正式计算路径。

同次 `ptxas -v` 检查显示通用 E/H kernel 使用 32/40 个寄存器，均为 0
spill。单点 trace kernel 使用 28 个寄存器，仅在显式请求 trace 时启动。

缓存策略 `-Xptxas=-dlcm=ca` 也做过独立测试。M 输入 1,000 步的 kernel
时间为 `0.8376 s`，与默认配置的 `0.8375 s` 在测量噪声范围内，没有可确认
的收益。100 步精度回归仍然逐位一致，因此该编译选项没有纳入正式配置。

## 带宽量级估算

每个时间步包含一次 E 更新和一次 H 更新。按每个更新约 200 字节的全局
内存读写量粗略估算，M 输入的 3,840,000 个单元、16,784 步会移动约
25.8 TB 数据。当前 13.898 秒 kernel 时间对应约 1.86 TB/s 的有效带宽
量级，已经接近 A100 PCIe 的实际可用带宽。shared-memory z staging 只减少
少量 z 邻居读取，所以实测提升约 0.8% 是合理的。更高收益需要复用更多
x/y halo 数据，或改变时间推进和通信分解，单纯调整线程块很难达到 50–100×。

## 2026-12-22 `octave` A100 复测

本次任务明确使用 `srun -N 1 -n 1 -p octave --gres=gpu:a100:1`，实际设备为
`NVIDIA A100-PCIE-40GB`。当前提交 `fix#21-fast-detector-bitwise` 的资源报告
仍显示 E/H kernel 使用 32/40 个寄存器，spill 为 0。

对完整 M 输入执行 16,784 步、重复 3 次，得到如下 CUDA event kernel 时间和
进程 wall time。

| 次数 | kernel 时间 | wall time |
|---:|---:|---:|
| 1 | 13.848394394 s | 15.097557504 s |
| 2 | 13.843420029 s | 14.997186560 s |
| 3 | 13.843228340 s | 15.006200320 s |
| 平均 | **13.8450143 s** | **15.0336481 s** |

同一输入执行 1,000 步的 block-size sweep 为。

| threads/block | kernel 时间 |
|---:|---:|
| 64 | 0.834137559 s |
| 128 | **0.826259255 s** |
| 256 | 0.833884478 s |
| 512 | 0.837308884 s |

因此正式配置继续使用 128 threads/block。`--fast-detector` 在当前提交中采用
确定性的 float32 累加顺序以保证 phasor bitwise 一致，检测器归约本身没有使用
并行浮点归约。上述 M 规模 benchmark 未启用 detector，kernel 时间不包含该额外
路径。

## Warp-shuffle z 邻居实验（分支 `feat#24-warp-shuffle`）

当前 component-major 布局沿 z 方向连续，因此实验用 warp shuffle 传递 q-1 和
q+1，只有 warp 边界和 z 边界访问 global memory。随机、CPML、退化网格和 C++
source 测例均与普通 kernel 逐字节一致。

A100 上 M 输入执行 1,000 步，三次测量如下。

| 路径 | kernel 时间 |
|---|---:|
| 普通 kernel | 0.826799 / 0.825352 / 0.825525 s |
| warp shuffle | 0.832634 / 0.832732 / 0.832737 s |

warp shuffle 平均慢约 0.8%。当前 shared-memory z staging 已经有效地处理了
这类邻居复用，额外的 shuffle 指令没有抵消原有路径的收益。因此该实验保留在
独立分支中，不进入正式路径。
