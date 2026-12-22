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

## z-only CPML profile 优化（分支 `feat#25-z-profile`）

真实 M 输入中的 `a` 和 `b` 系数经过逐元素检查，六个分量都只随 z 变化，且
横向四个分量满足 `a=0`、`b=1`。`invk` 在该输入中全为 1。新增的
`--z-profile` 会在启动时检查这些条件，随后把两个 z profile 放入 constant
memory，并在 kernel 中省略横向 CPML 系数和 `invk` 的显存读取。条件不满足时
程序直接报错，通用路径仍然保留。

在 `octave` 的 A100 上，完整 M 输入、16,784 步重复 3 次的 kernel 时间为：

| 路径 | 三次时间 | 平均 |
|---|---|---:|
| 普通路径（`--no-z-profile`） | 13.854775 / 13.848853 / 13.848532 s | 13.850720 s |
| `--z-profile` | 10.551364 / 10.551360 / 10.551211 s | **10.551312 s** |

平均 kernel speedup 为 **1.313×**，也就是 **23.8%**。普通路径和 z-profile
路径的完整 16,784 步输出通过 `cmp` 逐字节一致。通用精度套件和 detector
回归也在同一提交上通过。

该优化针对当前 M 场景的 z-only CPML 配置，不能直接代表包含横向 PML 或复杂
材料分布的所有输入。启用条件检查是精度和适用范围的一部分。

`--z-profile` 现在默认自动尝试。满足结构检查时会自动启用，其他输入会打印
fallback 原因并继续使用通用 kernel。`--no-z-profile` 可以强制关闭优化并用于
基线测量，显式写 `--z-profile` 时若条件不满足则返回错误，避免误用优化路径。

## 材料常量化（分支 `feat#26-material-constant`）

在 M 输入中逐元素检查得到 `inv_mu=1`、`sigma_e=0`、`sigma_h=0`。z-profile
kernel 现在同时把这些材料项视为编译期常量，减少 E/H 更新中的显存读取。若
材料条件不满足，自动选择逻辑会回退到通用 kernel。

A100 上完整 M 输入执行 16,784 步，重复 3 次：

| 路径 | 三次时间 | 平均 |
|---|---|---:|
| `--no-z-profile` | 13.851538 / 13.849564 / 13.849683 s | 13.850261 s |
| 自动 z-profile + 材料常量 | 8.692105 / 8.692031 / 8.692335 s | **8.692157 s** |

相对通用路径平均 speedup 为 **1.593×**，kernel 时间下降 **37.2%**。两条
完整 16,784 步输出逐字节一致。优化路径的 E/H kernel 分别使用 32/32 个寄存器，
均无 spill。

## inv_eps 材料 ID 压缩（分支 `feat#27-material-id`）

M 输入的三个 `inv_eps` 分量逐元素相同，整个网格只出现 3 个 float32 值。新增
的 z-profile 路径把它们编码为一个 byte material ID，并将 3 个原始 float 值
放入 constant memory。这样 E kernel 每个 cell 只读取一个 byte ID，仍通过原始
float32 值参与后续运算。

A100 上完整 M 输入执行 16,784 步，重复 3 次：

| 路径 | 三次时间 | 平均 |
|---|---|---:|
| `--no-z-profile` | 13.851817 / 13.849451 / 13.849985 s | 13.850418 s |
| 自动 profile + 材料 ID | 8.105382 / 8.105355 / 8.105165 s | **8.105301 s** |

相对通用路径平均 speedup 为 **1.709×**，kernel 时间下降 **41.5%**。两条
完整 16,784 步输出通过 `cmp` 逐字节一致。材料分量不共享分类图时，程序自动
回退到通用 kernel。

## CUDA Graph 实验（分支 `feat#29-optimized-cuda-graph`）

当前时间推进每个时间步固定执行一个 E kernel 和一个 H kernel。对不含
source、detector、checkpoint 或 trace 的纯传播任务，`--cuda-graph` 将两个
时间步捕获成一个 CUDA Graph，并重复提交该图。图中仍然使用原来的 E/H
kernel、128 threads/block、`--fmad=false` 和相同的交替缓冲区，改变的是提交
方式，不改变离散方程或线程内浮点运算顺序。奇数步会额外执行一个单步 tail
图，且已单独验证了缓冲区轮换。

在 `octave` 的 NVIDIA A100-PCIE-40GB 上，输入为完整 M case，网格为
`80×80×600`，共 3,840,000 个 cell，执行 16,784 步，编译命令为
`nvcc -O3 --fmad=false -arch=sm_80`。两条路径均自动启用 z-profile 和
material ID。

| 路径 | 三次 kernel 时间 | 平均 | 相对基线 |
|---|---|---:|---:|
| 自动 profile + material ID | 8.108573 / 8.105664 / 8.106394 s | 8.106877 s | 1.000× |
| 同上 + CUDA Graph | 8.069183 / 8.069219 / 8.069429 s | **8.069277 s** | **1.0047×** |

CUDA Graph 路径相对当前优化基线只减少约 `0.46%` 的 kernel event 时间，说明
此规模下主要成本仍是 E/H 内存访问和计算，kernel launch 已不是主要瓶颈。两条
16,784 步输出通过 `cmp` 逐字节一致。另用 7 步随机输入验证了 pair graph 加
tail graph 的奇数步路径，输出同样逐字节一致。包含 source、detector、checkpoint
或 trace 时，程序拒绝 `--cuda-graph`，避免捕获固定时间步参数后产生错误结果。

### #40 仅更新吸收层中会变化的辅助场

M 网格 80×80×600，16,784 步，完整光源及探测器，--record-detector。
octave A100-PCIE-40GB，128 线程，nvcc -O3 --fmad=false -arch=sm_80。
作业 333991、333992 各路径合计三次，按中位数比较。

| 计时范围 | --dense-psi | 默认路径 | 加速 |
|---|---:|---:|---:|
| CLI 含文件读写、初始化和探测器归约 | 12.939 s | 9.316 s | 1.39× |
| GPU 时间推进 | 8.2135 s | 4.4927 s | 1.83× |

吸收层依赖历史场量 ψ。若初值是正零、场量有限且只有 z 方向有吸收，
每个半步的六个分量中只有两个可能被驱动。驱动系数为零的位置保持零，
因此可省去这些位置每半步最多六次读和六次写。保留完整双缓冲和输出布局。
非零初值或不满足 z 条件时回退。此次只改 CLI，未改对象 API。

复现用 `srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G bash tests/run_sparse_psi.sh`。
两条 CUDA 路径的四组场和探测器文件逐字节相同。1024 步与逐步执行的原版
curl 参考四组场均 array_equal=True，最大绝对和相对误差及差异数全部为零。
完整历史文件 fdtd_M_full_expected.bin 的对比失败，脚本保留非零退出码。
以下均为 array_equal=False。历史文件来源仍需与未修改原版独立核对。

| 场 | 最大绝对误差 | 最大相对误差 | 差异数 |
|---|---:|---:|---:|
| E | 2.09020072e-8 | 137850.188 | 11518010 |
| H | 2.81775101e-8 | 54210.2383 | 11519572 |
| psi_E | 3.69100093e-8 | 1337920.12 | 2534375 |
| psi_H | 2.79673475e-8 | 3497911.5 | 2534393 |

## #46 CUDA 直接生成高斯平面光源

正入射的均匀平面波在同一时刻、同一平面上的 6400 个点取值相同。
新路径每个时间步由一个 GPU 线程按高斯包络和载波计算六个分量，
空间更新时整面共享。16,784 步的光源数据从 2,578,022,400 字节减至
402,816 字节，免去光源文件读入及主机到 GPU 的拷贝。
原有文件输入仍适用于非均匀光源。新选项仅用于真空中沿负 z 传播的平面波。
参数依次为 z 索引、网格间距和波长（米）、相对带宽、以时间步为单位的
磁场空间偏移。M 测例偏移 0.874773204 取自原版 Yee 半网格偏移，
当前作为显式配置传入。吸收层和材料仍从测试输入文件读取。

作业 334019 在 octave A100-PCIE-40GB 上交替运行，80×80×600，x 偏振，
16,784 步，nvcc -O3 --fmad=false -arch=sm_80，场更新每块 128 线程。
六次均与原版完整参考逐字节一致。下表为同一二进制的三次中位数。

|范围|文件输入|CUDA 直接生成|加速|
|---|---:|---:|---:|
|CLI 含初始化、输入输出和光源准备|8.885 s|6.218 s|1.43×|
|CUDA event 时间推进含探测器，不含光源准备|4.697 s|4.658 s|1.008×|

主要收益来自减少数据搬运。作业 334016 核对 x 偏振全部时间样本，
334017、334018 分别对照原版 fdtdx 0.6.2、JAX 0.7.2 的 x、y 偏振，
随机键 0。两种偏振的 E、H、psi_E、psi_H 及探测器复数均 array_equal=True，
最大绝对误差、最大相对误差和差异数为零。y 参考 SHA256 为
`2d6ea121bf8b0d2a3500d5229e5881c0ca7c84220f8f6f58c50ba1f7cd0968f3`。

```bash
source scripts/load_env.sh
make -j2 all build/plane_samples
for pol in x y; do
  FDTD_POL=$pol srun -N1 -n1 -p octave --gres=gpu:a100:1 -c8 --mem=32G tests/run_original_m.sh
done
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=24G bash -lc 'source scripts/load_env.sh && FDTD_SOURCE_STEPS=16784 python tests/check_upstream_source.py && python tests/compare_plane.py && tests/benchmark_plane.sh'
```
