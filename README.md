# fdtdx-cuda

这是 fdtdx 完全 C++/CUDA 移植的开发仓库。最终运行时和构建产物必须是纯
C++/CUDA，不依赖 JAX 或 Python。当前第一阶段纳入各向同性 Yee/CPML 状态推进核心，后续会逐项接入
fdtdx 的材料、source、detector 和完整接口。

测试目录中的 Python/JAX 代码只负责从**未修改的原始 fdtdx**生成精度
reference。它属于验证工具，不属于最终移植实现，也不会被 CUDA binary
运行时调用。

## 当前基线

`src/cuda/fdtd_step_kernel.cu` 支持以下状态和操作：

- 三个电场分量和三个磁场分量
- 六组 `psi_E` 和六组 `psi_H` CPML auxiliary 状态
- x/y 周期邻居和 z 边界
- plane source 注入
- serial detector、fast detector 和 record detector
- lossless 专用路径和 interior auxiliary 零状态检查

精度调试时可以用 `--checkpoint-prefix PREFIX` 让 CUDA 程序在每个时间步
写出 `PREFIX_step_000001.bin` 形式的完整 `E/H/psi_E/psi_H` 状态。这个选项
只增加显存到主机的调试拷贝，不改变更新 kernel 的算术顺序，适合定位第一步
出现差异的状态更新。

完整 M 输入还可以运行 `tests/run_original_scan_trace.sh`。该脚本恢复未修改
fdtdx 的 `curl_E` 和 `curl_H`，从原始 `jax.lax.scan` 导出指定网格点的逐步
E/H/CPML trace，再与 CUDA 的 `--trace-cell` 输出比较。它用于定位长序列首个
差异，不能把 trace 相等范围外推为完整端到端等价。

若需要继续拆分到单元更新内部，可运行 `tests/run_original_scan_terms.sh`。
它比较同一时间步的 `curl_H`、E 更新、六个 E 有限差分项、`curl_E` 和 H 更新，
用于判断差异来自哪个邻居或哪一段边界修正。

当前 kernel 使用 component-major、z-contiguous 的 float32 二进制状态布局。
输入格式和参考文件由上游 HOLO profiling 工具生成，接口稳定后会在本仓库
补充独立的生成器。

`include/fdtdx_cuda/case_io.hpp` 和 `src/host/case_io.cpp` 提供了纯 C++ 的
case/state 读写边界。CUDA stepper 现在通过这个 API 读取完整输入并写出
`E/H/psi_E/psi_H` 状态，二进制格式和此前版本保持一致。`tests/check_case_io.sh`
会在不启动 GPU 的情况下验证尺寸检查、数组长度、状态文件字节布局，以及
source/detector binary 的元数据和 float32 数组长度。

`write_case_file` 负责完整 case binary 的写入，host smoke test 会把读取后再写出
的 case 与原文件逐字节比较。

同一 API 还提供 `SourceData` 和 `DetectorData` 的读写函数。stepper 的 source
注入和 detector phase 输入已经通过这些纯 C++ 函数进入运行时，C++ generator
也使用同一组 writer 生成 binary 文件，避免两套格式实现发生漂移。

`SourceSpec` 与 `generate_source` 还提供 impulse、Gaussian 和 sinusoid waveform
的 C++ 生成接口，并支持 point/uniform plane profile、Ex/Ey/Ez/Hx/Hy/Hz 分量
以及 amplitude、center、width、period 参数。生成结果仍以 float32 binary 交给
CUDA runtime。`DetectorSpec` 与 `generate_detector` 以同样方式构造 detector
phase 序列。

`include/fdtdx_cuda/coefficients.hpp` 提供 CPML 与各向同性材料系数生成函数。
它们接受调用方的 `std::mt19937`，因此可以固定随机序列并复用到对象式
simulation setup。`tests/check_coefficients.sh` 检查 z-directed CPML 的内部区域
和 lossless 材料约束。

`include/fdtdx_cuda/cuda_stepper.hpp` 提供可嵌入其他 C++ 程序的
`CudaStepper` 对象接口。调用方把 `CaseData` 交给构造函数，通过
`initialize` 绑定可选的 `SourceData` 和 `DetectorData`，再用 `step` 或
`run` 推进时间步，最后用 `copy_state` 取回四组传播状态。这个接口直接
分配 CUDA 设备内存和启动 E/H kernel，不启动子进程，也不依赖 Python/JAX。
`build/fdtd_cpp_stepper_smoke` 是最小的纯 C++ 回归程序，验证对象 API 与
CLI 在同一 case、source、detector 下的状态和 phasor 逐字节一致。对没有
source/detector 副作用的批次，可以把 `StepperOptions::enable_cuda_graph`
设为 true。对象 API 会捕获两个时间步的 E/H kernel，并对奇数步使用 tail
graph。带时间索引输入的 source/detector 会自动使用普通 stream 路径。若调用
者在同一对象上混用单步 `step` 和 Graph 批次，API 会在指针轮换后自动回退
普通 stream，避免复用旧的 Graph 指针。

### 在 C++ 中采样电场和磁场

完成至少一步后可以读取任意网格长方体。下面从已推进的 `solver` 读取
z=10 平面的一块区域。六个分量按 Ex、Ey、Ez、Hx、Hy、Hz 排列，
掩码 0x23 只保留 Ex、Ey 和 Hz。输出维序为 [分量,x,y,z]，z 连续。

```cpp
fdtdx_cuda::FieldProbe plane{0, 0, 10, {40, 40, 1}, 0x23};
std::vector<float> samples;
std::string error;
if (!solver.sample_fields(plane, samples, &error)) throw std::runtime_error(error);
```

默认将前后半步的 H 取平均，再把六个分量对齐到 Ez 的网格位置。
`plane.exact_interpolation = false` 可读取最新原始交错网格值。
只在 x、y 方向周期延拓，z 外部补零。边界按整个仿真域计算。
调用同步返回最近一步的局部数据，不推进时间，不自动保存历史。

```bash
source scripts/load_env.sh
make build/field_probe
srun -N1 -n1 -p octave --gres=gpu:a100:1 -c4 --mem=24G python tests/check_field_probe.py
```

### 局部能量和能流

`FieldProbe` 还可在同一次 GPU 采样中计算能量密度和坡印廷矢量。
按掩码从低到高依次输出 Ex、Ey、Ez、Hx、Hy、Hz、能量密度、Sx、Sy、Sz，
未选的分量跳过。默认仍只输出六个场分量。

```cpp
using Probe = fdtdx_cuda::FieldProbe;
plane.components = Probe::energy | Probe::flux_z;
plane.reverse_flux = true;  // 取朝 -z 的通量
if (!solver.sample_fields(plane, samples, &error)) throw std::runtime_error(error);
```

能量密度按原版的归一化单位计算。能流为同一位置、同一时刻的电场与磁场叉积，
`reverse_flux` 仅反转所选能流分量。支持实数 float32、电磁材料各向同性
或逐轴对角系数。默认输出逐点数据。原版对照使用 A100 上的
设备数组。详细结果见 [精度记录](docs/precision_results.md)。

### 读取一个区域的平均场和总能流

沿用上面的探测面，设置 `plane.reduce_volume = true` 后再调用
`sample_fields`，每个选中的分量只会返回一个 float。电场和磁场取区域内
各点的算术平均，能量密度和能流分别逐点求和。若只需要穿过顶面的能流，
选择 `Probe::flux_z`。沿用原版的网格求和定义，不额外乘网格面积。

线程先按分量读取采样数据，按固定顺序相加。一个线程块最多处理
16384 个点。区域更大时先分组，再对组和做同样的归约。中间结果保留在
GPU 上。以下命令补测串行、线程束和多块求和切换处的网格尺寸。

```bash
source scripts/load_env.sh
make build/field_probe
srun -N1 -n1 -p octave --gres=gpu:a100:1 -c4 --mem=24G python tests/check_probe_sizes.py
```

### 按时间步批量采样

如果只在仿真结束后分析探测结果，可以让 GPU 先保存一批数据，最后一次回传。
例如从第 0 步开始，推进到第 5 步，记录其中三个时刻的结果。

```cpp
std::vector<float> history;
if (!solver.run_sampled(plane, {2, 3, 5}, history, &error)) throw std::runtime_error(error);
```

步数表示已完成的 E/H 更新对数，必须严格递增且大于当前步数。输出按时间排列，
每帧与 `sample_fields` 一致。空列表、越界区域和超出光源或探测器长度的请求
会在推进前失败。若有 F 帧、C 个分量、每帧 N 点，逐点模式需要 4FCN 字节
的设备历史空间，区域统计只需 4FC 字节，另加一帧的计算临时空间。
长序列可以分批调用，仍使用绝对步数。

```bash
source scripts/load_env.sh
make build/benchmark_probe_history
srun -N1 -n1 -p octave --gres=gpu:a100:1 -c4 --mem=16G build/benchmark_probe_history
```

### 从脉冲中测量一个频率的透射电场

`initialize_plane_detector` 适用于完整的 40×40、80×80 或 160×160 横截面。
输入时间间隔（秒）和角频率（弧度每秒），GPU 计算每一步的相位。探测器
插值 Ex 和 Ey，分别乘以该步的复相位，取空间平均后按时间累加。
这是原版 `scaling_mode="pulse"`、`reduce_volume=True` 的单频用法。

```cpp
fdtdx_cuda::DetectorSpec spec{shape, steps, monitor_z};
if (!solver.initialize_plane_detector(&source, spec, dt, omega, &error) ||
    !solver.run(0, steps, &error)) throw std::runtime_error(error);
std::vector<float> phasor;
if (!solver.copy_detector_phasor(phasor, &error)) throw std::runtime_error(error);
```

没有光源时传入 `nullptr`。可用 `run_sampled` 同时记录其他探测值。
输出依次为 Ex 实部、Ex 虚部、Ey 实部、Ey 虚部。原有 `initialize`
仍接受自定义相位表并采用串行求和，两条路径浮点顺序不同。此接口暂不
支持任意大小截面。连续波请使用下方的 `initialize_phasor`。

### 同时测量多个频率

使用 `initialize_spectrum` 传入 1 到 65535 个正角频率（rad/s），保持输入
顺序，允许重复。每一步只推进一次电磁场。每个频率独立累加 Ex、Ey 的
复数值，四个 float 连续存放。无需分配时间步数乘以频率数的相位表。

A100 上，80×80 面从 64 个频率开始、160×160 面从 32 个频率开始，
先把两个电场分量插值到探测面，所有频率共享这一帧。其余情况直接读取场值。
设置 `StepperOptions::share_spectrum_samples = false` 可关闭复用。
`benchmark_spectrum` 交替测试两种配置，阈值以下两者执行相同代码。

```cpp
std::vector<float> frequencies;
for (int i=0; i<=350; ++i) {
  double wavelength = (615.0 + 0.1*i)*1.e-9;
  frequencies.push_back(6.283185307179586f*float(299792458./wavelength));
}
if (!solver.initialize_spectrum(&source, spec, dt, frequencies, &error) ||
    !solver.run(0, steps, &error) ||
    !solver.copy_detector_phasor(phasor, &error)) throw std::runtime_error(error);
```

### 连续波和反向累加

连续正弦波测量需要消除记录时长对振幅的影响。原版在每个采样点把场值
乘以复相位，再乘 2/N，最后做空间平均。N 是整个实验计划记录的步数。
分段调用 `run` 时保持同一个 N。下面的接口默认采用连续波模式。

```cpp
fdtdx_cuda::PhasorOptions settings;
settings.inverse = false;
if (!solver.initialize_phasor(&source, spec, dt, frequencies, settings, &error))
  throw std::runtime_error(error);
```

设置 `settings.scaling = fdtdx_cuda::PhasorScaling::Pulse` 可关闭归一化。
设置 `settings.inverse = true` 从探测器状态中减去每步的贡献。它只改变
探测器累加的符号，电磁场仍按时间向前推进。`initialize_spectrum` 和
`initialize_plane_detector` 保持脉冲模式。测试连续波时可给
`build/benchmark_spectrum` 加上 `--continuous`。

### 控制频域探测器的记录时刻

`PhasorOptions::recording` 缺省时记录所有步。时间窗口使用未舍入的
double 秒数，含首尾端点。相位仍使用原版 float32 时间。索引从零开始，
第一次推进后用索引 0 记录。示例共推进 13 步，只记录索引 2、4、6、8、10。

```cpp
fdtdx_cuda::PhasorOptions settings;
auto& window = settings.recording.emplace();
window.start_time = 2*dt;
window.end_time = 10*dt;
window.interval = 2;
fdtdx_cuda::DetectorSpec detector{shape,13,monitor_z};
if (!solver.initialize_phasor(&source,detector,dt,frequencies,settings,&error) ||
    !solver.run(0,13,&error)) throw std::runtime_error(error);
```

间隔按绝对索引取模。可用 `period` 配合 `start_after_periods`、
`end_after_periods` 或 `on_for_periods`，也可直接用 `on_for_time` 指定时长。
`fixed_on_time_steps` 指定的列表优先于其他设置，支持负索引并自动去重。
`is_always_off` 可禁用频域测量。连续波归一化按实际启用的步数计算。
不记录时仍推进场和光源，频域累加值保持不变。修改了 C++ 头文件和时间参数
类型，使用新接口前需重新编译并链接。以下命令可单独核对开关和测试间隔采样。

```bash
source scripts/load_env.sh
make build/on_off_switch build/benchmark_spectrum
srun -N1 -n1 -p octave --gres=gpu:a100:1 -c2 --mem=12G python tests/check_on_off_switch.py
srun -N1 -n1 -p octave --gres=gpu:a100:1 -c4 --mem=16G build/benchmark_spectrum --window
```

复现实验使用以下命令。

```bash
source scripts/load_env.sh
make build/stepper_plane build/benchmark_spectrum
srun -N1 -n1 -p octave --gres=gpu:a100:1 -c4 --mem=16G build/benchmark_spectrum
srun -N1 -n1 -p octave --gres=gpu:a100:1 -c4 --mem=16G build/benchmark_spectrum --deep
srun -N1 -n1 -p octave --gres=gpu:a100:1 -c4 --mem=24G python tests/check_stepper_plane.py
```

### 观察某个区域内的振幅和相位分布

`initialize_field_phasor` 在三维网格中指定起点和长方体范围。点、线和面
都可用相应方向长度为 1 的区域表示。选择 Ex、Ey、Ez、Hx、Hy、Hz 中任意
非空组合。默认将磁场对齐到电场的时刻，并插值到 Ez 的位置。

```cpp
fdtdx_cuda::FieldProbe box{2,1,3,{5,4,4},0x2a}; // Ey、Hx、Hz
fdtdx_cuda::PhasorOptions settings;
if (!solver.initialize_field_phasor(nullptr,box,steps,dt,frequencies,settings,&error) ||
    !solver.run(0,steps,&error) ||
    !solver.copy_detector_phasor(phasor,&error)) throw std::runtime_error(error);
```

每个复数由两个 float 组成，逐点输出按 [频率, 所选分量, x, y, z, 实部或虚部]
排列。设 F 为频率数、C 为分量数、N 为区域点数，设备累加器与主机结果
各需 8FCN 字节。设备另用 4CN 字节存一帧，所有频率共用。原始交错场
可用 `box.exact_interpolation = false` 选择。能量和能流掩码不适用于此接口。

只关心区域平均场时，在初始化前指定 `box.reduce_volume = true`。
此时按 [频率, 所选分量, 实部或虚部] 返回 8FC 字节。每个记录时刻先把
各处的场乘相位与归一化系数，再对复数取空间平均并累加。不能先对
每个点的振幅取绝对值，反相的波在复数平均时会相互抵消。大区域的分组
部分和保存在 GPU，不回传中间结果。

```bash
source scripts/load_env.sh
make build/spatial_phasor build/benchmark_spectrum
srun -N1 -n1 -p octave --gres=gpu:a100:1 -c4 --mem=24G python tests/check_volume_phasor.py
srun -N1 -n1 -p octave --gres=gpu:a100:1 -c4 --mem=16G build/benchmark_spectrum --average
srun -N1 -n1 -p octave --gres=gpu:a100:1 -c4 --mem=24G python tests/check_spatial_phasor.py
srun -N1 -n1 -p octave --gres=gpu:a100:1 -c4 --mem=16G build/benchmark_spectrum --spatial
```

## 构建

```bash
source /home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/scripts/load_env.sh
make CUDA_ARCH=sm_80
```

也可以使用不依赖 Python/JAX 的 CMake 构建入口：

```bash
cmake -S . -B build-cmake -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build-cmake -j
```

同一构建还会生成纯 C++ 的 `fdtd_case_generator`。它用于创建与 CUDA
stepper 相同布局的随机、零场、恒定场和脉冲输入，例如：

```bash
build/fdtd_case_generator /tmp/case.bin 17 13 23 --pattern impulse --seed 7
build/fdtd_step_kernel /tmp/case.bin /tmp/result.bin 4
```

加入 `--pml-width 3` 可以生成 z 两端的 CPML 系数，内部网格的 auxiliary
系数保持为无 PML 状态，便于单独检查 CPML 更新区域。

它也可以生成 plane source 和 detector 配置文件。detector 平面需要留出
`monitor_z + 1` 的插值邻居。

```bash
build/fdtd_case_generator /tmp/case.bin 17 13 23 \
  --source /tmp/source.bin --source-steps 8 --source-z 11 \
  --detector /tmp/detector.bin --detector-steps 8 --monitor-z 12
build/fdtd_step_kernel /tmp/case.bin /tmp/result.bin 8 /tmp/source.bin /tmp/detector.bin
```

source binary 也可以由 C++ generator 直接生成多步波形。支持 `impulse`、
`gaussian` 和 `sinusoid`，并可选择 `Ex`、`Ey`、`Ez`、`Hx`、`Hy` 或 `Hz` 分量。
空间 profile 支持 `point` 和 `uniform`，后者会把同一采样值写到整个 source plane。
例如下面的命令生成 16 步 Gaussian `Ey` source。波形会写入 source binary，
CUDA runtime 只读取这些 float32 样本，不依赖 Python 或 JAX。

```bash
build/fdtd_case_generator /tmp/case.bin 17 13 23 \
  --source /tmp/source.bin --source-steps 16 --source-z 11 \
  --source-waveform gaussian --source-component Ey --source-profile uniform \
  --source-amplitude 0.75 --source-center 6 --source-width 2
build/fdtd_step_kernel /tmp/case.bin /tmp/result.bin 16 /tmp/source.bin
```

这个生成器只负责测试输入。最终 CUDA runtime 不调用它，也不依赖 Python
或 JAX。

## 分支和提交

请先阅读 `AGENTS.md`。每个移植或优化使用独立的 `feat#<issue>-<name>`
分支，并提供对应的精度和性能验证。

## 当前已知限制

- 这是第一阶段核心移植，尚未提供完整 fdtdx Python 对象接口。
- CUDA 与原始 fdtdx 长时间传播的浮点运算顺序还没有达到所有配置下的
  bitwise 一致。
- 任何性能数字必须明确区分 kernel 时间和完整端到端时间。

## 精度验证

精度 reference 必须是没有修改过的原始 fdtdx。验证分为 kernel/代码区域、
单步和短序列、完整端到端三层。测例清单在
`tests/precision_cases.json`，规则和误差报告格式在
`docs/precision_strategy.md`。每次局部优化优先运行前两层，改变数据布局、
边界、source、detector 或浮点顺序时必须升级到端到端验证。

## 在 A100 上独立运行 HOLO M 矩形柱

```bash
source scripts/load_env.sh
make -j2
srun -N1 -n1 -p octave --gres=gpu:a100:1 bash -lc 'source scripts/load_env.sh && build/fdtd_step_kernel --pillar-m /tmp/m-x.bin x'
```

将末尾的 x 换为 y 可切换偏振。输出路径可自行指定，示例文件保存在计算节点
/tmp 下。程序写出电磁场和吸收层状态，并在同名 .phasor 文件写出 Ex、Ey
两个 complex64 复振幅。此模式只需要编译好的程序及 CUDA 运行环境，
无需网格、材料、光源或探测器输入文件。默认几何尺寸、材料和时间参数见
src/cuda/pillar.cuh 及 docs/performance_baseline.md 的 #47。

### 10 nm 网格与两种分辨率回归

将上面的 `--pillar-m` 换成 `--pillar-s` 即可运行 40×40×300、8392 步的同一矩形柱。
以下命令为两种偏振生成原版参考文件，再从临时目录启动独立的 CUDA 程序。
参考生成所用的 Python 仅供测试。

```bash
for size in s m; do
  for pol in x y; do
    FDTD_SIZE=$size FDTD_POL=$pol srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=32G bash -lc 'source scripts/load_env.sh && python tests/original_m.py'
  done
done
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=8G tests/run_native_pillar.sh --both
```

### XL 同相周期阵列

`--pillar-xl output.bin x` 或 `--pillar-xl output.bin y` 运行 HOLO 指定的 8×8
重复阵列。程序写出完整 320×320×300 场和同名 .phasor 文件。
只适用于正入射、横向周期边界、64 个完全相同的柱和零初场。

```bash
source scripts/load_env.sh
make -j2
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=8G bash -lc 'source scripts/load_env.sh && build/fdtd_step_kernel --pillar-xl /tmp/xl.bin x'
# 生成原版 XL 双偏振参考并核对全部字节
for pol in x y; do
  FDTD_SIZE=xl FDTD_POL=$pol srun -N1 -n1 -p octave --gres=gpu:a100:1 -c8 --mem=48G bash -lc 'source scripts/load_env.sh && python -u tests/original_m.py'
done
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=12G tests/run_native_pillar.sh --xl
# 同一 GPU 上比较包含启动与输出的 x 偏振耗时
srun -N1 -n1 -p octave --gres=gpu:a100:1 -c8 --mem=48G tests/benchmark_xl.sh
```

### L 高分辨率介质柱

L 用 2.5 nm 空间步长离散同一根介质柱。网格为 160×160×1200，
共 33,568 步。生产程序只需预编译的 C++/CUDA 可执行文件。可选参数
`--steps N` 从零场运行到第 N 步，方便定位首次差异。完整场约 2.21 GB，
同名 .phasor 保存两路复振幅。

```bash
source scripts/load_env.sh
make -j2 && tests/check_pure_cuda_runtime.sh
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=12G build/fdtd_step_kernel --pillar-l build/l.bin x
```

核对原版参考时，以下各区间分别申请一个作业。下一区间使用上一区间结束时
的完整场和探测器，因此同一偏振应按顺序运行。下列脚本仅用于测试。

```bash
source scripts/load_env.sh
run_reference_interval() {
  srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=48G -c8 tests/run_reference_interval.sh l "$@"
}
run_reference_interval x 0 4096 &&
run_reference_interval x 4096 18832 &&
run_reference_interval x 18832 33568
run_reference_interval y 0 16784 &&
run_reference_interval y 16784 33568
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=12G tests/run_large_pillar.sh x 4096
for pol in x y; do
  srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=12G tests/run_large_pillar.sh "$pol"
done
FDTD_SIZE=l srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=48G -c8 python tests/check_plane_detector.py
```

[物理示意、并行计算和实测结果](docs/native_grids.html)

### M 和 L 网格的时间分块

单柱 M 默认沿 z 方向按 80 层分块，每块连续推进最多 32 步。
双条 M 和单柱 M 的 `--depth-layout` 仍使用 64 层、24 步。L 每块 24 层、最多 11 步。S、XL
保留各自的原更新顺序。可用 `--double-buffer` 回退到整网格双缓冲，
或用 `--in-place` 选择整网格原地更新。原生介质柱入口可显式指定
`--time-block 宽度 步数`，宽度取 32、64、128，单柱 M 的横截面布局还支持 80，L 的横截面布局还支持 16、24、40、48。每块步数为 1 到
宽度的一半减一，不能同时指定双缓冲。可与 `--steps N` 联用。

```bash
source scripts/load_env.sh
make -j2
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=12G build/fdtd_step_kernel --pillar-m build/m.bin x --time-block 64 24
```

上述命令显式恢复旧的分块参数。下面先检查原版精度，再与保留的 #76 可执行文件比较完整双偏振任务。

```bash
srun -N1 -n1 -p octave --gres=gpu:a100:1 -c4 --mem=16G tests/check_medium_slab.sh
srun -N1 -n1 -p octave --gres=gpu:a100:1 -c4 --mem=16G tests/benchmark_medium_slab.sh build/v76/fdtd_step_kernel
```

[空间分块的物理解释与实测结果](docs/native_grids.html)

### 时间分块的 CUDA Graph 调度

单柱 M 的 80 层、32 步，M 的 64 层、24 步和 L 的 24 层、11 步配置默认启用 CUDA Graph。一次捕获一批场更新、
光源注入和探测器采样，后续批次只替换光源和相位数据。用
`--no-block-graph` 关闭重放，保留时间分块。其他分块配置可显式加
`--block-graph`。不足两个完整批次时直接执行。文件输入的
`--cuda-graph` 仍只支持不含光源和探测器的传播。

```bash
source scripts/load_env.sh
make -j2 && tests/check_pure_cuda_runtime.sh
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=12G tests/check_block_graph.sh
```

### 改变介质柱的横向尺寸

在偏振参数后添加 `--width-nm 203.75 117.5`，依次指定 x、y 方向宽度。
默认 200 × 120 nm，每边范围为 0 到 400 nm。任一边为零时柱子消失，
两边都为 400 nm 时形成连续薄膜。S、M、L 和 XL 都使用居中矩形，
XL 的 64 个周期必须完全相同。柱高、材料和周期仍固定。
每个横向网格用 8 × 8 个采样点确定材料占比，见
[柱角处的计算示意](docs/native_grids.html#corner)。

```bash
source scripts/load_env.sh
make -j2 build/fdtd_step_kernel build/pillar_material
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=12G build/fdtd_step_kernel --pillar-m /tmp/custom.bin x --width-nm 203.75 117.5
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=32G -c4 python tests/check_pillar_material.py
for size in s m; do
  for pol in x y; do
    srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=32G -c6 python tests/check_pillar_widths.py "$size" "$pol"
  done
done
```

### M 和 L 按横截面连续存放场数据

M 和 L 时间分块默认使用 `--plane-layout`。M 每块 640 个线程，L 每块 128 个线程。
每个线程更新同一 z 层中的一个点，场、吸收层历史量和材料编号采用 [z,x,y] 存放。
输出时使用一份单分量缓冲区（M 15.36 MB，L 122.88 MB）逐分量恢复 [x,y,z]，无需更改读取程序。
`--depth-layout` 恢复 #59 的布局。这两个开关需要时间分块。L 使用旧布局时须指定兼容的分块宽度，例如 `--time-block 64 24 --depth-layout`。
以下命令分别验证局部更新、完整结果和同卡端到端耗时。

```bash
source scripts/load_env.sh
make -j2
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G tests/check_time_region.sh
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=12G tests/check_plane_layout.sh
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=48G -c8 tests/benchmark_native_grids.sh
```

### L 的时间分块回归

沿用上文原版 L 分段参考文件。三个作业分别验证第 4096 步的多种参数、
x 和 y 偏振的中间状态及 y 偏振全程、x 偏振六次交替全程计时。
`--double-buffer` 可恢复 L 原先的整网格更新。

```bash
source scripts/load_env.sh
make -j2
for mode in prefix checkpoints full; do
  srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G tests/check_large_planes.sh "$mode"
done
```

### 双倾斜介质条的材料模块

[交互式几何示意和检查结果](docs/bic_material.html)。`src/cuda/bic.cuh`
提供 `bic::make_bars` 与 `bic::build_material`，输入为角度（度）、宽度与长度
（nm），默认 12°、140 nm、320 nm。调用方提供 CUDA 流、一份二维
uint8 覆盖计数工作区及一份三维 uint8 材料编号数组。side=40 或 80，
nz=27×side/4，使用现有逆介电常数表。此处单独验证建模，完整求解见下节。

```bash
source scripts/load_env.sh
make build/bic_material
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=24G -c4 python tests/check_bic_material.py
```

作业 334102，A100 PCIe 40GB，sm_80，-O3 --fmad=false，测试程序增量构建
2.995 秒。每种网格 8 组输入，含默认、空结构、无倾角、反向倾斜、30°、
45°、90° 与临界宽度，各测 xyz、zxy 两种布局。对照 HOLO 的 bic_fraction
与未修改 fdtdx 0.6.2 构建的基底和吸收边界，沿用 HOLO 的逆介电常数混合式。
32 份 float32 三维数组均逐字节一致，array_equal=True，max_abs=0，
max_rel=0，nonzero=0。测试还检查了负宽度与不支持的网格。

覆盖计数每块 128 线程，生成材料编号每块 256 线程。默认几何只测了一次，
按 xyz 再 zxy 的顺序，CUDA event 分别为 S 1.346、0.0367 毫秒，
M 1.044、0.108 毫秒。首次启动可能包含模块加载，未单独测回传和文件输出，
不据此比较两种布局速度或推算完整程序加速比。

### 双介质条的完整时域传播和多波长探测

`--bic-s`、`--bic-m` 分别使用 40×40×270、80×80×540 网格。
仿真时长 2 ps，光源中心波长 632 nm。默认倾角 12°，可以用
`--tilt-deg -9.5` 改变，或用 `--empty` 运行无条的基底参考。
与单柱模式一样可以指定偏振和 `--steps`。场文件布局保持不变。
同名 .phasor 依次保存 615 到 650 nm、间隔 0.1 nm 的 Ex、Ey 复振幅，
共 351×2 个 complex64。以下两次仿真只需 CUDA 可执行文件。

```bash
source scripts/load_env.sh
make -j2
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G build/fdtd_step_kernel --bic-s build/empty.bin x --empty
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G build/fdtd_step_kernel --bic-s build/bars.bin x
```

对照测试使用 HOLO 的原始 bench_bic_fdtdx.build。先运行参考再做文件比较。
若已保留 build/bic_*.bin，可在 tests/run_bic.sh 的尺寸参数后加 compare
单独比较，无需重新执行 CUDA。

```bash
source scripts/load_env.sh
mkdir -p tests/data
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=36G -c6 python tests/check_bic_fields.py
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=36G -c6 python tests/check_bic_fields.py full-s
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=48G -c8 python tests/original_bic.py 40 both
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G tests/run_bic.sh s
```

### 计算相对透射率并导出 CSV

两次仿真使用同一网格、同一入射波与同一偏振。C++ 程序按波长读取两份
.phasor，对指定电场分量计算 |双条复振幅 / 空基底复振幅|²。结果为
351 行波长（nm）与相对透射率，包含表头。所选空基底分量为零时拒绝导出。
例如 x 偏振入射的例子应使用 x 分量。纯 C++/CUDA 主程序和后处理均由
make 或 CMake 构建，不需要原版参考数据。

```bash
source scripts/load_env.sh
make -j2
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=4G build/bic_transmission build/bars.bin.phasor build/empty.bin.phasor x build/spectrum.csv
```

[交互式透射谱](docs/bic_material.html)提供 S、M 两档采样值。
以下验证命令分别核对 S 的 CSV、在同一张卡上测量从启动到导出 CSV 的耗时。
第一条需要先运行上文的 S 参考生成和 tests/run_bic.sh s。

```bash
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=12G python tests/check_bic_transmission.py 40
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=36G -c6 tests/benchmark_bic.sh
```

M 的两份原版参考分别申请一个作业，避免两次传播合计超过时限。
在此机器上单次原版从启动到结束约 585 秒，接近 600 秒上限。

```bash
source scripts/load_env.sh
mkdir -p tests/data
for name in empty bars; do
  srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=48G -c8 python tests/original_bic.py 80 "$name"
done
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G tests/run_bic.sh m
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=12G python tests/check_bic_transmission.py 80
```

### 空基底的横向平移对称性

`--bic-s` 和 `--bic-m` 在指定 `--empty` 时默认只沿 z 推进一条网格线。
适用条件为零初场、横向周期边界、正入射均匀平面波、材料只随深度改变。
输出仍为完整 18 个分量和 351×2 个复振幅。加入 `--full-grid` 可使用
原有三维求解器。显式选择时间分块、布局、缓冲或图重放选项也会走三维路径。
有条结构不启用这个优化，倾角为零的两条结构同样要用三维网格。

```bash
source scripts/load_env.sh
make -j2 build/fdtd_step_kernel build/bic_detector
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=32G -c6 python tests/check_bic_detector.py --uniform
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=36G -c6 python tests/check_bic_fields.py empty
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G tests/benchmark_empty.sh
```

性能对比需先生成 S 和 M 的空基底光谱参考。以下脚本会自动用两次 srun
生成 M 在第 104900、209800 步的完整状态，单次作业不超过 10 分钟。

```bash
for geometry in empty bars; do
  tests/generate_bic_intervals.sh "$geometry"
  for end in 104900 209800; do
    srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=12G python tests/check_bic_interval.py 80 "$geometry" "$end"
  done
done
```

### S 网格的场布局与探测器求和

矩形柱和双条结构的 S 网格每层有 40×40 个点。默认将同一深度的点连续存放，
每个线程块处理 160 个点。整个网格只分一块，每次用 CUDA Graph 重放 32 步，
最后单独计算不足 32 步的部分。单频探测器仍按 128 个线程分组累加，
使同一组电场采样点按原版顺序相加。输出文件的坐标顺序不变。
用 `--in-place` 可恢复旧实现。空基底默认仍使用上文的单列传播。

准备好上文 S 柱和 S 双条的原版参考后，可交替测试两种布局。
第二条命令独立核验曾暴露浮点求和顺序差异的 y 偏振样例。

```bash
source scripts/load_env.sh
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G tests/benchmark_small_planes.sh
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=36G -c6 python tests/check_pillar_widths.py s y
```

### 单进程计算相对透射光谱

探测器先记录双条结构的透射电场，再用相同入射脉冲照射空基底。
每个波长上，将同偏振的双条复振幅除以空基底复振幅，取模的平方。
两个算例在同一张卡上依次运行，分别从零场开始。相除时直接读取
内存中的复振幅，仍然写出两份完整场、两份复振幅和 CSV。

```bash
source scripts/load_env.sh
make -j2 build/fdtd_step_kernel
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G build/fdtd_step_kernel --bic-pair-s build/sample x
```

输出为 `build/sample.bars`、`build/sample.empty`、各自附加
`.phasor` 的复振幅文件和 `build/sample.csv`。S 使用 10 nm 网格，
M 使用 5 nm 网格，请将参数换成 `--bic-pair-m`。末尾可以指定
`--tilt-deg -9.5` 改变双条倾角。默认角度为 12°，支持 x 或 y 偏振。
原先分别执行两个算例和 `bic_transmission` 的入口继续保留。

以下验证使用上文的原版光谱及区间终点文件。前两项对照完整场和输出文件，
第三项计时，最后一项从原版重新生成斜条 y 偏振参考。

```bash
make -j2 build/bic_transmission
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G tests/check_bic_pair.sh s
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G tests/check_bic_pair.sh m
BIC_PAIR=1 srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=36G -c6 tests/benchmark_bic.sh
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=36G -c6 python tests/check_pair_fields.py y -9.5
```

### 双条探测器按时间分批计算 351 个波长

双条的默认横截面布局把 351 个波长分成 117 组，每个线程块处理一个
电场分量、一个时刻和三个相邻波长。在磁场更新时读取两层已经更新的电场，
保存每步两个分量的插值结果。
S 每 32 步、M 每 24 步并行计算所有波长，每个频率先做空间求和，再
按原步序累加。每批最后一步之后可以复用缓冲区，尾批只读有效时刻。空基底和纵向布局沿用原算法。单独运行
`--bic-s` 或 `--bic-m` 时可附加 `--scalar-spectrum` 使用每个
线程块只处理一个波长的旧版。见[物理与并行示意](docs/bic_material.html)。

以下脚本分别检查随时间变化的随机输入、图重放边界和新旧完整任务耗时。
最后一条需要保留 #77 的可执行文件。可将 s 改为 m。

```bash
source scripts/load_env.sh
make build/bic_detector build/fdtd_step_kernel
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=36G -c6 python tests/check_bic_batches.py
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G tests/check_bic_batch_edges.sh
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G tests/benchmark_bic_batches.sh s build/v77/base77
```

以下命令依次生成并核对原版随机场参考，复测不同分组的 GPU 耗时，
交替测量新旧双条实现，并测量单进程完整光谱。双条全程验证需要上文
生成的 S、M 原版末步 npz 和光谱文件。

```bash
source scripts/load_env.sh
make -j2 build/bic_detector build/fdtd_step_kernel
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=36G -c6 python tests/check_bic_detector.py
for test in probe s m; do
  srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G tests/benchmark_wave_groups.sh "$test"
done
BIC_PAIR=1 srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=36G -c6 tests/benchmark_bic.sh
```

### 调整电磁场更新的线程块

单次仿真入口在横截面布局下接受 `--plane-threads N`。每层的全部点均分给
相同大小的线程块。N 须为 32 的正整数倍，不超过 1024，并能整除每层点数。
S、M 和 L 的默认值分别为 160、640、128。旧版 S、M 的值为 64、128。
此参数只影响场更新。探测器独立使用原版的分组顺序。空基底单列传播、
XL 和纵向布局不接受此开关。

```bash
source scripts/load_env.sh
make build/fdtd_step_kernel
for size in s m; do
  srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G tests/benchmark_plane_threads.sh "$size" sweep
done
```

脚本对照原版的 x、y 偏振柱文件，先扫描适用的线程块大小，再交替运行
新旧默认值各三次。不加 `sweep` 可以省略扫描。

### 一次得到单柱双偏振透射率和相位

报告中 `bench_fdtdx.py` 的一次任务包含四次仿真。对 x、y 两种入射偏振，
分别计算有柱结构和只有基底的结构。原来的 `--pillar-s` 等单次入口仍可用。
完整计算使用以下命令。

```bash
source scripts/load_env.sh
make build/fdtd_step_kernel
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G build/fdtd_step_kernel --pillar-response-s build/response
```

可换成 `--pillar-response-m`、`--pillar-response-l` 或 `--pillar-response-xl`。
可追加 `--width-nm 203.75 117.5`。输出前缀需指向已有目录，默认 L 和 XL 各需约
8.85 GB 输出空间。文件名末尾的 `.x`、`.y` 表示入射偏振，`.empty` 表示
空基底。四个状态文件各有同名附加 `.phasor` 的探测器文件。
`build/response.json` 的 `result.x` 和 `result.y` 分别包含以下数值。

| 字段 | 定义 |
|---|---|
| T_rel | 有柱与空基底的同偏振复振幅之比的模平方 |
| phase_rad | 上述复数比值的相位，单位为弧度 |
| cross_rel | 有柱时正交偏振复振幅除以空基底同偏振复振幅，再取模平方 |

只需要上述指标时，将 `--no-fields` 放在双偏振命令末尾，保留四份
`.phasor` 和 JSON，跳过四份全场的回传和写盘。该选项不会删除同名前缀
下以前的全场文件。需要逐点检查电磁场时使用默认模式。

```bash
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=24G build/fdtd_step_kernel --pillar-response-xl build/metrics --no-fields
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=32G -c4 tests/check_no_fields.sh xl
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=24G -c4 tests/benchmark_pillar_response.sh m --no-fields
```

只用预编译的 C++/CUDA 求解器即可生成全部结果。验证用的原始 HOLO
脚本在临时目录中运行，不改写原报告数据。

```bash
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=4G tests/check_response_math.sh
for size in s m; do
  srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=48G -c8 tests/benchmark_pillar_response.sh "$size"
  srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=48G -c8 python tests/check_response_fields.py "$size"
done
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=48G -c8 python tests/check_response_fields.py s --width-nm 203.75 117.5
```

L 和 XL 在已有上文有柱原版终点文件后，另生成两种偏振的空基底参考。
每次生成脚本通过 srun 请求 A100，L 分两段推进。

```bash
for size in l xl; do
  for pol in x y; do tests/generate_empty_response.sh "$size" "$pol"; done
  srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=32G -c4 tests/check_response_checkpoints.sh "$size"
done
```

### 可选双卡偏振并行

单柱双偏振命令加 `--dual-gpu` 后，设备 0 负责 x 偏振，设备 1 负责
y 偏振。每张卡各做一次有柱和一次空基底计算，保留原有的网格和累加顺序。
程序只使用 Slurm 分配后可见的前两张卡。默认仍为单卡，双卡选项在
可见设备不足时会报错。两种模式都能用 `--width-nm X Y` 和 `--no-fields`。

```bash
source scripts/load_env.sh
make build/fdtd_step_kernel
srun -N1 -n1 -p octave --gres=gpu:a100:2 -c4 --mem=24G build/fdtd_step_kernel --pillar-response-m build/dual --dual-gpu --no-fields
srun -N1 -n1 -p octave --gres=gpu:a100:2 -c4 --mem=16G tests/check_polarizations.sh
srun -N1 -n1 -p octave --gres=gpu:a100:2 -c6 --mem=48G tests/benchmark_polarizations.sh m
srun -N1 -n1 -p octave --gres=gpu:a100:2 -c6 --mem=48G python tests/check_response_fields.py m --dual-gpu
srun -N1 -n1 -p octave --gres=gpu:a100:2 -c4 --mem=32G tests/check_response_checkpoints.sh l --dual-gpu
srun -N1 -n1 -p octave --gres=gpu:a100:2 -c4 --mem=16G tests/compare_gpu_count.sh l
```

原版对照只看得到第一张卡。S 和 M 可直接运行原版，L 和 XL 使用上节的
原版终点文件。测试单次任务的延迟时，单卡和双卡统一跳过全场写盘。

### 单柱空基底的单列计算

S、M、L 和 XL 的双偏振入口默认只在空基底时使用单列传播。每层内的材料与激励
在横向完全相同，初场为零，横向周期边界保证每列在同一步仍相同。GPU 用一个
线程块更新所有深度，最后再把状态展开至全部横向网格点。探测器仍按
原版的分组和顺序计算浮点和。非空柱保留三维路径。
L 的 1200 层由 600 个线程分担，每个线程更新相隔 600 层的两个位置。
XL 在 320×320 的完整探测面上复现原版的浮点累加顺序。

```bash
source scripts/load_env.sh
make build/fdtd_step_kernel
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G build/fdtd_step_kernel --pillar-m build/bare x --empty
srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G tests/check_pillar_empty.sh
```

L 和 XL 可以分别核对探测器的随机输入和原版全场文件。先按上节生成参考文件。
L 的单独检查取第 16784 步，完整 33568 步由上节的双偏振测试覆盖。

```bash
make build/large_empty_detector
for size in l xl; do
  FDTD_SIZE="$size" FDTD_UNIFORM=1 srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=32G -c4 python tests/check_plane_detector.py
  srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=24G tests/check_large_empty.sh "$size"
done
```

单独计算空基底时可追加 `--full-grid` 用三维算法交叉检查。显式设置
缓冲区、时间分块、布局或图选项也会切回三维路径。`--empty` 不接受
`--width-nm`。若已将 #72 的可执行文件保存到 build/v72，可在同一卡上
比较两个版本完整运行的耗时以及全部九个输出文件。

```bash
for size in s m; do
  srun -N1 -n1 -p octave --gres=gpu:a100:1 --mem=16G tests/benchmark_response_empty.sh "$size" build/v72/fdtd_step_kernel
done
```
