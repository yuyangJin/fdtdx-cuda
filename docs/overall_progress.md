# fdtdx 纯 C++/CUDA 移植进展

## 一句话结论

当前仓库已经有可独立运行的纯 C++/CUDA FDTD 计算路径。它不在运行时依赖
Python 或 JAX。经过逐层精度回归和 A100 测量，稳定单偏振 M 案例的 GPU
kernel 约为 2.49 s，端到端 wall time 约为 2.98 s，和原始 fdtdx 进程相比
约为 22--28 倍量级。目标 50--100 倍尚未达到。

2026-12-23 又修复了 z 域多 GPU kernel 对非零 CPML 初始状态的隐含零值假设。
修复后，六组 E/H `psi` 在小、中规模和 temporal batching 测例中均与 dense-psi
单 GPU reference 逐位一致。该修复提升的是适用输入范围和正确性，不把它计作
性能加速。

## 算法和并行方式

fdtdx 使用 Yee 网格表示电磁场。每个时间步先用旧的磁场 `H` 更新电场 `E`，
再用新的 `E` 更新磁场 `H`。每个网格单元的更新只访问自己和相邻单元，因此
最内层可以把一个 CUDA thread 绑定到一个网格单元。CPML 吸收边界还维护
辅助 `psi` 状态，材料表提供每个单元的介电系数。

当前单 GPU 路径采用 component-major 数组，E/H 的三个分量分别连续存放。CUDA
kernel 负责场更新，host 负责输入输出和 detector 汇总。z 方向相邻值在 block
内使用 shared memory 或 warp shuffle 复用，x/y 邻居按周期边界读取。

本分支最新的 z 域 CLI 把 z 方向切成多个局部域。每个局部域保留上下各一层
ghost plane，完成 E 半步后交换 E halo，完成 H 半步后交换 H halo。局部计算
仍然是一格一个 thread，跨域通信只发生在相邻域的边界平面。这一原型已经通过
双 A100 的 kernel 级逐位比较。当前 feature branch 的 `fdtd_multi_gpu` 已使用
该路径，正式收益仍按 domain loop、初始化、通信和输出分开统计。

## 工作清单和效果

| 阶段或改动 | 当前状态 | 精度结果 | 性能或功能效果 |
|---|---|---|---|
| 原始 fdtdx 0.6.2 JAX 路径 | reference | 作为唯一基准 | 提供 E/H/psi 和 source/detector 参考 |
| C++ case/state 二进制接口 | 已完成 | 多组输入逐位一致 | 运行时不再需要 Python/JAX |
| multi-GPU CLI 构建入口 | 已提交 `8cfc488` | Makefile 与 CMake 均可构建 `fdtd_multi_gpu`，纯 CUDA runtime 检查通过 | 补齐独立多 GPU 入口的可复现构建链路 |
| source prefix 读取 | 当前提交 | 短运行只读取请求的 source 时间片，2 步 M source 与旧路径逐位一致 | 2 步 source 读取约 19.6 s 降至 3.7 ms，完整长序列无收益声明 |
| source 文件 mmap | 已提交 `28716bd` | 128 步和 16,784 步 source 输出与旧路径四个状态数组逐字节一致 | source host 初始化从约 1.9 s 降到亚毫秒，完整 M 端到端约降低 20--23% |
| domain case 文件 mmap | 已提交 `c32619e` | 映射数组与完整 case reader 逐字节一致，domain 输出保持 bitwise 一致 | `case_read_ms` 约 500 ms 降到 0.1 ms，完整 M 稳定端到端约 6.02--6.04 s |
| domain 初始化检查优化 | 已提交 `ded2af6` | 11×9×15、16-material 中规模和 M source 均逐位一致 | profile 检查约 120→22 ms，材料映射约 48→24 ms，完整 M 约 5.95--6.12 s |
| 稀疏 case 零状态检测 | 已提交 `6fd37bd` | sparse M、普通非稀疏 16-material 和随机非零 case 均逐位一致 | M 零扫描约 73→15 ms，普通文件自动回退完整扫描 |
| domain case 选择性读取 | 已提交 `8f1ce03` | 双 GPU domain CLI 只读取实际使用的场、CPML、profile 和 `inv_eps`，小/中/大规模输出与旧路径逐字节一致，并与单 GPU reference 逐元素一致 | case 读取约降低 31--95%，128 步 M 端到端约降低 9%，16,784 步 M 端到端约降低 2.6% |
| domain setup 分项 profiling | 已提交 `ce527c3` | 只增加计时字段，不改变运行路径 | 证明完整 source setup 主要由 source 读取和 H2D 构成，host slicing 仅几毫秒 |
| domain temporal batch CUDA Graph | 已撤回 `b54e4fb` | 随机非零、短 source 和完整 M source 均逐位一致 | 同步后循环时间无收益，4096 步约慢 11.9%，不计入正式加速 |
| domain plane-grid 索引映射 | 已撤回 `3408ee1` | 小规模随机非零和 M 状态逐位一致 | 约 0.28% 差异低于噪声，不计入正式加速 |
| domain x-y shared-memory tile | 已撤回 `7fdc96f` | 随机非零 CPML 和 M source 逐位一致 | 4096 步循环约慢 10%，shared-memory 填充/同步开销超过收益 |
| E/H source 并行 H2D | 已撤回 `67def7d` | source 状态与旧路径逐位一致 | microbenchmark 收益无法在生产 M case 复现，不计入正式加速 |
| CUDA E/H/CPML kernel | 已完成 | 随机、零场、lossy/lossless、周期边界、source、detector 测例通过 | 建立纯 CUDA 主路径 |
| C++ source 和 detector API | 已完成 | short sequence 和 API/CLI 输出逐文件一致 | source、detector 可由 C++ 生成和消费 |
| 多测例精度回归 | 已完成 | 逐元素 `array_equal`，通过测例的 max abs/max rel/nonzero 均为 0 | 覆盖 30 余组小中型输入和 kernel/区域级测试 |
| z 邻居 warp shuffle | 已验证 | bitwise 回归通过 | 约 0.7% kernel 改善，收益较小 |
| generic z-slab time blocking | 已验证 | bitwise 回归通过 | 约 1.35 倍，相比普通 CUDA kernel |
| generic time-block auto selection | 当前分支 `feat#176-auto-generic-time-block` | 原始 fdtdx 16 步显式 generic reference 通过，auto 在小/大规模与默认 CUDA 逐字节一致 | 运行时仅对满足条件的大网格选择 64/32，80×80×600、4096 步 kernel 平均约 1.30 倍；一次端到端 wall time 5.31→5.63 s，因此不计端到端 speedup |
| generic auto depth40 调整 | 当前分支 `feat#182-auto-time-depth40` | 中规模回退、大规模选择和 dense-psi 回退均逐字节通过 | 80×80×600、4096 步 auto kernel 平均约 0.847 s，相比本轮默认约 1.111 s，约 1.31 倍；仍只计 kernel 层 |
| 均匀 source auto generic | 当前分支 `feat#183-auto-generic-source` | 128 步 source 与未修改原始 fdtdx reference 逐字节一致，非均匀 source 自动回退 | 80×80×600、4096 步 source kernel 约 1.116→0.870 s，约 1.28 倍；一次端到端 7.71→8.37 s，不计端到端 speedup |
| source threshold profiling script | 已提交 `6efcb8d` | 脚本逐步比较默认/auto 并用 `cmp` 验证状态一致 | 可在 octave A100 上扫描 128/512/4096 步，短 source 的阈值仍待资源可用后重复测量 |
| z-profile 初始化裁剪 | 当前分支 `feat#178-skip-zprofile-coefficients` | z-profile 与非 z-profile 回退路径均逐字节一致，generic/reference 回归通过 | 80×80×600、128 步 `device_setup_s` 约 0.1093→0.0710 s，约 35.1% 初始化加速；kernel 和端到端收益未宣称 |
| case 文件读取 profiling | 当前分支 `feat#179-profile-case-read` | 只增加计时字段，不改变状态路径 | 80×80×600、128 步 `case_read_s` 约 0.494–0.505 s，确认读取/解析是短序列端到端的重要一次性开销 |
| uniform source CUDA Graph | 已验证 | bitwise 回归通过 | 约 1.28--1.29 倍，主要减少 launch 开销 |
| generic detector 并行路径 | 已验证 | detector 回归通过 | 当前约 0.91 倍，未计为加速 |
| native M plane-layout | 已完成 | 已通过对应短序列和状态回归 | 80×80×600、16,784 步稳定 kernel 约 2.49 s |
| native M plane 线程块调优 | 已提交 `3ab3aa6` | 只改变线程分组，已有 time-block 和状态回归通过 | M 平面线程数从 640 调为 320，稳定 kernel 约 2.452 s 降到 2.442 s，约 0.4% |
| `__restrict__` time-block 指针 | 已提交 `75fcc67` | 完整 precision suite 通过 | 1,000 步约 1.7%，H kernel 寄存器 39 降到 32，无 spill |
| 双 GPU x/y 偏振并发 | 已验证 | 输出与单卡顺序逐文件一致 | 两偏振工作流 5.37--5.39 s 降到 3.15--3.23 s，约 1.68 倍 |
| z 域 halo 分解原型 | 当前分支 `9b90bc8` | 双 A100、4 步、E/H 逐位一致 | 已证明通信方案正确，尚未做生产集成和正式 speedup |
| packed halo transfer | 当前分支 `98288d0` | 逐位结果保持一致 | 将每次 halo 的 3×nx×ny 个分散 copy 改为 GPU pack + 单次 peer copy + unpack。4 步测例的 halo host 时间从 26.6--27.2 ms 降到 0.61--0.63 ms，约 43 倍。该数字只代表通信部分 |
| 双 GPU z 域并发基准 | 探索性测试，未纳入正式 speedup | 逐位结果保持一致 | 在 8×8×16 小测例、1,000 步上，单 GPU 约 14.65 ms，当前双域约 316--318 ms。小网格下 kernel launch、pack/unpack 和同步开销远大于计算，因此该实现不能作为生产多 GPU 路径 |
| 多 GPU temporal halo batching | 已提交 `527d399` | 16784 步 source、16784 步 no-source 和 1023 步非整批尾部均与单 GPU CUDA 逐元素一致 | 默认深度 16，每 16 步交换 17 层重叠 halo。真实 M loop 从约 3.95 s 降到约 3.11 s，总 wall time 从约 7.9 s 降到约 6.8--7.0 s |
| sparse-psi 内部区间 profile 裁剪 | 待提交 `feat#175-domain-interior-sparse` | 小、中、大、source 和分区边界 CPML 测例均与原始 reference 逐字节一致 | 80×80×600 domain loop 约提升 0.5--0.8%，dense-psi 自动保留原路径 |
| component-major z-domain 局部布局 | 已撤回 `feat#172-domain-component-major` | 小、中、大规模及 source、dense/sparse psi 测例均与原始 reference 逐字节一致 | 大规模 sparse-psi loop 最快约 3.3%，中规模 dense-psi loop 慢约 75%。跨规模不通用，未计入正式 speedup |
| plane-major z 域布局 | 当前分支 `feat#136-plane-major-domain-layout` | 双 A100、E/H 逐位一致 | 局部字段改成 `[z][x,y][component]`，halo 可直接连续传输。三次通信测量 0.152--0.156 ms，约为 packed 方案的四分之一。尚未集成生产 CLI |
| stream/event halo 原型 | 当前分支 `feat#137-async-domain-halo` | sync/async 两种路径均逐位一致 | 使用 CUDA event 保证 halo 的生产和消费顺序。8×8×16 小测例没有稳定收益。参数化的 80×80×600、100 步测例也逐位通过，当前仍未形成稳定端到端收益 |
| z 域通信大测例 | `DOMAIN_NX=80 DOMAIN_NY=80 DOMAIN_NZ=600 DOMAIN_STEPS=100` | sync/async 均 `array_equal` | 同步路径 halo host 计时约 3.07--3.18 ms，异步 enqueue 计时约 5.62--5.74 ms。该 host 计时不等于 GPU 实际通信时间，wall time 受作业启动和节点状态影响，因此没有据此宣称加速 |
| 纯 z 域计算基准 | 同一 80×80×600 输入，A100 三次复测 | domain path 保持 kernel 级逐位验证 | 100 步时单 GPU 30.878--30.901 ms，双 GPU async 19.463--20.678 ms。扩展到 1,000 步后单 GPU 275.192--299.152 ms，双 GPU async 203.002--204.452 ms，约 1.35--1.47 倍。该结果只覆盖 z-only、各向同性材料原型 |
| 真实 M z 域验证 | `fdtd_M_full_case.bin`，80×80×600，16,784 步 | 双域 plane-major E/H 与 full-domain CUDA reference 逐位一致 | 单 GPU reference 4.030--4.046 s，双 GPU async 3.533--3.544 s，约 1.14 倍。计时包含 kernel、halo 和 host 调度，不包含 case 文件读取和显存初始化。当前 native time-block 约 2.49 s，因此该路径仍是探索性多 GPU方案 |
| 真实 M domain kernel 资源 | A100 `sm_80`，`nvcc -O3 --fmad=false -Xptxas=-v` | E/H domain kernel 无 spill | interleaved E 使用 32 registers，H 使用 30 registers，均为 0 spill。资源占用不是当前 domain 原型的主要限制 |

### source 注入实验边界

曾把原始 M source binary 接入 plane-major domain kernel。第 1--64 步与
full-domain CUDA reference 逐位一致，第 67 步开始出现约 `1e-32` 的 E/H
差异，首个差异位于 source 传播后的内部网格点，source plane 本身没有直接
差异。该实验已回退，没有进入正式代码或 speedup 统计。原因是 interleaved
布局下的浮点执行顺序还没有证明与 reference 完全相同。source/detector 接入
必须先解决这一问题，再进行生产集成。

在后续的 `feat#140-component-major-source-domain` 实验中，尝试让每个局部域的
线程保留全局 `q` 编号和全局 warp lane，并把全局 z 坐标映射到带 ghost plane
的 component-major 局部数组。该方案在真实 M source 输入上 128 步即出现首个
E/H 差异，约为 `1e-18` 量级，因此没有提交为正式实现。它说明仅保持线程编号
还不足以保证与完整域 kernel 的逐位浮点执行顺序一致。实验代码已撤回，当前稳定
代码仍然把这个方案作为正确性验证路径，而非生产性能路径。

随后定位到一个独立的设备初始化错误。CUDA constant memory 在每张 GPU 上各自
独立，之前只给 GPU0 写入了材料倒数表，GPU1 上的表为零。修复为每张设备分别
初始化材料表后，加入了全局 q 正确性 kernel 和 source 精度 runner。该 kernel
让每张 GPU 按完整域的全局 q 线程编号计算，再把本 GPU 拥有的 z 平面写入局部
component-major 数组，并使用 pack/unpack 交换 component-major halo。

真实 M 输入的结果如下。

| 步数 | E | H | 结果 |
|---:|---|---|---|
| 2 | bitwise passed | bitwise passed | passed |
| 128 | bitwise passed | bitwise passed | passed |
| 1,024 | bitwise passed | bitwise passed | passed |
| 4,096 | bitwise passed | bitwise passed | passed |
| 16,784 | bitwise passed | bitwise passed | passed |

初始版本每个 GPU 都启动完整 global-q 网格，并在 kernel 内跳过非本域平面，
因此它证明了 source 场景的浮点一致性和 halo 方案，暂时没有代表高性能多 GPU
实现。随后加入了 compact block 映射。每个 GPU 只启动自己拥有的 z block，
同时保留全局 q 到局部地址的明确映射。该版本仍然逐位通过完整 M 长序列。

在 A100 上，source 测例的 kernel 加通信 wall time 如下。

| 步数 | full global-q | compact block | 变化 | 精度 |
|---:|---:|---:|---:|---|
| 128 | 270.669 ms | 263.189 ms | 1.03 倍 | E/H bitwise passed |
| 1,024 | 1,080.322 ms | 1,045.173 ms | 1.03 倍 | E/H bitwise passed |
| 16,784 | 14,257.742 ms | 14,025.488 ms | 1.02 倍 | E/H bitwise passed |

这个收益主要来自减少非本域线程，整体增益受到当前同步 halo 实现限制。修复 constant memory 后重新测试了只启动本域 q 的局部 kernel，
它的差异已经从较大的错误缩小到约 `1e-45` 的非规格化数，但在 64--128 步仍
不能逐位通过，因此没有提升为生产路径。

随后把两个 GPU 的计算、halo pack、peer copy 和 unpack 放入各自 stream，使用
CUDA event 保证生产和消费顺序。异步 compact 版本的 A100 测量如下。

| 步数 | 同步 compact | 异步 compact | 变化 | 精度 |
|---:|---:|---:|---:|---|
| 128 | 263.189 ms | 250.822 ms | 1.05 倍 | E/H bitwise passed |
| 1,024 | 1,045.173 ms | 967.327 ms | 1.08 倍 | E/H bitwise passed |
| 16,784 | 14,025.488 ms | 13,111.237 ms | 1.07 倍 | E/H bitwise passed |

这个异步版本仍然是 source 域验证和性能原型，尚未替换当前生产 CLI。它证明
了 source、compact block、pack/unpack 和 stream/event 依赖可以同时保持逐位一致。

`ptxas -v` 在 A100 `sm_80` 上显示 global-q E/H kernel 均使用 32 个寄存器，
stack frame 为 0，spill stores 和 spill loads 均为 0。pack kernel 使用 8 个
寄存器，unpack kernel 使用 10 个寄存器。当前性能瓶颈更接近通信和同步，而不是
寄存器溢出。

### plane-major source halo

新增 plane-major global-q kernel。局部字段按 `[z][x,y][component]` 存放，halo
平面可以直接做一次 peer copy，不需要 component-major pack/unpack。真实 M 输入
在 A100 上的结果如下。

| 步数 | component-major async | plane-major sync | plane-major async | 精度 |
|---:|---:|---:|---:|---|
| 128 | 250.822 ms | 283.469 ms | 281.124 ms | E/H bitwise passed |
| 1,024 | 967.327 ms | 975.833 ms | 910.871 ms | E/H bitwise passed |
| 16,784 | 13,111.237 ms | 12,341.323 ms | 11,297.203 ms | E/H bitwise passed |

plane-major async 在完整 M 长序列上约比 component-major async 快 1.16 倍。
该 kernel 的 E/H 版本在 A100 `sm_80` 上均使用 32 个寄存器，没有 spill。该结果
仍属于多 GPU 原型，尚未接入已有 `fdtd_step_kernel` CLI。

### 独立多 GPU CLI

基于同一 plane-major kernel 新增了纯 C++/CUDA 程序 `build/fdtd_multi_gpu`。
它读取标准 case 和 source 文件，在两张 GPU 上完成 E/H 更新与异步 halo 交换，
最后写出标准 state 文件。真实 M 输入的 16,784 步结果与单 GPU CUDA CLI 逐元素
比较如下。

| 数组 | `array_equal` | `max_abs` | `max_rel` | `nonzero` |
|---|---|---:|---:|---:|
| E | True | 0 | 0 | 0 |
| H | True | 0 | 0 | 0 |
| psi_E | True | 0 | 0 | 0 |
| psi_H | True | 0 | 0 | 0 |

A100 测量中，多 GPU CLI 初始化约 3.58 秒，完整计算循环约 3.95 秒，其中 E
阶段 1.99 秒，H 阶段 1.96 秒，输出准备约 0.16 秒，输出写入约 0.21 秒。单
GPU CUDA kernel 约 4.36 秒，单 GPU CUDA CLI wall time 约 8.30 秒。多 GPU CLI
最新完整 wall time 约 7.90 秒，计算循环约为单 GPU kernel 的 1.10 倍，完整
wall time 约为单 GPU CLI 的 1.05 倍。计算循环已经观察到稳定的双 GPU 收益，
初始化和输出仍然占据较大比例。

另外直接使用未修改 fdtdx reference 重新生成了 1,024 步结果，再比较多 GPU CLI
输出。E、H、psi_E、psi_H 均为 `array_equal=True`，`max_abs=0`、`max_rel=0`、
`nonzero=0`。这条验证覆盖了多 GPU CLI 到原始 fdtdx 的直接精度链路。

新增 `tests/run_multi_gpu_original_precision.sh`，把多 GPU CLI 直接和未修改
fdtdx reference 比较，而不是只和单 GPU CUDA 结果比较。默认矩阵包含 2、128、
1024 步，真实 M source 输入在 octave A100 双卡上三组均通过 E、H、psi_E、
psi_H 的逐元素比较，四个数组的 `max_abs`、`max_rel` 和 `nonzero` 均为 0。
较长矩阵可以通过 `MULTI_GPU_STEPS="2 128 1024 16784"` 启用。

source 只在包含 source plane 的 GPU 上分配和复制，另一张 GPU 使用空 source
指针。CLI 直接复用 `SourceData` 的只读缓冲区，避免额外复制约 2.5 GB 的 host
source 数组。该改动保持 1,024 步和 16,784 步 bitwise 结果不变。随后移除了
每个半步创建的临时 host thread，改为直接向两个 GPU stream enqueue。16,784 步
wall time 一次复测为 7.90 秒。当前瓶颈主要是初始化和每个时间步的 halo 同步。

随后将两个 GPU 分区的 host 构造、CUDA allocation、初始 H2D 拷贝和 source 局部
拷贝放入两个 host thread 中并行执行。octave A100 双卡复测 1,024 步时，setup
为 3.18 秒，loop 为 0.26 秒，总计 3.76 秒。16,784 步时 setup 为 3.39 秒，loop
为 3.95 秒，总计 7.66 秒。相比此前约 3.66 秒的 setup，初始化缩短约 8--13%，
但它只影响一次性准备阶段，长序列的端到端收益有限。两次复测的 E、H、psi_E、
psi_H 均与单 GPU CUDA 输出逐元素一致，最大绝对误差和非零差异均为 0。

提交 `527d399` 后，CLI 默认使用 `FDTD_BATCH_DEPTH=16` 的 temporal halo batching。
每个 z 域额外保留 17 层重叠区域，每 16 步交换一次 E、H、psi_E、psi_H halo，
再在本地推进 16 步。真实 M、16,784 步 source 测量中，setup 约 3.4 秒，loop
约 3.11 秒，总计约 6.8--7.0 秒。相对逐步交换 halo 的 loop 约提升 1.27 倍，
完整多 GPU CLI wall time 约提升 1.15 倍。16784 步 source、16784 步 no-source、
1023 步尾部和 1024 步 direct original-fdtdx 矩阵均通过四类状态逐元素比较。
设置 `FDTD_BATCH_DEPTH=1` 可以回退到逐步交换的旧路径。
参数扫描可复现运行 `scripts/benchmark_multi_gpu_batch.sh`，默认比较深度 1、8、
16、32、64。

### 多 GPU CPML 辅助状态通信裁剪

在 temporal halo batching 中，E/H 场必须交换边界重叠层。CPML 的 `psi_E` 和
`psi_H` 只有在分区边界附近存在非零 CPML 系数或非零初始 psi 时才需要交换。
新增了运行时检查。真实 M 输入的 z 分区位于无 CPML 的内部区域，因此四组 psi
peer copy 可以跳过。对于边界附近存在 CPML 的输入，检查会自动恢复 psi halo
交换。

真实 M、80×80×600、16,784 步、双 A100 的三次复测如下。

| 路径 | 平均 loop | 平均完整 wall time | 精度 |
|---|---:|---:|---|
| 原 batch halo | 3.104 s | 4.845 s | 通过 |
| 跳过无效 psi halo | 2.887 s | 4.619 s | 通过 |

loop 约提升 1.07 倍，完整 wall time 约降低 4.7%。设置了分区边界 CPML 系数的
合成输入会自动进入 `psi_halo_exchange=enabled` 路径。该输入与旧实现逐字节
一致，并且与单 GPU CUDA 状态逐字节一致。这个优化只减少冗余通信，不改变任何
E/H/CPML 更新算术。

## 已测试但没有纳入正式代码的方案

- 全 x/y plane shared-memory staging，收益约 0.05%，属于噪声范围。
- 固定 80×80×600 特化，和当前版本重叠。
- 跳过 M 内部 CPML profile 读取，和当前版本重叠。
- `width=96` time-block，比当前 width=80/depth=32 慢约 7%。
- 320×2 z-tile shared-memory 方案约慢 16%。
- detector/restore restrict 低于 0.1%，未计为收益。

这些实验都已撤回，避免把无稳定收益的代码留在正式路径。

## 已回退的批次内 Graph 实验

在 temporal halo batching 之上尝试了批次内 CUDA Graph。1024 步结果保持 bitwise
精度，但 loop 从约 130 ms 增加到约 221 ms。跨 GPU event 和动态 source base 的
调度成本超过了 kernel 提交收益，因此该实验已回退，当前正式路径只保留 temporal
halo batching。

## 精度边界和未完成事项

精度比较对象始终是未修改的原始 fdtdx，而不是另一个 CUDA 版本。当前大量
kernel 级、短序列和 source/detector 测例达到逐位一致。完整 M 长序列在 JAX
`lax.scan` 参考上仍可能出现最小非规格化数级别的差异，原因与 JAX 执行图的
浮点舍入有关。因此不能把“所有输入完全 bitwise 对齐”写成已完成结论。

在当前提交上重新运行了原始 fdtdx 参考生成器与纯 CUDA 端到端状态比较。真实 M
输入、1,024 步、A100 结果为 E/H/psi_E/psi_H 全部 `array_equal=True`，四个数组
的 `max_abs`、`max_rel` 和 `nonzero` 均为 0。纯 CUDA kernel 计时为 0.2966 秒，
该结果覆盖单 GPU 生产路径，不等同于多 GPU 域分解原型的计时。

Nsight Compute 硬件计数器在当前集群作业权限下返回 `ERR_NVGPUCTRPERM`。性能
数字使用 CUDA event 和 `ptxas -v` 资源报告，不能提供受限的 cache hit 或 SM
throughput 计数器。

后续仍需扩大 z 域测例并测量真实文件输出场景。当前报告只把同一计时口径下已经
复现的 domain loop 收益计入 speedup，不能把输出写入 `/dev/null` 的 wall time
直接当成完整端到端结果。

### 全零初始状态的 GPU 初始化优化

真实 M case 的初始 E、H、psi_E、psi_H 都是正零。多 GPU 初始化现在先检查每个
完整输入数组。只有确认所有元素都是正零时，才跳过局部 host slicing，直接在目标
GPU 上使用 `cudaMemset`。含非零值或负零的输入仍使用原来的逐元素切片和 H2D
路径，因此不会改变这些输入的位模式。

在双 A100、真实 M source、16,784 步的交替复测中，初始化平均从约 3.41 s 降到
3.19 s，loop 同时受 psi halo 裁剪影响从约 3.11 s 降到 2.89 s，完整 wall time
从约 6.85 s 降到 6.43 s。2、128、1024 步 source 结果均直接与未修改 fdtdx
逐元素比较通过。新增回归还用非零初始 E 测试了旧的 H2D 路径。

| 任意非零 CPML 初始状态修复 | 已提交 `9e0f71f` | 六组 E/H `psi` 均递推，A100 小/中规模和 batch depth 16 全部 bitwise 一致 | 修复通用性缺陷，无性能收益声明 |
| domain runtime sparse `psi` kernel | 已提交 `22279a5`、`597f749` | M 规模 128/4096 步与 dense-psi CUDA reference 逐字节一致；128 步 source 还直接与未修改 fdtdx reference 比较通过；随机非零 `psi` 自动回退且逐字节一致 | 运行时确认 `psi=+0` 和 profile 零/一条件后跳过内部 CPML auxiliary 读写。16,784 步 domain loop 4.488→2.892 s，约 **35.5%**。包含初始化和 source H2D、输出写入 `/dev/null` 的 wall time 约 5.71→4.16 s，真实文件输出仍需单独测量 |
