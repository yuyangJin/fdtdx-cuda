# 当前性能基线

## 测试条件

- GPU：NVIDIA A100
- 输入：HOLO 中的完整 M 规模输入 `fdtd_M_full_case.bin`
- 网格单元：3,840,000
- 时间步：16,784
- 编译：`nvcc -O3 --fmad=false -arch=sm_80`
- detector：未启用

## 结果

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
