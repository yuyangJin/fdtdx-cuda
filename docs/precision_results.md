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
| ramp_11x10x9_s3 | 11×10×9 | 3 | 有损 | 待 GPU 重跑 |
| sinusoid_12x9x10_s4 | 12×9×10 | 4 | 有损 | 待 GPU 重跑 |
| constant_8x7x9_s3 | 8×7×9 | 3 | 有损 | 待 GPU 重跑 |
| degenerate_z_8x7x1_s3 | 8×7×1 | 3 | 有损 | 待 GPU 重跑 |

每个通过测例的四类数组均满足 `array_equal=True`、最大绝对误差为 0、
最大相对误差为 0、差异元素数量为 0。

截至 2026-12-21，结构化快速脚本共执行 20 组输入，新增棋盘场、稀疏多点场
和无损棋盘场各 1 组，全部通过。逐步前缀脚本覆盖 6 个输入族、32 个时间
前缀，全部通过。每个前缀都重新由未修改 fdtdx 生成 reference，因此这些结果
可以定位到已覆盖输入族的时间步边界。它们仍属于局部和短序列证据，不能单独
证明所有物理配置的端到端等价性。

## 重现

在 GPU 计算节点执行：

```bash
source scripts/load_env.sh
make CUDA_ARCH=sm_80
srun -p octave --gres=gpu:1 bash -lc \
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

新增测例已加入可执行套件，但截至本文更新时间尚未在 GPU 节点重新运行。若在
V100 上运行，应使用 `sm_70`。若在 A100 上运行，应使用 `sm_80`，避免使用不匹配
的 GPU 二进制。

## 当前精度边界

无损专用 kernel 会改变浮点运算顺序。它曾在随机场测试中产生明显差异，
所以当前自动路径使用保持 reference 运算顺序的通用 kernel。专用 kernel
只有在通过同样的 bitwise 回归后才能重新启用。
