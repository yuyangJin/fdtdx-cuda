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

每个通过测例的四类数组均满足 `array_equal=True`、最大绝对误差为 0、
最大相对误差为 0、差异元素数量为 0。

## 重现

在 GPU 计算节点执行：

```bash
source scripts/load_env.sh
make CUDA_ARCH=sm_80
tests/run_precision_suite.sh
```

脚本会重新用原始 fdtdx 生成 reference，然后运行 CUDA binary 并打印每类
数组的误差统计。`tests/data/` 是生成文件，不作为人工修改的 reference
提交到 Git。

## 当前精度边界

无损专用 kernel 会改变浮点运算顺序。它曾在随机场测试中产生明显差异，
所以当前自动路径使用保持 reference 运算顺序的通用 kernel。专用 kernel
只有在通过同样的 bitwise 回归后才能重新启用。
