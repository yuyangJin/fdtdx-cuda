# fdtdx-cuda

这是 fdtdx 完全 C++/CUDA 移植的开发仓库。当前第一阶段纳入已经在
NVIDIA A100 上验证过的各向同性 Yee/CPML 状态推进核心，后续会逐项接入
fdtdx 的材料、source、detector 和完整接口。

## 当前基线

`src/cuda/fdtd_step_kernel.cu` 支持以下状态和操作：

- 三个电场分量和三个磁场分量
- 六组 `psi_E` 和六组 `psi_H` CPML auxiliary 状态
- x/y 周期邻居和 z 边界
- plane source 注入
- serial detector、fast detector 和 record detector
- lossless 专用路径和 interior auxiliary 零状态检查

当前 kernel 使用 component-major、z-contiguous 的 float32 二进制状态布局。
输入格式和参考文件由上游 HOLO profiling 工具生成，接口稳定后会在本仓库
补充独立的生成器。

## 构建

```bash
source /home/jinyuyang/PACMAN_PROJECT/thuscc/HOLO/scripts/load_env.sh
make CUDA_ARCH=sm_80
```

## 分支和提交

请先阅读 `AGENTS.md`。每个移植或优化使用独立的 `feat#<issue>-<name>`
分支，并提供对应的精度和性能验证。

## 当前已知限制

- 这是第一阶段核心移植，尚未提供完整 fdtdx Python 对象接口。
- CUDA 与 JAX 长时间传播的浮点运算顺序还没有达到跨后端 bitwise 一致。
- 任何性能数字必须明确区分 kernel 时间和完整端到端时间。

## 精度验证

精度 reference 必须是没有修改过的原始 fdtdx。验证分为 kernel/代码区域、
单步和短序列、完整端到端三层。测例清单在
`tests/precision_cases.json`，规则和误差报告格式在
`docs/precision_strategy.md`。每次局部优化优先运行前两层，改变数据布局、
边界、source、detector 或浮点顺序时必须升级到端到端验证。
