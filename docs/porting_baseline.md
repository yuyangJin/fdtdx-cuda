# 第一阶段移植基线

来源代码为 HOLO 工作区中已经通过 A100 验证的
`cpp/fdtd_step_kernel.cu`。本次提交只负责把验证过的代码和回归脚本纳入
新的开发仓库，不改变 kernel 算法和数据布局。

## 验收输入

完整 M 档输入为 80×80×600 网格和 16,784 个时间步。验证内容包括 E、H、
`psi_E`、`psi_H` 状态，detector 结果另行比较。

## 后续拆分

1. 建立独立的 C++ 状态和二进制格式接口（已完成 `feat#30-cpp-case-api` 的
   case/state 读写层，并在 `feat#31-cpp-source-detector-api` 接入 source 和
   detector binary 读写，再在 `feat#32-cpp-source-detector-writer` 让 C++
   generator 复用同一组 writer，并在 `feat#33-cpp-source-waveform-api` 提供
   `SourceSpec` waveform 生成，再在 `feat#34-cpp-detector-api` 提供
   `DetectorSpec` phase 生成，并在 `feat#35-cpp-material-cpml-api` 提供可复用的
   CPML 和材料系数生成，当前分支还通过 `write_case_file` 统一完整 case
   binary 写入（`feat#36-cpp-case-writer`）
2. 复制 fdtdx 材料和 CPML 参数生成逻辑（当前已覆盖各向同性系数生成，完整
   fdtdx 材料对象和色散/ADE 模型仍未完成）
3. 接入 source waveform 生成
4. 接入 detector 和 bitwise 归约
5. 加入自动化精度回归和 profiling
6. 再进行独立的访存、融合和多 GPU 优化
