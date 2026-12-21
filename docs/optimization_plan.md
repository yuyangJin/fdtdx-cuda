# 下一阶段 CUDA 优化计划

当前通用 kernel 已通过 9 组原始 fdtdx bitwise 测试。M 规模基线是
14.01 秒 kernel 时间和 23.37 秒端到端时间。编译器 FMA、缓存策略和线程
块大小调整没有带来可确认的收益，因此下一阶段需要减少全局内存访问。

## 候选方案：三维 tile 加载

每个 CUDA block 负责一个有限的 `(x, y, z)` tile。线程先把 E 或 H 的
中心值和相邻 halo 单元加载到 shared memory，再计算 curl。x/y 周期边界
在加载 halo 时显式映射，z 边界保持当前零梯度规则。E 更新完成后写回全局
内存并同步，H 更新使用下一阶段的 E tile。每次只实现一个更新阶段，避免
同时修改 E、H 两套公式。

## 精度约束

- shared memory 只改变数据读取位置，不改变每个分量的加减乘除顺序
- 编译继续使用 `--fmad=false`
- 第一阶段禁止改变 detector、source 和 CPML 状态布局
- 每个 tile 版本必须通过 `tests/run_precision_suite.sh`
- 通过后再用完整 M 输入测 kernel 和端到端时间

## 失败回退条件

若 tile 版本需要改变浮点运算顺序、引入原子累加、或在边界处理上无法与
reference 对齐，则保留通用 kernel，不把该版本计入正式 speedup。每个可行
优化使用独立 `feat#<issue>-<name>` 分支和独立提交。

## z-contiguous 布局评估结论

当前 component-major、z-contiguous 布局已经让一个 warp 沿 z 方向连续访问。
直接改成三维 `(x,y,z)` block 会使 x/y halo 在全局内存中跨越整个 z 轴，
shared-memory 填充阶段产生非连续读取。若不同时改变数据布局或增加转置，
三维 tile 的 halo 复用收益可能被填充开销抵消。因此 `feat#3-xyz-tile`
分支在改变布局前不直接合入三维 tile kernel。下一步应先单独评估
z-major 重排的代价，再决定是否进行全局布局迁移。

布局迁移不能只测一次初始化转置。E 和 H 每个时间步都会交换推进顺序，
如果两套 kernel 使用不同布局，就需要在每步之间转置完整状态。M 输入中
单个 E 或 H 状态约为 46 MB，连同 CPML auxiliary 状态还会更大。这样的
额外全局读写会直接增加带宽压力，只有当新布局显著减少 curl 的邻居读取时
才可能抵消转置成本。因此布局重排必须以“包含所有转置和 I/O”的端到端时间
作为验收指标。
