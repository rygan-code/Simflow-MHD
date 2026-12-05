# RMHD 原始变量恢复扫描

在独立 `codex/relativistic-hydro` worktree 根目录运行：

```powershell
julia --startup-file=no --project=. tests/runtests.jl test_relativistic_magnetic_recovery.jl
julia --startup-file=no --project=. Benchmark/RELATIVISTIC_RECOVERY/run.jl
julia --startup-file=no --project=. Benchmark/RELATIVISTIC_RECOVERY/run.jl --details
```

默认只打印两种精度的汇总表；`--details` 额外打印各样本的参数、状态、迭代次数、
压力/密度相对误差、速度绝对误差、压力舍入风险估计及守恒重建误差。
输出到标准输出，不自动创建数据文件，也不修改运行配置。

## 参数与独立参考

`tests/reference/relativistic/RMHDRecoveryReference.jl` 使用 256-bit BigFloat 直接计算
RMHD 守恒量，再舍入到目标 Float32/Float64；不调用生产正向转换或恢复函数。
输入原始量本身先存储为目标精度，因此比较包含守恒量存储舍入及恢复误差，
不是纯粹的根求解截断误差。

- `rho=1`，`gamma ∈ {4/3,5/3,2}`。
- 目标 `W ∈ {1,2,10,100}`，速度沿 x 方向。
- `p/rho ∈ {1e-8,1e-4,1,1e4}`。
- `B²/rho ∈ {0,1e-4,1,1e4,1e8}`；这是实验室系磁场尺度，不是共动磁化度 `b²/(rho*h)`。
- B 与速度平行、垂直或斜交；零场和静止状态中部分方向重复，用于检查退化路径。
- 每种精度共 720 个样本；目标 W 与舍入后的实际 W 可能不同，尤其是 Float32。

独立随机三维速度、尺度变化、非法输入等回归另在测试文件中执行，不包含在 720 个扫描数内。

## 2026-09-12 实测

Julia 1.12.1、CPU、基于 `67be279` 的独立未提交扩展；默认恢复参数。
两种精度的全部 1440 个样本均执行，不能把被拒绝样本从统计分母中删除。

| 精度 | 成功 | 非法状态 | 未收敛 | 精度拒绝 | 成功样本最大压力相对误差 | 最大守恒重建误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Float32 | 365 | 0 | 0 | 355 | `9.97943e-3` | `9.53627e-7` |
| Float64 | 684 | 0 | 0 | 36 | `2.80548e-4` | `1.63701e-15` |

约 1% 的 Float32 最大压力误差说明，小守恒残差并不保证高速/冷流的热压准确。
Float64 也有约 0.028% 的最大压力误差及 36 个精度拒绝，不能宣称全域无损反演。
精度拒绝是本实现的保守检查结果，不证明每个被拒绝状态的有效数字均已不可逆丢失。

回归要求扫描状态仅为成功或精度不足，验证成功状态的实际压力误差、磁场保留及失败 NaN 契约；
另要求 Float64 中 `p/rho>=1e-4` 且 `B²/rho<=1e4` 的子域全部成功。
运行入口的 `--details` 路径已验证正常退出并输出 1444 行（两张表的表头、汇总与详细记录）。
包括恢复测试在内的八个相关测试文件共 12762 项通过，退出码 0；原工作区保持干净。

本次算法源文件 SHA256：

```text
src/numerics/relativistic/rmhd_recovery_state.jl
1DB08A0F17EC5BC42A2D4D89B59A263A5655663F9D839E63E6AE3BC39F1335A0
src/numerics/relativistic/rmhd_primitive_recovery.jl
071F3009B2B236B2831B2BF1882A0B9097738079F3F859F60448F14664C07F4D
```

算法、字段和失败语义见 `docs/development/rmhd_recovery.md`。
这不是 RMHD 时间演化、磁化激波精度或 GRMHD 验收报告。
