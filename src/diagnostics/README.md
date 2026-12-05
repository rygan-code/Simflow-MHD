# 运行时诊断 (`diagnostics_monitors`)

本目录保存求解器观测、采样、通量捕获、读回及审计代码，统一通过
[`diagnostics_module.jl`](diagnostics_module.jl) 作为可选 `SolverModule`（`ENABLE_DIAGNOSTICS_MODULE`）按阶段装配与静态裁剪。
默认模板位于 [`config/modules/diagnostics_monitors.toml`](../../config/modules/diagnostics_monitors.toml)，五个子功能段（`[time_average]`、`[flow_monitors]`、`[runtime_checks]`、`[ct_audits]`、`[ct_capture]`）的所有布尔开关默认均为 `false`。

| 子目录 | 责任 |
|---|---|
| `diagnostics_module.jl` | 统一诊断模块总控与 `@diagnostics_phase` 编译期分阶段加载/零开销桩 |
| `flow/` | 熵诊断（`entropy = false` 默认关闭）、全局统计、时间平均及流动后处理 |
| `checks/` | NaN、接口振荡、ghost/stage 审计与演化见证 |
| `ct/audits/` | 磁能预算、低 β、局部/共享面功率与压力审计 |
| `ct/capture/` | EM/生产通量记录、接口追踪、写出与读回验证 |
| `ct/reference/` | Cartesian/Green/Hodge 参考算子及功率契约 |

注：网格 GCL 闭合校验 `structured_metric_closure.jl` 位于 `src/mesh/structured/`，
核心 CT 通量拆解/捕获契约 `ct_flux_parts.jl` 与 `ct_flux_capture.jl` 位于 `src/numerics/ct/`，不属于可选诊断模块。
`ct/audits/ct_lowbeta_diagnostics.jl` 仅计算只读低 β 偏差。
探针文件写入接口位于 `src/io/probes.jl`。
