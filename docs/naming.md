# Simflow 命名约定

当前程序名和 Julia 包/模块名为 **Simflow**，桌面端为 **Simflow Workbench**。
桌面端 npm/Cargo 包名和可执行文件名使用 `simflow-workbench`，Rust 库名为
`simflow_workbench_lib`。启动横幅、界面标题、工具说明和新生成图中的程序标签使用新名称。

以下旧名称有意保留，不属于待批量替换的显示文本：

- `OPENCFD_*` 环境变量的程序前缀（含 `OPENCFD_ROOT`）：不另建 `SIMFLOW_*` 前缀。含开发编号的 CT 功能键只使用下文的功能名称，旧键不再读入。
- 比较脚本的 `--opencfd-*` 参数、`read_opencfd` 等函数以及 JSON/CSV 的 `opencfd` 字段：保留已有调用和数据消费接口，仅将图例、说明和报错中的程序名改为 Simflow。
- 桌面应用内部标识 `org.opencfd.workbench`：维持已有安装的应用身份；本轮未迁移应用设置或重装客户端。
- 已存在的磁盘目录、远端资源路径与 `legacy` 远端地址：名称不是程序标识，不在源码清理中移动或重写。
- 历史审查报告、运行记录、原始输出与提交历史：保留当时使用的名称，避免改变研究记录。
- OpenCFD Lab / contributors 署名，以及 OpenCFD-EC、OpenCFD-SCU 等外部文献或软件名称：不将原作者或外部项目重命名为 Simflow。

新增面向用户的说明与功能使用 Simflow。今后如需迁移环境变量、分析数据格式或应用标识，
应另行提供旧名兼容、优先级规则和迁移测试，而不是对整个工作目录做字符串替换。

## Julia 数值模块

名称描述物理量、算法、资源职责或执行动作。开发计划中的工作包、里程碑和问题编号不能作为
函数、类型、配置键或源文件名的一部分。采用 Julia 的惯例，不再给变量附加重复的存储类型前缀。

| 对象 | 约定 | 示例 |
|---|---|---|
| 函数、局部变量、字段 | `snake_case`，函数说明动作或返回量 | `advance_ct_internal_energy!`、`source_increment` |
| 修改输入的函数 | 末尾加 `!` | `fill_ct_physical_energy_ghosts!` |
| GPU kernel | 功能名加 `_kernel!` | `ct_internal_energy_rk_kernel!` |
| 类型、模块 | `PascalCase` | `CTCompatibleFacePower`、`StructuredStageResources` |
| 内部常量 | `UPPER_SNAKE_CASE` | `CT_EM_FLUX_CAPTURE` |
| 算例选项 | 小写功能名；开关可用 `_enabled` | `ct_split_compatible_energy`、`ct_compatible_dissipation_enabled` |
| 文件 | `snake_case.jl`，与模块职责对应 | `ct_canonical_rp.jl`、`ct_energy_halo.jl` |

`RK3`、`WENO7`、`LSQ2`、`POINT6`、`RKL2`、`BDF2`、`SBP2`、`SG07` 等说明算法、阶数或
已命名的方法，可以保留。`B0`、`U5`、`R_p` 等明确的物理/数学符号也可以保留；应在接口说明中
注明量纲与数组布局。例如历史字段 `Block.Vol` 存储的是**逆体积**，面场数组存储的是定向磁通。

本次迁移覆盖 WP 系列、电磁接口追踪、Hodge/Riemann 功率配对、RK 资源契约，以及按采样编号命名的
局部诊断函数。诊断日志已有的 T0–T5 列表示实际采样时点，保留其数据格式；调用函数使用
`after_face_update`、`after_recovery`、`after_positivity` 等名称。

## CT 配置迁移

| 旧名称 | 功能名称 |
|---|---|
| `CT_WP7_COMPATIBLE_ENERGY` | `CT_SPLIT_COMPATIBLE_ENERGY` |
| `CTWP7FacePower` | `CTCompatibleFacePower` |
| `ct_wp7_production_wiring.jl` | `ct_compatible_energy_coupling.jl` |
| `CT_WP3_EM_CAPTURE` | `CT_EM_FLUX_CAPTURE` |
| `CT_WP0_PRODUCER_CAPTURE` | `CT_PRODUCER_FLUX_CAPTURE` |
| `CT_WP5_PRODUCTION_WIRING` | `CT_COMPATIBLE_DISSIPATION` |
| `CT_WP8_TOTAL_HODGE` | `CT_COMPATIBLE_TOTAL_FIELD_HODGE` |
| `CT_WP8_MOM_CAND` | `CT_MOMENTUM_ADJOINT_CORRECTION` |
| `ct_wp8_adjoint.jl` | （已退役，原 `ct_stokes_adjoint.jl`） |
| `CTS3AProducerScratch` | `CTInterfaceTraceScratch` |
| `CT_SOLVER_HODGE_B42_PAIR` | `CT_HODGE_RIEMANN_PAIRING` |
| `StructuredD2StageResources` | `StructuredStageResources` |
| `CT_PLANA_EINT_FLUX` | `CT_DUAL_ENERGY_INTERFACE_STATE` |
| `CT_PLANA_V2_CARRIER` | `CT_DUAL_ENERGY_TOTAL_ENERGY_RESET` |

CT 配置只读入功能名称，不再转换旧环境键或旧入口常量。入口脚本中的显式配置常量
继续优先于环境默认值；未设置时采用功能默认值。

例如，作业使用 `OPENCFD_CT_SPLIT_COMPATIBLE_ENERGY=on` 与
`OPENCFD_CT_EM_FLUX_CAPTURE=on`。已有作业、源码 `include` 或内部函数调用应按
完整名称映射（历史内部归档） 更新。

历史设计文档、审查报告及已生成的数据不重写。新的实现说明应使用功能名，需要回溯旧记录时可引用映射。

## 实现、验证和实验目录

生产数值实现放在 `src/numerics/`、`src/time/`；运行时采样和审计放在
[`src/diagnostics/`](../src/diagnostics/README.md)。内部测试参考算子与任务图原型位于开发分支的测试目录，不能由生产源码反向 include。

`ct_d1_local_poynting_contract.jl` 已改为 `tests/reference/numerics/ct_local_poynting_contract.jl`。
实验性动量候选和局部校准已冻结到
实验归档目录（`experiments/archive/ct_energy/`），
当前求解器拒绝这两项开关。失效的源码覆盖实验与固定单元探针也保存在 `experiments/archive/`。

## 文件职责与长度

代码文件最多 **3000 个物理行**，计入空行和注释。此限制覆盖源码、测试、运行入口、
工具和桌面端代码，已有归档代码也参加只读检查；依赖、构建输出和 scratch 副本不计入。
`tests/test_source_layout.jl` 执行这项检查。

按职责拆分完整函数和阶段组件，模块入口保留明确的加载顺序。数值核、状态转换、
时间积分、网格加载、通信、诊断与 I/O 分别放在对应目录。新文件应说明实际处理的对象和动作。

| 职责 | 当前入口或实现 |
|---|---|
| 显式/隐式求解器生命周期 | `src/solver/lifecycle/structured_solver.jl` |
| 每次求解共享状态 | `src/solver/resources/structured_solver_state.jl` |
| RK、隐式、电阻阶段 | `structured_rk_callbacks.jl`、`structured_implicit_runtime.jl`、`structured_resistive_runtime.jl`，均在 `src/time/` |
| Block 数据与网格连接 | `src/core/state/structured_block.jl`、`src/mesh/topology/structured_connectivity.jl` |
| 配置校验、传感器、斜率限制器 | `src/core/config/structured_run_validation.jl`、`src/numerics/stabilization/shock_sensor.jl`、`src/numerics/reconstruction/slope_limiters.jl` |
| 状态转换、CFL、RK 组合、源项增量 | `state_conversion.jl` 留在 `src/core/`；推进相关实现位于 `src/time/` |
| CT 算子与重构模块 | `src/numerics/ct/magnetic/constrained_transport.jl`、`src/numerics/reconstruction/structured_reconstruction.jl` 加载各职责组件 |
| 熵、均值、棋盘格与 metric 闭合诊断 | `src/diagnostics/` |
| 探针记录、重启读取 | `src/io/probes.jl`、`src/io/structured_restart.jl` |

共享运行状态由 `time_step` 为每次求解创建；各阶段通过明确的初始化函数注册回调，
保持任务图的阶段顺序、缓冲区所有权和数值核接口。
