# src 源码逐文件中文导览

> 注：本导览初版整理于 2026-09-07（对应彼时 196 个 `src/` 文件）；此后代码库已演进为按 `SolverModule` 按需加载的双层算例目录架构（新增 `src/core/modules/`、`src/core/relativistic/`、`src/numerics/relativistic/`、`src/solver/relativistic/` 及统一聚合入口 [`diagnostics_module.jl`](../src/diagnostics/diagnostics_module.jl)），当前各子目录包含现行模块化与相对论 MHD 实现。

日期：2026-09-07（初版统计）。初版 `src/` 共 **196 个文件：194 个 Julia 源文件、2 个 README**。初期目录重排中，OpenFOAM 测试网格生成器已移至 `Utils/mesh/`。本导览按文件职责组织，不代表全部数值组合均已运行验证。

## 目录与责任边界

| 目录 | 文件数 | 主要职责 |
|---|---:|---|
| 根目录 | 1 | 包入口与公开 API |
| core | 16 | 配置模式、状态存储、单位与转换 |
| mesh | 8 | 结构化/非结构化几何及规范拓扑 |
| physics | 14 | 方程物理通量、物理边界、源项和解析初值 |
| numerics | 55 | 重构、数值通量、离散算子、CT 与稳定化 |
| parallel | 23 | 设备、分区、halo 和同步 |
| time | 12 | 显式/隐式/电阻时间积分算法 |
| solver | 29 | 算例生命周期、资源所有权、回调编排与任务图 |
| diagnostics | 34 | 流动观测、检查、CT 捕获/审计/参考算子 |
| io | 4 | 场输出、检查点和探针文件 |

`physics` 给出物理关系和边界规则，`numerics` 将其离散到单元、面或边；`time` 提供时间积分公式，`solver` 负责何时调用以及资源归谁管理。诊断可以采样和输出，守恒状态修正位于数值方法中。

## 公开运行路径

```text
CaseConfig / 双层算例目录 (case.toml + <module>.toml) → validate_case_config → run_case!
  ├─ structured：独立算例 Module → 配置/设备/网格/分区 → 扩展与校验
  │    → initialize_structured_solver! → advance_structured_solver! → finalize
  │       └─ ghost / CT / RK / implicit / resistive / post 任务与回调
  └─ unstructured：独立运行 Module → 网格与 METIS 分区 → 初始化
       → unstruct_time_step → 输出与收尾
```

`prepare_case` 目前只暴露结构化生命周期状态。数值实现仍以 include 链进入单算例特化模块，编译期配置常量与运行状态各有归属；没有把全部算法改写成新类型体系。MPI 属于进程，同进程顺序运行算例不由单个算例执行 `MPI.Finalize()`。详见[原生算例 API](native_case_api.md)。

结构化 `numerics.order=7` 标记基础 UP7/CD6 重构载体；CT 的 PLM2/WENO7 选择另由 `structured.parameters.ct_characteristic_reconstruction` 等参数决定。不能把 `order=7` 解读为每个 CT、边界和黏性算子都是七阶。

内部拓扑采用必需的带符号接口变换及周期平移。旧 HDF5 连接信息仅在读入边界升级；旧 CT 配置别名适配文件和 `legacy_entry` 运行代理已移除。入口负责解析参数并构造 CaseConfig，应用层不借修改进程 `ARGS`/`ENV` 驱动求解器。

常见记号：U 为守恒量、Q 为原始量；CT 面量为有向磁通、边 EMF 为有向线积分；halo/ghost 的几何、格心状态与交错场各有独立约定。部分 `Vol` 字段存体积倒数，阅读积分式时应核对具体数组语义。

## src

| 文件 | 用途 |
|---|---|
| [Simflow.jl](../src/Simflow.jl) | 包入口。导出类型化 CaseConfig、原生 run_case! / prepare_case 与加载器；按目标 Module 记录已加载求解栈。 |

## src/core/config

| 文件 | 用途 |
|---|---|
| [case_config.jl](../src/core/config/case_config.jl) | 定义通用/结构化配置类型，解析严格键集合和字段类型，校验后端支持组合，并序列化请求配置或运行时生效配置。 |
| [ct_background_config.jl](../src/core/config/ct_background_config.jl) | 背景/扰动场重构和分裂能量重组的规范配置及约束。显式参数优先于环境默认值。 |
| [ct_diagnostic_flags.jl](../src/core/config/ct_diagnostic_flags.jl) | 定义 CT 诊断/捕获的规范布尔开关，供条件加载与运行时采样共同使用。 |
| [ct_diagnostic_options.jl](../src/core/config/ct_diagnostic_options.jl) | 定义 CT 诊断的间隔、容差等选项并验证取值，避免把观测配置混入数值方法实现。 |
| [ct_flux_capture_config.jl](../src/core/config/ct_flux_capture_config.jl) | 定义 CT 通量捕获的编译期开关及依赖条件，控制实际电磁通量和生产通量的额外记录。 |
| [equation_config.jl](../src/core/config/equation_config.jl) | 方程体系和数值选项的基础配置：可压缩流/MHD、CT/GLM、变量数与索引、重构和能量相关常量。 |
| [positivity_policy.jl](../src/core/config/positivity_policy.jl) | 统一密度/压力正性策略、下限及修复统计；决定遇到非法状态时报告还是报错。 |
| [structured_case_options.jl](../src/core/config/structured_case_options.jl) | 结构化参数默认值、配置合并和后端专用校验；区分 CT 重构、面磁场恢复、积分器及物理选项。 |
| [structured_environment_keys.jl](../src/core/config/structured_environment_keys.jl) | 显式列举可记录在结构化生效配置中的求解器环境变量名。 |
| [structured_parameter_schema.jl](../src/core/config/structured_parameter_schema.jl) | 结构化可选参数的规范键名和类型分类；为解析、验证及运行时常量构造提供共同模式。 |
| [structured_run_validation.jl](../src/core/config/structured_run_validation.jl) | 校验方程类型、通量方案及隐式/双时间推进组合是否支持。 |
| [structured_solver_config.jl](../src/core/config/structured_solver_config.jl) | 在求解器加载时固化运行脚本中的功能开关，例如 fringe、旋转体力和其他可选功能。 |

## src/core/state

| 文件 | 用途 |
|---|---|
| [mhd_units.jl](../src/core/state/mhd_units.jl) | MHD 的 SI 单位、磁能、磁压、声速/磁声速及热力学换算；还校验 CT 热力学配置。 |
| [state_conversion.jl](../src/core/state/state_conversion.jl) | 单元守恒量 U 与原始量 Q 的转换，含 CT 磁场读取、等温分支和相关热力学恢复。 |
| [structured_block.jl](../src/core/state/structured_block.jl) | 定义结构化 Block 数据容器，保存尺寸、分区位置、流场、几何、交错磁场和块级缓冲。 |

## src/mesh/structured

| 文件 | 用途 |
|---|---|
| [structured_block_loading.jl](../src/mesh/structured/structured_block_loading.jl) | load_block：读入当前 rank 的局部网格块，建立几何、初始流场及块所属的计算缓冲。 |
| [structured_coordinates.jl](../src/mesh/structured/structured_coordinates.jl) | 结构化节点网格的公共坐标采样工具，例如由节点坐标求单元中心。 |
| [structured_edge_integrals.jl](../src/mesh/structured/structured_edge_integrals.jl) | 计算逻辑边上 Lagrange 插值的精确积分，供几何构造、矢量势和线积分使用。 |
| [structured_ghost_coordinates.jl](../src/mesh/structured/structured_ghost_coordinates.jl) | 扩展网格 ghost 节点坐标，处理周期/块间/物理边界及边角拓扑，并计算有限体积几何度量。 |

## src/mesh/topology

| 文件 | 用途 |
|---|---|
| [ct_junction_topology.jl](../src/mesh/topology/ct_junction_topology.jl) | 从连接关系构建有向多块交汇拓扑、边成员和对应交换任务。 |
| [structured_connectivity.jl](../src/mesh/topology/structured_connectivity.jl) | 加载和验证 HDF5 多块连接、面边界及尺寸元数据。在输入边界将旧反转字段升级为必需的带符号变换与周期平移；内部消费者只使用规范连接记录。 |
| [structured_interface_transform.jl](../src/mesh/topology/structured_interface_transform.jl) | 块接口局部到邻块的带符号轴置换、面索引和逆变换，是拓扑方向的统一表达。 |

## src/mesh/unstructured

| 文件 | 用途 |
|---|---|
| [unstructured_mesh.jl](../src/mesh/unstructured/unstructured_mesh.jl) | 定义 UnstructBlock 及 CT/分区元数据；读取 OpenFOAM 网格，建立 cell-face/neighbor CSR 邻接，也提供笛卡尔测试网格。 |

## src/physics/boundary_conditions

| 文件 | 用途 |
|---|---|
| [boundary_types.jl](../src/physics/boundary_conditions/boundary_types.jl) | 统一边界条件整数编号，供求解器、网格连接文件和转换工具共同使用。 |
| [ct_edge_boundary.jl](../src/physics/boundary_conditions/ct_edge_boundary.jl) | CT 边电动势的物理边界规则，例如导体壁切向电场约束；周期拷贝位于 parallel/halo。 |
| [ct_face_boundary.jl](../src/physics/boundary_conditions/ct_face_boundary.jl) | 交错面磁通的零梯度、反射/绝缘壁及外加磁场物理边界，包含壁面磁场恢复；周期拷贝位于 parallel/halo。 |
| [external_magnetic_boundary.jl](../src/physics/boundary_conditions/external_magnetic_boundary.jl) | 外场物理边界类型判定、模型参数编码、背景/扰动场边界策略及缓存或解析场读取。 |
| [mhd_boundary_state.jl](../src/physics/boundary_conditions/mhd_boundary_state.jl) | MHD 壁面磁场反射的公共代数函数，按边界要求保留法向或切向分量。 |
| [structured_boundary.jl](../src/physics/boundary_conditions/structured_boundary.jl) | 结构化流场 ghost 边界的主要实现，含入口/出口/壁面、旋转壁、DSRFG 合成湍流和 MHD 热力学配套处理。 |
| [unstructured_boundary.jl](../src/physics/boundary_conditions/unstructured_boundary.jl) | 非结构化后端的物理 ghost 边界，检查支持的边界类型，并填充流场、周期梯度和限制器数据。 |

## src/physics/equations

| 文件 | 用途 |
|---|---|
| [euler_flux.jl](../src/physics/equations/euler_flux.jl) | 无磁可压缩 Euler 方程的小型公共物理函数：原始量转守恒量和法向 Rusanov 通量。 |
| [mhd_flux.jl](../src/physics/equations/mhd_flux.jl) | MHD 原始/守恒量换算、快速磁声速、GLM 法向物理通量及 Rusanov 通量。 |

## src/physics/initial_conditions

| 文件 | 用途 |
|---|---|
| [external_magnetic_field.jl](../src/physics/initial_conditions/external_magnetic_field.jl) | 有限螺线管、Bessel 与轴对称喷管解析模型、参数校验、磁场和矢势表达式；不负责 CT 离散或运行编排。 |
| [initial_conditions.jl](../src/physics/initial_conditions/initial_conditions.jl) | 各算例的流场初始化：管流、平板、Sod、TGV、HIT、磁喷管及 MHD 验证场等；支持初始 CT 用户钩子。 |

## src/physics/sources

| 文件 | 用途 |
|---|---|
| [fringe_source.jl](../src/physics/sources/fringe_source.jl) | 计算 fringe 区的平滑阻尼系数和向目标状态松弛的源项，用于周期计算域中的流动回收/缓冲。 |
| [sponge_source.jl](../src/physics/sources/sponge_source.jl) | 出口海绵层：构建平滑阻尼，维护平均目标状态，抑制出流扰动和压力漂移。 |
| [volume_sources.jl](../src/physics/sources/volume_sources.jl) | 体源项与驱动控制：旋转惯性力、管流 bulk/恒质量流率/Deschamps 驱动、扰动激励和 HIT 强迫等。 |

## src/numerics/ct/energy

| 文件 | 用途 |
|---|---|
| [ct_dual_energy_interface.jl](../src/numerics/ct/energy/ct_dual_energy_interface.jl) | 在重构界面按双能量策略选择热内能/压力，必要时重建界面总能量。 |
| [ct_energy_closure.jl](../src/numerics/ct/energy/ct_energy_closure.jl) | 初始化和推进过程中协调 CT 单元平均总能量与内能，含等温载体重建和 Point6 闭合。 |
| [ct_hodge_adjoint_power.jl](../src/numerics/ct/energy/ct_hodge_adjoint_power.jl) | 构建磁 Hodge 与离散旋度的矩阵形式伴随功率算子，用于能量恒等式和参考计算。 |
| [ct_internal_energy.jl](../src/numerics/ct/energy/ct_internal_energy.jl) | 独立推进辅助热内能，计算内能输运、压力膨胀功和源项；采用阶段候选状态再提交。 |
| [ct_split_energy_closure.jl](../src/numerics/ct/energy/ct_split_energy_closure.jl) | 背景分裂 CT 的阶段能量闭合，使演化的扰动面磁通与使用总磁场的热力学/Riemann 状态配对。 |

## src/numerics/ct/magnetic

| 文件 | 用途 |
|---|---|
| [constrained_transport.jl](../src/numerics/ct/magnetic/constrained_transport.jl) | 结构化 CT 算子加载入口，串起面磁通初始化、理想/电阻 EMF、边界、面推进、单元恢复和能量闭合。 |
| [ct_background_reconstruction.jl](../src/numerics/ct/magnetic/ct_background_reconstruction.jl) | 背景场分裂 B=B0+b 下的界面磁场和能量重构，保持背景、扰动与界面热力学表示一致。 |
| [ct_canonical_rp.jl](../src/numerics/ct/magnetic/ct_canonical_rp.jl) | 统一的面磁通→单元磁场恢复算子 R_p；提供 LSQ2、Point6 等路径，供压力、正性、滤波及诊断共享。 |
| [ct_cell_recovery.jl](../src/numerics/ct/magnetic/ct_cell_recovery.jl) | 从交错面磁通恢复单元磁场和原始量，包含物理 ghost、背景场及扩展壳层数据的处理。 |
| [ct_characteristic_reconstruction.jl](../src/numerics/ct/magnetic/ct_characteristic_reconstruction.jl) | CT-MHD 特征空间界面重构及 HLLD 通量，配套 WENO7 缓存和状态检查。 |
| [ct_external_field.jl](../src/numerics/ct/magnetic/ct_external_field.jl) | 外场的节点/单元/面采样、矢势边积分、离散 Stokes 面磁通，以及 CT 外场边界与缓存填充内核。 |
| [ct_face_evolution.jl](../src/numerics/ct/magnetic/ct_face_evolution.jl) | 用边电动势的离散 Stokes 环量更新面磁通，提供 RK/RKL2 组合及面状态备份。 |
| [ct_face_initialization.jl](../src/numerics/ct/magnetic/ct_face_initialization.jl) | 初始化有向面磁通，支持矢量势的边线积分再取离散旋度，以构造离散无散初场。 |
| [ct_fofc_flux.jl](../src/numerics/ct/magnetic/ct_fofc_flux.jl) | 一阶通量修正 FOFC 与输运缩放，依据问题单元标记替换或限制高阶通量。 |
| [ct_ideal_emf.jl](../src/numerics/ct/magnetic/ct_ideal_emf.jl) | 从流场与面通量构造理想 MHD 的边电动势，包含适配几何的 SG07 处理和限制缩放。 |
| [ct_local_face_hodge.jl](../src/numerics/ct/magnetic/ct_local_face_hodge.jl) | 六面局部 LSQ 磁能几何算子；保存小型 Gram 逆矩阵，供生产面功率和诊断共用。 |
| [ct_magnetic_hodge.jl](../src/numerics/ct/magnetic/ct_magnetic_hodge.jl) | 面磁通恢复为单元磁场及其诱导磁能二次型的 CPU 参考实现，区分总场和扰动场表示。 |
| [ct_positivity.jl](../src/numerics/ct/magnetic/ct_positivity.jl) | 严格 CT/HLLD 路径的正性判定、首个失败状态记录和回退计数等；这里的诊断本身不裁剪状态。 |
| [ct_resistive_fluxes.jl](../src/numerics/ct/magnetic/ct_resistive_fluxes.jl) | 电阻电动势、相应面能量输运和 Joule/磁能算子。 |
| [ct_solver_hodge_geometry.jl](../src/numerics/ct/magnetic/ct_solver_hodge_geometry.jl) | 从真实求解器几何和面磁通构造 Hodge 面功率所需数据，供生产路径与捕获共享。 |
| [ct_state.jl](../src/numerics/ct/magnetic/ct_state.jl) | 重构与诊断共享的 CT 状态代数、EMF 权重、背景/扰动场关系及 MHD 特征相关辅助函数。 |
| [ct_weno7.jl](../src/numerics/ct/magnetic/ct_weno7.jl) | CT 高阶边电场构造所需的 WENO7 插值/迎风工具，附非有限值定位和检查。 |
| [unstructured_ct.jl](../src/numerics/ct/magnetic/unstructured_ct.jl) | 一般多面体网格的边式 CT：建立边面拓扑、初始化磁通、构造边 EMF、更新和恢复磁场。 |

## src/numerics/fluxes

| 文件 | 用途 |
|---|---|
| [mhd_flux_contract.jl](../src/numerics/fluxes/mhd_flux_contract.jl) | 用类型明确 MHD 总通量、电磁分量、元数据及实际施加的面通量，供修正与审计共享。 |
| [riemann_solvers.jl](../src/numerics/fluxes/riemann_solvers.jl) | 数值 Riemann/通量分裂算法集合，包括 HLLC、Roe、Van Leer、Steger-Warming、KEP 及 MHD 分支。 |
| [structured_face_fluxes.jl](../src/numerics/fluxes/structured_face_fluxes.jl) | 面通量计算的启动/组织层：调用重构、面求积、扩散通量及 CT FOFC 等修正。 |
| [structured_flux_blending.jl](../src/numerics/fluxes/structured_flux_blending.jl) | 根据方案和传感信息混合不同 Riemann 通量，统一 Blend_Flux 入口。 |
| [unstructured_viscous_flux.jl](../src/numerics/fluxes/unstructured_viscous_flux.jl) | 非结构化黏性及电阻扩散面通量，含非正交面梯度修正。 |
| [viscous_flux.jl](../src/numerics/fluxes/viscous_flux.jl) | 结构化黏性/电阻面通量离散：高阶差分梯度、Jacobian 度量映射和可选 Green–Gauss 修正；内含温度黏性系数计算。 |

## src/numerics/operators

| 文件 | 用途 |
|---|---|
| [structured_divergence.jl](../src/numerics/operators/structured_divergence.jl) | 面通量求差形成守恒残差/RHS，执行时间步或 RK 更新，配套热力学恢复及 CT 能量处理。 |
| [structured_face_quadrature.jl](../src/numerics/operators/structured_face_quadrature.jl) | 面点值与面平均之间的高阶转换/求积，含受 troubled 标记控制的自适应处理。 |
| [structured_initial_quadrature.jl](../src/numerics/operators/structured_initial_quadrature.jl) | 对解析初始条件做高阶有限体积体积分，生成守恒量单元平均。 |
| [structured_numerics.jl](../src/numerics/operators/structured_numerics.jl) | 轻量加载入口，导入运行配置校验、激波传感器和斜率限制器。 |
| [unstructured_divergence.jl](../src/numerics/operators/unstructured_divergence.jl) | 非结构化单元面通量累加、RK3 更新、原始/守恒量转换、正性处理和 CFL kernel。 |
| [unstructured_gradients.jl](../src/numerics/operators/unstructured_gradients.jl) | 最小二乘物理梯度与 Venkatakrishnan 限制器，为二阶 MUSCL 重构供数据。 |

## src/numerics/reconstruction

| 文件 | 用途 |
|---|---|
| [glm_characteristic_reconstruction.jl](../src/numerics/reconstruction/glm_characteristic_reconstruction.jl) | GLM-MHD 特征重构：结合七波 MHD 基与独立的法向磁场/清洗变量系统。 |
| [slope_limiters.jl](../src/numerics/reconstruction/slope_limiters.jl) | 基础标量斜率限制器，例如 minmod。 |
| [structured_characteristic_reconstruction.jl](../src/numerics/reconstruction/structured_characteristic_reconstruction.jl) | 结构化三方向特征变量重构，含 Euler 局部切向基构造。 |
| [structured_conservative_reconstruction.jl](../src/numerics/reconstruction/structured_conservative_reconstruction.jl) | 结构化三方向守恒变量重构，将单元 stencil 生成界面状态并计算面通量。 |
| [structured_reconstruction.jl](../src/numerics/reconstruction/structured_reconstruction.jl) | 重构加载入口，按依赖顺序装配通量捕获、背景场、双能量、特征/守恒重构和拓扑保护。 |
| [unstructured_reconstruction.jl](../src/numerics/reconstruction/unstructured_reconstruction.jl) | 非结构化面重构和数值通量，包含一阶/二阶 MUSCL、HLLC/Rusanov 与 MHD 路径。 |
| [weno7_reconstruction.jl](../src/numerics/reconstruction/weno7_reconstruction.jl) | 通用 WENO7 候选多项式、光滑性指标和 WENO-Z 权重；为高阶界面插值供公共工具。 |
| [weno_zq_blend.jl](../src/numerics/reconstruction/weno_zq_blend.jl) | 把多个候选重构值通过 WENO-ZQ 非线性权重混合。 |

## src/numerics/stabilization

| 文件 | 用途 |
|---|---|
| [filter_interface.jl](../src/numerics/stabilization/filter_interface.jl) | 多块接口附近的专用滤波，控制接口高频振荡，并处理 CT 能量变量与限制条件。 |
| [shock_sensor.jl](../src/numerics/stabilization/shock_sensor.jl) | 压力激波传感器与 CT 问题单元分类，用于非线性重构、降阶和稳健性控制。 |
| [structured_filter_step.jl](../src/numerics/stabilization/structured_filter_step.jl) | 确定滤波各方向可作用的单元范围，避开物理边界附近不适用的 stencil。 |
| [structured_filters.jl](../src/numerics/stabilization/structured_filters.jl) | 方向性线性/非线性滤波 kernel；CT 分支对背景磁能和辅助能量采用相应表示。 |
| [structured_interface_protection.jl](../src/numerics/stabilization/structured_interface_protection.jl) | 接口附近 stencil 渐变和几何光滑性保护，调整重构权重/指标。 |
| [structured_topology_protection.jl](../src/numerics/stabilization/structured_topology_protection.jl) | 识别多块交汇边的拓扑奇异位置，在其附近调整重构光滑性保护。 |

## src/parallel/backend

| 文件 | 用途 |
|---|---|
| [auto_tune.jl](../src/parallel/backend/auto_tune.jl) | 跨 CUDA/ROCm/CPU 的 kernel 启动配置调优，考察线程块、寄存器和 occupancy 等。 |
| [device_selection.jl](../src/parallel/backend/device_selection.jl) | 解析算例与环境变量要求的计算设备，加载并激活 CUDA 或 ROCm 后端。 |
| [gpu_backend.jl](../src/parallel/backend/gpu_backend.jl) | 统一设备数组、kernel 启动、流与原子操作。EFFECTIVE_DEVICE 优先决定后端，独立 include 缺少该值时才按已导入包判断。 |
| [structured_solver_tuning.jl](../src/parallel/backend/structured_solver_tuning.jl) | 把通用 auto_tune 接入本次求解，对实际选择的重构、黏性、传感器等 kernel 调优并保存配置。 |

## src/parallel/halo

| 文件 | 用途 |
|---|---|
| [ct_derivation_halo.jl](../src/parallel/halo/ct_derivation_halo.jl) | 定义超出普通 padded 数组的 CT 扩展 stencil 壳层布局及索引；用于额外推导/恢复所需数据。 |
| [ct_derivation_halo_runtime.jl](../src/parallel/halo/ct_derivation_halo_runtime.jl) | 建立上述扩展 halo 的存储、收集任务与通信计划，执行局部/跨 rank 数据填充。 |
| [ct_energy_halo.jl](../src/parallel/halo/ct_energy_halo.jl) | 为独立标量能量变量提供 halo 和物理 ghost 处理，复用流场的拓扑与方向变换。 |
| [ct_face_halo.jl](../src/parallel/halo/ct_face_halo.jl) | 交换交错面磁通的 ghost 层；分别处理法向、切向分量及其不同数组尺寸。 |
| [ct_periodic_halo.jl](../src/parallel/halo/ct_periodic_halo.jl) | 交错 CT 面磁通与边 EMF 的本地周期 ownership/ghost 拷贝，不承载物理边界本构规则。 |
| [ct_troubled_mask_halo.jl](../src/parallel/halo/ct_troubled_mask_halo.jl) | 同步 CT troubled-cell 分类标记，使接口两侧的降阶/修正判断使用一致信息。 |
| [structured_face_exchange.jl](../src/parallel/halo/structured_face_exchange.jl) | 结构化块间面交换的索引与分区范围工具，处理面局部坐标、方向和非均匀子域尺寸。 |
| [structured_local_halo.jl](../src/parallel/halo/structured_local_halo.jl) | 本地 halo 拷贝及单方向周期 ghost kernel；按活动变量数处理连续缓冲区前缀。 |
| [structured_mpi.jl](../src/parallel/halo/structured_mpi.jl) | 结构化流场的 MPI ghost 交换，含打包/解包、通信缓冲池、GPU-aware 与 CPU 中转路径。 |
| [structured_periodic_state.jl](../src/parallel/halo/structured_periodic_state.jl) | 直接从对侧物理单元填充周期 U/Q 和标量 ghost，覆盖薄方向及边角情形。 |
| [structured_solver_halo_plans.jl](../src/parallel/halo/structured_solver_halo_plans.jl) | 求解启动时建立 rank 偏移、ghost 缓冲池和后续交换所需的通信计划。 |
| [unstructured_mpi.jl](../src/parallel/halo/unstructured_mpi.jl) | 基于单元索引列表交换非结构化流场/梯度等 halo，同时构建和执行 CT 面磁通、边电动势共享通信。 本地周期状态、梯度和限制器的 ownership 拷贝也集中于此。 |

## src/parallel/partition

| 文件 | 用途 |
|---|---|
| [auto_partition.jl](../src/parallel/partition/auto_partition.jl) | 按块单元数、设备内存和分区代价分配 MPI ranks，并选择每块三维分解。 |
| [unstructured_partition.jl](../src/parallel/partition/unstructured_partition.jl) | 构建单元对偶图，用 Metis 结合计算/内存权重分区，评估分区质量并生成各 rank 的局部网格。 |

## src/parallel/synchronization

| 文件 | 用途 |
|---|---|
| [ct_interface_sync.jl](../src/parallel/synchronization/ct_interface_sync.jl) | 建立 CT 两块接口交换，统一共享面磁通和共享边电动势的方向、标识和数值。 |
| [ct_junction_sync.jl](../src/parallel/synchronization/ct_junction_sync.jl) | 多块交汇处的数据打包、合并/求解和同步，使交汇边采用一致的 CT 更新数据。 |
| [ct_sync.jl](../src/parallel/synchronization/ct_sync.jl) | CT 通信加载入口：按顺序 include 同步类型、交汇拓扑、接口/交汇同步、面 halo 和几何同步。 |
| [ct_sync_types.jl](../src/parallel/synchronization/ct_sync_types.jl) | 定义 CT 接口、共享边、交汇点及其交换计划的数据结构。 |
| [structured_metric_sync.jl](../src/parallel/synchronization/structured_metric_sync.jl) | 同步跨 rank、跨块和交汇边的几何度量与 ghost，保证共享几何一致。 |

## src/time/explicit

| 文件 | 用途 |
|---|---|
| [rk_source_candidate.jl](../src/time/explicit/rk_source_candidate.jl) | RK 阶段源项候选状态的复制/校验/提交公共辅助函数，不拥有缓冲区生命周期。 |
| [source_updates.jl](../src/time/explicit/source_updates.jl) | 把源项率乘以局部时间步加入状态，同时累计 CT 所需的源项能量增量。 |
| [split_source_integration.jl](../src/time/explicit/split_source_integration.jl) | 在算子分裂步骤中对各块施加源项，组织给定源项时间长度内的更新。 |
| [structured_cfl.jl](../src/time/explicit/structured_cfl.jl) | 计算对流、黏性、电阻扩散所限制的局部时间步。 |
| [structured_rk_state.jl](../src/time/explicit/structured_rk_state.jl) | 同步备份流体/辅助能量的 RK 基态，计算源项和阶段输出所对应的物理时间。 |
| [structured_state_kernels.jl](../src/time/explicit/structured_state_kernels.jl) | 状态更新相关加载入口，装配变量转换、RK 组合、CFL、滤波、正性、源项和时间平均。 |
| [structured_state_updates.jl](../src/time/explicit/structured_state_updates.jl) | RK 状态线性组合，以及融合正性处理/原始量刷新的 kernel。 |

## src/time/implicit

| 文件 | 用途 |
|---|---|
| [bdf2_history.jl](../src/time/implicit/bdf2_history.jl) | 计算可变步长 BDF2 时间系数及步长增长限制；尚无历史步时采用后向 Euler 建立历史。 |
| [implicit_solver.jl](../src/time/implicit/implicit_solver.jl) | 隐式求解的核心数值实现：谱半径、对角项、超平面并行 LU-SGS 前后扫及 Jacobi 等配套操作。 |
| [restarted_gmres.jl](../src/time/implicit/restarted_gmres.jl) | 带重启的 GMRES 线性迭代和工作区；大数组保留在所属后端，本文件不执行 MPI。 |

## src/time/resistive

| 文件 | 用途 |
|---|---|
| [ct_rkl2.jl](../src/time/resistive/ct_rkl2.jl) | 二阶 Runge–Kutta–Legendre 超时间步的阶段数、系数与递推组合。 |

## src/solver/lifecycle

| 文件 | 用途 |
|---|---|
| [backend_interface.jl](../src/solver/lifecycle/backend_interface.jl) | 定义结构化/非结构化空间后端及统一生命周期接口：准备、校验、初始化、推进、输出和收尾。 |
| [configured_execution.jl](../src/solver/lifecycle/configured_execution.jl) | 原生 run_case! 分派结构化/非结构化生命周期；prepare_case 暴露结构化状态；CLI 解析 --set 与 --validate-only 后传入配置。 |
| [structured_backend_lifecycle.jl](../src/solver/lifecycle/structured_backend_lifecycle.jl) | 为单算例建立独立特化 Module，固化配置、选择设备、准备/验证网格与分区、加载扩展、初始化/推进/收尾并写出生效配置。MPI 保持进程级生命周期。 |
| [structured_initial_state.jl](../src/solver/lifecycle/structured_initial_state.jl) | 构造初始化完成后可正式推进的 CT/流体状态，并初始化时间推进历史。 |
| [structured_solver.jl](../src/solver/lifecycle/structured_solver.jl) | 显式加载结构化实现栈；分别提供初始化、推进和清理函数，time_step 组合这些阶段。初始观测钩子仅在初始化时调用一次。 |
| [structured_solver_mesh.jl](../src/solver/lifecycle/structured_solver_mesh.jl) | 组织求解器的网格初始化和初始几何同步，建立块集合并检查接口几何一致性。 |
| [structured_solver_validation.jl](../src/solver/lifecycle/structured_solver_validation.jl) | 在初始化前校验本次求解所需配置及组合。 |
| [unstructured_backend_lifecycle.jl](../src/solver/lifecycle/unstructured_backend_lifecycle.jl) | 非结构化后端生命周期适配：读配置、加载/分区网格、初始化、推进和收尾。 |
| [unstructured_rk3_solver.jl](../src/solver/lifecycle/unstructured_rk3_solver.jl) | 非结构化主时间循环，组织算例初始化、ghost、重构、通量、RK3、CT、检查和输出。 |

## src/solver/resources

| 文件 | 用途 |
|---|---|
| [ct_capture_types.jl](../src/solver/resources/ct_capture_types.jl) | 定义禁用/基础/完整 CT 捕获缓冲类型及 Adapt 适配，隔离存储所有权和数值写入逻辑。 |
| [ct_stage_flux_capture.jl](../src/solver/resources/ct_stage_flux_capture.jl) | 保留各块本 RK 阶段实际施加的电磁/Maxwell 通量，直到所有块 CT 更新完成，避免共享 scratch 被提前覆盖。 |
| [structured_buffer_requirements.jl](../src/solver/resources/structured_buffer_requirements.jl) | 按黏性、电阻、面求积和 CT 特征重构需求，判定辅助通量缓冲是否需要及其尺寸。 |
| [structured_external_field_cache.jl](../src/solver/resources/structured_external_field_cache.jl) | 为本 rank 的结构化 CT-MHD 块建立固定外磁场缓存，并检查启用条件。 |
| [structured_solver_resources.jl](../src/solver/resources/structured_solver_resources.jl) | 分配共享面通量、源项、CT、阶段状态及任务运行所需的计算资源。 |
| [structured_solver_state.jl](../src/solver/resources/structured_solver_state.jl) | 定义单次求解的共享状态 StructuredSolverState，并初始化时间/步数/驱动控制；回调通过它访问资源。 |

## src/solver/runtime

| 文件 | 用途 |
|---|---|
| [external_magnetic_field_runtime.jl](../src/solver/runtime/external_magnetic_field_runtime.jl) | 将算例外场模型同步到磁场边界参数，并组织各块 CT 初始矢势线积分，含 Athena 比较路径。 |
| [structured_cebl_coupling.jl](../src/solver/runtime/structured_cebl_coupling.jl) | 把前驱域出口映射到主域入口 ghost；复制压力脉动并调整平均压力，组织 GPU 上的 CEBL 耦合。 |
| [structured_ct_state.jl](../src/solver/runtime/structured_ct_state.jl) | 组织 CT 单元恢复、背景缓存、磁场边界、相关状态/能量同步及 Point6 时间锚点。 |
| [structured_ghost_runtime.jl](../src/solver/runtime/structured_ghost_runtime.jl) | 注册并执行流场 ghost/CT 同步事务，把通信、边界处理接入调度回调。 |
| [structured_implicit_runtime.jl](../src/solver/runtime/structured_implicit_runtime.jl) | 将隐式迭代、预计算和接受步后的 BDF2 历史更新接入求解状态/任务图。 |
| [structured_postprocessing_runtime.jl](../src/solver/runtime/structured_postprocessing_runtime.jl) | 组织接受步之后的滤波、平均、出口控制、诊断与输出回调。 |
| [structured_resistive_flux.jl](../src/solver/runtime/structured_resistive_flux.jl) | 为当前求解注册电阻 EMF、面能量等算子操作。 |
| [structured_resistive_runtime.jl](../src/solver/runtime/structured_resistive_runtime.jl) | 组织电阻扩散子循环及 STS/RKL2 阶段、时间步安排和相关正性检查。 |
| [structured_rk_callbacks.jl](../src/solver/runtime/structured_rk_callbacks.jl) | 注册显式 RK 各节点实际执行的操作，并从 run_state 获取当前块、共享缓冲与阶段信息。 |

## src/solver/taskgraph

| 文件 | 用途 |
|---|---|
| [structured_graph_drivers.jl](../src/solver/taskgraph/structured_graph_drivers.jl) | 构造运行时任务上下文，并驱动显式 RK、ghost、后处理和最终输出任务图。 |
| [structured_task_catalog.jl](../src/solver/taskgraph/structured_task_catalog.jl) | 声明具体任务图：显式 RK3、ghost/CT、电阻、隐式、后处理及独立输出的节点和依赖。 |
| [structured_task_context.jl](../src/solver/taskgraph/structured_task_context.jl) | 保存任务图运行上下文、阶段/epoch、完成状态及执行期检查。 |
| [structured_task_graph.jl](../src/solver/taskgraph/structured_task_graph.jl) | 通用任务图基础设施：节点、资源、依赖、构建与执行检查、失败/死锁报告；不依赖 GPU/MPI 或流场数据。 |

## src/diagnostics

| 文件 | 用途 |
|---|---|
| [README.md](../src/diagnostics/README.md) | 说明诊断目录的观测职责、加载开关与状态修改边界，区分生产数值方法和参考算子。 |

## src/diagnostics/checks

| 文件 | 用途 |
|---|---|
| [checkerboard_diagnostic.jl](../src/diagnostics/checks/checkerboard_diagnostic.jl) | 检测结构化块接口的棋盘格/两网格尺度振荡，帮助定位接口异常。 |
| [nan_diagnostic.jl](../src/diagnostics/checks/nan_diagnostic.jl) | 复用非有限值检查缓冲，检测异常状态并提供定位/详细失败报告。 |
| [structured_evolution_witness.jl](../src/diagnostics/checks/structured_evolution_witness.jl) | 记录已提交状态相对真实初态的变化，以及质量、动量、能量、最小密度/压力和磁散度等演化证据；POINT6 压力/内能取一致的点态热力学表示，守恒积分仍使用单元平均态。 |
| [structured_ghost_diagnostics.jl](../src/diagnostics/checks/structured_ghost_diagnostics.jl) | 初始化 ghost 坐标/状态相关诊断操作和记录，帮助检查接口/边界填充。 |
| [structured_metric_closure.jl](../src/mesh/structured/structured_metric_closure.jl) | 测量离散几何度量闭合的绝对和相对残差；几何通信由 parallel 目录负责。 |
| [structured_stage_audits.jl](../src/diagnostics/checks/structured_stage_audits.jl) | 将局部能量、压力、接口及面通量等审计接到具体 RK/CT 阶段。 |

## src/diagnostics/ct/audits

| 文件 | 用途 |
|---|---|
| [ct_cartesian_maxwell_work_probe.jl](../src/diagnostics/ct/audits/ct_cartesian_maxwell_work_probe.jl) | 接收真实电磁动量增量，计算 Cartesian 审计所需 Maxwell 做功；要求调用者提供正确的动量输入。 |
| [ct_energy_budget.jl](../src/diagnostics/ct/audits/ct_energy_budget.jl) | 统计 CT 总能量、磁能等预算及面通量贡献，执行全局/分裂能量审计采样。 |
| [ct_local_energy_audit.jl](../src/diagnostics/ct/audits/ct_local_energy_audit.jl) | 逐目标单元记录 RK 基态、几何、状态及通量，检查局部 CT 能量相容性。 |
| [ct_local_rusanov_face_audit.jl](../src/diagnostics/ct/audits/ct_local_rusanov_face_audit.jl) | 主机端逐面 Rusanov/CT 电磁能量采样和重构分析，用于定位局部通量不匹配。 |
| [ct_lowbeta_diagnostics.jl](../src/diagnostics/ct/audits/ct_lowbeta_diagnostics.jl) | 低 beta 情形的压力/内能及不同能量变量偏差检查；批量读回快照后统计，不承担能量重置。 |
| [ct_point6_pressure_audit.jl](../src/diagnostics/ct/audits/ct_point6_pressure_audit.jl) | 检查任务节点上 Q 缓存压力与从 U5、不同磁场/Point6 恢复得到的压力是否一致。 |
| [ct_production_power_audit.jl](../src/diagnostics/ct/audits/ct_production_power_audit.jl) | 针对完成面平均、方向处理、低阶替换和缩放后的实际生产通量，构建 CPU 功率账本。 |

## src/diagnostics/ct/capture

| 文件 | 用途 |
|---|---|
| [ct_diagnostic_config.jl](../src/diagnostics/ct/capture/ct_diagnostic_config.jl) | 轻量诊断开关与捕获目标配置，使较重的 EM/Hodge 记录及参考算子可按需加载。 |
| [ct_em_final_write_validate.jl](../src/diagnostics/ct/capture/ct_em_final_write_validate.jl) | 在散度实际消费面通量的位置检查：写入状态所用的能量通量是否与捕获分解一致。 |
| [ct_em_flux_capture.jl](../src/diagnostics/ct/capture/ct_em_flux_capture.jl) | CPU 参考形式的电磁面能量捕获记录，核对实际 Riemann 电磁通量与 Hodge 面功率差。 |
| [ct_em_production_emit.jl](../src/diagnostics/ct/capture/ct_em_production_emit.jl) | 把真实生产步骤的 EM 捕获快照整理并输出为诊断数据文件。 |
| [ct_em_readback.jl](../src/diagnostics/ct/capture/ct_em_readback.jl) | 将 EM 捕获缓冲读回主机，转换为逐面记录，配对共享面并计算差值/输出。 |
| [ct_flux_capture.jl](../src/numerics/ct/ct_flux_capture.jl) | 重构/通量内核中的实际电磁与生产通量写入接口，支持总量、中心/耗散分解及修正前后快照。 |
| [ct_hodge_riemann_pairing.jl](../src/diagnostics/ct/capture/ct_hodge_riemann_pairing.jl) | 在同阶段、同共享面及同方向上，对比 CT-Hodge 功率和真实施加的 Riemann 电磁能量通量。 |
| [ct_interface_trace.jl](../src/diagnostics/ct/capture/ct_interface_trace.jl) | 管理目标单元的接口追踪 scratch、阶段重置、位置选择和采样输出。 |
| [ct_interface_trace_capture.jl](../src/diagnostics/ct/capture/ct_interface_trace_capture.jl) | 定义紧凑接口追踪格式和设备写入工具，记录目标单元相关界面状态、几何、背景场及通量。 |

## src/diagnostics/ct/reference

| 文件 | 用途 |
|---|---|
| [ct_cartesian_matrix_free_power.jl](../src/diagnostics/ct/reference/ct_cartesian_matrix_free_power.jl) | 周期笛卡尔网格上的无矩阵 CT/Hodge 功率参考运算，用局部 stencil 核对伴随恒等式。 |
| [ct_energy_audit_algebra.jl](../src/diagnostics/ct/reference/ct_energy_audit_algebra.jl) | 无 GPU/MPI 依赖的能量审计代数：目标单元解析、局部所有权、RK 能量闭合和磁场差异公式。 |
| [ct_shared_face_energy_flux.jl](../src/diagnostics/ct/reference/ct_shared_face_energy_flux.jl) | 共享面电磁能量通量的参考数据契约，连接 CT 侧 Hodge/Green 功率与 Riemann 侧实际能量通量。 |
| [ct_shared_face_power_contract.jl](../src/diagnostics/ct/reference/ct_shared_face_power_contract.jl) | 定义共享面功率的唯一所有权、方向和散度记账规则，验证内部面相消。 |
| [ct_solver_hodge_face_power.jl](../src/diagnostics/ct/reference/ct_solver_hodge_face_power.jl) | 把同阶段真实求解器的 CT 状态转为可观测的 Hodge 共享面功率记录。 |
| [ct_unified_green_operator.jl](../src/diagnostics/ct/reference/ct_unified_green_operator.jl) | 周期 Cartesian CT/Maxwell/Poynting 系统的统一离散 Green/伴随 CPU 参考算子。 |

## src/diagnostics/flow

| 文件 | 用途 |
|---|---|
| [entropy_diagnostic.jl](../src/diagnostics/flow/entropy_diagnostic.jl) | 计算熵/自由能类积分的单元贡献，区分绝热与等温分支；全局归约由调用层组织。 |
| [flow_statistics.jl](../src/diagnostics/flow/flow_statistics.jl) | 计算跨块全局 bulk 流动量及体积分能量，通过 MPI 汇总。 |
| [structured_postprocessing.jl](../src/diagnostics/flow/structured_postprocessing.jl) | 后处理加载入口，装配全局流动统计、探针接口和棋盘格诊断。 |
| [structured_runtime_diagnostics.jl](../src/diagnostics/flow/structured_runtime_diagnostics.jl) | 为本次求解初始化运行期诊断配置、缓冲和日志等资源。 |
| [time_average.jl](../src/diagnostics/flow/time_average.jl) | 累积普通时间平均和密度加权 Favre 平均。 |

## src/io

| 文件 | 用途 |
|---|---|
| [probes.jl](../src/io/probes.jl) | 按坐标抽取点探针值，汇集 MPI 记录并写入时间序列；公共点选最小 communicator rank，其本地按 block ID、再按 (k,j,i) 单元顺序取值，每次采样按 probe ID 排序且每个探针只写一行。 |
| [structured_io.jl](../src/io/structured_io.jl) | 结构化多块场输出和检查点读写，使用 HDF5/XDMF；含 CT 面状态恢复与几何签名兼容检查。 |
| [structured_restart.jl](../src/io/structured_restart.jl) | 将检查点/重启读取接入 run_state，恢复求解继续运行所需状态。 |
| [unstructured_io.jl](../src/io/unstructured_io.jl) | 非结构化流场的 VTK VTU 输出。 |

## 已迁出 src 的工具

| 文件 | 用途 |
|---|---|
| [openfoam_mesh_generator.jl](../Utils/mesh/openfoam_mesh_generator.jl) | 生成最小 OpenFOAM polyMesh 测试网格，属于离线工具。 |
