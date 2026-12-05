# 原生算例 API 与迁移说明

结构化和非结构化算例均由 `CaseConfig` 进入 `run_case!`。配置文件描述物理、网格和数值选择，扩展文件提供算例专用函数。常用入口见 [bin/run_case.jl](../bin/run_case.jl)，实现入口见 [configured_execution.jl](../src/solver/lifecycle/configured_execution.jl)。

## 使用

### 只读能力与默认查询

```powershell
julia --startup-file=no --history-file=no --compiled-modules=existing --threads=1 --project=. bin/run_case.jl --capabilities
julia --startup-file=no --compiled-modules=existing --project=. bin/run_case.jl --capabilities --instance P6A3-02-CPU-20261104 --format toml
```

CLI、[生成的具名范围/默认/限制报告](classic_algorithm_capabilities.md)和桌面“能力”页读取同一发布/API。
默认值来自原配置解析器和参数函数，实例显式设置不成为默认。能力模式不运行case，也不与case路径、`--set`或`--validate-only`混用。
精确实例V不自动授给当前编辑case；配置菜单与“配置有效”也不是数值或硬件资格。
其它历史算法/设备具名资格按原专项，不能用这份CPU目录扩大或撤销它们。

结构化精度须显式选择；非结构不能写`structured.precision`来改变原生精度。
非结构NS启用黏性时，完整TOML/source视图须显式提供`physics.sutherland_constant`和`physics.sutherland_temperature`，不会自动选择测试流体。
默认与派生选择的含义及兼容性约束以上述 `--capabilities` 输出及[经典算法具名范围](classic_algorithm_capabilities.md)为准。

### 运行或校验case

在仓库根目录执行：

```powershell
julia --project=. bin/run_case.jl config/cases/orszag_tang_2d --validate-only
julia --project=. bin/run_case.jl config/cases/orszag_tang_2d --set time.max_steps=10
```

示例需要该算例的 HDF5 网格。`--set section.key=value` 使用 TOML 值语法；相同键重复出现时最后一次生效。Julia API 可直接接收配置：

```julia
using Simflow
root = pwd() # 仓库根目录
config = load_case_config(joinpath(root, "config/cases/orszag_tang_2d"))
run_case!(config; project_root=root, validate_only=true)
result = run_case!(config; project_root=root)
```

程序化构造用 `case_config_from_document(document)`，再调用 `validate_case_config(config)`。未知键、错误类型或不支持的组合会报错；无需自定义旧入口脚本路径。网格、扩展和输出相对路径均以 `project_root` 为基准。

结构化普通隐式（`implicit=true`，`dual_time=false`或缺省）使用LU-SGS或debug Jacobi；配置驱动的校验、准备和运行入口拒绝显式`implicit_solver="gmres"`，因为该路径不消费这一选择。GMRES需要`implicit=true, dual_time=true`的BDF路径；程序不会自动打开dual-time或切换算法。`implicit=false`时此选择未活跃，本规则不拒绝。`load_case_config`本身只解析，仍需校验；直接 include 常量或调用底层算子不属于这一入口保护范围。

非结构化配置不得显式写`structured.precision`、`structured.ghost_width`、`structured.periodic`或`structured.rank_layout`；TOML/document及CLI `--set`即使指定默认值或空layout也报错。当前configured非结构路径固定Float64；Cartesian物理周期边界在`mesh.boundaries`成对设置，分区选择在`parallel`设置。不要把`structured.periodic`当作非结构物理边界入口。空`[structured]`、空parameters/extensions仅作为无请求容器保留兼容，非空参数和扩展仍拒绝。

直接构造共享`CaseConfig/StructuredCaseConfig`没有字段presence信息，因此允许precision=`:float64`、ghost_width=`4`、空rank_layout/parameters/extensions，以及periodic全false或与mesh.boundaries配对派生一致的**默认占位**；不宣称这些字段可控制非结构求解器。其余值在校验、快照准备及序列化/effective输出前拒绝，避免往返时丢掉请求。OpenFOAM的派生tuple只是既有解析占位，不表示文件网格的物理边界由这些metadata覆盖。

桌面新建非结构模板不写structured。把旧结构化文档切为非结构后，编辑器会保留原structured表；真实桌面校验走CLI并拒绝残留选项，需要显式迁移TOML，程序不自动删选项或改变物理。浏览器预览mock未执行求解器能力校验，其“配置有效”提示不能作为实际验证结果。

`validate_only` 会准备运行模块、检查配置和相关网格/分区要求，结构化扩展也会被加载并执行专用校验；它不是只解析 TOML。它不进入求解状态初始化和时间推进，返回的状态已执行收尾，不能作为后续推进句柄。它也不能证明 GPU 数值结果或整个算例已通过验证。

## 正常返回与停止原因

非结构化原生后端和现有一阶周期 RMHD1D CPU 检查点使用独立策略表：

```toml
[checkpoint]
enabled = true
directory = "CHK/my-run"
interval = 1000
keep = 2
# restart = "CHK/previous/chk-2000-complete.h5"
```

启用保存或恢复时，非结构化必须显式选择 `backend.device="cpu"/"cuda"/"rocm"`。WORLD1无分区沿原 `parallel.enabled=false` 路径；同分区多rank设置 `parallel.enabled=true` 并以实际多rank共同调用，当前只接受同rank数/ordered partition/global IDs/后端/网格/模型/数值表示的Float64。RMHD1D仍只允许CPU/WORLD1、parallel=false。配置接受不等于后端已验证，ROCm尚无本叶硬件证据。`keep=0`保留全部完整组；`restart`可单独使用，enabled=false仍可恢复但不继续保存。路径相对project_root。WORLD1组为b1.h5＋manifest＋complete；多rank每rank一个b(r+1).h5，加统一manifest/complete，共P+2文件，必须整组保留，不能只传一个文件或VTU/legacy。缺省不启用检查点，现有无此表的配置保持原序列化。

同分区多 rank 恢复遵循以下一致性协议：root唯一管理发布/保留；原值U和CT owner Phi为权威，replica先验校验后才native同步；完整候选和来源共同通过才copy/accept。不支持重分区、跨backend/precision迁移，不把per-rank serial HDF5当parallel HDF5。所有rank须同序调用公共API、保持原owner/Task/context/stream；未知transport由job终止，不能在单rank非法状态继续重入。marker已提交后的retention/传播故障不代表新组无效或可回滚。

本叶实际已验CPU及同卡CUDA WORLD2的Euler、活跃GLM、非零CT full4/prefix2/fresh2。CUDA worker采用MPI初始化后按rank协调包加载，资格限实际已有cache/driver栈；不宣称stock CLI并发冷启动。CT完整代表为原zero-gradient，既有partitioner仍要求周期面配对同rank。ROCm、更多rank/拓扑及科学/长期/性能未由本叶验收。

设备恢复使用独立候选和原生严格校验；source 重查及输入保护后才复制 U/Phi，实际完成后才提交时钟与报告。不会重新执行初值、CT bootstrap、Q→U、floor 修复或磁能调节。CPU schema 保持，CPU↔GPU、CUDA↔ROCm 文件组迁移在 target 兼容层拒绝。单卡与多 rank 的后端兼容性边界以各自设备的实际配置校验与运行环境能力为准。

保存发生在完整步及观测成功之后，终止 write 会补非间隔终点并对同一步去重。恢复保留 owned U（含GLM psi）、CT定向面磁通及累计time/step/dt/ch_glm/观测确认；先核对完整组和当前目标，再恢复原值、重建Q/ghost，不执行初值provider或CT bootstrap。`time.max_steps` 是含重启前步数的总预算，可以延长，不能小于保存步；`time.final_time` 同样不能早于保存时间。输入文件组受唯一manager保护。

不同后端（CPU/CUDA/ROCm）及跨分解、跨精度的非结构检查点不自动迁移。经典结构化使用原有CHK参数，不接受此新表；结构化正式重启要求 `schema_version = 2`（含 `chk-<step>-manifest.toml` 与 SHA-256 `chk-<step>-complete.h5`，历史 v1 检查点须先通过 `scripts/migrate_checkpoint_v1_to_v2.jl` 离线迁移），且结构化契约 v1 放行 `backend.device`、`parallel.gpu_aware` 与 `structured.parameters.gpu_aware_mpi` 的跨设备/跨传输重启；桌面编辑器没有专用控件时应保留/编辑原TOML，预览提示不能作为后端恢复资格。

正式推进的正常返回保留原有字段，并新增共享的 `result.outcome::Simflow.RunOutcome`。结构化、非结构化和当前原生 RMHD 路径采用相同的停止事实；异常继续抛出，不包装成成功结果。`validate_only` 仍返回验证结果，不生成推进 outcome。

| 字段 | 含义 |
| --- | --- |
| `stop_reason` | `:final_time`达到生效终时；`:step_limit`先达到步数上限；`:time_limit`达到小于目标的物理时间限；`:yielded`是调用者明确请求的正常让出 |
| `reached_final_time` | 已接受时间达到求解器实际采用精度下的目标终时；同时命中时间和步数上限时优先`:final_time` |
| `accepted_time` / `accepted_steps` | 与旧`time` / `steps`一致，描述已提交状态 |
| `last_dt` | 调用路径记录的最后一个已接受步长；没有记录已接受区间时为0，不表示下一步候选步长 |

以上字段也直接出现在`result`顶层，与`outcome`内的值一致。`time_limit`是物理时间而非墙钟预算；RunOutcome元数据本身不授予分段、墙钟超时或整步回滚能力。非结构公开预算分段现由下面的阶段API提供；历史步数可能含重启前步骤，不能只由`accepted_steps>0`推断本次调用执行过一步，重启profile及完整历史仍须单独验收。

旧`completed`暂保各路径原行为：结构化和RMHD达到步数上限时也可为`true`，非结构化则仅在达到终时为`true`。新调用方判断物理目标是否完成应使用`reached_final_time`，调度停止原因应使用`stop_reason`。尚未完成所有调用点迁移前，不删除或静默改变旧字段。

CLI正常返回先输出`CASE_STOP`，携带停止原因、是否到终时、已接受时间/步数和最后步长；随后保留桌面解析所需的原`CASE_COMPLETE name=... steps=... time=...`行。旧日志行表示命令正常返回，物理目标是否完成以`CASE_STOP`为准。validate-only仅输出`CASE_CONFIG_VALID`。

## 支持范围

| 项目 | 结构化 | 非结构化 |
|---|---|---|
| 网格 | Cartesian 或 HDF5 多块 | Cartesian 或 OpenFOAM |
| 方程 | compressible / MHD，按配置启用黏性、电阻和 CT | compressible / MHD，按实现启用黏性、电阻和 CT |
| `numerics.order` | 仅 7，基础 UP7/CD6 载体 | 1 或 2 |
| 可压缩 Riemann | hllc、sw、vl、roe、kep | rusanov、hllc |
| MHD Riemann | rusanov、hlld、hlle、kep | rusanov |
| 分区选择 | auto / manual，手动用 rank_layout | metis |
| 专用参数与扩展 | `[structured.parameters]`、`structured.extensions` | 不接受结构化参数或扩展 |
| `prepare_case` | 支持分阶段生命周期 | 支持prepare/物理initialize/预算advance/终止write/finalize；分段能力按实际CPU证据声明 |
| 初始条件 | 内置结构化集合及 Custom 扩展 | Sod、TGV、BrioWu |

各功能同时启用时仍受配置与运行校验约束，表中列举不等于任意组合都可运行。设备可请求 cpu/cuda/rocm/auto；实际可用性由安装包、设备和 MPI 环境决定。保留各原有算例的后端及算法默认配置，没有把所有入口统一改成同一设备或同一积分器。

CT 重构独立于基础载体阶数。例如：

```toml
[numerics]
order = 7

[structured.parameters]
ct_characteristic_reconstruction = 2
```

这表示基础载体保持 UP7/CD6，而 CT 特征重构选择 PLM2；设为 7 才选择对应高阶 CT 特征重构。面法向磁场恢复、背景场重构、黏性阶数等另有各自参数。不要用 `numerics.order=2` 表示结构化 CT 的 PLM2。

## 配置优先级与可复现输出

配置流为 TOML 文档 → CLI `--set` 覆盖 → 类型/键校验 → 默认值与显式参数合并 → 单算例运行模块。结构化参数的显式值优先于对应环境默认值，包括显式 `false`。未显式绑定的可选参数由规范配置加载器推导；普通参数已有默认值时，不应假定任意同名环境变量都能覆盖它。

CLI内部先由独立配置解析函数处理argv，再进入原运行入口；重复覆盖沿同一配置链传递。例如TOML `time.max_steps=10`，依次`--set time.max_steps=20`、`--set time.max_steps=30`，解析配置、准备快照、运行模块`maxStep`和effective记录均为30。此冷配置链的检查不需要初始化或时间推进，不代表完整资源准备或物理算例验收。

`case_config_document(config)`返回独立序列化容器。准备入口另外创建`PreparedCaseSnapshot`，复制原配置、参数数组、默认值、环境与项目根；准备后修改原document或CaseConfig不会改变已准备的运行选择。runtime与effective输出消费该快照及实际采用值，容器按只读契约使用。它不冻结外部文件内容、全部相对诊断路径或任意CWD变化，也不是强制深不可变对象。

每个运行模块保存进程环境的快照，再合并配置中的 `[environment]` 字符串表；该表同名值优先。显式 `backend.device=cpu/cuda/rocm` 优先于环境；只有配置为 `auto` 时才查询 `OPENCFD_DEVICE`。若仍为 `auto`，依次尝试 CUDA、ROCm、CPU，最终以 `EFFECTIVE_DEVICE` 驱动数组和内核选择，失败探测遗留的包绑定不会覆盖最终设备。应用层不改写进程 `ARGS` 或 `ENV`。

结构化初始化后，rank 0 向 `output.directory/effective_case.toml` 写入普通配置、已采用的默认/派生规范参数、最终设备，以及允许记录的运行环境键和配置内环境项。扩展路径也保存在配置中。该文件记录实际运行选择；手工调用 `write_effective_case_config(path, config)` 而不传运行时值，只能序列化已知配置和默认值，不能替代完成准备后的实际配置记录。

旧 CT 选项别名不再是规范输入；使用 [structured_parameter_schema.jl](../src/core/config/structured_parameter_schema.jl) 和 [structured_case_options.jl](../src/core/config/structured_case_options.jl) 定义的键。未知结构化参数会被拒绝。

## 扩展钩子

`structured.extensions` 是按顺序加载的 Julia 文件路径数组。扩展在数值类型和函数加载之后、求解状态初始化之前进入当前算例模块，可以读取已固化配置并定义物理模型、初始化和诊断函数。它们不是任意 TOML 值的替代品，不应重新定义已有配置常量。

| 钩子 | 调用位置与用途 |
|---|---|
| `validate_configured_case!()` | 准备阶段的算例专用约束检查；validate-only 也调用 |
| `configure_case_extensions!(builder)` | host purelocal 注册具名 source、BC、post 和观测职责；准备时冻结并核对同域声明，数值层在构图前安装固定调用位置。注册函数不取得 run-state 或 callback 表 |
| `in_situ_initial_process(time, blocks, world_rank, Block_Nprocs, block_comms)` | 初始化完成后的初始观测，每次算例初始化只调用一次 |
| `in_situ_post_process(step, time, dt, blocks, world_rank, Block_Nprocs, block_comms)` | 已提交时间步后的原位处理，保留已有参数签名 |
| `configured_case_diagnostics!(result)` | 正常推进返回后的最终算例诊断/验收 |

扩展可为 `Custom` 初值提供已有初始化接口要求的函数；具体例子见 [config/extensions](../config/extensions)。外部磁场模型属于解析初值，CT 边积分与面磁通构造由数值层负责。

旧 `configure_case_solver!(run_state)` 在执行前报错，不再作为兼容写入口。请迁移到 `Simflow.register_case_extension!` 或 `Simflow.register_case_boundary!`，不要改私有 callback 字典、解析显示名字或替换数值操作。原初始/终步 in-situ 和 CT 初始场 hook 的签名继续保留；具名 cell 初值使用独立的初始化 registry。

注册函数只声明职责，不执行 I/O、设备工作或数值提交。例如下例在真实数值操作成功后输出阶段元数据：

```julia
# simflow-extension-loading: purelocal
function configure_case_extensions!(builder)
    observe = ctx -> begin
        ctx.scope === :rk && ctx.operation === :rk_divergence || return nothing
        println("stage=", ctx.stage, " block=", ctx.block, " step=", ctx.step)
        return nothing
    end
    Simflow.register_case_extension!(builder, :operation_observe, :case_stage_log,
        observe; contract=:purelocal, version=1)
end
Simflow.declare_case_hook!(@__MODULE__, :configure_case_extensions!, :purelocal)
```

| 注册 slot | 固定调用位置与允许职责 |
| --- | --- |
| `rk_source_after` | 完整 native RK source builder、原 prediv 预算采样之后；追加私有完整候选上的 Euler 源项增量，不再乘 RK 权重 |
| `post_update_before` | native x-filter 前；显式的 owned U/Q/carrier 数值修正窗，成功后由数值层执行 stage-0 halo |
| `setup` | manifest 一致、数值安装后，构图和初始 ghost 前；配置侧 setup，单例 |
| `ghost_complete` | native positivity 成功后；只读物理状态，写观测 sidecar |
| `rk_flux_applied` | divergence 前；只读当前 block 实际施加的共享通量/EM capture |
| `post_observe` | native in-situ 成功后；读取已提交步，写观测 sidecar/输出 |
| `operation_observe` | native ghost/RK 操作成功返回后；读取显式 operation/stage/block/iteration/phase，显示名字仅作标签 |

名称全局唯一，setup 和 BC 各最多一个；未知 slot、重复、非法通信声明和冻结后注册均拒绝。只有 `post_update_before`、`ghost_complete`、`post_observe` 可声明 `:collective`，其余必须 `:purelocal`；注册入口本身始终 purelocal。顺序属于合同，不能用名字排序改变源项叠加顺序。冻结三张数值 callback 表后，普通写入、清空、删除、合并和属性重绑均拒绝。

context 为一次调用的浅借用：source 可写私有 candidate，numerical-post 可写指定 owned 数值窗，观察只读物理数组。它不提供整个 Block/run root、任务图或阶段 Ref；闭包与数组不会深冻结，Julia 反射或任意 module eval 也不是被隔离的安全沙箱。注册回调的调用次序、通信声明与只读/可写边界由运行时在准备阶段统一校验与冻结。

## 分阶段运行与迁移边界

```julia
state = prepare_case(config; project_root=root) # 结构化专用
backend = StructuredBackend()
try
    initialize_backend_case!(backend, state)
    result = advance_backend_case!(backend, state)
finally
    finalize_backend_case!(backend, state)
end
```

直接使用阶段 API 时由调用者管理最后的输出/诊断需求；`run_case!` 会组合默认生命周期并在异常路径收尾。每个算例有独立特化模块和状态，核函数继续使用编译期常量；MPI 保持进程级作用域，算例收尾释放本算例资源而不终止整个 MPI 进程环境。这不保证多个算例可在同一进程并发使用同一设备或通信器。

`case_phase(state)`查询共同控制阶段：prepare成功为prepared，initialize成功为ready；结构化既有advance正常返回finished，非结构预算yield/time_limit回ready可继续、全局停止才finished，finalize尝试结束为finalized。初始化前推进、双初始化、finished后重复推进和收尾后初始化/推进抛ArgumentError；再次运行应创建新对象。finished包含累计步数上限，是否到终时仍看reached_final_time。

非法调用保持原阶段和数组；执行失败保留第一primary_error，独立收尾失败记录cleanup_error并保留原异常。正常运行遇收尾失败也会抛出。finalized是不可复用的控制状态，cleanup_error非空时不能解释为资源已全部成功释放。外层write钩子只调用一次；数值层原有plot/CHK时刻和管理方式另有自己的规则。

非结构UnstructuredCaseState现组合唯一UnstructuredRunState；两者共享CaseLifecycle，累计time/steps/dt/ch只在numericstate中。公开prepare只检查配置/网格/控制，返回prepared；initialize建立物理初值/ghost/CT并记录effective，成功后ready具有物理初始化完成含义。P1-C.1 block初始化/完整RK3+GLM操作保持，C.2低层whole-wrapper及数值公式保留。

公开调用使用Simflow.UnstructuredBackend；包级方法路由到状态所属运行模块，用户函数无需自己用invokelatest。advance接受until_time及max_additional_steps，预算耗尽/较小物理上限返回ready可继续；全局终时/累计cap返回finished。zero预算不清零last_dt、不做数值或观测；调用者不得在RK阶段中间切段。累计step1/输出间隔写plt-N，yield/time_limit不写final。

手动阶段调用在finished后必须显式write_backend_case!(backend,state,result)，使用当前累计结果写最终文件一次；陈旧/不一致的顶层事实或nestedOutcome被拒绝，检查事实一致性不认证跨实例身份。finalize只收尾、幂等关闭，不替提前yield或未写终止状态补final文件；run_case!仍自动完成write和收尾。write_output=false仍记录effective并检查NaN。阶段使用单owner，没有线程锁；数值/输出执行失败共享failed，已提交metadata按失败时点保持，原地数组或部分文件不回滚。

非结构阶段使用示例（CPU/网格及配置需符合能力限制）：

```julia
state = prepare_case(config; project_root=root)
backend = Simflow.UnstructuredBackend()
try
    initialize_backend_case!(backend, state)
    result = advance_backend_case!(backend, state; max_additional_steps=1)
    while case_phase(state) == :ready
        result = advance_backend_case!(backend, state; max_additional_steps=2)
    end
    write_backend_case!(backend, state, result)
finally
    finalize_backend_case!(backend, state)
end
```

## 遗留入口迁移与资源管理

旧 `mode="legacy_entry"`、入口脚本代理及旧 CT 别名适配层已移除。已有便利入口保留其参数与默认配置语义，内部统一构造 `CaseConfig` 并调用原生 API。新增配置建议放入双层 TOML 算例目录（`case.toml` 与 `<module>.toml`）或 case builder，新增物理与观测逻辑放入算例扩展文件，避免依赖修改全局 `ARGS` 或进程 `ENV`。

纯局部扩展取得文件等外部资源时，可使用 `Simflow.acquire_case_resource!(acquire, CASE_RESOURCE_REGISTRY, :unique_name; cleanup=close)` 注册清理回调；不得将进程级 MPI 或设备全局句柄交由单算例资源表管理。

## 多 rank 启动与扩展 hook 通信声明

配置扩展若定义 `validate_configured_case!`、`configure_case_extensions!`、`in_situ_initial_process` 或 CT 初始边/面回调，应在扩展模块中声明其通信属性，并在多 rank 文件前导注释中标注加载合同：

```julia
# simflow-extension-loading: purelocal
function initialize_case_state!(Q, x, y, z, rx, ry, np, nx, ny, nz, bid)
    # 按本 rank 拥有的 block 执行局部初始化
end
Simflow.declare_case_hook!(@__MODULE__, :initialize_case_state!, :purelocal)
```

`:purelocal` 承诺函数内部不发起跨 rank 通信或隐藏 collective 调用；`:collective` 保留已有共同通信流程，但 `configure` 阶段与多 rank `Custom` 初值要求声明为 `:purelocal`。

## 扩展注册接口（初值 / 源项 / 边界 / 观测）

- **初值扩展**：`configure_case_initialization!(builder)` 通过公开的 `register_initializer!` 与 `register_region!` 选择具名 cell 初值并在 `prepared` 前冻结；实际选择记录于 `initialization_provider.toml`。
- **源项扩展**：`register_case_extension!(builder, :rk_source_after, name, callback)` 在显式 RK 路径的原生源项构建后追加 Euler 源项增量（隐式时间积分与非兼容配置会在校验期显式拒绝）。
- **结构化边界接口**：通过 `Simflow.register_case_boundary!(builder, provider)` 结合 `BCContext`、`StructuredBoundaryFaces` 与 `StructuredBoundaryProvider` 注入算例边界处理，在通信图构建前完成类型校验与安装。
- **观测负载与后处理**：在 `ghost_complete`、`rk_flux_applied`、`post_observe`、`operation_observe` 回调中，只读状态应通过 `Simflow.copy_structured_observer_payload(ctx.event; ...)` 复制保留，并由 `Simflow.emit_structured_observer_payload` 格式化输出；避免将底层原生数组引用保留到下一 stage。

## 运行期执行域与诊断开关

已绑定执行域的算例状态可通过 `execution_domain(state)` 取得只读域句柄，并调用 `execution_device`、`execution_stream`、`execution_communicator`、`execution_communicator_owner` 与 `execution_owned_ranges` 读取对应计算与通信资源；算例 `finalize` 之后访问器将拒绝访问。

结构化显式 RK 路径可通过 `structured.parameters.ct_em_final_write_report = false`（或环境变量 `OPENCFD_CT_EM_FINAL_WRITE_REPORT=off`）关闭首步诊断输出报告，同时保持算法必需的通量捕获不变。

## RMHD 能力查询与二阶默认说明

RMHD 生产能力矩阵与二阶配置默认可通过 CLI 只读查询：

```bash
julia --project=. bin/run_case.jl --rmhd-capabilities --device cuda --dimension 3 --transport mpi --format toml
julia --project=. bin/run_case.jl --rmhd-capabilities --device rocm --dimension 3 --transport mpi --format toml
```

二阶空间精度在 RMHD 配置中需显式设置 `numerics.order = 2`；省略该字段时保持一阶兼容默认。
