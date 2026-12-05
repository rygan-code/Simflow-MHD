# Simflow v2.0.0

**Simflow** 是基于 Julia 的三维可压缩流体、磁流体力学（MHD）与狭义相对论磁流体力学（RMHD）有限体积求解器，面向 **CPU / NVIDIA CUDA / AMD ROCm / MPI** 异构并行计算，并配套基于 **Tauri + React** 的 **Simflow Workbench** 桌面工作台（[`desktop/`](desktop/README.md)）。

完整的物理模型、离散算法与配置使用说明见 [用户手册](docs/manual.md)，版本变更详情见 [CHANGELOG](CHANGELOG.md)。

---

## 核心特性（v2.0.0）

- **按需 `SolverModule` 插件架构**：围绕 `hydro`、`viscous_turbulence`、`electromagnetics`、`resistive_mhd`、`relativistic_mhd`、`implicit_solver`、`flow_control_sources` 与 `diagnostics_monitors` 八个独立模块构建，支持两级目录配置 `<case_dir>/{case.toml, <module>.toml}`，仅编译与分配启用模块，同时保持 GPU 内核编译期常量折叠；详见 [SolverModule 目录](docs/solver_modules.md)。
- **经典可压缩 Euler / Navier-Stokes 与 MHD 求解体系**：覆盖三维多块结构化与非结构化（CSR / OpenFOAM polyMesh）有限体积路径，支持 WENO7-Z 特征重构、6 阶中心差分粘性通量、Dedner GLM 散度清理、交错网格 Constrained Transport（`POINT6`）、RKL2/STS 电阻时间推进与隐式 LU-SGS / dual-time BDF2-GMRES；详见 [原生算例 API](docs/native_case_api.md) 与 [经典算法具名范围](docs/classic_algorithm_capabilities.md)。
- **狭义相对论磁流体（$c = 1$ RMHD）**：通过独立守恒/原始状态块与 `SolverModule` 集成，支持 1D/2D/3D 多块与曲线网格 CT-RMHD、WENO5-Z 重构、正性保护 HLLD/HLL 通量及保护性原始量恢复。
- **GPU 与多节点 GPU-aware MPI 加速**：统一内核派发封装支持 CUDA 与 ROCm（如 `gfx906`）后端，集成静态 FP64 2D/3D 粘性度量缓存、融合矢通量平均核、ROCm 内存池滞回管理、无冲突块并行 Halo 波次调度、两阶段升序 1:1 多卡设备绑定，以及 GPU-aware MPI 设备指针安全封装。
- **检查点 v2 与桌面工作台**：结构化正式检查点采用 `schema_version = 2`（manifest + 并行 SHA-256 校验，历史 v1 检查点可通过 [`scripts/migrate_checkpoint_v1_to_v2.jl`](scripts/migrate_checkpoint_v1_to_v2.jl) 离线迁移）；`desktop/` 提供算例配置编辑、前置校验与本地运行监控界面。

---

## 仓库目录结构

```text
Simflow/
├── Project.toml              Julia 项目清单与依赖声明（v2.0.0）
├── Manifest-v1.13.toml       固定依赖快照
├── CHANGELOG.md              版本变更日志
├── LICENSE                   MIT 开源许可证
├── src/                      求解器核心源码（core / mesh / numerics / parallel / physics / solver / time / io）
├── bin/                      CLI 主入口（run_case.jl 等）
├── config/                   内置算例配置与能力清单
├── cases/                    代表性应用算例（agn_borse, agn_moll, agn_moll_spherical, mishra2025_magnetic_nozzle）
├── Benchmark/                标准物理基准与收敛验证算例
├── Utils/                    网格转换、重启诊断与分析工具脚本
├── post/                     后处理与模态分析模块
├── tools/                    稳定运行器与辅助工具
├── scripts/                  契约导出、模块清单检查与检查点迁移脚本
├── run/                      扩展算例构造与诊断脚本
├── desktop/                  Simflow Workbench 桌面应用（React + Tauri / Rust）
└── docs/                     用户手册、理论文档、模块目录与源码导览
```

更多文件级源码索引见 [源码逐文件导览](docs/src_source_guide_zh.md)。

---

## 环境安装与快速开始

建议使用 Julia 1.10+（或与 `Manifest-v1.13.toml` 匹配的运行环境）。首次安装依赖：

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

### 1. 查询模块与求解器能力

```bash
# 列出按需装配模块与依赖/冲突关系
julia --project=. bin/run_case.jl --modules --format markdown

# 查询经典物理路径的只读能力目录
julia --project=. bin/run_case.jl --capabilities

# 查询 RMHD 能力矩阵（支持 cpu / cuda / rocm）
julia --project=. bin/run_case.jl --rmhd-capabilities --device cuda --dimension 3 --transport mpi --format toml
```

### 2. 校验并运行算例

统一 CLI 入口为 [`bin/run_case.jl`](bin/run_case.jl)，接收两级 TOML 算例目录或配置文件：

```bash
# 使用内置直角网格算例执行配置、模块装配与网格预检（无需额外生成网格文件）
julia --project=. bin/run_case.jl config/cases/rmhd_alfven --validate-only
julia --project=. bin/run_case.jl config/cases/unstructured_smoke --validate-only

# 运行算例（可通过 --set 覆盖指定参数）
julia --project=. bin/run_case.jl config/cases/unstructured_smoke --set time.max_steps=10
```

> 提示：依赖预生成 HDF5 网格的结构化基准算例（如 `config/cases/orszag_tang_2d`）需先运行对应网格生成脚本（例如 `julia --project=. Benchmark/ORSZAG_TANG_2D/gen_mesh.jl`）生成 `MESH/` 后再执行校验或计算。

MPI 与 GPU 多卡作业请使用与 `MPI.jl` 匹配的 `mpiexec` / `mpirun` 启动，各应用算例说明见 [`cases/`](cases/agn_moll/README.md) 与 [`Benchmark/`](Benchmark/PIPEFLOW/README.md)。

### 3. 启动或构建桌面工作台（可选）

桌面端位于 [`desktop/`](desktop/README.md)，需 Node.js 与 Rust/Tauri 工具链：

```bash
npm --prefix desktop install
npm --prefix desktop run build
```

---

## 文档导航

- [理论、算法与使用手册](docs/manual.md)
- [按需装配 `SolverModule` 目录](docs/solver_modules.md)
- [原生算例 API 与迁移说明](docs/native_case_api.md)
- [经典算法具名范围与默认参数](docs/classic_algorithm_capabilities.md)
- [源码逐文件导览](docs/src_source_guide_zh.md)

## 开源许可

本项目采用 MIT 许可证开源，详见 [LICENSE](LICENSE)。
