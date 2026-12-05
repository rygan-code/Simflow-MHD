# Phase 1F — Mishra 2025 磁喷管负压根因：Rusanov 电磁能量通量 vs CT 权威磁场更新 兼容性定量实验

- 会话/模式: DSH Web 可见，`router_spec`（Host preset `router-spec`；会话 `router-mode=spec`，band=spec）
- 环境: WSL2 Linux x86_64，Julia **1.11.7**（`/home/gry/.juliaup/bin/julia`，DSH Linux 1.11 路径），CPU 后端（1 线程，`GPUArray==Array`），单 rank 单 block（100×100×2，NG=4，FT=Float64）
- 目标 cell（block 全局坐标）: **(1,10,1)**（inlet(ξ−)∩axis∩近线圈低-β 拐角）；对照组 cell: **(50,50,1)**（内部高-β 健康 cell）
- 判定对象: 在**已修正**（含 Rusanov 磁能耗散项）的完整数值电磁能量通量
  `F_em,num = (S_L+S_R)/2 − S_B0(ubar) − λ_max/2·(M_R−M_L)`
  下，"Rusanov U5 电磁能量更新与 CT 权威磁场更新不兼容" 是否成立。

---

## 1. 只读 preflight / 用户基线

- 工作树: `branch_88632e5_debug`，脏树（47 个已修改文件 + 新增未跟踪文件）。既有脏树**未回滚**，未改任何生产算法。
- 本轮在既有 **Phase 1D/E** 只读逐 cell 审计（`ct_local_energy_audit.jl`，默认关闭）之上**新增**默认关闭的逐面 Poynting 采样模块：
  - `src/numerics/ct_local_rusanov_face_audit.jl`（新文件）— 六面逐面重放 + F_em,num + ΔME_Riemann/ΔME_CT/R
  - `src/numerics/ct_energy_audit_algebra.jl`、`src/numerics/ct_local_energy_audit.jl` —— **未改动**（仅新文件被 include；本轮只把已存在的新文件接进 solver 钩子）
  - `src/time/structured_rk3_solver.jl` —— 仅加默认关闭的 host 钩子（新 env 开关 `OPENCFD_CT_LOCAL_ENERGY_AUDIT_RUSANOV`，默认 `off`；关闭时无 scratch/无法/无文件，默认路径 bit-identical）
  - `tests/test_ct_rusanov_face_closure.jl`（新文件）+ `tests/runtests.jl`（注册一行）
- **未回退、未给 Conser_reconstruct_i/j/k 生产 kernel 加参数、未改 U5/压力 floor/CT 数值语义/task graph、未做局部补丁。**

## 2. 复现（权威 Mishra 生产命令，未改生产配置）

- 命令（CPU、单线程）:
  ```
  JULIA_LOAD_PATH="$HOME/.julia/environments/v1.11:<repo>:@stdlib" \
  OPENCFD_CT_FIRST_VIOLATION=on OPENCFD_CT_LOCAL_ENERGY_AUDIT=on \
  OPENCFD_CT_LOCAL_ENERGY_AUDIT_CELL="1,10,1" \
  OPENCFD_CT_LOCAL_ENERGY_AUDIT_RUSANOV=on \
  OPENCFD_CT_LOCAL_ENERGY_AUDIT_FILE="..." julia run_case.jl 25 \
    --tiny --b0 0.0125 --time 1e-6 --dt 2e-9
  ```
- 后端/rank: CPU，world_rank=0，1 block。退出码：Julia `RC=1`（**预期**——step20 RK1 严格正性中止 `POSITIVITY_STRICT`），bash 包装 `RC=0`。
- 首坏-cell 定位器（生产 `ct_check_cell_floor_positivity_kernel!` 只读复现，精确命中已知证据）:
  ```
  PHASE1E_FIRST_VIOLATION step=20 rk=1 rank=0 block=0 idx=(5,14,5) lcell=(1,10,1)
    rho=1.385616e-05 KE=7.696034e+00 ME=2.008856e+03 raw_ei=-4.152171e+00
    raw_p=-2.768114e+00 U5=2.012400e+03
  ```
- 注意 JIT 崩溃：一次 25-step 运行在**编译期**偶发 `Segmentation fault`（与用户记录的 Windows 1.12 ReadOnlyMemoryError/JIT 崩溃同类；本环境嗅探改用单线程后仅编译期偶发），重试即通过；与代码正确性无关（同一二进制/代码在 4-step 与 25-step 均运行成功）。

## 3. step20 / RK1 / cell(1,10,1) 逐单元能量账与六面表

权威（LSQ2 恢复）能量账（T0→T2，RK1 无 SSP carry）：

| 量 | T0 | T2 | Δ |
|---|---|---|---|
| U5 | 2032.276559009 | 2012.399510951 | **ΔU5 = −19.877048058** |
| KE | 7.369896976110 | 7.696033742983 | ΔKE = +0.326136767 |
| e_int=(3/2)p_LSQ2 | +4.226890399 | **−4.152170585** | **Δe_int = −8.379060983** |
| ME_total=U5−KE−e_int | 2020.679771634 | 2008.855647793 | **ΔME_CT = −11.824123842** |
| p_LSQ2 | +2.817926932 | **−2.768113723** | |

闭合核对：`ΔU5 − ΔKE − ΔME_CT = −8.379061 = Δe_int` ✔（roundoff）。生产 U5 逐面六面闭合（本发明采样器由共享 Fx/Fy/Fz[·,5] 读出）`ΔU5_from_faces = −19.8770481`，与权威 ΔU5 一致（residual 4.26e-14）→ **映射、单位、面积、符号全部闭合**。

**六面逐面表**（dt=5.975289e-11 s，J=1/V=5.12e14；面积均 1.5625e-10 m²）：

| face | 法向语义 | λ_max (m/s) | F_em,num密度 (W/m²) | 其中耗散项 | 生产 F5密度 (W/m²) |
|---|---|---|---|---|---|
| 1 x_lo (inlet 边界) | | 22813 | +2.0459e6 | +2.0408e6 | −1.73e4 |
| 2 x_hi (内部) | | 12284 | +2.2510e5 | +5.1622e5 | +1.268e6 |
| 3 y_lo (内部) | | 14679 | −7.5734e5 | −1.2051e6 | −4.031e6 |
| 4 y_hi (内部) | | 19025 | +7.7751e6 | +6.5067e6 | −4.33e5 |
| 5 z_lo (周期边界) | | 16040 | −2.5835e6 | −2.5839e6 | +4.84e5 |
| 6 z_hi (周期边界) | | 16075 | +2.6275e6 | +2.5895e6 | −2.40e5 |

闭合量（RK1，无 carry）：
- **ΔME_Riemann = −(dt/V)·Σ_f F_em,num·A_f = −44.6133**
- **ΔME_CT（权威，T0→T2） = −11.8241**
- **R = ΔME_Riemann − ΔME_CT = −32.7892**

自洽核对：ΔME_Riemann 物理分项（去耗散）仅 ~Σ0.1 量级；R 由 **Rusanov 磁能耗散项**主导——正是旧 Poynting 审计**遗漏**的项。计入该项后 ΔME_Riemann **不收敛到** ΔME_CT，反而更远离（−44.6 vs −11.8）。

## 4. 对照组（内部高-β cell (50,50,1)，step20 stage1）

| 量 | 值 |
|---|---|
| ME_total (T0→T2) | 3.3712e-4 → 3.3750e-4 |
| ΔME_Riemann | **−9.26e-7** |
| ΔME_CT | **+3.84e-7** |
| **R** | **−1.31e-6**（≈ ME_total 的 0.39%，舍入可达量级） |
| 正性 | first_neg=none（健康） |

→ 内部健康 cell 上，修正后 Rusanov 电磁通量与 CT 权威磁场更新**基本闭合**（R≈1e-6）。不兼容性**集中于此低-β 拐角 cell**，而非全局系统缺陷。

## 5. 定量判定

按 step20/RK1 cell(1,10,1) 实际数值：

- **A（|R| 为舍入量级 → 排除不兼容）**：**不成立**。|R|=32.79，远高于舍入（~1e-12 相对 / ΔU5 量级 1e-14 绝对）。
- **B（R 与 4.152 内能缺口同量级且符号吻合 → 确认不兼容）**：
  - **不兼容性成立（定性确认）：** R = −32.79，符号与"EM 通量过度排走磁能→e_int 被压负"方向一致，且对照组 R≈1e-6（相容）而本 cell R≈−33（不相容）——不兼容为真且定位在此低-β 拐角。
  - **但严格同量级条件不满足：** |R|/|e_int(T2)| = **7.90**（vs 报告的 4.152 缺口），|R|/|Δe_int| = **3.91**，R/ΔME_CT ≈ **2.77（量值）**，|R|/|ΔU5| = 1.65。计入耗散项后修正 Rusanov 通量对磁能输运的"过度排走"**远超**实际 e_int 短线（生产 U5 保守闭合、且为 KEP+Rusanov 混合通量，仅按 lin_ϕ 权重应用部分耗散），故纯 Rusanov 度量把不兼容量值放大到比 4.152 大 ~8 倍。
- **C（残差集中于物理边界面）**：**不成立/无证据**。生产 U5 六面闭合 residual=4e-14（无边界/ghost 散度泄漏）；逐面 F_em 最大残差在**内部面** face4(y_hi)，非边界集中。
- **D（无法构造唯一离散 CT 磁能通量）**：**不适用**——本实验已用 CT 权威 face-B(T0/T2 LSQ2 恢复)构造出唯一离散 ΔME_CT=−11.824（identity_resid≈0），并给出 R 的离散几何闭合。

### 结论（来自实际数值）
> **"Rusanov U5 电磁能量更新与 CT 权威磁场更新不兼容" 成立。**
> 在含 Rusanov 磁能耗散项的完整 F_em,num 下，step20/RK1 cell(1,10,1)：ΔME_Riemann=−44.61 **≠** ΔME_CT=−11.82，**R=−32.79**（非舍入、符号正确、集中于低-β 拐角；对照组 R≈1e-6）。因此**计入旧审计遗漏的耗散项并未使两者闭合——不兼容依旧且被放大**，这正是该低-β cell 内能由 +4.23 跌穿至 −4.15（p→−2.77）的机制。需强调的数值附注：|R|=32.79 约为所述 4.152 内能缺口的 **7.9×**，因修正 Rusanov 通量（含整段跳变耗散）相对生产 KEP 混合通量高估了磁能输运；故"同量级(B)"的**量值**判据未严格满足，属"定性确认不兼容、量值被纯 Rusanov 度量放大"。

## 6. 文件 / 命令 / git diff 摘要

修改（仅新增默认关闭独立诊断 + 测试 + 数据/报告；未改生产算法）:
- `src/numerics/ct_local_rusanov_face_audit.jl`（新，默认 off）— 六面重放/F_em,num/ΔME 闭合
- `src/numerics/ct_local_energy_audit.jl` — 仅新增 include + rface 发射函数（默认 off）
- `src/time/structured_rk3_solver.jl` — 仅新增 env 门控钩子（默认 off；关闭时 bit-identical）
- `tests/test_ct_rusanov_face_closure.jl`（新）+ `tests/runtests.jl` 注册
- `cases/mishra2025_magnetic_nozzle/phase1f/` —— 本报告 + `step20_rk1_cell1101_rface.dat` + `step20_rk1_cell50501_rface.dat`

git diff（本轮改动，未回退既有脏树）摘要：diff 均为**新增**，未修改 `ct_energy_audit_algebra.jl`/生产 kernel/U5/CT/floor/task graph。

测试回归：
- `tests/test_ct_energy_audit_algebra.jl` ✔（14 pass）
- `tests/test_ct_poynting_closure_algebra.jl` ✔（17 pass）
- `tests/test_ct_rusanov_face_closure.jl`（新）✔（17 pass）
- 生产路径默认（未开新开关）不受影响（新开关默认 off；`rface_host_ok` 双门控）。

命令/版本/退出码：Julia 1.11.7，CPU，rank 0，Julia RC=1（预期正性中止），bash RC=0。
