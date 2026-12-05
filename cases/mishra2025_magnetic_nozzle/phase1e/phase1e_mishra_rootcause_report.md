# Phase 1E — Mishra 2025 磁喷管生产算例 真实负压根因报告

- 日期/会话: 单会话复现（CPU 后端，原始生产配置不变）
- 目标: 定位 `cases/mishra2025_magnetic_nozzle/run_case.jl` 生产路径中第一个负压/NaN 的真实根因
- 纪律: 主算例保持 B0=0.0125 T、CFL=0.25、split/CT/边界/mesh/Riemann/SSP-RK3 全部不变；仅添加**默认关闭、只读**的 T4/T5 诊断与首坏-cell 定位器（不改守恒方程/Riemann flux/CT face-B/edge-EMF/positivity/BC/MPI/mesh/split-field，不做局部 p/U5 修补）。
- 工作树: 保留用户既有脏树，未回滚任何改动；未修改生产算法。

---

## 1. 复现事实

| # | 运行 | 命令（同一 run_case.jl；仅 env/step 数不同） | 退出码 | 结果 |
|---|------|------|--------|------|
| A | GPU 基线 | `OPENCFD_DEVICE=cuda julia run_case.jl 5 --tiny --b0 0.0125 --time 1e-7 --dt 2e-9` | 1 | **CUDA 编译期失败**（物理求解前）：`Conser_reconstruct_i` 内核 `unsupported dynamic function invocation (call to weno7_face_left/right)`，脏树 `structured_reconstruction.jl` 代码生成问题 → GPU 分支按纪律 6B 记录并停止，未修复 |
| B | CPU 基线 | `OPENCFD_DEVICE=cpu julia run_case.jl 6 --tiny --b0 0.0125 --time 1e-7 --dt 2e-9` | 0 | 6 步全部干净完成，无负压/NaN |
| C | CPU 延长 | `OPENCFD_DEVICE=cpu julia run_case.jl 150 --tiny --b0 0.0125 --time 1e-6 --dt 2e-9` | 1 | **step=20 RK=1 节点 `ct_direct_state` 中止**：`positivity violation ... cells=1, volume_integrated_conservative_delta=[0,0,0,0,0]`（无 cell 坐标） |
| D | 定位器 | `OPENCFD_CT_FIRST_VIOLATION=on julia run_case.jl 25 ...` | 1 | 定位首个坏 cell：`step=20 rk=1 block=0 idx=(5,14,5) lcell=(1,10,1) rho=1.385616e-05 KE=7.696034 ME=2.008856e+03 raw_ei=-4.152171 raw_p=-2.768114 U5=2.012400e+03` |
| E | 定点 T0-T5 | `OPENCFD_CT_FIRST_VIOLATION=on OPENCFD_CT_LOCAL_ENERGY_AUDIT=on ...CELL="1,10,1" ...` | 1 | 输出该坏 cell 的逐 RK stage T0-T5 全程（step 1→20） |

日志/产物路径（均在 `cases/mishra2025_magnetic_nozzle/phase1e/`）：
- `phase1e_baseline_gpu.log` (A)、`phase1e_baseline_cpu.log` (B)、`phase1e_ext150_run.log` (C)
- `phase1e_locator_run.log` (D)
- `phase1e_mishra_rootcause_cell1101.dat` + `phase1e_t45_targeted_run.log` (E)
- `phase1e_t45_verify.dat`（T4/T5 验证：3 步×3 stage，`first_neg=none`）

> 关键：该算例 `strict_ct_positivity=false` → `rk_positivity` 节点为 no-op（无重建降阶 fallback）；真正的中止检查是 `positivity_mode=:strict` → `POSITIVITY_STRICT` 的 `ct_direct_state`（stage-sync 的 Q 推导/原始量恢复，`structured_divergence.jl` `_store_structured_primitive!` → `positivity_report_or_throw!`），只报 `cells=N`，不打印坐标 —— 这是 Phase 1E 需要补定位的原因。

---

## 2. T0–T5 诊断（默认关闭、只读）实现与顺序

已确认 task graph 顺序（`structured_task_catalog.jl` + `structured_rk3_solver.jl`），每 RK stage：

```
stage_seed(T0) → shock → shock_halo → [troubled/resistive_pre/FOFC]
 → flux_b → face_average_b → diffusive_b → edge_emf → source_b → divergence_b(T1/L5, U5 散度后、face-B 未 CT)
 → edge_barrier → junction_barrier → face_b_update(face-B pre/post) → face_barrier(T2, face-B 更新后、cell-B 恢复前)
 → stage_sync(T3, cell-B 恢复 + 全场 sync；内部含 ct_direct_state) → rk_positivity(T4) → 下一 stage seed(T5, 重构/通量前)
```

- **T3(stage_sync) 在 rk_positivity 之前** ✔（审计核心确认项）
- 新增（只读、默认关闭，env 门控）：
  - `T4` = rk_positivity 之后快照；`T5` = 下一 stage seed（重构/通量前）快照；同一 stage 记录在 T5 边界统一 emit（唯一阶段块，含 U5/ρ/KE、p_BQ/p_LSQ2/p_P6、U5 closure、六面 U5 通量散度、face-B before/base/after + loop-curl、CT 磁能有限增量残差）。
  - `OPENCFD_CT_FIRST_VIOLATION` 全局首坏-cell 定位器：复用生产 `ct_check_cell_floor_positivity_kernel!`（只读 U/Q，只写诊断 meta），在严格中止时打印真实坏 cell 坐标。
- 默认关闭时：不分配 scratch、不启 kernel、不做 MPI 归约/通信、不写文件；**无数值状态变化、无设备/通信/I/O 工作**。注意：不苛求“严格零 CPU 指令开销”——`_ct_local_audit_seed!/div!/faceb!/t2!/t3!/t4!/stage_close!` 各含一个 `_ct_local_audit_target()` 守卫即返回的主机端辅助调用（每 RK stage 数次），另每步 2 次 `state[:rk_stage]` 字典簿记（无数值/设备/通信/IO 效应）。

---

## 3. 失败现场（step 20 RK1，cell (1,10,1)）逐 site p / 能量

| site | U5 | rho | KE | p_BQ | p_LSQ2 | p_P6 |
|------|-----|-----|-----|------|--------|------|
| **T0** | 2032.2766 | 1.40495e-5 | 7.3699 | **+2.8179** | +2.8179 | +0.3112 |
| **T1** | 2012.3995 | 1.38562e-5 | 7.6960 | **−10.65086** | −10.65086 | −13.1576 |
| **T2** | 2012.3995 | 1.38562e-5 | 7.6960 | −10.65086 | **−2.76811** | −2.2573 |
| T3/T4/T5 | NaN（中止于 stage-sync，未到达） | | | | | |

- U5 closure：residual=4.3e-14（≈0，U5 严格保守）；stage1 `rk_carry=0`，`flux=ΔU5=−19.877`。
- CT `me_inc`（审计输出）= −0.40545（**perturbation-only**）。
- production 中止时 `volume_integrated_conservative_delta=[0,0,0,0,0]` → U5 未被修补（非能量失保守）。

---

## 4. 唯一权威状态下的 T0→T2 能量账（严格计算，修正版）

非等温 MHD：`p = (γ−1)·e_int`，γ=5/3 → `e_int = (3/2)p`；分裂场总磁能
`ME_total = |B0+b|²/(2μ0) = |B0|²/(2μ0) + (B0·b)/μ0 + |b|²/(2μ0)`（B0 冻结）。

**关键修正（确认的状态混用）**：`p_BQ` 在 T1/T2 仍是 **stale-Q**（cell-centered Q[B] 在该时间切片未反映权威 face-B/LSQ2 恢复）。T2 的 **权威** face-B/LSQ2 恢复压力为 `p_LSQ2(T2) = −2.768113723133`。因此 T0 与 T2 一律用 **权威 p_LSQ2** 计算能量账。

cell (1,10,1)，step 20 RK1（单位 = 密度量纲；权威 LSQ2 状态）：

| 量 | T0 (p_LSQ2=+2.817926932367) | T2 (p_LSQ2=−2.768113723133) | Δ (T2−T0) |
|----|----|----|-----------|
| U5 | 2032.276559009 | 2012.399510951 | **ΔU5 = −19.8770480580** |
| KE | 7.369896976110 | 7.696033742983 | **ΔKE = +0.326136766873** |
| e_int = (3/2)·p_LSQ2 | +4.226890398551 | −4.152170584700 | **Δe_int = −8.37906098325** |
| **ME_total = U5−KE−e_int（权威）** | 2020.67977163434 | 2008.85564779272 | **ΔME_total = −11.82412384162** |
| p_LSQ2 | +2.817926932367 | −2.768113723133 | |

核对：`ΔU5 − ΔKE − ΔME_total = −8.37906098325 = Δe_int` ✔（闭合到 roundoff）

**要点：**
- **权威总磁能并非常量**：T0→T2 `ΔME_total = −11.824`（U5 掉 −19.88、KE +0.33、e_int −8.38）。
- **p_LSQ2(T2) = −2.768 是真实负压**（非 B_Q stale 态的 −10.65）。
- T1/T2 的 `p_BQ=−10.65` 是 **stale-Q 放大的负压**：cell-centered Q[B] 切片不一致，把真实小量负压(−2.77)放大到 −10.65。
- **审计 `me_inc = −0.405452251` 只是 recovered perturbation-b（|b|²/2μ0）的有限增量**，与上述 T0→T2 权威总磁能变化（−11.824）**不是同一状态定义/时间切片**，不能据此断言 `B0·Δb = +0.405` 或「总磁能不变」。`me_inc` 仅核对本 stage CT face-B 更新带来的 perturbation-b 磁能增量，不构成权威总磁能守恒判据。

---

## 5. 根因分类（修正版）

**首次负压出现位置：`T1`**（U5 散度/RK source 步骤之后、本 stage CT face-B 更新**之前**）。T0 权威 p_LSQ2=+2.82（正），T1 转负，T2 权威 p_LSQ2=−2.768（仍负，**真实负压**）。

**根因类别：U5 六面能量通量与 CT 权威磁场更新不兼容（低-β 总能预算）** —— 具体地：

1. 拐角 cell (1,10,1)（inlet(ξ−)∩axis(η−)、邻近线圈）处于**极低 β**：T0 `e_int / ME_total ≈ 4.23 / 2020.7 ≈ 0.002`，p≈2.8 Pa；冻结线圈场在该 cell 存储了大磁能（ME_total≈2020.7）。
2. 单次 RK3 的 **U5 六面流通量/散度抽出 ΔU5=−19.88**（`conservative_delta=0`，U5 保守、未被修补）；同时 **CT 权威磁场更新使 ME_total 变化 ΔME_total=−11.82**。两者合成使 `e_int = U5−KE−ME_total` 由 +4.23 跌穿 0 至 −4.15（权威）→ **p_LSQ2 由 +2.82 → −2.77 真实转负**。
3. **T1/T2 的 `p_BQ=−10.65` 是 stale-Q 放大的负压**（cell-centered Q[B] 切片不一致）；权威估算为 −2.77。恢复算子/磁场估计器把负压放大/量值改变，但**不改变「该 cell 真实负压」这一事实**。

**已证明（PROVEN）**
- 首负于 T1；T0 权威为正。
- 权威 T0→T2 恒等式 `ΔU5−ΔKE−ΔME_total = Δe_int` 闭合到 roundoff。
- `p_LSQ2(T2)=−2.768` 是真实负压；`p_BQ=−10.65` 为 stale-Q 放大。
- U5 保守（delta=0）；**CT face-B 更新本身非首个成因**（T1 已负）；**positivity 顺序非因**（rk_positivity 为 no-op，且负压出现在 T4 之前的 T1/T2）；**SSP-RK3 系数非因**（stage1 rk_carry=0）。
- 消费节点：`ct_direct_state`（stage-sync Q 推导/原始量恢复）经 `POSITIVITY_STRICT` 报 cells=1 中止。

**「未证明（NOT proven，仅假设，不作为结论）」**
- **边界/ghost**（inlet∩axis∩线圈拐角是否为低-β 种子 / 出流异常之源）：未证实。按纪律 7，step19 的 T4/T5 已转正、step20 因中止为 NaN，**不满足「T4/T5 仍负」的 A/B 触发条件，本报告不提出 periodic-ghost A/B**。
- **MPI**、**恢复算子**（B_Q/LSQ2/POINT6 差异）是否为根因：未证明，仅为负压放大/状态不一致的贡献假设；未做任何 MPI 变体或恢复算子对比作为主结论。

**对照说明**：未把任何非生产配置当作主结论；GPU 分支因脏树 CUDA 编译错误受阻（禁止为主结论），主结论基于同一物理配置的 CPU 复现（B/C/D/E）。

---

## 6. 文件 / 命令 / 退出码 / 日志

修改（仅默认关闭只读诊断）：
- `src/numerics/ct_local_energy_audit.jl` — CTLocalAuditStageBuf 增 t4/t5；snap!/first_neg/emit 支持 T4/T5。
- `src/time/structured_rk3_solver.jl` — `_ct_local_audit_t3!/t4!/stage_close!`；**T4 快照置于 `rk_positivity` 回调的整个 `@static if strict_ct_positivity && ct_mode` fallback 块之后、`StructuredTaskDone` 之前**（已修正此前误置于 fallback 之前）；stage-seed/step-end 取 T5 并 emit；`OPENCFD_CT_FIRST_VIOLATION` 首坏-cell 定位器；`state[:rk_stage]` 簿记（非数值）。
- `tests/test_phase1e_t4_order.jl` + `tests/runtests.jl` — 纯源序回归测试：断言 `_ct_local_audit_t4!` 位于 fallback 块闭合 `end` 之后、`StructuredTaskDone` 之前（11/11 通过）。
未改动：守恒方程、Riemann flux、CT face-B/edge-EMF、SSP-RK3 系数、positivity/fallback 生产行为、BC、MPI/ghost、mesh generator、split-field 生产算法；无局部 p/U5 修补；无回滚。

| 文件 | 命令要点 | 退出码 | 日志 |
|------|---------|--------|------|
| A GPU | `OPENCFD_DEVICE=cuda ... 5 ...` | 1（CUDA 编译错，未到物理） | `phase1e/phase1e_baseline_gpu.log` |
| B CPU | `OPENCFD_DEVICE=cpu ... 6 ...` | 0 | `phase1e/phase1e_baseline_cpu.log` |
| C 延长 | `... 150 --time 1e-6 ...` | 1（step20 RK1 ct_direct_state） | `phase1e/phase1e_ext150_run.log` |
| D 定位 | `OPENCFD_CT_FIRST_VIOLATION=on ... 25 ...` | 1 | `phase1e/phase1e_locator_run.log` |
| E 定点 | `..._AUDIT=on OPENCFD_CT_LOCAL_ENERGY_AUDIT_CELL=1,10,1 ... 25 ...` | 1 | `phase1e/phase1e_mishra_rootcause_cell1101.dat` |
| 验证 | `..._AUDIT=on ... 3 ...` | 0 | `phase1e/phase1e_t45_verify.dat` |

---

## 最终摘要（修正版）

- **位置/时间**：首个真实负压 cell = **lcell (1,10,1)**（inlet∩axis 拐角，邻近线圈）；**step=20，RK stage=1**；消费/检测节点 = **`ct_direct_state`**（stage-sync Q 推导/原始量恢复），经 `POSITIVITY_STRICT` 报 cells=1 中止。
- **首次转负 site = T1**（U5 散度/RK source 之后、本 stage CT face-B 更新之前）；T0 权威 p_LSQ2=+2.82（正）。
- **T1/T2 的 p_BQ=−10.65 是 stale-Q 放大的负压**；T2 的**权威** face-B/LSQ2 恢复为 **p_LSQ2=−2.768（真实负压，仍负）**。
- **权威能量账（T0→T2，p_LSQ2）**：`ΔU5=−19.877`、`ΔKE=+0.326`、`ΔME_total=−11.824`、`Δe_int=−8.379`，且 `ΔU5−ΔKE−ΔME_total = Δe_int`（闭合到 roundoff）。
- **权威总磁能并非常量**（`ΔME_total=−11.824`）。审计 `me_inc=−0.405` 仅是 recovered perturbation-b（|b|²/2μ0）的有限增量，与权威总磁能变化**不是同一状态定义/时间切片**，不能据此断言 `B0·Δb=+0.405` 或总磁能不变。
- **根因类别 = U5 六面能量通量与 CT 权威磁场更新不兼容（低-β 总能预算）**：极低 β cell（T0 e_int/ME_total≈0.002，p≈2.8 Pa）在 RK3 的 U5 六面通量/散度更新（ΔU5=−19.88，保守）与 CT 权威磁场更新（ΔME_total=−11.82）共同作用下，`e_int=U5−KE−ME_total` 由 +4.23 转负。
- **未证明**（仅假设）：边界/ghost（inlet∩axis∩线圈拐角为低-β 之源）、MPI、恢复算子（B_Q/LSQ2/POINT6 差异）是否为根因——不作为结论；按纪律 7 不提出 periodic-ghost A/B（step19 T4/T5 已转正，step20 因中止为 NaN，不满足「T4/T5 仍负」触发条件）。
