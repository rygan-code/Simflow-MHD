# SRHD 独立 Riemann 基准

本目录测试平直时空 gamma-law 法向流。生产解使用 HLL、MUSCL、SSP-RK3；
参考解独立实现解析波曲线和数值求根/求积，不使用生产状态恢复或数值面通量。
这里“精确解”指 Riemann 问题的解析波系，计算仍受浮点数及求根/求积容差限制。

## 运行

在独立开发 worktree 根目录：

```powershell
julia --startup-file=no --project=. tests/runtests.jl test_relativistic_riemann.jl
julia --startup-file=no --project=. Benchmark/RELATIVISTIC_RIEMANN/run.jl 80 160 320
julia --startup-file=no --project=. Benchmark/RELATIVISTIC_RIEMANN/run.jl 320 640 1280
```

入口只向标准输出打印 CSV，不创建结果文件、不改配置。
列包含算例、格数、接受/拒绝步数、`D/Sx/tau` 的绝对 L1 误差、D 相对 L1 误差和守恒残差。
网格均匀覆盖 `[0,1]`，间断在 `x=0.5`，格数必须为不小于 20 的偶数，保证初始间断落在面上。
全部算例使用 `gamma=5/3`、`t=0.4`、外推边界，波前尚未到达边界。
初始横向速度均为零。

| 名称 | 左侧 `(rho,vx,p)` | 右侧 `(rho,vx,p)` | 波系 |
| --- | --- | --- | --- |
| mild_blast | `(10,0,40/3)` | `(1,0,1e-6)` | 稀疏波、接触、激波 |
| strong_blast | `(1,0,1000)` | `(1,0,0.01)` | 稀疏波、接触、激波 |
| two_shocks | `(1,0.5,0.1)` | `(1,-0.5,0.1)` | 两侧激波 |
| two_rarefactions | `(1,-0.2,1)` | `(1,0.2,1)` | 两侧稀疏波 |

## 参考解逻辑

代码位于 `tests/reference/relativistic/`：

- `SRHDExactRiemann.jl`：验证输入，匹配左右波曲线，二分求星区压力，使两侧速度相等。
- `wave_curves.jl`：激波用 Taub 绝热线与质量通量求后态和波速；稀疏波保持
  `p/rho^gamma` 与相对论 Riemann 不变量，通过 rapidity 加减避免经典速度叠加。
- `sampling.jl`：按 `xi=(x-x0)/t` 识别波区，扇内求解 `lambda(Q)=xi`；
  在所有波头、波尾和接触位置处分段，再对守恒量作 Gauss–Legendre 求积。

测试先验证激波的 `F_star-F_initial = V_shock*(U_star-U_initial)`、Taub 条件、
熵增加、稀疏波不变量与自相似微分方程，再比较数值解。
8/16 点求积交叉检查、分片精确接触、反射对称性及全局精确守恒共同约束参考结果。
零横向速度是参考算法的限制，不是生产 SRHD 状态布局的限制；
非零横向速度与形成真空的数据明确拒绝，不静默给出错误答案。

## 误差约定

有限体积保存的是守恒单元平均，故比较量为：

```text
U_exact[cell] = integral_cell U_exact(x,t) dx / dx
absolute_L1[component] = sum_cell |U_num[cell]-U_exact[cell]| dx
relative_L1[component] = absolute_L1 / sum_cell |U_exact[cell]| dx
conservation = final_integral - initial_integral - boundary_exchange
```

本域长度为一，入口中的 `/cells` 即为 `dx`。分母为零时输出绝对误差，不除以零。
不将精确中心点原始量与数值守恒单元平均混用，不把间断解误差下降称为光滑二阶收敛。

## 2026-09-12 CPU / Float64 实测

环境：Julia 1.12.1，独立 `codex/relativistic-hydro` worktree，基于 `67be279` 的未提交扩展。
以下数值由本实现计算，不声称是从论文中核对过的数值表。

| 算例 | 格数 | D 绝对 L1 误差 |
| --- | --- | --- |
| mild_blast | 80 → 160 | `0.146118 → 0.0903954` |
| two_shocks | 80 → 160 | `0.0207677 → 0.0125946` |
| two_rarefactions | 80 → 160 | `0.00656520 → 0.00358537` |
| strong_blast | 320 → 640 → 1280 | `0.406916 → 0.281003 → 0.175651` |

四类回归对 `D/Sx/tau` 各自要求加密后误差至少下降 10%，并检查到达指定时间和
边界预算修正后的守恒残差小于 `1e-9`。强爆炸回归使用 320/640 格，其余使用 80/160 格。

**强爆炸仍是精度限制，不是已经解决的问题。**
该例精确星区压力约 `18.59707868`、接触速度约 `0.96040961`、右激波速度约 `0.98680425`。
压缩层宽 `(V_shock-v_contact)*t ≈ 0.0105579`，80/160 格分别只有约 0.845/1.689 个单元；
80→160 格的 D 误差仅下降约 4%，不满足上述加密条件，不能放宽断言掩盖欠分辨。
320/640/1280 格逐步改善，但 1280 格的 D 相对 L1 仍约 17.6%；
原始密度峰值约 `9.68147`，精确星区密度约 `10.41558`。
这说明求解器具有当前测试范围内的收敛趋势，并非强激波已经达到生产精度。

## 公式来源与后续范围

- [Martí & Müller, Analytical solution of the Riemann problem in relativistic hydrodynamics](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/abs/analytical-solution-of-the-riemann-problem-in-relativistic-hydrodynamics/ACFB60CD3557DF2AF8AFF6B72D8B03A4)
- [作者提供的相对论 Riemann 解说明](https://www.uv.es/astrorela/simulacionnumerica/node38.html)

横向速度 Riemann 解、极冷高速流参数扫描、更多 EOS、RMHD 波系和多维 CT 另行验收。
此基准不验证 GPU、MPI、多块几何或 GR 度规源项。
