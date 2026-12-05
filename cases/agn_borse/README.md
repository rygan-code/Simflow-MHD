# AGN Borse 型局部柱段基准

两种配置：HEL2 型螺旋场主案、UNI 轴向场对照。无需修改求解器核心。

## 运行

在仓库根目录启动（Julia 使用本仓库 project）：

```powershell
julia --startup-file=no --project=. cases/agn_borse/run.jl --model=hel2 --profile=smoke
julia --startup-file=no --project=. cases/agn_borse/run.jl --model=uni --profile=smoke
```

加 `--amplitude=0` 运行无扰动对照。`--validate-only` 检查配置但不推进；`--device=cuda` 请求 CUDA，默认 CPU。当前只支持单块、单 MPI rank；请勿用 mpirun 启动本算例。初始化和诊断使用主机数组，GPU 路径不等于全 GPU 诊断，尚需独立硬件验证。

| profile | 网格 | 终止时间 | 用途 |
| --- | --- | --- | --- |
| smoke（默认） | 16×16×8 | 0.002，4 步 | 初始化、推进和输出的启动检查；不解析剪切层 |
| pilot | 64×64×32 | 0.2 | 较细网格短时试算；仍不是收敛结果 |
| reference | 200×200×100 | 15 = 3.75 ta | 目标时段配置，尚需运行验证和更细分辨率对照 |

时间单位为 L*/V*，ta=4；smoke 使用固定 dt=0.0005，其余自适应 CFL=0.2。达到步数上限但未到终止时间会报错，不写完成标记。首次 Julia 编译可能需要数分钟，短算例总耗时主要是编译。

## 与论文的区别：不是严格复现

- 固定计算相似尺度 L*=1 m、ρ*=1 kg/m³、V*=1 m/s，所以 p*=1 Pa、B*=sqrt(μ0) Tesla、t*=1 s。此为数值相似模型，不是 AGN 真实 SI 尺度；所有输出按这组尺度解释。换回天体物理尺度需同时转换全部量。
- 采用静止环境，`vz=Uj/2[1+tanh((1-r)/0.1)]`，`Uj=1.26sqrt(5/3)`。明确将 1.26 定义为轴心声学马赫数，消除原文 V/2 与文字歧义。
- `δvr=δV exp[-(r-1)²/(16a²)] cosθ sin(πz)`，a=0.1、δV=0.01（或 0）；采用公式，因此指数包络宽度 4a=0.4，未采用原文不一致的 0.2。
- 横向零梯度边界，轴向周期；未声称对应 PLUTO reflective。零梯度也不等于无反射，需要延长横向域及无扰动检查来量化边界影响。
- CT + HLLD + PLM/SG07，Float64、绝热 γ=5/3、无黏性/电阻/强迫/滤波。与论文声明的 HLLC 方法不同。
- HEL2：Bz/sqrt(μ0)=0.25，Bφ/sqrt(μ0)=(r/0.5)/[1+(r/0.5)²]；p=1−0.5{1−[1+(r/0.5)²]⁻²}，ρ=1。UNI：仅保留相同 Bz，p=ρ=1。
- 面磁通由矢势离散环量初始化，Az=−sqrt(μ0)·0.25 log[1+(r/0.5)²]，另取 Ax=−sqrt(μ0)·0.125y、Ay=sqrt(μ0)·0.125x。

## 输出和分析

每次运行创建独立 `outputs/<model>-<profile>-<amplitude>-<timestamp>/`，保存扩展副本、参数 options.toml、requested_case.toml、求解器 effective_case.toml、HDF5/XDMF 场、diagnostics.csv 和完成后 completed.txt。输出目录不纳入版本控制。

smoke 每步诊断；pilot/reference 每 100 步及终点诊断，避免大网格逐步主机读回。可批量启动四个 smoke 并检查结果：

```powershell
julia --startup-file=no --project=. cases/agn_borse/verify_smoke.jl
python cases/agn_borse/check_smoke_outputs.py
```

CSV 包含最小密度/压力、质量、总能、横向/轴向动能、磁能、固定 r<1 区域的轴向动能流、全截面总能流的轴向平均、初始扰动形状的有符号投影及相对磁散度。

`seed_projection` 是固定形状投影，不是完整复数 m=1 模态范数；模式平移/相位变化也能改变它，不能直接对全部时段取对数拟合增长率。`fixed_core_axial_ke_flux` 使用 ρvz³/2，积分固定 r<1 截面后沿 z 平均；核心位移会使它减少，不等于跟随核心测得的真实损失。

横向为开放边界，总质量/能量变化包含边界通量；当前 CSV 未构成离散闭合收支。两案初始压力/磁能不同，总能流不能只比较绝对值。周期柱段没有注入/出口效率；不要从它直接声称长程传播保持。

本阶段不含被动标量。模态谱、随核心移动的截面积分、边界能量收支及完整修复计数分析属于后续诊断扩展；先以无扰动和短时推进结果决定是否进入较长运行。
