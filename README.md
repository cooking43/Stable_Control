# Stable_Control

**异步六杆执行器下的船载廊桥末端稳位与加速度控制**  
Closed-loop control of a vessel-mounted gangway with asynchronous Stewart-platform actuators.

目标是在廊桥接近固定风机入口、尚未接触时，降低桥端的三维加速度，同时保持位置精度。控制器每 50 ms 求解一次约束优化，按六根杆的指令到达时刻生成 10 组间隔 5 ms 的位置参考。离线校准同时考虑活动约束、历史命令、双极点伺服响应和实际桥端几何。

**证据范围**　船体升沉、横摇和纵摇来自公开实测记录。六杆、廊桥及传感噪声由仿真产生。以下结果不代表实船登靠测试、载人安全认证或实时控制器的最坏耗时保证。

![末段比较。水平轴为位置 RMS 变化，垂直轴为加速度 RMS 变化。绿色为同时改善，橙色为位置误差上升。](study/figs/confpairs.png)

## 1. 一分钟核对归档结果

在终端中运行以下命令。建议使用 64 位 Python 3.13，Windows 上可用 `py -3.13` 替代 `python`。

```bash
git clone https://github.com/cooking43/Stable_Control.git
cd Stable_Control
python -X utf8 study/reproduce.py audit
```

这一步只用 Python 标准库，克隆后可离线执行。它读取已提交的 CSV、模型和校验值，复核代码与系数摘要、记录配对、限幅、收缩常数及结果表。成功时会输出 `Counts, solver status, input limits and reported RMS changes verified.`。请勿使用 `python -O`，验证依赖断言。重新计算闭环轨迹请执行第 3 节。

## 2. 安装环境并试跑控制器

在仓库根目录创建独立环境。参考实验使用 Windows、Python 3.13.7，依赖版本见 [requirements.txt](study/requirements.txt)。

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

激活后在两种环境下运行相同命令。

```bash
python -m pip install --no-cache-dir -r study/requirements.txt
python -m pip check
python -X utf8 study/smoke.py
python -X utf8 study/src/published.py check
```

`pip check` 应报告 `No broken requirements found.`。安装时关闭缓存，避免依赖系统缓存目录的写入权限。

`smoke.py` 用合成运动和冻结权重运行两个域的单帧闭环，无须下载实测记录。`published.py check` 核对速度前馈 PID 公式及开源 pyadrc 0.6.1 的一阶自抗扰实现。[上游 wheel 与许可](research/robot_checks/)仅用于交叉核验。两项均不计入论文性能结果。

## 3. 用公开数据复现核心结果

```bash
python -X utf8 study/reproduce.py data
python -X utf8 study/replay.py --workers 2
```

- `data` 首次需联网，从发布方读取原始数据并核对 SHA-256，按工况生成 20 Hz 回放。已有文件会先校验再复用。若下载受限或文件更新，见[来源、单位和手工缓存说明](study/data/README.md)。
- `replay.py` 使用已发布的权重，重新仿真主要比较的 **27 条记录 × 2 个噪声种子 × 2 种方法**。脚本将 108 行输出写到 `runs/`，逐条对照归档结果，不覆盖原表。内存有限时可改用 `--workers 1`。首次试跑可加 `--records G01 H01`。
- 计分取每条记录的第 860–895 秒，前 5 秒即 855–860 秒为启动段。G03 在 859.5 秒结束，未参与本轮。每条先平均两个种子再按来源等权汇总。该留出方式考察同一批记录的新时段，不能代表新船或新航次。

### 应复现的固定参数结果

对照为同样使用 576 个修正系数、相同预测模型和控制权重的多变量预报控制器（MIMO）。`micro` 使用子步闭环灵敏度校准系数。以下均按 200 Hz 模拟轨迹计算。仪器原始采样率见第 5 节。

| 运动输入 | 位置 RMS，mm（MIMO → micro） | 加速度 RMS，m/s²（MIMO → micro） | 加速度降幅 | 两项同时达标 |
|---|---:|---:|---:|---:|
| G · 实船运动 | 3.628 → 3.597 | 2.097 → 1.901 | 9.32% | 6/6 |
| H · 水池船模 | 6.771 → 6.609 | 3.165 → 2.919 | 7.75% | 18/21 |

[原始评分](study/result/confirm.csv) · [逐记录比较](study/result/confirm_pairs.csv) · [分组汇总](study/result/confirm_summary.csv)。查看主比较时筛选 `scale=1.0`，其余倍率用于平滑权重敏感性分析。

复跑结束应显示 `G | joint improvements: 6/6` 和 `H | joint improvements: 18/21`。输出中百分比按新方法相对 MIMO 的变化量计算，负值代表指标下降。脚本同时检查每个种子的位置、加速度和倾角差值，任意绝对差达到 `1e-4`（以表中单位及度为准）时报告失败，并保留本次输出供复查。这个容差仅用于跨环境核对，性能比较的位置 RMS 容差为零。

**已知边界**　27 条记录的加速度均下降。H09、H18、H21 位置 RMS 增加，两组倾角 RMS 分别增加 4.22% 和 5.30%。[逐杆时延交替偏差 ±10 ms](study/data/micro_mismatch.md) 会明显放大位置误差。[1 ms 复核](study/data/refine.md)发现原采样网格的速度约束不能保证连续时刻不超限。[额外收紧试验](study/src/continuous.py)把两法命令限速都降到 0.899 m/s。该试验与上表分开报告。

## 4. 从原始数据开始训练和跑全套试验

建议使用另一个干净克隆。下列阶段会写回同名权重、缓存、结果表和图。使用默认设置时部分脚本会创建多达 13 个并行进程，批量校准需要较充足的内存。只核验主要结果可使用第 3 节。

```bash
python -X utf8 study/reproduce.py all
```

也可依次执行这些阶段，便于定位下载、训练或制图问题。

| 阶段 | 命令 | 产物或检查 |
|---|---|---|
| 生成回放 | `python -X utf8 study/reproduce.py data` | 28 组原始时标和重采样 CSV |
| 单速率训练 | `python -X utf8 study/reproduce.py train` | 预报器、灵敏度二次型和基线权重 |
| 参数验证 | `python -X utf8 study/reproduce.py validation` | 公开控制律自检和验证集扫描 |
| 闭环实验 | `python -X utf8 study/reproduce.py experiments` | 主比较、双极点校准、消融和压力试验 |
| 独立核查 | `python -X utf8 study/reproduce.py checks` | 几何、因果时序、优化与导数核验 |
| 生成图表 | `python -X utf8 study/reproduce.py figures` | 依赖训练缓存、回放和实验轨迹。显示中文需中文字体 |
| 结果核验 | `python -X utf8 study/reproduce.py audit` | 检查汇总、受控量和记录数 |

更换采样率、几何或数据后应重建缓存。不同系统的数值库可能影响求解器迭代和耗时。参考数值对应本仓库的采样、噪声、时段和几何参数。

## 5. 数据和方法

| 数据源 | 原始测量 | 用途与许可 |
|---|---|---|
| [NTNU Gunnerus 2023 波浪遮蔽试验](https://github.com/shiplab/gunnerus/tree/main/operational/wave-shielding-2023) | Seapath 船体运动约 2 Hz，7 个浪向 | 实船扰动回放，[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [河海大学系泊船模试验](https://doi.org/10.5281/zenodo.17435614) | 船模运动 50 Hz，21 个工况 | 水池扰动回放，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

原始文件从发布方获取。插值和双向滤波仅用于离线构造扰动，控制器只接收构造后的当前与历史量测。上采样没有增加实测带宽。数据许可、上游软件许可与本项目的授权范围分别适用。

| 从哪里开始读 | 文件 |
|---|---|
| 实验设计与时间划分 | [原方案](study/protocol.md) · [逐记录预算](study/extension.md) · [多速率核查](study/multirate.md) |
| 公式对应的实现 | [几何](study/src/geometry.py) · [伺服与队列](study/src/lifted.py) · [闭环求导](study/src/micro.py) · [预算求解](study/src/robust.py) |
| 单帧控制 | [使用示例与单位](study/data/live_micro.md) · [LiveMicro](study/src/live_micro.py) |
| 对照与边界 | [文献矩阵](study/literature/baselines.tsv) · [控制律移植](study/literature/published.md) · [平滑权重扫描](study/data/dense.md) · [噪声试验](study/data/micro_noise.md) |
| 实验诊断 | [采样率对照](study/data/intersample.md) · [内部消融](study/data/high_ablation.md) · [复算审核代码](study/proof/verify_micro.py) |

仓库提供研究和复现实验代码。原始测量、论文文稿、项目申请材料和本地开发缓存不随仓库发布。
