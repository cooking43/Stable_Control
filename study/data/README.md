# 公开实测船体运动数据与20 Hz离线回放

实船航次和物理模型试验均来自公开记录。**原始运动是真实测量，后接项目模型所得控制效果是离线仿真**。两者均未提供本项目登靠平台的闭环缸长、接触或人员转移记录。评价时应对两组分别统计，并保留各工况结果。

| 组别 | 测量场景 | 原始频率 | 原始样本数 | 回放样本数 | 使用范围 |
|---|---|---:|---:|---:|---|
| G01–G07 | 挪威 NTNU 的 R/V Gunnerus 实船，DP 定位、7种船首相对浪向 | 约2 Hz | 15,120 | 151,134 | 船体低频响应、不同浪向及慢偏置条件下的回放 |
| H01–H21 | 河海大学水池试验，5万载重吨级集装箱船的物理模型，21个泊位、波况、系缆组合 | 50 Hz | 944,998 | 378,000 | 设计范围外的高频输入压力测试 |

## 获取与手工缓存

默认运行 python -X utf8 study/reproduce.py data。下载中断后可重试，已下载的文件按哈希复用。若需在联网机器准备缓存，在该机器运行同一命令，将整个 study/data/raw/ 目录复制到目标机器对应位置，再执行 data。也可按 [prepare.py](prepare.py) 的 FILES 映射将各原始文件保存在 raw/ 下，另以 raw/zenodo.json 保存 [Zenodo 元数据](https://zenodo.org/api/records/17435614)。文件摘要变化时，请核对发布方版本，不要跳过校验。下文所列 raw、records、20Hz 文件均为本地生成文件。

## 读取和复算

[index.csv](index.csv) 一行对应一份原生记录和一份回放。相对本目录，文件位于 `records/<id>.csv` 与 `20Hz/<id>.csv`，例如 G01原生时标（`records/G01.csv`）、G01回放（`20Hz/G01.csv`）、H01原生时标（`records/H01.csv`）、H01回放（`20Hz/H01.csv`）。文件首行均为 `t_s,heave_m,roll_rad,pitch_rad`。时间相对工况内第一点。两个角度列都已从度转为弧度。保留绝对均值和静态倾斜，未按实验表现做幅度归一化、重排或筛选。

```python
from pathlib import Path
import numpy as np

f = Path("study/data/20Hz/G01.csv")
t, heave, roll, pitch = np.loadtxt(f, delimiter=",", skiprows=1).T
motion = np.column_stack([heave, roll, pitch])
assert np.allclose(np.diff(t), 0.05)
```

在项目根目录使用包含 NumPy 和 SciPy 的 Python 环境执行以下命令。依赖版本见 [requirements.txt](../requirements.txt)。

```powershell
python study/data/prepare.py
python study/data/audit.py
```

[prepare.py](prepare.py) 优先使用本地已保存的原始文件，缺失时从发布方补取。原文件按 SHA-256 核验。若 GitHub 主分支发生变化，脚本将拒绝用内容不同的版本覆盖本次记录。河海大学附件另按 Zenodo 发布的 MD5 核对，运动文件为 `0a571c0b9348c963eab8a6b0a085b103`，说明文件为 `20f019e08b0615dde7805163b1fa33eb`。CSV 的哈希、长度、采样间隔和全部列的有限性经 [audit.py](audit.py) 再检查。

## G 组测量及坐标

来源为 Ha, J. 与 Gaspar, H. M. 整理、NTNU 发布的 [Gunnerus Open Data Set](https://doi.org/10.5281/zenodo.22983657) 中的 [2023年波浪遮蔽实验](https://github.com/shiplab/gunnerus/tree/main/operational/wave-shielding-2023)。实验由 Wang, T.、Skulstad, R.、Holmeset, F. T.、Halse, K. H.、Hildre, H. P. 和 Zhang, H. 报道，见 [Ocean Engineering 320, 120189](https://doi.org/10.1016/j.oceaneng.2024.120189)。数据按 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 授权，用于非商业研究，须保留署名和变更说明。论文自身的 CC BY 许可不替代数据条款。

* 按源说明（`raw/README.md`），船长36.25 m、型宽9.6 m、吃水2.7 m、排水量543.79 t。地点在挪威 Ålesund 以西的 Breisundet。数据时间为2023-10-31 10:00–12:10 UTC。源说明指出论文文字日期和数据相差一天，本处理按实测文件日期。
* 从 Kongsberg Seapath 船体测量（`raw/seapath_2hz.csv.gz`） 读取三个同步通道。50 Hz 高速数据属于波浪浮标，不能作为船体姿态使用。按 cases.csv（`raw/cases.csv`） 对应的 case 列分开七段，排除 case=0 的转向部分。每段约860–1520 s，相对第一列波浪的七个角度从90°至180°间隔15°。每段实测步长0.491–0.502 s，原生文件保留该时间抖动。
* channels.csv（`raw/channels.csv`） 给定升沉向下为正、横摇左舷升高为正、纵摇船首升高为正。为配合右手坐标 x 向前、y 向左舷、z 向上，使用 `heave = −heave_down_m`、`roll = roll_deg × π/180`、`pitch = −pitch_deg × π/180`。这里统一通道方向。没有推定 Seapath 参考点就是本项目运维船重心，也没有虚构杆臂修正。
* 每段实际时间戳内用分段保形三次插值 PCHIP 离线构造0.05 s间隔的回放，时间不超过最后一条实测。2 Hz 原始信息带宽不增加。插值使用相邻后续点，只用于生成事先固定的外部扰动。不能把插值样本当成高频独立测量，也不能据此评价真实2 Hz传感器的在线预测精度或插值时延。特别是0.5 s内的预测可能利用插值的平滑特征。

## H 组水池与处理边界

来源为 Zhang, W.、Chen, G.、Yan, S.、Zhu, Y. 和 Zheng, J. 发布的[河海大学物模试验数据 v1](https://doi.org/10.5281/zenodo.17435614)，对应[系泊系统动力学实验论文](https://doi.org/10.1016/j.oceaneng.2025.123616)。该数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可，见元数据快照（`raw/zenodo.json`）。本次仅下载船体运动工作簿（`raw/motion.xlsx`）及原始说明（`raw/description.pdf`），未使用缆绳力文件。

* 按原工作簿顺序，H01–H09 为 D 泊位 T1–T9、A 型缆，H10–H12 和 H13–H15 分别为 B、C 泊位 T7–T9、A 型缆。H16–H18 和 H19–H21 是 D 泊位 T3、T6、T8，分别对应 B、C 型缆。工作表名可在 index.csv 中逐项对照。
* 原始列为 Sway、Surge、Heave、Roll、Pitch、Yaw。保留原测量文件，并抽取第3至第5列。H09与H16各有44,999点，其余各45,000点。因原表无单独时间列，按发布者给出的50 Hz生成相对时标。未补点，无法根据原文档判断有没有缺失的中间时刻。各段长度约900 s。
* 说明给出平移以米、转动以度记录。公开说明和可核论文节选没有充分交代输出是否按原型尺度换算或转动的具体正方向，因此保留其原符号和单位定义，仅把两个角度转为弧度。未将H组解释为目标船在海上的真实幅度、周期或浪级，也未按臆测比例换算。跨测站使用时应复核坐标。
* 各段独立调用 `resample_poly(y, 2, 5, axis=0, window=("kaiser",5.), padtype="line")` 做抗混叠低通和有理重采样。输出每段18,000点。居中 FIR 仅用于离线准备扰动，模型输入应始终截断于当前决策步。作实时部署评估还要加入测量滤波群延迟。

## 进入控制器前的处理

[policy.load](../src/policy.py) 的标准路径对实船输入直接读取原时标并使用三次样条，对船模输入读取上述 20 Hz 文件后再做 1 Hz 双向低通。替代重构试验使用 G 的 PCHIP 和 H 的无额外低通版本。每条记录使用前 60 秒去均值。

## 质量、重复性与分组

index.csv 中的均值和总体标准差用原生记录计算，单位 m 或 rad。主频由120 s分段的 Welch 功率谱在去掉0 Hz后找最大值，G 组按名义2 Hz近似。频率代表船体测量通道的主峰，不等同于入射波谱峰。

| 组别 | 升沉标准差 m | 横摇标准差 ° | 纵摇标准差 ° | 升沉谱主峰 Hz |
|---|---:|---:|---:|---:|
| G | 0.128–0.147 | 1.041–2.792 | 0.469–0.760 | 0.117–0.142 |
| H | 0.078–0.225 | 0.251–0.494 | 0.061–0.123 | 0.417–0.550 |

[质量表](quality.csv)包括各通道标准差相对变动、时间间隔和回放绝对峰值。对28条记录的84个通道，回放相对原生记录的标准差最大变化约0.358%。这一检查无法证明能还原原始带宽之外的冲击。

[工况间相关性](dependence.csv)以20 Hz升沉回放做筛查。逐对截取共同长度，分别去均值并除以总体标准差。固定分母为共同长度，计算±20 s滞后内的最大绝对互相关。H16与H17在−12.45 s处达0.945，尽管零滞后只有0.068。由此发现不同试验表中含有相近波形，尚不能据此判定其造波种子。七个G工况也来自同一条船和同一航次。

**推荐报告28个工况分组的配对差值和两组分别的描述统计。** 不把每帧、同一数据切片或重加噪声后的版本当成独立海试。若需要训练，应整组留出，避免同一航次或高相关试验分别进入训练和测试。两个来源的许可不同，发布包含G组的二次数据前应核对非商业使用条件。
