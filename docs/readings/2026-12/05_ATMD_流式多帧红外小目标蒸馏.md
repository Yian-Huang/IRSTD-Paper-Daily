# 05 · 非对称时间调制蒸馏：流式多帧红外小目标检测 / Asymmetric Temporal Modulation Distillation for Streaming Multi-Frame Infrared Small Target Detection

> **arXiv**：2612.10663v4（2026-12-11；原文版权行标注 AAAI 2027）｜**代码**：<https://github.com/timereader1/TGSMNet-ATMD>
> **作者**：Xiang Zhou, Ruojing Li, Yingqian Wang, Xin Zhang, Xinyi Ying*, Huaiyu Chen*, Jun Chen*（*通讯）
> **单位**：National University of Defense Technology（国防科技大学），Changsha, China（中国长沙）
> **一句话**：把“窗口级非因果教师”的时间判别力，经同一套 TSFiLM 尺度–偏移调制接口定向蒸馏给“逐帧因果流式学生”，学生仅 0.266M 参数、0.73 GFLOPs、347.85 FPS，三个数据集上 AUC 与教师差距 ≤0.42 点。

> **Abstract（原文照录）**：Multi-frame infrared small target (MIRST) detection requires both effective use of temporal evidence to distinguish dim targets from dynamic clutter and efficient frame-wise inference for practical deployment. Temporal-window methods preserve fine-grained evidence but require multi-frame buffering and redundant computation over overlapping windows, whereas streaming detectors support efficient long-horizon modeling through one-pass processing and cached states but may attenuate weak target cues through recurrent compression. To bridge this accuracy–efficiency gap, we propose Asymmetric Temporal Modulation Distillation (ATMD), which transfers temporal discrimination from Temporal Guided Spatial Mamba Network (TGSMNet), a temporal-window teacher that converts window-level temporal evidence into spatial modulation, to TGSMNet-S, a lightweight streaming student that preserves the same spatial-recalibration mechanism through recurrent state updates. Despite their different temporal mechanisms, both models expose temporally generated scale–shift coefficients that form a functionally aligned distillation interface without architecture-specific feature matching. Through this interface, ATMD imposes teacher-relative directional constraints that penalize student coefficient deficits in target regions and excesses in background regions. Across three public MIRST benchmarks, TGSMNet achieves favorable target recovery and false-alarm trade-offs, while TGSMNet-S retains competitive detection using 73.4% fewer parameters and 75.7% fewer GFLOPs, with 6.9× the throughput and lower peak memory than its teacher.

## 1. 研究问题与动机

- **任务**：MIRST 要在红外序列中定位暗弱小目标，服务监视、预警与遥感。目标往往只占几个像素、单帧信杂比低，必须用连续帧的“持续存在”证据对抗传感器噪声、动态背景和结构化杂波，同时还要满足实用性所需的逐帧高效推理。
- **时窗范式的痛点**：联合处理连续帧，能保留输入窗内全部观测的细粒度时间证据；但信息覆盖受窗长限制，重叠窗推理对共享帧重复计算并需缓存多帧，带来额外计算与峰值显存。
- **流式范式的痛点**：每帧只处理一次，用当前观测加缓存历史状态（Ying et al. 2025），可高效建模长得多的因果历史；但递归压缩可能衰减弱目标线索。
- **蒸馏要回答的两问**：①迁什么——教师保留“逐帧分辨”的窗内证据，学生把因果历史压进递归状态，内部特征的时间语义可能不同，须找一个在两种时间机制下功能含义相同的量；②怎么迁——目标恢复要“补不足”，杂波抑制要“压过量”，方向相反，不能盲目强制师生相等。
- **为什么现在**：S4/Mamba 的有限序列（双向、非因果）形式与递归（因果）形式同属一个建模族，天然可实例化窗口教师与流式学生；已有时间蒸馏假设相同或离线的 temporal access，尚未处理“非因果窗口教师→严格因果流式学生”的访问方式不对称。

## 2. 核心贡献

- **ATMD 框架**：首次把时间判别力从窗口教师 TGSMNet 迁到流式学生 TGSMNet-S，桥接两种时间访问范式，且不要求两者内部特征一致。
- **功能对齐接口**：两个模型在 S4/S8 都输出时间生成的 scale–shift 系数 $(\alpha,\beta)$，对同一仿射重标定起作用，因此可直接比较，无需架构特定的特征匹配。
- **定向约束**：只惩罚学生前景系数“低于”教师、背景系数“高于”教师；再用背景单侧的预测级约束压制残余杂波。
- **结果**：三个公开 MIRST 基准；教师取得“目标恢复/虚警”的良好折中，学生以少 73.4% 参数、少 75.7% GFLOPs、6.9× 吞吐、更低峰值显存保持有竞争力的检测。

## 3. 方法

### 3.1 总体流程（训练 vs 推理）

- 两阶段训练：先仅用 GT 训练 TGSMNet（40 epoch）并冻结；再在 GT + ATMD 联合监督下训练 TGSMNet-S（120 epoch）。教师走时间窗，学生把同一序列逐帧喂入。
- 监督信号有两级：S4/S8 的调制系数（ATMD）与输出预测（GT 分支 + 背景单侧蒸馏）。GT 同时提供前景/背景掩码。
- 推理时教师与所有蒸馏分支全部丢弃；TGSMNet-S 单模型逐帧处理、维护跨帧持久状态，不缓存多帧输入，也不做重叠窗重复计算。

### 3.2 教师 TGSMNet：窗口时间证据 → 空间调制

- 在 S4（1/4 分辨率）与 S8（1/8 分辨率）阶段，特征分别进入时间分支与空间分支。
- 时间分支用**双向时间 Mamba**，在每个空间位置聚合整个输入窗的观测（非因果）；空间分支用空间 Mamba 建模帧内响应，输出响应张量 $S$。
- 时间分支输出被投影为时间条件化的空间 FiLM（TSFiLM）系数 $(\alpha,\beta)$，再对 $S$ 做重标定：
  $$\mathcal{R}(S;\alpha,\beta)=S\odot\big(1+\tanh(\alpha)\big)+\beta$$
  尺度因子有界于 $(0,2)$，$\alpha=0$ 时等于 1，是以 1 为中心的恒等路径，不出现符号翻转或无界放大。拼接/相加会混淆“时间决定在哪、多强地重标定”与“保留局部响应结构”两种角色，TSFiLM 则把时间证据显式暴露为空间重标定信号。
- 随后由 inverted-residual 卷积前馈网络（IRFFN）做局部细化，再输出投影。

### 3.3 学生 TGSMNet-S：递归状态复用同一调制接口

- 每个阶段用**递归 Mamba** 对当前帧特征做逐位置状态更新；状态衰减固定 $d=0.98$（所有基准相同），状态随每帧到达而更新，输出被投影为“帧特定”的 $(\alpha,\beta)$。
- 空间侧是带 ReLU6 的轻量 depthwise 路径，之后用与教师相同的仿射算子重标定；学生缓存按场景维护、在场景边界重置，因此教师窗口并不限制学生的全场景因果历史。
- 被调制的 S4 特征送入 S8 编码器；解码器再把被调制的 S8 响应与 S4、S2、全分辨率编码器特征依次融合。于是 S4/S8 系数张量与教师具有相同功能角色，但部署时避免了重叠窗推理与空间序列建模。

### 3.4 蒸馏接口与 ATMD 目标函数

- 两模型内部特征与空间响应不同，ATMD **不假设**特征相同或通道语义等价；只利用“对应阶段参数化同一仿射重标定”的系数：$Q^{(k)}_m=[\alpha^{(k)}_m;\beta^{(k)}_m]$，$m\in\{t,s\}$，$k\in\{4,8\}$；对应阶段通道维度一致，可直接比较。
- 前景只罚**不足**、背景只罚**过量**（$[x]_+=\max(x,0)$；$N_k$ 为阶段 $k$ 系数元素数，掩码缩放到各阶段并广播）：
  $$\mathcal{L}^{fg}_{mod}=\sum_{k\in\{4,8\}}\frac{1}{N_k}\big\|M_{fg}\odot[Q^{(k)}_t-Q^{(k)}_s]_+\big\|_2^2$$
  $$\mathcal{L}^{bg}_{mod}=\sum_{k\in\{4,8\}}\frac{1}{N_k}\big\|M_{bg}\odot[Q^{(k)}_s-Q^{(k)}_t]_+\big\|_2^2$$
- 预测级只约束背景：$P_s,P_t$ 为 sigmoid 概率图，$N$ 为预测元素数：
  $$\mathcal{L}_{pred}=\frac{1}{N}\big\|M_{bg}\odot[P_s-P_t]_+\big\|_2^2$$
- 学生总目标（$\mathcal{L}_{mod}=\lambda_{fg}\mathcal{L}^{fg}_{mod}+\lambda_{bg}\mathcal{L}^{bg}_{mod}$；$\lambda_{fg}=500,\ \lambda_{bg}=10,\ \lambda_{pred}=2$）：
  $$\mathcal{L}_{student}=\mathcal{L}^{GT}_{student}+\mathcal{L}_{mod}+\lambda_{pred}\mathcal{L}_{pred}$$
- 为何方向性有依据：学生 ReLU6 路径保证 $S_s\ge 0$，固定 $S_s$ 时 $\partial \mathcal{R}/\partial \alpha=S_s\,\mathrm{sech}^2(\alpha)\ge 0$、$\partial \mathcal{R}/\partial \beta=1>0$，故前景下界主要守住目标对比度（$\alpha$），背景上界主要抑制杂波偏置（$\beta$）。这些是重标定前系数上的单侧正则，不是对最终响应的硬保证（最终响应还依赖 $S$）。
- 预测级前景修正被关闭，前景指导只保留在调制层；因为前景已受 GT 掩码与调制约束监督。

**参数速查**

| 符号 | 含义 |
|---|---|
| $k\in\{4,8\}$ | 发生蒸馏的 S4/S8 分辨率阶段 |
| $Q^{(k)}_m=[\alpha^{(k)}_m;\beta^{(k)}_m]$ | 模型 $m$ 的尺度–偏移系数张量（通道拼接） |
| $S$ | 空间分支响应张量；学生 ReLU6 后 $S_s\ge0$ |
| $M_{fg},M_{bg}=1-M_{fg}$ | 前景/背景掩码，按阶段缩放并广播到通道 |
| $N_k$ / $N$ | 阶段 $k$ 系数元素数 / 预测元素数 |
| $d=0.98$ | 学生递归状态衰减，所有基准固定 |
| $P_s,P_t$ | 学生/教师经 sigmoid 的预测概率图 |
| $\lambda_{fg},\lambda_{bg},\lambda_{pred}$ | 500、10、2 |

## 4. 实验

### 4.1 数据、指标与实现

- **数据集**：IRSatVideo-LEO（Ying et al. 2025）、NUDT-MIRSDT-HiNo（Li et al. 2026）、TSIRMT（Huang et al. 2024），均用官方划分；训练用 24 帧 clip，前两个数据集 256×256 裁剪，TSIRMT 原帧 200×150、用 128×128 裁剪。
- **指标**：默认阈值 0.5 下的目标级检测概率 $P_d$、每像素虚警数 $F_a$，以及阈值扫描 $P_d$–$F_a$ 曲线的 AUC；$P_d$/AUC 单位 $10^{-2}$、$F_a$ 单位 $10^{-5}$，统计在全分辨率帧上（前两个基准 pad 到 32 的倍数，TSIRMT pad 到 8）。参数/GFLOPs/FPS 按 DeepPro 协议在同一工作站、256×256、每输出帧测。
- **实现**：教师 40 epoch、学生 120 epoch；AdamW，batch 6，余弦退火学习率初值分别 $5\times10^{-4}$ 与 $3\times10^{-4}$；单张 NVIDIA RTX 3090 Ti。表 3 的学生变体按 best-mIoU checkpoint 选模，$d$ 固定 0.98。

### 4.2 主结果
表 1（关键行；$P_d$/AUC ×$10^{-2}$，$F_a$ ×$10^{-5}$；参数量 M、GFLOPs、FPS）

| 方法 | LEO $P_d$/$F_a$/AUC | HiNo $P_d$/$F_a$/AUC | TSIRMT $P_d$/$F_a$/AUC | 参数↓ | GFLOPs↓ | FPS↑ |
|---|---|---|---|---|---|---|
| STDMANet | 93.92 / 1.38 / 99.07 | 51.65 / 1.95 / 87.66 | 45.45 / 692.20 / 89.72 | 47.518 | 95.54 | 21.54 |
| ResU+DTUM | 87.00 / 1.59 / 95.79 | 43.90 / 4.86 / 94.13 | 94.04 / 1297.02 / 97.13 | 1.193 | 6.28 | 152.93 |
| ResU+RFR | 91.70 / 2.07 / 97.55 | 55.64 / 111.23 / 86.55 | 77.94 / 139.35 / 93.67 | 4.096 | 9.43 | 160.28 |
| DeepPro | 93.32 / 104.27 / 99.45 | 58.82 / 1.66 / 96.38 | 75.05 / 418.21 / 94.13 | 0.197 | 1.01 | 242.68 |
| **TGSMNet（教师）** | 96.43 / 0.04 / 98.52 | 64.34 / 1.09 / 95.49 | 91.37 / 34.25 / 98.94 | 1.001 | 3.00 | 50.21 |
| **TGSMNet-S（学生）** | 94.25 / 0.16 / 98.68 | 63.04 / 1.75 / 95.07 | 86.95 / 46.52 / 98.84 | 0.266 | 0.73 | 347.85 |

- **教师是“工作点平衡”而非全指标碾压**：LEO、HiNo 的默认阈值 $P_d$ 与 $F_a$ 双最佳；但 LEO AUC 前三为 DeepPro 99.45、DQAligner 99.16、STDMANet 99.07，教师的 98.52 并不领先。DeepPro 的 LEO AUC 更高但 $F_a$ 达 104.27；ResU+DTUM 的 TSIRMT $P_d$ 更高（94.04）但 $F_a$ 达 1297.02。作者明确以在线预警的可用性（高召回但杂波多无用）而非单一指标论优劣。
- **学生保留了大部分判别力**：LEO/HiNo 上 $P_d$ 较教师差 2.18 / 1.30 点，三数据集 AUC 差距均 ≤0.42 点；TSIRMT 上 $P_d$ 低 4.42 点、AUC 低 0.10 点、$F_a$ 高 $12.27\times10^{-5}$，但 AUC 仍为全场第二、$F_a$ 为 MIRST 方法中第二低（46.52，仅高于教师 34.25）。
- **效率**：学生参数量为教师的 26.6%、GFLOPs 为 24.3%，256×256 下快 6.9×；相对递归式 ResU+RFR 参数少 93.5%、GFLOPs 少 92.3%、快 2.17×，且三个数据集的三项指标全面更优。相对 DeepPro，学生参数略多（0.266M vs 0.197M）但 GFLOPs 少 27.7%、快 43.3%，三个数据集 $P_d$ 均更高、LEO 与 TSIRMT 的 $F_a$ 大幅更低；DeepPro 在 LEO/HiNo 的 AUC 仍更高，学生 TSIRMT AUC 高 4.71 点。
- **补充对比**：在相同协议下，SSTNet 三数据集 AUC 为 75.45/90.40/97.62，MoPKL 为 32.90/80.97/38.34，均低于学生的 98.68/95.07/98.84；两者默认阈值 0.5 时部分划分预测为空，降阈值到 0.001/0.01 后仍是更低 $P_d$、更高 $F_a$。（$F_a$ 指标越低越好。）

### 4.3 消融

表 2 教师 TGSM 组件与融合策略消融（IRSatVideo-LEO；教师完整版 96.43 / 0.04 / 98.52）

| 变体 | $P_d$ | $F_a$ | AUC |
|---|---|---|---|
| w/o TGSM | 80.01 | 2.14 | 90.72 |
| Temporal only | 95.47 | 2.69 | 99.31 |
| Spatial only | 81.50 | 4.28 | 98.28 |
| w/o IRFFN | 91.03 | 0.21 | 95.27 |
| Concat fusion | 90.84 | 1.30 | 96.38 |
| Add fusion | 94.15 | 0.15 | 98.29 |
| Standard FiLM | 92.94 | 0.15 | 96.78 |
| **TGSMNet** | **96.43** | **0.04** | **98.52** |

- 无 TGSM 使 $P_d$/AUC 降 16.42/7.80 点；仅时间分支 AUC 99.31 最高，但 $F_a=2.69$ 是完整版 0.04 的约 67 倍——**只看 AUC 会严重误判**；仅空间分支 $P_d$ 降 14.93 点；去 IRFFN $P_d$ 降 5.40 点。Concat、Add、标准 FiLM 均无法同时达到完整工作点，说明“时间引导 + 有界 TSFiLM + IRFFN 细化”互补。

表 3 蒸馏策略对比与 ATMD 方向性、前景/背景约束消融（IRSatVideo-LEO）

| 变体 | $P_d$ | $F_a$ | AUC |
|---|---|---|---|
| Student baseline（无 KD） | 92.24 | 1.05 | 94.92 |
| Logit KD | 92.85 | 0.44 | 95.27 |
| Attention KD | 92.81 | 0.74 | 95.16 |
| CWD | 91.91 | 0.49 | 96.99 |
| MGD | 92.56 | 0.66 | 97.10 |
| HeteroAKD | 93.37 | 1.14 | 98.25 |
| Symmetric KD | 91.42 | 3.02 | 97.98 |
| Exact symmetric | 91.96 | 2.33 | 97.72 |
| Directional FG + symmetric BG | 93.32 | 1.69 | 97.53 |
| Symmetric FG + directional BG | 89.71 | 5.72 | 98.61 |
| w/o FG constraint | 89.02 | 4.31 | 98.13 |
| w/o BG constraint | 91.71 | 2.97 | 97.58 |
| **ATMD（TGSMNet-S）** | **94.25** | **0.16** | **98.68** |

- 通用 KD 只带来有限工作点改善，最强的 HeteroAKD 为 93.37/1.14/98.25；ATMD 较其 $P_d$ +0.88、AUC +0.43，$F_a$ 从 1.14 降到 0.16。特征 MSE（91.58/1.33/94.54）与调制 MSE（90.58/0.45/94.08）甚至不如基线；对称 KD 的 AUC 到 97.98，但 $F_a=3.02$。**“迁什么”与“怎么迁”缺一不可。**
- 方向性消融：完整版之外，Exact symmetric 为 91.96/2.33/97.72；去掉 FG 约束 89.02/4.31/98.13，去掉 BG 约束 91.71/2.97/97.58；只把一侧做成方向性（93.32/1.69/97.53 或 89.71/5.72/98.61）均无法复现完整版，验证前景补不足、背景压过量需同时成立。
- 监督位置（表 4 上）：Final only 92.98/0.56/95.07，S4 only 93.24/0.89/95.28，S8 only 91.57/0.85/94.18，S4+S8 92.62/1.41/95.11，Final+S4 94.03/0.88/95.96，Final+S8 90.28/0.50/93.70，仅完整 ATMD 94.25/0.16/98.68 三指标同时最优。组合非单调，说明中间层 S4/S8 调制与输出层控制必须协同。
- 预测级前景/背景（表 4 下）：FG only 88.52/0.64/95.57，FG+BG 89.95/0.60/94.89，BG only（即完整 ATMD）94.25/0.16/98.68；前景已被 GT 掩码和调制约束监督，再在预测级加前景反而有害。
- 鲁棒性：NUDT-MIRSDT-HiNo 上 ATMD 把无 KD 的 58.94/2.12/93.68 提升到 63.04/1.75/95.07；IRSatVideo-LEO 种子 42–44 的 AUC 为 98.68/98.13/98.80（$98.54\pm0.36$），每个种子均高于 HeteroAKD 的 98.25/97.96/98.41（$98.21\pm0.23$）；零样本跨数据集 HiNo→TSIRMT 教师/学生 AUC 为 91.15/88.37，TSIRMT→HiNo 为 87.42/82.82，差距保持 2.8–4.6 点。

## 5. 结论、局限与可迁移点

- **作者结论**：TGSMNet 把细粒度窗级时间证据转成有界空间调制，TGSMNet-S 通过递归状态更新保留同一重标定接口；ATMD 用教师相对的方向性约束迁移调制行为而非直接模仿特征，学生以 0.27M 参数、0.73 GFLOPs、347.85 FPS 保持有竞争力的检测。
- **作者自述局限**：评测仅聚焦成对的 Mamba 模型；把 ATMD 扩展到更广的 backbone 与任务留作未来工作。
- **接口强绑定**：需要 S4/S8 同角色、同通道维度的系数，所谓异构只覆盖“时间访问方式”，跨空间 backbone 的异构性未验证。
- **递归超参与场景代价**：$d=0.98$ 在所有基准固定，没有敏感性实验；TSIRMT 上学生 $P_d$ 降 4.42 点、$F_a$ 升 $12.27\times10^{-5}$，原文归因于强噪声与标注不够精确，弱目标更模糊。
- **评测覆盖**：主要消融只在 IRSatVideo-LEO、单种子；多种子仅 42–44 的主结果。FPS/显存按每输出帧 256×256 报告（图 5 给分辨率趋势），未给端到端流式时延、抖动、边缘设备表现与教师训练成本；两阶段 24 帧 clip 训练开销未量化。
- **掩码与激活依赖**：方向性损失依赖 GT 前景掩码，掩码要缩放到 S8，几个像素的小目标边界本身模糊；且 $\alpha/\beta$ 的符号解释依赖学生 ReLU6 保证 $S_s\ge0$，换激活需重新分析。
- **可迁移点**：①“功能对齐接口 + 定向约束”的蒸馏范式可搬到其他“离线窗口→在线流式”场景（视频分割、医学视频病灶、SAR/事件相机运动目标）；②面向召回/精确率不对称的 dense 任务，用单侧 KD 替代对称匹配；③TSFiLM 的有界 $(0,2)$ 尺度与恒等中心可作时间–空间融合的稳定条件化模块；④评测应并报 $P_d$/$F_a$/AUC 与参数量/GFLOPs/FPS/峰值显存，并警惕 AUC 与默认阈值工作点的结论冲突（如 Temporal only 的 AUC 最高但 $F_a$ 最差）；⑤流式状态按场景维护、场景边界重置，是长时流式部署的工程要点。

## 6. 引用

```bibtex
@article{zhou2026atmd,
  title   = {Asymmetric Temporal Modulation Distillation for Streaming Multi-Frame Infrared Small Target Detection},
  author  = {Zhou, Xiang and Li, Ruojing and Wang, Yingqian and Zhang, Xin and Ying, Xinyi and Chen, Huaiyu and Chen, Jun},
  journal = {arXiv preprint arXiv:2612.10663},
  year    = {2026},
  note    = {v4, 2026-12-11; code: https://github.com/timereader1/TGSMNet-ATMD}
}
```
