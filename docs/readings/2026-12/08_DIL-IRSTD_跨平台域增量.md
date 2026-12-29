# 08 · 跨平台域增量红外小目标检测：域变异通道去相关 / Rethinking Domain-Incremental Learning for IRSTD: A Cross-Platform Domain-Variant Channel Decorrelation Method

> **arXiv**：2612.38237（2026-12-23；版权页标注 AAAI 2027）｜**代码**：https://github.com/ArsenalWYJ/CP-DIL
> **作者**：Yuji Wang, Ruojing Li, Xiangqian Liu, Rixiang Ni, Zhengxing Long, Yan Zhang, Boyang Li*, Hao Chang*（*通讯作者）
> **单位**：National University of Defense Technology（国防科技大学，中国；首页仅写校名、未写城市，邮箱 @nudt.edu.cn）
> **一句话**：首次定义“跨平台域增量学习（CP-DIL）”，用“复杂度引导域感知回放 CDAR + 目标感知域变异通道去相关 T-DVCD”在陆/空/天基平台间连续学习，自建 4,290 图 benchmark 上三种到达顺序相对微调均明显降低遗忘（顺序 I：FOR 3.88% vs Active-DDC 6.08%，Avg.F1 76.37%）。

> **Abstract（原文照录）**：Infrared small target detection (IRSTD) methods have achieved impressive performance, but existing models often suffer from severe catastrophic forgetting and performance degradation when transferred to emerging domains (e.g., from air-based to space-based platforms). To address these challenges, we define the Cross-Platform Domain-Incremental Learning (CP-DIL) task. Unlike conventional dataset-level incremental learning, the intrinsic difficulty of CP-DIL lies in domain gaps induced by platform-inherent discrepancies—such as sensors, wavebands, and observation geometries—rather than nominal distribution shifts between benchmarks.
>
> Therefore, we propose a novel Cross-Platform Domain-Variant Channel Decorrelation method for IRSTD. Specifically, we first design a Complexity-Guided Domain-Aware Replay (CDAR) strategy. This strategy selects representative samples as historical knowledge by evaluating infrared small-target characteristics (i.e., background complexity, platform-level detection difficulty, and sample-level detection scores). Then, we introduce a Target-Aware Domain-Variant Channel Decorrelation (T-DVCD) module. This module identifies unstable channel relations by comparing platform-wise mean covariances of current and replay samples. It selectively decorrelates these relations and uses local sparse responses to reduce penalties on potentially target-sensitive channels.
>
> Furthermore, we develop IRSTD-CP, the first specialized cross-platform benchmark, containing 4,290 samples across space-, air-, and land-based environments. Experimental results demonstrate that our method effectively alleviates historical-domain forgetting and improves overall detection performance compared with existing incremental learning methods.

## 1. 研究问题与动机

- **应用背景**：IRSTD 用于陆基反无人机（Zhao et al. 2023）、空基监视（Wu et al. 2023）、天基导航（Kou et al. 2023）；但单平台训练的模型换平台部署会灾难性遗忘、性能骤降（如空基→天基）。
- **与普通持续学习/DIL 的差别**：CP-DIL 任务与输出空间固定，变化的是**观测平台**；域差源自传感器、波段、观测几何等平台固有物理差异，而非 benchmark 间的名义分布偏移；各平台差异不对称，平台到达顺序会改变适应与遗忘形态。作者用“平台 DIL vs 数据集 ID DIL”的对照（补充表 S1）说明两者行为不同：同一方法在平台协议下 Avg.F1 76.37%，在 5 个数据集的数据集协议下仅 57.74%，且后者 Fine-tune 的 Avg.F1（62.26%）反而最高——但两组顺序、域数、数据量不同，**不能直接横比**。
- **为什么红外小目标更难**：目标缺纹理与明显形状，像素占比极低（中位前景面积 Land 0.0211%、Space 0.00763%、Air 0.0578%），特征往往只在少数空间位置形成稀疏尖峰；通用 CL 的“保护重要参数/对齐特征统计”难以区分“平台相关背景响应”与“目标线索”。
- **痛点一（历史样本选择）**：一张图的回放价值应由检测性能、背景杂波、平台整体难度共同决定；随机采样或全局统一排序会漏掉强杂波/难域样本，且全域混排时强域样本会挤占弱域配额。
- **痛点二（平台不变知识的保留与迁移）**：平台变化同时改变通道响应及其相关性；RobustNet、InMedicalReplay 等选择性去相关把“跨域协方差变化大”的关系一律当干扰压制，但这些关系可能承载稀疏目标的判别线索，一刀切会削弱目标响应。
- **现有工作缺口**：WideIRSTD、AuxDet、RealScene-ISTD 等处理光谱/分辨率/平台/场景差异，但都未研究“平台按序到达、历史数据受限”的 CP-DIL；作者据此同时定义任务、benchmark 与方法。

## 2. 核心贡献

- **任务定义**：首次形式化 CP-DIL（式 1）——固定检测任务与输出空间，平台 $D_1,\dots,D_T$ 顺序到达，阶段 $t$ 仅可访问 $D_t$ 与容量受限内存 $M_{t-1}$，目标为适应 $D_t$ 同时保持 $D_{1:t}$ 的检测性能。
- **CDAR 回放**：按“背景复杂度级 → 域难度”两级分配回放配额，再在桶内按样本 F1 选代表样本；使有限内存偏向难域与强杂波，同时保留可蒸馏的高质量样本。
- **T-DVCD + STRS**：用当前域与回放样本的按域均值通道协方差挑选跨平台变异大的通道对做选择性去相关；用局部峰值—均值比（STRS）降低对可能目标敏感通道对的惩罚，避免盲目白化抹掉稀疏目标。
- **IRSTD-CP benchmark**：首个面向 IRSTD 的跨平台域增量 benchmark，4,290 图、Land/Air/Space 三平台，每平台固定 1,000/140/290 划分（源自 WideIRSTD 的目标正样本）。
- **系统实验**：3 种循环平台顺序、6 个增量基线 + 微调 + 离线 Joint Training，报告重复运行、回放容量、特征层、损失权重、存储/时延等分析。

## 3. 方法

**问题定义。** 序列 $\{D_1,\dots,D_T\}$，$D_t=\{(x_t^j,y_t^j)\}_{j=1}^{N_t}$，$y$ 为像素级小目标标注；每个域对应一个观测平台。阶段 $t$ 可访问 $D_t$ 与 $M_{t-1}$，完整历史 $D_{1:t-1}$ 不可得；学得模型 $f_{\theta_t}$。域标签**只在训练时**使用，推理不需要平台 ID，也不保存/读取内存。
$$D_t=\{(x_t^j,y_t^j)\}_{j=1}^{N_t},\qquad \text{阶段 }t:\ \text{仅 } D_t \cup M_{t-1} \text{ 可用}\tag{1}$$

**总体流程（CP-DVCD）。** $t>1$ 时分别从 $D_t$ 采样当前批 $B_t$、从 $M_{t-1}$ 采样回放批 $B_m$：当前批算分割损失；回放批用冻结的上一阶段模型 $f_{\theta_{t-1}}$ 做 logit 蒸馏；两批特征共同为 T-DVCD 提供跨平台统计；阶段结束后 CDAR 用当前+已存样本更新 $M_t$。$M_0=\varnothing$，第 1 阶段只用 $\mathcal{L}_{seg}$。推理只保留最终学生网络。

**CDAR：复杂度引导、域感知的回放。**
1. 背景复杂度（方差加权灰度熵）：$H(x)=-\sum_{s=0}^{255}(s-\bar s)^2 p_s\log(p_s+\epsilon)$，$p_s$ 为灰度 $s$ 的频率；平方偏差加权使高对比强度变化主导，比常规熵更关注杂波强度起伏。
2. 用阶段 $t$ 的模型算每图检测分数 $q(x)$（阈值 0.5 的像素 F1）；当前域按 $H(x)$ 的等频分位划成 $K=4$ 级，历史样本沿用入内存时存下的级与分数。候选池 $P_t=D_t\cup M_{t-1}$，$P_t^i=\{x\in P_t\mid \ell(x)=i\}$。
3. 复杂度级难度系数 $a_i=1/(\bar q_i+\epsilon)$，$\bar q_i$ 为该级平均检测分数；级配额 $B_i=B_{mem}\,a_i/\sum_{k=1}^{K}a_k$（$\sum_i B_i=B_{mem}$），越难级配额越大（实现中 $\epsilon=0.01$）。
4. 级内再按域难度细分：$\bar q_{i,d}$、$a_{i,d}=1/(\bar q_{i,d}+\epsilon)$、$B_{i,d}=B_i\,a_{i,d}/\sum_{d'\in S_i}a_{i,d'}$；用最大余数法取整，预算允许时每个已出现域至少 1 图。桶 $(i,d)$ 内保留 $q(x)$ 最高的样本组成 $M_t$。
5. 设计动机：难度配额保证难域/杂波场景不被强域挤掉；“桶内选高分”保证保留的是“难但已被当前模型学会”的样本，蒸馏更可靠。

**T-DVCD：目标感知的域变异通道去相关。** 对编码器第 $l$ 层特征 $f_l^n\in\mathbb{R}^{C_l\times N_l}$：
- 每个通道在空间维标准化得 $z_l^n=\mathrm{Norm}(f_l^n)$；样本通道协方差 $\Sigma_l^n=\frac{1}{N_l}z_l^n(z_l^n)^\top\in\mathbb{R}^{C_l\times C_l}$。
- 域 $d$ 的批内均值协方差 $\bar\Sigma_l^d=\frac{1}{|B_d|}\sum_{n\in B_d}\Sigma_l^n$，全体均值 $\bar\Sigma_l=\frac{1}{|S|}\sum_{d\in S}\bar\Sigma_l^d$；跨域协方差变异矩阵 $V_l=\frac{1}{|S|}\sum_{d\in S}(\bar\Sigma_l^d-\bar\Sigma_l)^{\odot 2}$。$V_l(i,j)$ 大 ⇒ 通道 $i,j$ 的共激活关系随平台显著变化。
- 对 $V_l$ 的非对角元做一维 k-means（$k=3$、最多 25 轮、收敛容差 $10^{-6}$），取质心最大的簇为高变异关系集 $H_l$，指示矩阵 $I_l(i,j)=1$ 若 $(i,j)\in H_l$ 且 $i\ne j$；聚类退化时取变异最大的 50% 非对角元；批内域不足 2 个则该层不贡献。
- STRS：$r_l(c)=\mathrm{Norm}_{[0,1]}\big[\frac{1}{N_b}\sum_n \frac{\max_p|z_l^n(c,p)|}{\mathrm{mean}_p|z_l^n(c,p)|+\epsilon}\big]$，越大表示该通道存在强局部稀疏峰（可能来自目标，也可能来自杂波）。
- 保护权重 $P_l(i,j)=(1-r_l(i))(1-r_l(j))$，通道 $i$ 或 $j$ 的稀疏峰越强，该通道对受到的去相关惩罚越弱；最终掩码 $W_l=I_l\odot P_l$。
- 去相关损失 $\mathcal{L}_l^{\mathrm{T-DVCD}}=\frac{1}{N_b}\sum_n\frac{\lVert W_l\odot\Sigma_l^n\rVert_1}{\max(\lVert W_l\rVert_1,\epsilon)}$；对编码器 Pool-1…Pool-4 四层等权平均得 $\mathcal{L}_{\mathrm{T-DVCD}}$。梯度可流过协方差，但通道对选择与 STRS 权重固定（不回传），即“选哪些关系”由跨域统计决定，而不是让网络自己挑软柿子。

**损失与训练。** $\mathcal{L}_{seg}$ 为 Soft-IoU 分割损失（当前批）；蒸馏 $\mathcal{L}_{KD}=\frac{1}{|B_m|}\sum_{x\in B_m}\lVert f_{\theta_t}(x)-f_{\theta_{t-1}}(x)\rVert_2^2$，作用在 **sigmoid 之前的 logits**：
$$\mathcal{L}=\mathcal{L}_{seg}+\lambda_{KD}\mathcal{L}_{KD}+\lambda_D\mathcal{L}_{\mathrm{T-DVCD}}\tag{18}$$
默认 $\lambda_{KD}=0.1,\ \lambda_D=1$；CDAR 的 $B_{mem}=500$，当前/回放批各 16，256×256 裁剪，每域 200 epoch，DNA-Net（ResNet-18 backbone）+ Adagrad（初始 lr 0.05，余弦退火至 $10^{-5}$），单张 RTX 3090（24 GB）。

| 符号 | 含义 | 符号 | 含义 |
|---|---|---|---|
| $D_t$ | 第 $t$ 个平台域 | $M_{t-1}$ | 容量受限回放内存 |
| $H(x)$ | 方差加权灰度熵，背景复杂度 | $q(x)$ | 样本像素 F1，检测分数 |
| $B_{mem}$ | 总回放容量 | $a_i,a_{i,d}$ | 级/域难度系数 $1/(\bar q+\epsilon)$ |
| $\Sigma_l^n$ | 单样本通道协方差 | $\bar\Sigma_l^d,\bar\Sigma_l$ | 域均值/全体均值协方差 |
| $V_l$ | 跨域协方差变异矩阵 | $I_l$ | 高变异通道对指示矩阵 |
| $r_l(c)$ | STRS 稀疏峰响应 | $P_l,W_l$ | 保护权重 / 最终去相关掩码 |
| $\lambda_{KD},\lambda_D$ | 蒸馏 / 去相关权重 | $E$ | 使用 T-DVCD 的编码器层集合 |

## 4. 实验

**数据与协议。** IRSTD-CP 由 WideIRSTD 平台标注中挑选 target-positive 图构建；每平台固定且互不相交的 1,000 train / 140 val / 290 test，共 4,290 图。Land、Air 主波段 LWIR，Space 以 NIR 为主（1,416 NIR + 14 SWIR）；模态分辨率分别 512²/1024²/256²；中位前景面积 0.0211%/0.00763%/0.0578%。作者指出平台标签与波段、原生分辨率、前景尺度共变；文中视角图为示意（Land/Air 取地平或斜视，Space 取星下点）。

**指标。** 目标级 $P_d$（Recall）与 F1：8 连通域后，GT 中心与预测中心欧氏距离严格 <3 像素才算匹配，概率阈值 0.5；$F_a$=未匹配预测像素 / 全图像素（表 1 以 $10^{-5}$ 为单位）。持续学习用 $Avg.F1=\frac{1}{t}\sum_{d=1}^{t}R_{t,d}$、$FOR=\frac{1}{T-1}\sum_{d=1}^{T-1}(\max_{k\in\{d,\dots,T-1\}}R_{k,d}-R_{T,d})$、$BWT=\frac{1}{T-1}\sum_{d=1}^{T-1}(R_{T,d}-R_{d,d})$、$FWT=\frac{1}{T-1}\sum_{d=2}^{T}(R_{d-1,d}-b_d)$（$b_d$ 为随机初始化模型 F1），以及不带平台标签的 Joint-Test F1。**注意：本文不用 mIoU、也不报像素级 F1；不要与本批次前几篇的 mIoU 口径混淆**。FWT 用于衡量模型在学新平台之前对该平台的先验迁移能力，Joint-Test 衡量混合平台下的统一检测。

**主结果（顺序 I：Land→Space→Air；表 1）**

| 方法 | Land F1 | Space F1 | Air F1 | Avg.F1↑ | FOR↓ | BWT↑ | FWT↑ | Joint F1↑ |
|---|---|---|---|---|---|---|---|---|
| Joint Training†（离线上限） | 83.72 | 57.41 | 96.92 | 79.35 | 1.56 | 0.97 | 57.83 | 66.24 |
| Fine-tune | 57.01 | 28.55 | 95.95 | 60.50 | 24.35 | −24.35 | 43.20 | 43.88 |
| Active-DDC (2025) | 71.87 | 43.86 | 91.46 | 69.06 | 6.08 | −6.08 | 52.36 | 55.27 |
| **CP-DVCD** | **80.64** | **53.20** | 95.29 | **76.37** | **3.88** | **−3.21** | 51.50 | **61.68** |

- Fine-tune 呈“末域偏置”：Air 95.95，但 Land/Space 跌到 57.01/28.55，FOR 24.35%；EWC 也仅 61.16/31.87（Avg 62.41）。来自通用目标检测的 ABR 直接崩溃（Avg 29.29%、FOR 39.71%），说明常规 CL 方法不能直接移植到稀疏小目标。
- CP-DVCD 在最难 Space 上达 53.20%，比最好基线 Active-DDC 高 9.34 个点，距离线 Joint Training（57.41）仅 4.21 个点；FOR 低 2.20 个点（3.88 vs 6.08），BWT 高 2.87 个点（−3.21 vs −6.08），Joint-Test 61.68 vs 55.27。
- 代价：FWT 51.50 略低于 Active-DDC 的 52.36（差 0.86），即“保持换来的新平台零样本迁移”并非全面占优；但最终跨平台混合检测与留旧能力更好，作者认为综合更优。

**对平台顺序的稳健性（表 2；Avg.F1/FOR/Joint F1）**

| 顺序 | Fine-tune | Active-DDC | CP-DVCD |
|---|---|---|---|
| I：Land→Space→Air | 60.50 / 24.35 / 43.88 | 69.06 / 6.08 / 55.27 | 76.37 / 3.88 / 61.68 |
| II：Space→Air→Land | 66.15 / 19.81 / 48.86 | 67.89 / 9.09 / 55.77 | 68.98 / 9.13 / 56.39 |
| III：Air→Land→Space | 36.15 / 61.91 / 45.67 | 68.13 / 6.51 / 56.00 | 74.89 / 2.68 / 65.95 |

- 顺序 II 优势很小（Avg +1.09，FOR 9.13 反而略差于 9.09），说明平台差异**不对称**，方法并非每个顺序都稳赢；顺序 III 差距最大（Avg +6.76、FOR 低 3.83），此时 Fine-tune 几乎学一个新域忘一个旧域（FOR 61.91%）。

**消融 1：模块（表 3，顺序 I）**

| KD | T-DVCD | STRS | Avg.F1 | FOR | BWT | FWT |
|---|---|---|---|---|---|---|
| ✓ | | | 70.73 | 11.40 | −9.11 | 51.66 |
| | ✓ | | 62.30 | 23.26 | −23.26 | 28.93 |
| | ✓ | ✓ | 60.60 | 9.47 | −9.47 | 61.42 |
| ✓ | ✓ | | 71.64 | 6.54 | −5.44 | 49.17 |
| ✓ | ✓ | ✓ | **76.37** | **3.88** | **−3.21** | 51.50 |

- KD 是保持历史预测的基础（只加 KD：70.73）；T-DVCD 单独用且无 KD 时 Avg 62.30、FOR 23.26，几乎退回微调水平——说明**没有回放/蒸馏锚点，特征正则救不了遗忘**。
- KD+T-DVCD 把 FOR 从 11.40 压到 6.54（−4.86），配合 CDAR 后进一步到 3.88：回放选样本与特征约束互补。STRS 在无 KD 时降 FOR（23.26→9.47）但 Avg 降 1.70，是“保目标 vs 保稳定”的取舍；有 KD 时 STRS 才同时抬 Avg（71.64→76.37）并降 FOR（6.54→3.88）。补充材料 S10 提醒：无 STRS 行是验证集选模、有 STRS 行是末 epoch，差距不能全部归因于 STRS。
- 定性（Fig.4 特征热图）：无 T-DVCD 时激活与平台特有杂波强耦合（Land 横向图案、Air 地形结构）；无 STRS 时背景响应下降，但目标激活也变弱/碎裂，说明去相关过度；完整模型同时压低域变异背景并保留紧凑目标激活。

**消融 2：回放选择策略（表 4，顺序 I，统一 KD 配置、关闭 T-DVCD、500 图预算）**

| 策略 | Land F1 | Space F1 | Air F1 | Avg.F1 | FOR | Joint F1 |
|---|---|---|---|---|---|---|
| Random | 71.47 | 34.06 | 88.13 | 64.55 | 6.30 | 42.98 |
| Sort（按像素 F1 排序） | 75.98 | 27.01 | 76.52 | 59.84 | 6.08 | 39.81 |
| ALER（Active-DDC 选择器） | 55.90 | 2.87 | 63.22 | 40.67 | 21.99 | 21.77 |
| ABR | 75.75 | 33.98 | 92.81 | 67.51 | 3.19 | 48.00 |
| OSR | 28.89 | 15.39 | 84.99 | 43.09 | 37.27 | 21.58 |
| **CDAR** | 77.05 | **40.99** | 85.04 | **67.69** | **2.61** | **50.34** |

- CDAR 取得最低 FOR（2.61%）与最高 Joint F1（50.34%），且最难 Space 上优于 ABR（40.99 vs 33.98）；ABR 在 Air 更强（92.81 vs 85.04，单域较易）但综合更差。补充材料显示 Air 训练开始时 CDAR 的缓冲在复杂度级间的 Land/Space 分布为 55/51、56/58、58/62、60/100，确实向高复杂度层倾斜；但与 Random 相比其 Land/Space 计数为 229/271（Random 为 173/327），并非简单按域均衡，而由复杂度级配额与域难度共同决定，故增益不能简单归因于“多存了难域样本”。

**消融 3：特征层（表 5，结果列 Avg.F1/FOR/Joint F1）**：Pool-1 72.51/9.13/54.66，Pool-2 72.45/5.96/59.16，Pool-3 70.01/10.59/49.91，Pool-4 63.25/7.41/53.80，All（Pool-1～4）76.37/3.88/61.68。浅层去相关优于深层（深层多次下采样已把稀疏目标响应削弱）；Pool-1 偏 Air/前向迁移，Pool-2 偏保持与 Joint-Test，多层互补，故最终用全部四层。

**补充证据与代价。** 重复运行（补表 S6）：CP-DVCD 三次 Avg.F1 为 76.37/71.47/73.78，均值 73.88±2.45，Active-DDC 为 68.07±1.36；方差更大且部分运行种子未能核实。回放容量（补表 S7）：300/500/800 图对应 Avg.F1 69.37/76.37/73.64、FOR 7.05/3.88/2.91——500 的 Avg 最高，800 的 FOR 最低但 Avg 反而下降；500 图仅占最终阶段可用历史图像的 25%（占首个增量时的 50%）。成本：每步训练时间 +6.13%（Space）/+6.37%（Air），峰值 reserved 显存增加 1.6–2.3 GiB（Space 18.453→20.709 GiB，Air 19.078→20.711 GiB）；500 图缓冲占 406.25 MiB（磁盘 406.54 MiB），最终模型 4,696,888 参数，256×256 推理 27.860 GFLOPs、25.305 ms/图。

## 5. 结论、局限与可迁移点

**作者结论。** IRSTD-CP + CP-DVCD 在三个平台循环顺序上同时降低历史域遗忘、提升混合平台整体检测；CDAR 用背景复杂度与域难度分配有限内存，T-DVCD 降低对平台相关通道关系的依赖并用 STRS 保护目标敏感响应。

**局限。**
- 作者自述：只在一种检测器（DNA-Net/ResNet-18）、三个循环平台顺序和有限基线上验证；未来扩展到不同检测器架构与更多平台序列。
- 补充材料自曝的评估风险：超参与特征层由顺序 I 的测试结果选定，存在选择偏差；STRS 开/关的模型选择标准不同；若运行种子未核实、难度配额与等配额对比不同种子，则部分增益不能单因子归因；桶内“高分优先”本身未做消融；$H(x)$ 是整图直方图代理，会受辐射定标影响；协方差诊断只表明相关、不构成因果。
- 我的观察：（1）Space F1 仍只有 53.20%，距离线 57.41% 有 4.21 点，Avg.F1 被容易的 Air（≈95%）拉高，最弱平台仍是短板；（2）顺序 II 仅小幅领先且 FOR 略差，跨平台鲁棒性依赖到达顺序；（3）仅用回放原图（500 图≈406 MiB），无生成式/无样本回放，长序列（>3 平台）与存储/隐私约束下未验证；（4）评测用 3 像素中心匹配与阈值 0.5 的目标级指标，且未报 mIoU/像素 F1，对中位仅 37–74 像素的目标的分辨率有限，结论未必迁移到像素级评估；（5）训练期需要域标签（T-DVCD/CDAR），未测试无域 ID 的在线设定。

**可迁移启发。** ①“复杂度级 → 域难度”的两级配额可移到多光谱/跨视角/SAR-红外小目标回放，甚至与主动学习采样联动；②把“按域均值协方差的跨域方差”作为域变异关系探测器，可用于任意密集预测骨干，比 RobustNet 式图像增广对比更贴近物理平台差；③STRS 的“局部峰均比保护”适合点目标/弱小目标/条带目标的正则设计，避免白化式去相关误伤稀疏目标；④评测应同时给 FOR/BWT/FWT、Joint-Test 和循环顺序，平台级划分比数据集级划分更贴近部署；⑤后续可做无回放、跨模态（NIR/SWIR/LWIR）、跨架构（ViT/基础模型 IRSTD）、更长非循环流与遗忘-迁移权衡的理论分析。

## 6. 引用

```bibtex
@inproceedings{wang2026cpdil,
  title     = {Rethinking Domain-Incremental Learning for IRSTD: A Cross-Platform Domain-Variant Channel Decorrelation Method},
  author    = {Wang, Yuji and Li, Ruojing and Liu, Xiangqian and Ni, Rixiang and Long, Zhengxing and Zhang, Yan and Li, Boyang and Chang, Hao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027},
  note      = {arXiv:2612.38237, 2026-12-23; code: https://github.com/ArsenalWYJ/CP-DIL}
}
```
