# 06 · UAVTrack-110k：错位 RGB-T 反无人机跟踪的基准与容错框架 / UAVTrack-110k: A Benchmark and Alignment-Tolerant Framework for Misaligned RGB-T Anti-UAV Tracking

> **arXiv**：2612.20001（2026-12-12）｜**代码**：原文未给出（作者称 "The benchmark and code will be released"）
> **作者**：Menghao Hu, Shanheng Liu, Haowei Sun, Yufeng Wang, Shenghui Huang, Xiaoshan Yang, Ke Chen, Changsheng Xu, Ke Lu, Yaowei Wang（Ke Lu、Yaowei Wang 为通讯作者）
> **单位**：Peng Cheng Laboratory（深圳 518066）；South China University of Technology 计算机科学与工程学院（广州 510006）；State Key Laboratory of Multimodal Artificial Intelligence Systems, Institute of Automation, CAS（北京 100190）+ UCAS（北京 100049）；Harbin Institute of Technology, Shenzhen（518055）
> **一句话**：针对固定地面站 RGB-T 反无人机中天然存在的跨模态空间错位，给出 252 对同步序列、114,771 对帧的基准（保留传感器原始错位、双模态独立标注、可任选原生输出域评测），并给出无需配准与逐帧偏移监督的 SGUAF-Track，mSA 在 RGB 输出域 0.716→0.741、TIR 输出域 0.631→0.674。

**摘要（原文照录）**

> RGB and thermal infrared (TIR) sensing is attractive for anti-unmanned aerial vehicle (anti-UAV) tracking, yet dual-sensor systems rarely provide pixel-aligned observations. Tiny targets, cluttered low-altitude backgrounds, modality-specific degradation, and cross-modal spatial mismatch make direct fusion unreliable. We introduce UAVTrack-110k, a fixed-ground RGB-T anti-UAV benchmark with 252 synchronized sequence pairs and 114,771 paired frames. It preserves sensor-produced mismatch, independently annotates RGB and TIR targets, and supports RGB-only, TIR-only, and RGB-T evaluation in either native output domain. We propose SGUAF-Track, a direction-specific primary–auxiliary framework. A task-driven saliency gate suppresses harmful responses, while local cross-attention retrieves auxiliary cues without dense registration or frame-wise offset supervision. On UAVTrack-110k, SGUAF-Track improves mean state accuracy (mSA) from 0.716 to 0.741 for RGB output and from 0.631 to 0.674 for TIR output. Native-domain comparisons and output-domain assessments show that fixed first-frame and ground-truth-assisted affine mappings cannot replace native optimization. When independently trained and evaluated on the Anti-UAV benchmark, SGUAF-Track achieves mSA scores of 0.741 and 0.711 for RGB and TIR output, respectively. Paired significance tests, bidirectional ablations, scene-wise analyses, and complexity measurements further validate the task formulation and framework.

## 1. 研究问题与动机
- **任务定义**：固定地面站（相机静止）+ 双传感器（可见光 + 非制冷长波红外）同步观测下，对单个小型无人机做单目标跟踪；目标框在**指定模态的原生坐标域**内输出与评测（TIR→RGB 或 RGB→TIR）。
- **痛点 1（错位是常态而非噪声）**：现有 RGB-T 跟踪器几乎都假设两模态目标近似共位；实际系统中视角、基线、分辨率、标定差异会带来**结构化**错位。对只有几十像素的无人机，点对点融合会把"目标证据"换成"背景纹理"。
- **痛点 2（基准错位）**：Anti-UAV 等基准虽含 RGB-T，但未把天然错位作为主评测维度；LUART（1,453 对序列 / 1.02M 帧）、MUART244（244 对 / 205K 图像对）是机载/多平台通用目标的非对齐跟踪，与"固定地面站 + 小型 UAV"设定不同。
- **痛点 3（对齐方法代价高）**：显式配准/偏移回归需要逐帧偏移或稠密对应监督，在模态被遮挡、消失或漂移时不可靠；全图交叉注意力又会让微小目标的 query 被大量远处背景 token 淹没。
- **本文要回答**：不提供稠密对应、不预测逐帧偏移的前提下，能否"容忍"错位地融合辅助模态？以及跨输出域的性能能否靠后处理坐标变换互转？后者的答案（不能）正是"原生域优化"论点的证据。

## 2. 核心贡献
- **UAVTrack-110k 基准**：保留采集时真实存在的跨模态错位，不做后配准；RGB/TIR **各自独立**标注框与缺失标志，因而可做目标级错位分析与任一坐标域评测。
- **SGUAF-Track 框架**：主-辅（primary–auxiliary）定向结构，SGM 任务驱动空间门控 + LCA 局部邻域检索 + 零初始化残差，无需显式配准或逐帧偏移监督。
- **原生输出域评测协议与诊断**：定义 RGB-only / TIR-only / RGB-T 三协议，并系统证明"用 GT 拟合全局仿射"或"首帧平移缩放"都无法替代原生域训练——给出可复用的 benchmark 方法论。

## 3. 方法
### 3.1 总体流程
- 输入：成对模板 $Z=(Z^P,Z^A)$ 与搜索帧 $X_t=(X_t^P,X_t^A)$；输出主模态坐标域内的框：
  $$\hat{B}_t^P=f_\theta^{A\to P}\big(Z^P,Z^A,X_t^P,X_t^A\big)$$
- 主干：两条 Swin-T 各取 4 个 stage 特征 $\{F^i_{b,m}\}_{i=1}^4$；**每一级**过 SGUAF block（模板、搜索分支同构）；FPN 分别聚合得 $Z_{fused},X_{fused}$；再走 SiamDT 式两阶段头（RPN → RoIAlign → 相似匹配 → R-CNN 分类/回归）。
- $A\to P$ 只表示"辅助→主"的增强方向，主模态决定输出坐标域；换方向只需交换模态角色，但两个方向**分别训练**（非数值对称）。训练与推理同一流程，推理时不使用图像级配准、首帧后的 GT 或在线偏移估计。

### 3.2 SGM（Saliency Gate Module）
$$C^i_{b,m}=\sigma\!\Big(\psi_{1\times1}\big[\mathrm{ReLU}(\psi_{3\times3}(F^i_{b,m}))+\beta^i_m\big]\Big),\qquad \bar F^i_{b,m}=F^i_{b,m}\odot C^i_{b,m}$$
- 每层为两模态各产生 1 通道空间门（$\odot$ 为通道广播乘），因为云雾/低照/背景纹理与热交叉/反射/近地杂波的污染是**局部**的，单一全局模态权重不够。
- $\beta$ 零初始化 = sigmoid 中点，不预设哪个模态可靠；"saliency" 指跟踪任务相关性，无显著性/质量标签监督，仅由跟踪损失训练；作者明确其输出不是校准置信度。

### 3.3 DCF / LCA（Dual-Modal Cross-Fusion / Local Cross-Attention）
$$Q=\phi_q(\bar F^P),\quad K=\phi_k(F^A),\quad V=\phi_v(\bar F^A)$$
$$e_{uv}=\frac{Q_uK_v^\top}{\sqrt{D_i}}+r^i_{v-u},\quad \alpha_{uv}=\mathrm{softmax}_{v\in\mathcal N_k(u)}e_{uv},\quad \hat F^i(u)=\sum_{v\in\mathcal N_k(u)}\alpha_{uv}V_v$$
- 非对称设计：Q 用**门控后**主特征（不可靠的主响应不发起检索），V 用**门控后**辅助特征（控制注入内容），K 用**未门控**辅助特征——即使辅助门不理想也保留完整空间字典。
- 只在 $k\times k$（默认 3×3，四级固定）邻域内做 softmax，带可学习相对位置偏置 $r_{v-u}$，本质是"局部软对应"而非配准；复杂度 $O(N_{b,i}k^2D_i)$ 计算、$O(N_{b,i}k^2)$ 内存，对比全局 $O(N_{b,i}D_i)$/$O(N_{b,i}^2)$。浅层细粒度、深层更大图像感受范围；$k=1$ 退化为逐点融合，全图退化为全局注意力。
- 辅助证据通过**零初始化**输出投影做残差：$F^i_{b,fused}=\bar F^i_{b,P}+\psi^i_{out}(\hat F^i_b)$，训练初期辅助贡献为 0、主干路径照常优化，避免随机跨模态交互干扰（注意主特征仍被 $C^i_{b,P}$ 调制，故不保证原始幅值不变）。

### 3.4 损失与训练
- $\mathcal L=\mathcal L_{cls}+\mathcal L_{reg}$，两项均汇总 proposal 与 refinement 两阶段；SGM、DCF 无额外监督。
- Swin-T 由 Cascade Mask R-CNN Swin-T 初始化；SGD（momentum 0.9、wd $10^{-4}$、lr 0.002）微调 12 epoch，500 iter 线性 warm-up，第 8、11 epoch 衰减；k=3、门偏置 0、输出投影 0；单张 RTX 3090。

| 符号 | 含义 |
|---|---|
| $P, A$ | 主模态（定义输出坐标域）/ 辅助模态 |
| $Z, X_t$ | 模板 / 第 $t$ 帧搜索输入（成对） |
| $F^i_{b,m}$ | 分支 $b\in\{z,x\}$、模态 $m$、第 $i$ 级特征 |
| $C^i_{b,m}$ | SGM 空间门（$[0,1]^{1\times H\times W}$） |
| $k$ | LCA 局部窗口边长（默认 3） |
| $r^i_{v-u}$ | 可学习相对位置偏置 |

## 4. 实验
### 4.1 数据、错位度量与协议
- **规模**："110k" 的单位是**成对帧数**：252 对同步序列、114,771 对帧（不是 11 万个视频/序列）；按原始录制互斥划分 202 训练 / 50 测试对；测试集含 11 Buildings、13 Clouds、7 Power Lines、6 Near-Ground Clutter、13 Vegetation。
- **采集**：屋顶 HP-DMS15 光电平台，RGB 1920×1080 + 非制冷长波红外 640×512，硬件同步；单一固定装置（故研究的是场景/深度/目标依赖的投影变化，而非跨装置泛化）；两台 UAV（DJI Matrice 350 RTK、Matrice 4E）；5 类低空场景；无预裁剪 patch、不做后配准；每模态独立框 + modality-specific absence flag；**不提供稠密配准标签**（视角/景深/遮挡无法用单一全局变换描述）。
- **错位度量**（式 1）：归一化目标面积 $a^m_i=w h/(W^mH^m)$；中心偏移 $\Delta x_i=c^R_x/W^R-c^T_x/W^T$、$\Delta y_i$ 同理；偏移模 $\rho_i=\|\delta_i\|_2$；帧间运动 $d^m_i$。偏移统计只在**双模态都有有效框**的同步帧上计算，$a,d$ 在各自模态内计算。
- **程度**：偏移并非均匀随机，而随场景/深度/视角/尺度呈现**结构化**差异；合成平移/裁剪/全局形变无法复现这种耦合不确定性；TIR 消失尾部更重、帧间运动相当；小型目标占主导（对比 COCO 小目标阈值 $32^2/(W^mH^m)$）。**具体像素级偏移均值/分位数原文未给出**（仅图 3(c)(d) 给分布）。
- **协议**：RGB-only / TIR-only（单模态输入+该模态首帧框，同域评测）；RGB-T（成对输入+成对首帧框，任一模态为输出域，对另一模态的定位与可见性无约束）。首帧成对框只暴露粗粒度目标级偏移，**不能**当作序列级固定映射（深度/视角/位姿/尺度/可见性都会变）；在线偏移估计允许但不可靠。除首帧初始化外不提供 GT 框、帧级偏移、稠密对应、标定修正、GT 重初始化、未来帧或外部检测器。
- **指标**：主指标 mSA $=\frac1N\sum_j\frac1{T_j}\sum_t\big[\mathrm{IoU}_{j,t}\mathbb I(v_{j,t}=1)+p_{j,t}\mathbb I(v_{j,t}=0)\big]$（可见帧用 IoU，缺失帧用"是否预测为空框"$p$ 计分）；Precision@20（中心误差 <20 像素的帧占比）；Normalized Precision（归一化中心误差曲线下面积，即 AUC 式指标）。论文**未报告严格意义的 AUC**，与 AUC 对应的是 Normalized Precision；因两模态分辨率不同且目标极小，作者强调 mSA 与 NormP，P@20 只在同一输出域内比较。

### 4.2 主结果（UAVTrack-110k，各自输出域原生训练）
| 方法 | 输入 | RGB mSA | RGB P@20 | RGB NormP | TIR mSA | TIR P@20 | TIR NormP |
|---|---|---|---|---|---|---|---|
| AsymTrack | Single | 0.685 | 0.841 | 0.733 | 0.646 | 0.894 | 0.700 |
| SiamDT | Single | 0.716 | 0.869 | 0.762 | 0.631 | 0.796 | 0.675 |
| FMTrack | RGB+TIR | 0.465 | 0.576 | 0.538 | 0.531 | 0.755 | 0.670 |
| QSTNet | RGB+TIR | 0.436 | 0.538 | 0.479 | 0.486 | 0.651 | 0.583 |
| TUMFNet | RGB+TIR | 0.499 | 0.614 | 0.581 | 0.476 | 0.641 | 0.573 |
| SGUAF-Track | RGB+TIR | **0.741** | **0.895** | **0.787** | **0.674** | 0.836 | **0.710** |

- 同主干/同划分/同损失对照 SiamDT：RGB 提升 0.025/0.026/0.025，TIR 提升 0.043/0.040/0.035；两方向都涨，说明主–辅结构在两种实例化下都有效。
- 重要负结果：直接把两模态逐点相加的 RGB-T 方法（mSA 0.436–0.531）**低于单模态 SiamDT**（0.716/0.631）——在该数据上"有辅助模态"不等于"更强"，未处理错位的融合是负收益。AsymTrack 在 TIR 域 P@20 最高（0.894），SGUAF 域内 P@20 反低（0.836），但 mSA 高 0.028、NormP 高 0.010：即 SGUAF 靠状态感知与尺度归一化定位，而非固定 20 像素阈值内的集中预测。
- 排名反转：TIR 输出 FMTrack 最佳、RGB 输出 TUMFNet 最佳（0.531 vs 0.499），说明输出域与跟踪器设计强耦合，**一个域的性能不能外推另一域**。
- 显著性：TIR→RGB 平均 mSA 增益 0.0254（95% CI [0.0130,0.0390]），RGB→TIR 0.0432（[0.0247,0.0643]）；$p_{perm}<10^{-4}$，40 胜/0 平/10 负（50 条测试序列），基于 10,000 次成对 bootstrap 与 10,000 次符号翻转置换。

### 4.3 输出域诊断（说明为何必须"原生域"训练，仅 mSA、不参与排名）
| 方法 | RGB Native | RGB GT-Aff. | RGB Init | RGB Cross-Dom. | TIR Native | TIR GT-Aff. | TIR Init | TIR No-map |
|---|---|---|---|---|---|---|---|---|
| FMTrack | 0.4647 | 0.4544 | 0.2051 | 0.0684 | 0.5310 | 0.3740 | 0.1996 | 0.0035 |
| QSTNet | 0.4363 | 0.4191 | 0.1935 | 0.0622 | 0.4862 | 0.3527 | 0.1912 | 0.0075 |
| TUMFNet | 0.4986 | 0.4065 | 0.1935 | 0.0454 | 0.4757 | 0.3980 | 0.2003 | 0.0024 |

- GT-Aff. 用全部可用成对测试标注拟合全局仿射（逐序列），Init 只用首帧成对框估平移+缩放，Cross-Dom./No-map 分别是在另一域管线推理/直接比较不换算。三者在 RGB 域均低于原生 0.0103/0.0172/0.0921，TIR 域同样显著更低；首帧映射与跨域推理近乎失效（0.045–0.205）。所有设置都喂同样的 256×256 搜索裁剪，故差距不能归因于输入尺寸变化，而应归于**输出域监督、模态缩放方向、坐标几何**差异。

### 4.4 Anti-UAV 独立验证与复杂度
- 独立训练于 Anti-UAV 官方 160 对训练划分、测 91 对测试划分，无任何 UAVTrack-110k 数据/模型/参数迁移，Protocol III：mSA 0.741（RGB）/0.711（TIR），P@20 0.922/0.924，NormP 0.809/0.789；对比多模态 SiamFusion（0.607/0.661）增益 0.134/0.050。参照：SiamSRT TIR mSA 0.716 仍略高（单模态协议 II，不可直接比较），DFSC RGB P@20 0.939 更高。
- 复杂度（RTX 3090、batch 1、含预处理）：SiamDT 62.36M / 160.20G FLOPs / 7.5 (RGB) 与 8.7 (TIR) FPS；SGUAF-Track 69.00M / 240.46G / 5.5 与 6.7 FPS——参数小幅增加（+6.64M），计算量与耗时明显上升，作者称"优先对齐鲁棒性而非实时"。

### 4.5 消融（Table IV，同一训练/评测设置）
| 变体 | Gate | Retrieval | Window | RGB mSA | TIR mSA |
|---|---|---|---|---|---|
| Primary-only（SiamDT） | – | – | – | 0.716 | 0.631 |
| Direct Addition | – | – | – | 0.538 | 0.532 |
| SGM only | ✓ | – | – | 0.725 | 0.639 |
| LCA only | – | ✓ | 3×3 | 0.725 | 0.603 |
| SGUAF-pointwise | ✓ | ✓ | 1×1 | 0.732 | 0.652 |
| Full SGUAF | ✓ | ✓ | 3×3 | **0.741** | **0.674** |

- 逐点相加使 mSA 从 0.716/0.631 跌到 0.538/0.532（−0.178/−0.099），直接证实错位下朴素融合有害，且两方向都如此。
- 单加 SGM 稳定小涨（+0.009/+0.008）；单加 LCA 在 RGB 域中性（+0.009），在 TIR 域**低于**基线 0.028（0.603）——没有门控的检索会把辅助模态里的杂波拉进来，尤其在辅助流较"脏"时。
- 完整模型相对 LCA-only 增益 0.016（RGB）/0.071（TIR）；门控与检索在 RGB 域互补，TIR 域门控近乎是检索生效的前提（作者解释：RGB 辅助特征含建筑/电线/植被等结构化背景响应，易被无门控检索注入；TIR 响应更稀疏但热交叉/反射会退化，此解释仍待 attention 误差分析证实）。
- 超参：局部 3×3 窗口与中性门初始化取得"对应容忍 vs 噪声抑制"的最佳平衡（正文陈述，**逐项数值表原文未给出**）；1×1（逐点）与 3×3 的差距（0.732→0.741 / 0.652→0.674）即"容忍位移"的净贡献量。

## 5. 结论、局限与可迁移点
- **作者结论**：保留天然错位的固定地面 RGB-T 反无人机基准 + 不依赖配准/偏移监督的主–辅框架，能在两个原生输出域稳定超过同主干基线；且任何后处理坐标映射都不能替代原生域优化。
- **局限（作者自述）**：所有序列来自**同一固定装置**，只覆盖场景/深度/目标依赖的投影变化、不保证跨 rig 泛化；模型以对齐鲁棒性优先，5.5 FPS 不满足实时；两个输出方向需**分别训练**，且方向间不具数值对称性。此外，跨方法比较是 benchmark-adapted（架构/优化不同）而非同主干受控。
- **我观察到的局限**：(1) 局部窗固定 k=3，容忍位移有上界，深层语义窗口虽大但分辨率低，论文未给出"位移—成功率"曲线来标定该上界；(2) 不做偏移估计也不做帧级监督，错位大且单模态缺失时可依赖的证据更少，但消融只做了窗口维度、未做位移幅度分组（原文未给出）；(3) 错位"程度"只有分布图，无像素均值/分位数/按场景的定量表，复现难度标定困难；(4) mSA 混合了可见帧 IoU 与缺失帧状态判定，而 TIR 消失尾部更重，跨数据集比较 mSA 需谨慎；scene-wise 定量表正文未给出（仅提及 Near-Ground Clutter/Vegetation 提升）。
- **对 IRSTD 的启发**：①"局部交叉注意力 + 门控 + 零初始化残差"是比可变形配准更轻的跨模态错位缓解手段，可直接迁移到小目标红外弱小目标检测的多光谱/多帧融合；② Output-domain 诊断思路（native vs GT-affine vs 首帧 vs 跨域直推）可作为验证"某融合模块是否只是学到全局几何"的标准检查；③"独立双模态标注 + 模态缺失标志"的多任务评测设计，适合评估缺失/退化模态下的检测与持续跟踪；④ 保留传感器原始错位而非合成平移，更接近真实低空部署，可作为自建数据集的原则；⑤ 负结果值得记住：逐点融合在小目标+错位下是负收益，加入辅助模态前必须先解决对应关系的不确定性。

## 6. 引用
```bibtex
@article{hu2026uavtrack,
  title   = {UAVTrack-110k: A Benchmark and Alignment-Tolerant Framework for Misaligned RGB-T Anti-UAV Tracking},
  author  = {Hu, Menghao and Liu, Shanheng and Sun, Haowei and Wang, Yufeng and Huang, Shenghui and Yang, Xiaoshan and Chen, Ke and Xu, Changsheng and Lu, Ke and Wang, Yaowei},
  journal = {arXiv preprint arXiv:2612.20001},
  year    = {2026}
}
```
