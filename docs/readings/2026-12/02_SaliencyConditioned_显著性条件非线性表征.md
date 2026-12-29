# 02 · 显著性条件化的非线性表征学习用于红外小目标检测 / Saliency-Conditioned Nonlinear Representation Learning for Infrared Small Target Detection

> **arXiv**：2612.11300v1（2026-12-07）｜**代码**：原文未给出（未提供 GitHub/项目页）
> **作者**：Yiming Zhu, Jianuo Chen, Shuai Yuan, Yecheng Zhao, Meng Yang, Lang Wu, Guangmang Cui, Jufeng Zhao（通讯作者：Jufeng Zhao）
> **单位**：原文未给出——PDF 首页与 arXiv HTML 均未列作者单位；仅见资助信息：国家自然科学基金（No. 62075169、62003247、62061160370）与湖北省重点研发计划（2021BBA235）
> **一句话**：针对“目标相关线索只用于特征加权、非线性映射却对目标/背景一视同仁”的 IRSTD 痛点，提出 SG-KAN：DLCE-Attn 先用多尺度局部对比+轴向注意力提炼特征，SG-KANB 再由一个无显著标注、端到端学习的显著性头在 KAN 分支与轻量背景分支**映射前**做互补输入调制；SIRST3 上 IoU 84.36%、Pd 98.59%，较 SP-KAN 高 0.16/0.45 个百分点，但参数量 9.853M（SP-KAN 4.400M）。

**摘要（原文照录）**
> Infrared small target detection (IRSTD) plays a critical role in long-range early warning and low-altitude surveillance. However, many existing IRSTD methods struggle to discriminate dim targets embedded in complex backgrounds, because target-related information is generally used only as a weighting or enhancement signal, while nonlinear mappings are applied uniformly across target and background regions. To tackle this issue, we investigate IRSTD from the perspective of saliency-conditioned nonlinear representation learning problem driven by target-relevance modulation and propose a Saliency-Guided Kolmogorov–Arnold Network (SG-KAN). Specifically, a differentiable local contrast-enhanced axial attention module (DLCE-Attn) is first designed to extract local discriminative cues via multi-scale center–surround differences and finite-difference responses, while capturing long-range context through axial attention. A saliency-guided KAN bottleneck (SG-KANB) is then introduced to apply complementary input modulation before branch-specific transformations. Within SG-KANB, an infrared-oriented sparse sine KAN layer (IR-SSKAL) with a bounded input domain aligns intermediate feature inputs with the function grid, and a stop-gradient operation on the background gating weights establishes asymmetric gradient feedback to couple forward representation formation with conditioning-signal learning. Extensive experiments on public IRSTD benchmarks demonstrate that SG-KAN achieves competitive detection accuracy and favorable robustness, and ablation studies validate the effectiveness of the proposed components.

## 1. 研究问题与动机
- **任务**：单帧红外图像中检测/分割仅占极少像素的小目标，输出像素级掩膜；长波红外被动成像，距离远、分辨率低，目标无纹理/形状。
- **痛点 1（空间稀疏、背景主导）**：目标常小于图像面积的 **0.15%**（原文引 [2]）；不加约束时海量背景样本会主导特征学习，稀疏目标信息被淹没。
- **痛点 2（低 SCR、低可分性）**：目标辐射与周围仅微弱差异，缺可靠形状与纹理，易与云边缘、海面反射、局部亮斑混淆；点扩散与采样效应让未分辨目标只在中心形成弱而平滑的响应，引发虚警。
- **痛点 3（结构干扰）**：复杂背景含大量冗余结构与局部突变，要求模型既保留稀疏弱响应，又利用上下文排除“像目标”的局部结构。
- **现有方法**：传统方法（局部对比度、低秩稀疏、形态学）对固定参数与复杂背景敏感；CNN 类（ACM/DNANet/ISNet/L2 SKNet/DHiF/RPCANet++）做上下文调制、嵌套融合、形状先验、动态滤波；Transformer/Mamba 类（SCTransNet、MiM-ISTD、SAIST、SCOFM-Net）强化长程依赖与目标引导；KAN 类（PKNet、KPF-Net、IRKAN、SP-KAN）探索并行交互、特征融合、小波基、稀疏正弦建模。
- **本文要回答**：目标相关性能否作为**条件变量**，调节不同非线性映射通路的**输入与贡献**，而不只是当特征加权/增强信号？（原文："whether target relevance can act as a conditioning variable that regulates the inputs and contributions of different nonlinear mapping pathways"）
- **为什么现在**：KAN 用可学习单变量函数构造非线性映射，参数化不同于 MLP；SP-KAN 已证明稀疏正弦 KAN 对暗弱目标的潜力。但现有 KAN 检测框架聚焦算子、架构、融合，**目标与背景仍共享同一套非线性映射**，忽略两类区域不同的表征需求。且目标未必是局部最强响应（云边缘可能更“显著”），条件信号必须融合局部对比与长程上下文；同一显著性同时调制两条通路时，其学习会被两条通路的梯度共同影响，故还需区分梯度反馈。

## 2. 核心贡献
1. **问题重述 + SG-KAN**：把 IRSTD 形式化为“显著性条件化的非线性表征学习”，用估计的目标相关性在映射前调制输入与通路贡献，而非仅对输出特征加权。
2. **DLCE-Attn**：把多尺度中心–环绕差、有限差分梯度幅值与轴向注意力残差融合，为显著性估计提供局部–全局互补表征。
3. **SG-KANB**：对 KAN 通路与轻量背景通路做互补输入调制；对背景门施加 stop-gradient，形成非对称梯度反馈（$K(s\odot X)\neq s\odot K(X)$，改变的是函数输入而非输出权重）。
4. **IR-SSKAL**：用 sigmoid 把每层 KAN 输入约束到 $(0,1)$，与 $[0,1]$ 上的稀疏正弦基网格对齐；沿用 SP-KAN 的基函数族，只做输入域适配，使连续三层 KAN 变换始终落在有效网格内。

## 3. 方法
### 3.1 总体流程
- 输入 $I\in\mathbb{R}^{B\times1\times H\times W}$ → 五阶段 DLCE-Attn 编码器（通道 16/32/64/128/256）→ 在 $H/32\times W/32$、$H/16\times W/16$ 各放一个 SG-KANB → 四阶段 CNN 解码器（跳跃连接）→ 输出；编码器每阶段含 DLCE-Attn。
- 训练时 6 个预测输出做深监督，推理仅保留最终预测；显著性头无额外显著图标注，也无路由/显著性专用损失。

### 3.2 DLCE-Attn：条件信号的“原料”从哪来
- **对比支路**：给定 $F\in\mathbb{R}^{B\times C\times H\times W}$，$\hat F_c=\mathrm{LN}_c(F)$；$C_\mu=\mathrm{ReLU}(\hat F_c-\mathrm{AvgPool}_3(\hat F_c))$、$C_s=\mathrm{ReLU}(\mathrm{AvgPool}_3(\hat F_c)-\mathrm{AvgPool}_{k_s}(\hat F_c))$ 分别是“像素减 3×3 邻域均值”的细粒度偏差与“3×3 对 $k_s\times k_s$”的中心–环绕对比（ReLU 只留亮于周围的正响应）；$E=\sqrt{(\Delta_x\hat F_c)^2+(\Delta_y\hat F_c)^2+\epsilon}$ 为有限差分梯度幅值，补足突变结构。按阶段融合：$R_s=C_s+0.5C_\mu+0.25E$（$s\in\{1,2,3\}$）、$R_s=C_\mu+0.25E$（$s\in\{4,5\}$），$k_s$ 前三阶段取 7,7,5、深层去掉大环绕项；$R_s$ 经 1×1 卷积+BN+SiLU 得 $\mathcal{C}(\hat F_c)$。
- **轴向注意力**：$\hat F_a=\mathrm{LN}_a(F)$ 经 1×1 卷积投影 $Q,K,V$，$A_h=\mathrm{Softmax}(Q_hK_h^\top/\sqrt d)V_h$、$A_w=\mathrm{Softmax}(Q_wK_w^\top/\sqrt d)V_w$ 分别沿高/宽轴；$\mathcal A(\hat F_a)=\mathrm{Proj}((A_h+A_w)/2)$，不构造全图二维注意力矩阵。
- **残差融合**：
$$F'=F+\alpha\mathcal{A}(\mathrm{LN}_a(F))+\beta\mathcal{C}(\mathrm{LN}_c(F)),\qquad F_{\mathrm{out}}=F'+\mathrm{FFN}(\mathrm{LN}_f(F'))$$
$\alpha,\beta$ 为可学习标量（初值 0.5），式 (6)/(7)；$(1)$–$(7)$ 共同把**局部对比与长程上下文**注入编码特征。
- **关键点**：这些特征既是检测表征，也是 SG-KANB 显著性头 $\mathbf S$ 的输入，因此“saliency”不是原始灰度或手工先验，而是任务驱动、上下文增强后的目标相关性。

### 3.3 SG-KANB：条件从哪里来、如何进入非线性映射
- 输入 token $\mathbf X\in\mathbb{R}^{B\times N\times C}$，$\hat{\mathbf X}=\mathrm{LN}(\mathbf X)$ 后 reshape 为 $\hat{\mathbf F}$；轻量头（1×1 卷积→BN→SiLU→3×3 卷积→sigmoid）给出：
$$\mathbf S=\sigma\Big(\mathrm{Conv}_{3\times3}\big(\mathrm{SiLU}(\mathrm{BN}(\mathrm{Conv}_{1\times1}(\hat{\mathbf F})))\big)\Big)$$
$\mathbf S\in(0,1)^{B\times1\times H\times W}$ 展平为 $\mathbf s$。每个空间位置仅一个跨通道共享标量，由最终检测 BCE 隐式学习，无显著图标注。
- **条件来源**：$\mathbf s$ 由 (i) 已含局部对比/轴向上下文的编码特征 $\hat{\mathbf F}$ 与 (ii) 轻量头预测的 target relevance 共同决定；不同于依赖局部亮度的手工显著性或 SAM/CLIP 提示。
- **互补输入调制 + 双通路**：
$$\mathbf X_t=\hat{\mathbf X}\odot\mathbf s,\qquad \mathbf X_b=\hat{\mathbf X}\odot(1-\mathrm{SG}(\mathbf s)),$$
$$\mathbf Z_t=\mathcal K(\mathbf X_t),\ \mathbf Z_b=\mathcal B(\mathbf X_b),\ \mathbf X_{\mathrm{out}}=\mathbf X+\mathrm{DropPath}(\mathcal K(\mathbf X_t)+\mathcal B(\mathbf X_b))$$
$\mathcal K$ 为三层 IR-SSKAL 串联（层间深度卷积+BN+ReLU），$\mathcal B$ 为线性投影+深度卷积+归一化；前向 $\mathbf X_t+\mathbf X_b=\hat{\mathbf X}$，软加权保留全部空间信息，避免硬区域切分的二值错误。
- **非对称梯度**（$\hat{\mathbf X}$ 固定时）：
$$\frac{\partial\mathcal{L}}{\partial s_i}\Big|_t=\sum_{c=1}^{C}\hat{\mathbf X}_{i,c}\frac{\partial\mathcal{L}}{\partial X_{t,i,c}},\qquad \frac{\partial\mathcal{L}}{\partial s_i}\Big|_b=0$$
背景门由 SG 截断梯度，但背景通路参数与输入仍可训练；$s$ 只从 KAN 门接收直接梯度，作者意图是让条件学习指向非线性通路，避免占主导的背景梯度拉偏显著性头。

### 3.4 IR-SSKAL：非线性表征如何建模
- 每层 KAN 前 $z=\sigma(u)$、$z_i\in(0,1)$，基网格固定 $[0,1]$；这是“bounded-domain”的全部含义——约束输入数值范围，不显式拟合原始红外灰度分布。
$$\psi_j(z)=\begin{cases}\sin\!\Big(\pi\frac{z-g_j}{g_{j+1}-g_j}\Big),&g_j\le z<g_{j+1}\\0,&\text{otherwise}\end{cases},\qquad g_j=(j-r)\Delta,\ j=0,\dots,K+2r$$
取 $K=5,r=3,\Delta=1/K$，共 11 个基区间；因 $z\in(0,1)$，只有 5 个主区间落在输入域，扩展网格在域外；$\psi_j$ 紧支撑，局部响应拼成非线性。
$$y_o=\sum_{i=1}^{C_{in}}W^{base}_{o,i}\mathrm{SiLU}(z_i)+\sum_{i=1}^{C_{in}}\sum_{j=0}^{K+2r-1}W^{sine}_{o,i,j}\psi_j(z_i)$$
第一项为 SiLU 基础映射，第二项为稀疏正弦展开，两层权重可学习。三层通路 $U^{(l)}=D_l(\Phi_l(\sigma(U^{(l-1)})))$、$l=1,2,3$，$\Phi_l$ 为第 $l$ 个 IR-SSKAL、$D_l$ 为深度卷积+BN+ReLU；每层前重新 sigmoid 保证输入域一致。对比：SP-KAN 用 grid 12，本文 IR-SSKAL 用 grid 5（Table I），不发明新基函数，只对准特征域。

### 3.5 与普通 CNN / Transformer / SP-KAN 的区别
- **普通 CNN**：同一卷积核与非线性对全图所有位置一视同仁，只共享权重；SG-KANB 用学到的 $s$ 在映射前分成目标主导/背景主导两支，目标支走三次 KAN，背景支走廉价线性+深度卷积，避免背景样本“占用”非线性容量。
- **Transformer**：自注意力重加权的是 token 混合/上下文，FFN 仍对所有 token 施加同一非线性；本文条件化针对“进入非线性映射的输入”，且显著性头本身由局部对比+轴向上下文估计。
- **SP-KAN**：同样用稀疏正弦 KAN，但非线性映射统一施加；SG-KAN 增加输入条件化、双通路与非对称梯度，并用 bounded-domain 适配。
- **输出级加权**：通常映射后乘权重；本文乘法在映射前。消融中输出条件化 vs 输入条件化只差 0.09 IoU（4.3 节），说明“输入级”独立增益有限，主要收益来自双通路分解。

### 3.6 损失与训练/推理
- 6 个预测 = 4 辅助 + 1 融合辅助（5 个 logits 拼接后 1×1 卷积+sigmoid）+ 1 最终输出；$\mathcal L_{det}=\sum_{j=1}^{6}\mathrm{BCE}(\hat M_j,M)$，等权；显著性只通过检测目标隐式优化，无额外显著标注/路由损失。推理只保留最终预测，阈值 0.5，DropPath 关闭。

### 3.7 公式/符号速查
| 符号 | 含义 |
|---|---|
| $I,F,\hat F_c$ | 输入图像；编码器特征；对比分支 LN 后特征 |
| $C_\mu,C_s,E$ | 微观/宏观中心–环绕差；有限差分梯度幅值 |
| $F',F_{\mathrm{out}},\alpha,\beta$ | 残差融合结果；FFN 后输出；可学习标量（初值 0.5） |
| $\hat{\mathbf X},\mathbf s,\mathbf S$ | LN 后 token；每位置标量权重；空间显著性图 |
| $\mathbf X_t,\mathbf X_b$ | 目标导向/背景导向的受调制输入 |
| $\mathcal K,\mathcal B$ | 三重 IR-SSKAL 非线性通路；线性+深度卷积背景通路 |
| $g_j,\psi_j,K,r,\Delta$ | KAN 网格点；分段正弦基；主区间 5；扩展 3；步长 $1/K$ |
| $W^{base},W^{sine},\Phi_l,D_l$ | SiLU / 稀疏正弦权重；第 $l$ 个 KAN 映射；深度卷积+BN+ReLU |
| $M,\hat M_j,\mathrm{SG}$ | 真值掩膜；第 $j$ 个预测；stop-gradient（前向恒等、反向截断） |

## 4. 实验
### 4.1 数据、指标与实现
- **数据集**：SIRST V1（427）、NUDT-SIRST（1,327）、IRSTD-1K（1,001）、SIRST3（2,755，集成前三个）；按 SP-KAN 协议：SIRST V1、NUDT-SIRST 各 5:5，IRSTD-1K 8:2，SIRST3 1,676 训练/1,079 测试。
- **指标**：$\mathrm{IoU}=\sum TP/\sum(G+P-TP)$（全测试集聚合）；$F1=2PR/(P+R)$（逐图平均）；$P_d=N_{det}/N_{gt}$，预测/真值质心欧氏距离 **<3 像素**算检出；$F_a=N_{false}/N_{pixels}$，未匹配候选按质心准则计虚警；另报 ROC/AUC、Params、FLOPs（512×512）。
- **实现**：五阶段 U 形，基础通道 16、维度 [16,32,64,128,256]，注意力头 [1,1,2,4,4]；两个 SG-KANB（$H/32$、$H/16$），显著性头+双通路；非线性通路 3 层 IR-SSKAL、grid 5、固定域 [0,1]。输入 512×512、Kaiming 初始化、Adam、batch 8、1000 epoch、学习率 1e-3→1e-5 余弦、PyTorch、单张 RTX 4090。
- **对比**：22 个单帧方法 = 8 个传统（Top-Hat、IPI、RIPT、NRAM、PSTNN、TLLCM、WSLCM、SRWS）+ 14 个深度方法（ACM、ALCNet、ISTDU-Net、IAANet、RDIAN、MTU-Net、DNANet、AGPCNet、UIU-Net、SCTransNet、MSHNet、L2 SKNet、DFINet、SP-KAN）。

### 4.2 主结果（Table II；IoU/F1/Pd 为 %，Fa 为 $10^{-6}$）
| 方法 | SIRST V1 IoU/F1/Pd/Fa | NUDT-SIRST IoU/F1/Pd/Fa | IRSTD-1K IoU/F1/Pd/Fa | SIRST3 IoU/F1/Pd/Fa |
|---|---|---|---|---|
| SCTransNet | 77.50 / 87.32 / 96.95 / 13.92 | 94.09 / 96.95 / 98.62 / 4.29 | 68.15 / 80.91 / 93.27 / 10.74 | 83.43 / 90.96 / 97.28 / 8.62 |
| SP-KAN | 79.15 / 88.36 / 97.72 / 14.82 | 95.24 / 97.56 / 99.36 / 3.17 | 68.02 / 80.96 / 93.27 / 10.12 | 84.20 / 91.42 / 98.14 / 8.01 |
| **SG-KAN** | **79.89 / 89.12 / 97.98 / 11.26** | **95.62 / 97.23 / 99.57 / 3.11** | **68.76 / 80.53 / 94.12 / 10.64** | **84.36 / 91.89 / 98.59 / 7.32** |
- **IoU/Pd**：IoU 较 SP-KAN 分别 +0.74、+0.38、+0.74、+0.16 个百分点；四个数据集 Pd 均为对比方法最高（97.98 / 99.57 / 94.12 / 98.59）。
- **并非每项最好**：F1 在 NUDT-SIRST（97.23 vs SP-KAN 97.56）与 IRSTD-1K（80.53 vs 80.96）低于 SP-KAN；Fa 在 IRSTD-1K 为 10.64、高于 SP-KAN 的 10.12；Fa 最低只在 NUDT-SIRST（3.11）与 SIRST3（7.32），SIRST V1 为第二低（11.26，最低是 L2 SKNet 12.20）。故作者用“competitive accuracy”而非全面 SOTA。
- **AUC 与复杂度**：$F_a^p=0.5$ 下 AUC 0.9713 / 0.9931 / 0.9176（SP-KAN 0.9690 / 0.9928 / 0.9138）；$F_a^p=1.0$ 下 0.9789 / 0.9943 / 0.9283，高 0.0075 / 0.0005 / 0.0003。SG-KAN 为 9.853M 参数、4.983G FLOPs；SP-KAN 为 4.400M、4.706G——参数量翻倍以上，FLOPs 只小增，且低于 SCTransNet（10.12G）与 DFINet（121.4G）；作者定位为“精度–复杂度权衡”，不是降参。

### 4.3 消融
**核心组件（Table IV，SIRST3）**
| 变体 | DLCE-Attn | SG-KANB | IR-SSKAL | IoU | F1 | Pd | Fa | Params(M) | FLOPs(G) |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | × | × | × | 79.28 | 88.62 | 95.12 | 18.92 | 3.940† | 4.250† |
| Model A | ✓ | × | × | 82.17 | 88.31 | 97.19 | 10.25 | 4.220† | 4.580† |
| Model B | × | ✓ | × | 82.87 | 90.58 | 97.27 | 10.12 | 5.240† | 4.620† |
| Model C | ✓ | ✓ | × | 83.62 | 91.25 | 97.86 | 8.16 | 5.520† | 4.910† |
| SG-KAN | ✓ | ✓ | ✓ | 84.36 | 91.89 | 98.59 | 7.32 | 9.853 | 4.983† |
- 单独加 DLCE-Attn：79.28→82.17（+2.89）；单独加 SG-KANB：79.28→82.87（+3.59）；两者合并 83.62；再加 IR-SSKAL 到 84.36（+0.74）。† 表示“复杂度为初步测量、待基于 checkpoint 复核”；作者声明 baseline **不是** SP-KAN 的复现，仅作受控参照。

**条件化策略（Table VI，SIRST3）**
| 变体 | KAN | Linear | 条件化位置 | IoU | F1 | Pd | Fa |
|---|---|---|---|---|---|---|---|
| KAN-only | ✓ | × | None | 81.87 | 89.37 | 97.19 | 10.24 |
| Linear-only | × | ✓ | None | 81.14 | 88.79 | 97.41 | 10.87 |
| Direct Fusion | ✓ | ✓ | None | 83.84 | 90.86 | 98.17 | 8.93 |
| Output Conditioning | ✓ | ✓ | Output | 84.27 | 91.28 | 98.42 | 7.91 |
| **Input Conditioning (Ours)** | ✓ | ✓ | **Input** | **84.36** | **91.89** | **98.59** | **7.32** |
- 双通路直接融合（83.84）比单 KAN（81.87）高 1.97 个 IoU 点；输出条件化再加 0.43；输入条件化只再多 0.09（F1 +0.61、Pd +0.17、Fa −0.59×10⁻⁶）。**主要收益来自 KAN+线性双通路分解，输入级条件化的独立增益很小**。
- 容量不匹配需注意：Input Conditioning 行 9.853M，而 Output Conditioning 仅 5.620M；Table V 中 CViT 参考 4.380M、完整 DLCE-Attn 9.853M。作者用 † 标注部分复杂度，但这些容量差会混淆“条件化”的归因。
- **DLCE-Attn（Table V）与梯度反馈（Table VII）**：CViT 参考 82.72 IoU / 9.58 Fa → 完整 84.36 / 7.32（+1.64 IoU，Fa −2.26×10⁻⁶）；固定 7×7 为 84.25、固定 5×5 为 83.92，阶段自适应再高 0.11；轴向单独 82.97 但 Fa 升至 10.24，对比单独 83.47、Fa 9.89，说明两支互补、纯上下文不保证抑虚警。梯度上，无 stop-grad 84.21 / 91.47 / 98.31 / 7.41；只截断 KAN 门 84.28 / 91.79 / 98.51 / 7.17（Fa 最低）；截断背景门（本文）84.36 / 91.89 / 98.59 / 7.32——相对无 stop-grad 仅 +0.15 / +0.42 / +0.28 个百分点、Fa −0.09×10⁻⁶，且 Fa 高于“截断 KAN”变体。

### 4.4 鲁棒性与泛化
- **噪声（SIRST3，Table VIII）**：高斯 IoU 46.36（SP-KAN 45.68），但 Pd 65.17 低于 71.95、Fa 50.49 低于 70.62（以召回换虚警）；条纹 IoU 62.49（61.73），Pd 86.29（85.08），但 F1 75.42 低于 76.34、Fa 71.28 也略高于 70.14；混合噪声 36.27 / 53.27 / 57.14 / 65.17，四项均优于 SP-KAN 的 35.91 / 52.85 / 55.98 / 67.33。
- **跨数据集（NUDT-SIRST→SIRST V1，Fig. 11）**：54.61 IoU、87.74 Pd、27.09×10⁻⁶ Fa；较 SP-KAN 高 0.81 / 1.02 个百分点、Fa 低 1.06×10⁻⁶。但相对域内（79.89 / 97.98 / 11.26）IoU、Pd 分别掉 25.28、10.24 个百分点，Fa 升 15.83×10⁻⁶；SP-KAN 的 IoU/Pd 掉幅更大（25.35 / 11.00），其 Fa 升幅反而更小（13.33×10⁻⁶）。

## 5. 结论、局限与可迁移点
- **作者结论与自述局限**：把“统一非线性映射”改为“按估计目标相关性差异化表征”，FLOPs 增加有限，在四个基准和噪声/跨域条件下取得有竞争力且较稳健的性能；局限是 KAN 映射计算开销、严重噪声与域偏移下显著性条件化不稳定，且显著性头无显式监督、只靠检测目标隐式学习。
- **我的局限 1（增益小且不一致）**：SIRST3 IoU 仅 +0.16，F1 在 NUDT-SIRST/IRSTD-1K 反而低于 SP-KAN、IRSTD-1K Fa 更高；“favorable robustness”依赖指标与噪声类型（高斯下 Pd 掉 6.78 个点、条纹下 Fa 略升）。
- **我的局限 2（机制证据弱于架构证据）**：输入 vs 输出条件化只差 0.09 IoU，双通路融合贡献大得多；消融 baseline 不是 SP-KAN 复现，参数从 3.940M 增到 9.853M，容量与结构变化未完全解耦。Table V/VI 的参数量账目前后不自洽（CViT 4.380 vs DLCE 9.853；Input 9.853 vs Output 5.620；Model C 5.520），且部分复杂度为“待复核”，需要等容量对照确认“输入级条件化”的净收益。
- **我的局限 3（条件信号粗粒度）**：显著性 $s$ 是逐像素单标量、跨通道共享，对多通道语义差异可能过粗；本文未可视化 $s$、未做通道级条件化或显著性头质量分析，噪声/域偏移下该头本身可能失准（作者亦承认稳定性问题）。非对称梯度也非全面占优：截断背景门 IoU/F1/Pd 最高，但 Fa 高于截断 KAN 门（7.32 vs 7.17）。
- **可迁移点**：(1) 把“条件化放在映射前还是映射后”作为独立研究问题，系统比较输入级/输出级门控；(2) stop-gradient/非对称梯度共享条件信号可迁移到双分支去噪、MoE/Adapter 路由、显著性引导稀疏化，避免主导分支梯度淹没条件估计；(3) 任意 KAN/局部基层前的 bounded-domain 变换（sigmoid/归一化）是低成本工程点；(4) 条件信号由“多尺度中心–环绕+有限差分+轴向上下文”估计，比单看局部亮度更抗云边缘/亮角；(5) 下一步应做容量匹配消融、$s$ 可视化与扰动实验，并把双通路/条件化扩展到视频时序、SAR/声呐、医学微小病灶等稀疏目标场景。

## 6. 引用
```bibtex
@misc{zhu2026saliency,
  title         = {Saliency-Conditioned Nonlinear Representation Learning for Infrared Small Target Detection},
  author        = {Zhu, Yiming and Chen, Jianuo and Yuan, Shuai and Zhao, Yecheng and Yang, Meng and Wu, Lang and Cui, Guangmang and Zhao, Jufeng},
  year          = {2026},
  eprint        = {2612.11300},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2612.11300},
  note          = {16 pages, 11 figures, 8 tables}
}
```
