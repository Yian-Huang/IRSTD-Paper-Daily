# 09 · RPCANet++：把 RPCA 迭代展开成网络层的可解释稀疏目标分割 / RPCANet++: Deep Interpretable Robust PCA for Sparse Object Segmentation

> **arXiv**：2508.04190v2（2026-12-23；v1 2025-08）｜**代码**：原文仅称 "Codes are available at our Project Webpage"，未给出 URL；低秩/稀疏度量工具称 "open-sourced on our Github Repository"，同样未给链接（附录仅见作者主页 https://yimian.grokcv.ai/）
> **作者**：Fengyi Wu, Yimian Dai, Tianfang Zhang, Yixuan Ding, Jian Yang, Ming-Ming Cheng, Zhenming Peng（通讯作者：Zhenming Peng）
> **单位**（据 PDF 首页脚注）：F. Wu、Y. Ding、Z. Peng：电子科技大学信息与通信工程学院 + Laboratory of Imaging Detection and Intelligent Perception（中国成都）；Y. Dai、M. Cheng、J. Yang：南开大学计算机学院 PCA Lab, VCIP（中国天津）；T. Zhang：清华大学自动化系（中国北京）
> **一句话**：把松弛 RPCA 的三步闭式迭代（$\hat B=\mathrm{prox}$、$\hat O=$ 泰勒梯度步、$\hat D=\hat B+\hat O$）逐条映射成 BAM/OEM/IRM 三层网络，再用 Memory-Augmented Module 补跨阶段背景特征损失、用可学习对比度先验 DCPM 补任务先验，IRSTD 上以 2.915M 参数取得 94.39% IoU（较 RPCANet +5.08）。

## 1. 研究问题与动机

- **任务**：把图像 $D$ 分解为低秩背景 $B$ 与稀疏目标 $O$（$D=B+O$），用于红外小目标检测 IRSTD、血管分割 VS、缺陷检测 DD；Fig. 2(b) 显示三类任务平均目标面积：IRSTD <0.15%、VS ~5%、DD ~10%，IRSTD 最"稀疏"。
- **痛点 1：传统 RPCA 慢且僵**。反复 SVD、超参手工调、先验刚性（核范数/$\ell_1$）；作者另指出高层任务目标常**并不严格稀疏**（"average area frequently exceeds 20%…can even surpass 40%"），经典 RPCA 失效，只能把稀疏分量当下游先验。
- **痛点 2：DNN 黑箱**。FPN/U-Net/Transformer/SAM 精度高，但不施加物理约束（背景低秩、目标显著），在需要结构保证的领域不可靠。
- **痛点 3：DUN 用于分割的三个缺口**：(a) SVD、软阈值难翻译为可学参数；(b) $B$ 与 $O$ 的"互判"被**阶段间传输损失**破坏，背景被高估（RPCANet 亦然，Fig. 9d）；(c) 缺任务先验，无法主动引导稀疏目标提取，收敛慢。
- **为什么现在**：DUN 已在去噪/超分/复原成功，却少有人系统迁移到**高层分割**；且低秩/稀疏一侧一直缺"可事后核验"的指标。

## 2. 核心贡献

1. **算法→网络一一映射**：把 $B$、$O$、$D$ 三个子问题的闭式解分别对应 BAM、OEM、IRM，每个模块承担一个物理角色（Fig. 5），而非"不透明层"。
2. **MAM（Memory-Augmented Module）**：在 BAM 内用 ConvLSTM 显式记忆并选择性传递背景的隐状态/细胞状态，缓解阶段间特征退化，保住低秩一致性（Eq. 15）。
3. **DCPM（Deep Contrast Prior Module）**：把中心差分卷积的对比度因子 $\theta$ 变成可学习（通道注意力 $\theta_c$），作为先验注入 OEM 的梯度步（Eq. 19–21），加速暗淡/小目标提取。
4. **事后可解释性度量**：低秩度（逐秩奇异值）与稀疏率 $r_s$，配合逐阶段 $B^k/O^k$ 热图，证明内部传播满足 RPCA 先验；作者称这是 "first fully interpretable pipeline for sparse object segmentation across multiple domains"。
5. **跨任务验证**：IRSTD 4 集、VS 3 集、DD 2 集；IRSTD/VS 达 SOTA，DD（目标大、不稀疏）保持竞争力。

## 3. 方法

### 3.1 从优化式到三步迭代

(2) $\min \mathrm{rank}(B)+\lambda\|O\|_0$ → (3) 凸松弛 PCP $\min \|B\|_*+\lambda\|O\|_1$ → (4) 泛化为隐式正则 $\min R(B)+\lambda S(O)$（$R,S$ 由网络动态参数化）→ (5) 用 Frobenius 项去约束：

$$L(B,O)=R(B)+\lambda S(O)+\frac{\mu}{2}\|D-B-O\|_F^2$$

- **$B$ 步**：$B^*=\arg\min_B R(B)+\frac{\mu}{2}\|B+O-D\|_F^2$。传统取 $R=\|\cdot\|_*$，闭式解为 SVT：$B^*=\mathcal D_\mu(D-O)$，代价是每次迭代 SVD；本文改为**可学习近端算子**

$$B^k=\mathrm{prox}_\mu(D^{k-1}-O^{k-1})$$

  由卷积网络 proxNet 实现（Eq. 8），从而绕开 SVD 与显式阈值。
- **$O$ 步**：设 $S(O)$ 梯度 $L_S$-Lipschitz，在 $O^{k-1}$ 处做二阶泰勒展开（Eq. 10），目标化成两个 $\ell_2$ 项之和（Eq. 11），求导置零得 Eq. 12，系数归一再参数化为

$$O^k=\gamma O^{k-1}+(1-\gamma)(D^{k-1}-B^k)-\rho\nabla S(O^{k-1}),\quad \gamma=\frac{\lambda L_S}{\lambda L_S+\mu},\ \rho=\frac{\lambda}{\lambda L_S+\mu}$$

  这样**不用软阈值、不模拟非光滑算子**，端到端学 $\nabla S$ 仍保证 Lipschitz 性。
- **$D$ 步（数据一致性）**：$D^k=B^k+O^k$（Eq. 14），闭环并作为下一阶段的观测。

### 3.2 三个模块 + 两处增强（K 阶段堆叠）

- **BAM**（Eq. 16）：$B^k=\mathrm{proxNet}(D^{k-1},O^{k-1},[B_h^{k-1},B_c^{k-1}])=D^{k-1}-O^{k-1}+\mathrm{Conv}_{B2}(\mathrm{RB}_2(\mathrm{ConvLSTM}(\mathrm{RB}_1(\mathrm{Conv}_{B1}(D^{k-1}-O^{k-1})),[B_h^{k-1},B_c^{k-1}])))$，含残差结构稳训练。**MAM**：$[B_h^k,B_c^k]=\mathrm{ConvLSTM}(B^{k-1},[B_h^{k-1},B_c^{k-1}])$（Eq. 15），遗忘门保留历史背景、输入门融合新估计——物理上对应"背景缓慢变化、低秩结构稳定，而 $O$ 与噪声是阶段间瞬变"。
- **OEM**（Eq. 17/21）：经验取 $\gamma=0.5$，$\rho$ 为逐阶段可学标量 $\rho^k$，$\nabla S$ 用 [Conv+ReLU] 堆成的 $G(\cdot)$ 模拟（$l_O$ 层）。无先验时 $O^k=O^{k-1}+D^{k-1}-B^k-\rho^kG^k(O^{k-1})$；有 DCPM 时令 $X^{k-1}=O^{k-1}+D^{k-1}-B^k$，

$$O^k=O^{k-1}+D^{k-1}-B^k-\rho^kG^k(X^{k-1}+W^k)$$

  **DCPM**：$P(X^{k-1})=\theta_c(X^{k-1})\cdot P_s(X^{k-1})-P_o(X^{k-1})$（Eq. 19，中心差分 + 通道注意力产生 $\theta$），$W^k=\mathrm{Conv}_{T2}(P(\mathrm{Conv}_{T1}(X^{k-1})))$（Eq. 20）。它替代手工先验 $W^k=CT/(|O^{k-1}|+\varepsilon)$（Eq. 18）：后者需调参且除法会出现 Inf；DCPM 把对比度先验做成可学网络，等价于调制正则强度——低显著区被压制、高对比区保留。核尺寸 $s=17$、注意力压缩比 $r=4$。
- **IRM**（Eq. 22）：$D^k=M^k(B^k+O^k)$，$M$ 为 [Conv+ReLU]+$l_D$×[Conv+BN+ReLU]+Conv，保证分解与输入一致。
- **结构取值**：$C=32$；ConvLSTM 隐/胞状态 32、核 3×3；RB 为 [Conv+BN+ReLU+Conv+BN+Skip]；$K=6$、$l_O=6$、$l_D=3$；全部卷积 3×3、stride 1，**无下采样**（为保留可解释运算，作者在局限中自述）。

**算法→网络对应（Fig. 5 整理）**

| 迭代式 | 网络层 | 具体实现 |
|---|---|---|
| (8) $B^k=\mathrm{prox}_\mu(D^{k-1}-O^{k-1})$ | BAM | proxNet：Conv→RB→MAM(ConvLSTM)→RB→Conv + 残差，Eq. 16 |
| (8) 中的可学深度正则项 | MAM | $[B_h^k,B_c^k]=\mathrm{ConvLSTM}(B^{k-1},\cdot)$，Eq. 15 |
| (13)/(18) $O$ 步梯度 $\rho^k\nabla(W^kO^{k-1})$ | OEM | $G(\cdot)$=[Conv+ReLU]，$\gamma=0.5$，Eq. 17 |
| 手工权重 $W^k=CT/(|O^{k-1}|+\varepsilon)$ | DCPM | 可学 $\theta_c$ 中心差分，$s=17$，Eq. 19–21 |
| (14) $D^k=B^k+O^k$ | IRM | $D^k=M^k(B^k+O^k)$，Eq. 22 |
| 学习参数 $\Theta$ | — | $\{\Theta^k_{\mathrm{BAM}},\Theta^k_{\mathrm{OEM}},\Theta^k_{\mathrm{IRM}},\rho^k\}_{k=1}^K$ |

### 3.3 损失与训练

$$L_{All}=L_{SoftIoU}+\sigma L_{MSE}=1-\frac{1}{N_t}\sum_i\frac{TP}{FP+TP+FN}+\frac{\sigma}{N_t N}\sum_i\|D^K-D\|_F^2$$

同时监督掩膜与重建图像，$\sigma=0.1$（消融选优）。Adam + 多项式衰减 $(1-\mathrm{iter}/\mathrm{total})^{0.9}$；IRSTD：lr $10^{-4}$、batch 8、800 epoch（SIRST-Aug 400）；VS：lr $5\times10^{-4}$、batch 4、400 epoch；DD：200/400 epoch、lr $10^{-4}$；RTX 3090；IRSTD 训练统一 resize 到 256×256，VS 在全尺寸图评测。

### 3.4 符号速查

| 符号 | 含义 |
|---|---|
| $D,B,O$ | 观测/重建图、低秩背景、稀疏目标矩阵 |
| $D^k$ | 第 $k$ 阶段重建（IRM 输出），$D^0=$ 原图 |
| $R(B),S(O)$ | 可学习的背景/目标隐式正则项（代替核范数与 $\ell_1$） |
| $\gamma,\rho^k$ | 惯性系数（网络取 0.5）；逐阶段可学梯度步长 |
| $G(\cdot)$ | 拟合 $\nabla S$ 的 [Conv+ReLU] 网络（$l_O=6$） |
| $[B_h,B_c]$ | MAM 的 ConvLSTM 隐状态/细胞状态（背景记忆） |
| $W^k,P(\cdot)$ | DCPM 输出的深度对比先验；带可学 $\theta_c$ 的中心差分算子 |
| $M^k$ | IRM 的重建子网 |
| $K,C$ | 展开阶段数（6）、通道数（32） |

## 4. 实验

### 4.1 数据与指标

- **IRSTD**：NUDT-SIRST（1327 张 256²，50:50）、IRSTD-1K（1000 张 512²，按 [94] 改 80:20）、SIRST（427 张，80:20）、SIRST-Aug（9070 张 256²，8525/545）；指标 IoU、F1、$P_d$、$F_a$（$10^{-5}$）、ROC/AUC。
- **VS**：DRIVE（40 张 584×565）、CHASE DB1（28 张，20/8）、STARE（20 张，80/20）；Acc/Sen/Pre/AUC/F1/IoU。
- **DD**：NEU-Seg（4470 张 200²，3630/840）、SD-saliency-900（900 张，810/900）；S-measure、MAE、IoU、F1。

### 4.2 主结果（Table 10，IRSTD；IoU/F1/$P_d$/$F_a$，Params 与 GPU 时间）

| 方法 | NUDT-SIRST | IRSTD-1K | SIRST | SIRST-Aug | Params(M) | GPU(s) |
|---|---|---|---|---|---|---|
| RPCANet [32] | 89.31/94.35/97.14/2.87 | 63.21/77.45/88.31/4.39 | 70.37/82.61/95.41/7.42 | 72.54/84.08/98.21/34.14 | 0.680 | 0.0217 |
| ILNet [119]（强基线） | 93.14/96.45/99.47/2.00 | 61.23/75.96/94.85/5.40 | 66.51/79.89/98.17/10.90 | 72.40/83.99/98.21/26.40 | 4.039 | 0.0423 |
| **Ours-S3** | 92.70/96.21/98.31/1.67 | 64.40/78.34/92.78/5.56 | 75.52/86.06/100.0/8.70 | 73.90/85.01/98.90/28.64 | 1.435 | 0.0262 |
| **Ours-S6** | **94.39/97.12/98.41/1.34** | 64.93/78.73/89.70/4.35 | 74.76/85.47/100.0/10.77 | **74.89/85.44/98.76/28.00** | 2.915 | 0.0471 |
| **Ours-S9** | 93.97/96.89/98.41/1.44 | 63.23/77.48/89.35/4.28 | 72.62/84.14/100.0/9.57 | 73.13/84.48/97.66/32.18 | 4.396 | 0.0627 |

- 相对 RPCANet 的标注增益（S6）：NUDT-SIRST +5.08 IoU/+2.77 F1、SIRST +4.39/+2.86、SIRST-Aug +2.35/+1.36、IRSTD-1K +1.72/+1.28；NUDT-SIRST 虚警 2.87→1.34。
- 处在 IRSTD 最强一档：同表 L2SKNet 93.08、ILNet 93.14、RSF-ConvUNet 92.35 均低于 94.39；参数 2.915M 远低于 UIUNet 50.54M、TherNetV1 84.07M；S6 GPU 0.0471 s/张。
- AUC（Table 11）：S6 在 NUDT-SIRST 99.27（RPCANet 96.50）、IRSTD-1K 95.04（88.58）、SIRST 99.31（91.58），但 **SIRST-Aug 95.52 低于 RPCANet 的 96.01（−0.49）**；S3 在该集为 99.43。
- VS（Table 12）：S6 在 DRIVE F1 82.58（+0.43）、IoU 70.35（+0.61）、Acc 96.91；CHASE DB1 F1 80.07（+2.07）、IoU 66.81（+2.81）；STARE 基本持平（F1 77.33 vs 77.15）。
- DD（Table 13）：S6 在 NEU-Seg IoU 80.32（+4.10）、F1 89.09（+2.58）、Sm 85.75；SD-saliency-900 IoU 83.30（+2.02）、F1 90.89（+1.21）。作者自评 "improvements are smaller…defects tend to be larger and less sparse"。

### 4.3 消融（NUDT-SIRST，除注明）

**MAM 传输策略（Table 2，IoU/F1/$P_d$/$F_a$）**

| 策略 | IoU | F1 | $P_d$ | $F_a$ |
|---|---|---|---|---|
| Plain（RPCANet 式） | 92.33 | 96.02 | 97.35 | 1.70 |
| TT / CT [72] | 91.52 / 91.70 | 95.57 / 95.67 | 96.85 / 97.67 | 1.93 / 1.95 |
| HT [73] | 91.87 | 95.76 | 97.67 | 2.31 |
| SK / LSK / MoE / Mamba | 93.75 / 92.15 / 93.90 / 92.06 | 96.77 / 95.91 / 96.85 / 95.86 | 98.62 / 96.61 / 97.78 / 98.77 | 1.57 / 1.62 / 1.36 / 2.61 |
| **Our MAM** | **94.39** | **97.12** | 98.41 | **1.34** |

- 直接相加（TT/CT）**低于** Plain，作者归因于逐元素相加只能逼近边缘等初级特征（Fig. 11 中背景/目标划分错乱）；MAM 相对 Plain 提 IoU +2.06、$F_a$ 降 0.36。SK 提精度、MoE 降虚警、Mamba 取最高 $P_d$（98.77）但 4.928M 参数。
- 特征提取器深度（Table 1，$l_B$/RB）：$l_B=1,2,3$ 为 92.26/92.27/92.02，two RBs 93.65，single RB 94.39——残差结构优于堆卷积，过深反而掉点，故 MAM 前后各取一个 RB。
- 重建质量（Table 3，IRSTD-1K）：RPCANet SSIM 45.35 / PSNR 21.51 / MAE 6.69；w/o MAM 42.66/21.08/7.15；RPCANet++ **58.56/22.20/6.08**——说明 MAM 不只是"提目标"，而是稳住背景估计。
- **Lipschitz 必要性（Table 4）**：Non-Lipschitz 版在 $K=3/6/9$ **全部不收敛**；Lipschitz 版 92.70/96.21、94.39/97.12、93.97/96.89，Fig. 13 其损失震荡不收敛。
- **DCPM（Table 5）**：w/o DCPM 90.99/95.24/96.51/2.50；+CDC（固定 $\theta$）91.74；+SE 90.58；+CBAM 91.78；+SAM 94.06/96.94/98.94/1.48（10.79M）；+DCPM 在 $s=3/5/9$ 为 93.15/93.15/93.43；Ours（$s=17$）94.39。原文称"中心差分"带来 +0.75 IoU、$F_a$ 降 30%，可学 $\theta_c$ 再带来 +2.65 IoU。
- **OEM 结构（Table 6）**：$l_O$ 2→4 提升（92.27→92.89），8/10 回落（92.68/92.60），取 6；只用 $O^{k-1}$ 作输入 IoU 掉 1.90（92.49）；特征拼接 93.27 < Plus 相加 94.39。
- **阶段数（Table 7）**：$K=1\to6$ 单调上升 86.69→90.61→92.70→93.01→93.52→94.39，$K=7/9$ 回落 93.50/93.97；SIRST-Aug 上 $K=6$（74.89）亦最优；参数 0.447M→4.396M；$K$ 上限受显存限制。
- **损失权重（Table 8）**：$\sigma=0$ 时 93.78，$\sigma=0.1$ 时 94.39（RPCANet 88.23→89.31），两者均在 $\sigma=0.1$ 最优，故取 0.1。
- **模块逐项（Table 9，SIRST-Aug）**：Config 1（OEM+BAM，无背景正则、$D=B+O$）60.48 → 2（+背景重建损失）61.99 → 3（+IRM）68.75 → 4（+MAM）72.30 → 5（+DCPM）73.60 → 6（两者）74.89。原文记相对 Config 1 的累计提升为 1.51/8.27/11.82/13.12/14.41，MAM、DCPM 单独（相对 Config 3）提升 3.55、4.85。

### 4.4 可解释性验证（Fig. 8–12）

- 逐阶段热图：$B^k$ 从仅边缘→逐步纳入强度变化与非局部结构；$O^k$ 的杂波/虚警被逐级抑制、轮廓变锐（Fig. 8）。
- 低秩度：对 $B^k$ 做 SVD 取逐秩奇异值（Eq. 24）；RPCANet++ 随阶段递增奇异值更快趋零，而无 MAM 版本与 RPCANet 的第 6 层均值奇异值甚至超过原图（背景高估）。
- 稀疏率：$r_s=\|O^k\|_0/(H\times W)$（Eq. 25），随阶段迅速收敛到稳定低值且低于 RPCANet，与 Fig. 10 热图一致。

## 5. 结论、局限与可迁移点

- **作者结论**：把松弛 RPCA 的闭式迭代逐条映射为 BAM/OEM/IRM，并加 MAM（记忆背景）与 DCPM（对比度先验），即可在保持可解释结构的同时取得 IRSTD/VS 的 SOTA 与 DD 的竞争力；低秩/稀疏事后指标证实内部传播符合理论先验。
- **作者自述局限**：(1) 只适合稀疏/微小目标——Fig. 20 显示目标面积 >15% 后不如 U-Net/A-Net；(2) "稀疏即目标"会与类目标的稀疏虚警混淆（Fig. 21）；(3) 无下采样导致推理速度次优，参数/可解释性平衡待改进；未来引入时空/多模态与背景感知先验。
- **我观察到的局限**：
  1. **可解释性是"事后"而非"因果"**：低秩度/稀疏率只验证 $B^k$、$O^k$ 的谱与支撑性质，未做干预实验（如抽取某阶段、破坏 MAM 记忆后指标与性能的对照），难以区分"网络学到的低秩"与"低秩带来的性能"。
  2. **表格与正文小不一致**：正文称 DCPM 核 $s=9\to17$ 带来 "+0.94 IoU"，Table 5 实为 93.43→94.39（+0.96）；正文列 $l_O\in\{2,4,6,8,10\}$，抽取到的 Table 6 缺 $l_O=6$ 一行。审稿时应要求补齐。
  3. **增益随目标变大消失**，且 SIRST-Aug AUC 反降、S9 在 IRSTD-1K/SIRST 上低于 S6——"越深越好"不成立，$K$ 与 $\rho$、正则化存在隐式耦合，论文未解释。
  4. **绕开 SVD 的代价未量化**：全文未给 FLOPs/显存对比，只有一个运行时数字（0.0471 s/张），"用卷积替代 SVD 更省"缺少直接证据。
  5. **协议公平性**：IRSTD 图像统一 resize 到 256×256、IRSTD-1K 改 80:20，与部分基线原始协议不一致；基线"用官方实现重训"但训练预算是否对齐未说明。
- **可迁移到 IRSTD**：
  - 把"迭代算法 ↔ 网络层"的映射当**设计语言**：凡带物理分解先验的问题（BFS、条带噪声、海面杂波）都可按"$B$ prox / $O$ 梯度 / $D$ 重组"拆三层，模块职责可解释，而非自由堆叠。
  - **记忆增强**直击展开网络通病（单通道特征逐层传递丢上下文）；对需要跨阶段保背景一致的任务（含视频/时序 IRSTD）可直接搬 ConvLSTM 隐状态。
  - **可学 $\theta$ 的中心差分**是把显式手工先验（重加权 $W$）改造成可学模块的模板，可迁移到 patch-tensor 方法的加权项。
  - **事后验证指标**（逐阶段奇异值、稀疏率）成本极低，可作为 DUN 类论文的"可解释性自检"标配；建议再加"抽取/删除某阶段"的干预消融。
  - 结果给出经验边界：**目标越稀疏（IRSTD），RPCA 展开收益越大**（+5.08 IoU）；到 DD 这种大面积目标收益收窄到 +2~4，不宜指望它替代通用分割器。

## 6. 引用

```bibtex
@article{wu2026rpcanetpp,
  title   = {RPCANet++: Deep Interpretable Robust PCA for Sparse Object Segmentation},
  author  = {Wu, Fengyi and Dai, Yimian and Zhang, Tianfang and Ding, Yixuan and Yang, Jian and Cheng, Ming-Ming and Peng, Zhenming},
  journal = {arXiv preprint arXiv:2508.04190v2},
  year    = {2026},
  note    = {v1: 2025-08; v2: 2026-12-23}
}
```
