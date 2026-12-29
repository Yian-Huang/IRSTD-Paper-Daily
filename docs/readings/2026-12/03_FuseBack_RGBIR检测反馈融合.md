# 03 · FuseBack：融合到编码器的反馈用于 RGB–IR 目标检测 / FuseBack: Fusion-to-Encoder Feedback for RGB–IR Object Detection

> **arXiv**：2612.11157（2026-12-07，cs.CV）｜**代码**：原文未给出；论文承诺录用后以 research-only 许可公开代码、UAV2UAV 数据及固定划分
> **作者**：Xianhui Liu, Kunyu Peng, Siqi Jiang, Qingzhuo Wang, Hanli Wang, Rui Feng
> **单位**：原文 PDF 首页未列出作者单位（仅列作者姓名，无机构/城市/邮箱信息），无法从原文核实
> **一句话**：现有 RGB–IR 检测是"提取→融合→预测"的单向流水线；FuseBack 把第 ℓ 层融合共识作为 top-down 校正信号回灌第 ℓ+1 层单模态编码器，在单次前向内闭合"融合→编码器"回路，并在 LLVIP/UAV2UAV 上达到 SOTA。

> **Abstract（原文照录）**：RGB–infrared (RGB–IR) object detection enables robust perception under adverse illumination by leveraging the complementary properties of visible and thermal imagery. However, existing methods largely follow one-way feed-forward pipelines, in which fused multimodal semantics are used only for downstream detection and never refine the upstream modality-specific representations. Degraded features therefore persist uncorrected and carry spectral noise and background clutter into fusion as cross-modal interference. We propose FuseBack, a feedback-driven framework that establishes an explicit fusion-to-encoder feedback path: the fused semantics obtained at one pyramid level are fed back as a top-down corrective signal that guides modality-specific feature extraction at the next level, within a single forward pass. A Spectro-Semantic Purifier (SSP) suppresses spectral noise and background clutter before fusion, and a Modality-Decoupled Fusion Feedback (MDFF) module fuses decoupled shared and specific representations and routes the fused consensus back to recalibrate the modality-specific encoders. To stress-test fusion on tiny targets, we further introduce UAV2UAV, the first large-scale geometrically aligned RGB–IR air-to-air benchmark for multi-rotor UAV detection, with 11,203 aligned pairs spanning day–night conditions and every target under 5% of the image area. FuseBack achieves state-of-the-art results on LLVIP and UAV2UAV and the best mAP@50 on FLIR, generalizes to one-stage, two-stage, and transformer-based detectors, and measurably raises the target-to-background distinctiveness of the features it refines.

## 1. 研究问题与动机
- **任务**：给定几何对齐的 RGB/IR 图像对，输出目标框；LLVIP/FLIR 面向地面行人/车辆，UAV2UAV 面向空中多旋翼小目标。
- **痛点一（开环）**：主流 RGB–IR 检测按"模态编码→融合→检测头"单向前馈，融合语义只服务下游预测、从不回传修正上游特征；编码器自身的退化特征（光谱噪声、背景杂波）因此原样进入融合，成为跨模态干扰。
- **痛点二（中间层交换缺少仲裁）**：ICAFusion、RSDet、Fusion-Mamba 等中期融合虽更早交互，但多为同层横向交换，融合前未对两模态可靠性加权，"交换的是未仲裁的原始证据而非共识"；循环式 fuse-and-refine 也只是复用同层融合特征，仍不指导后续编码阶段。
- **痛点三（top-down 反馈未被用于跨模态）**：Feedback CNN、Feedback Networks、DetectoRS 等已验证 top-down 调制，但反馈信号是同一流更深/更晚的版本，且常以递归展开或二次 backbone 前递为代价；尚无工作让"融合后的跨模态共识"驱动单模态编码器。
- **基准缺口**：LLVIP 已近饱和（mAP@50 逼近 98），近年方法差距常在零点几个点；DroneVehicle/ATR-UMOD 等空对地数据目标较大，Det-Fly 仅可见光，MMFW-UAV 仅固定翼，Tavaris 等数据小且未对齐——缺少"极小空中目标 + 几何对齐 RGB–IR"测试床。
- **本文问题**：能否在不引入测试时迭代、教师网络/蒸馏、额外 backbone 前递的前提下，让融合共识在单次前向中反向校正模态特异编码，尤其在单模态证据最弱的小目标/低光场景？

## 2. 核心贡献
- 提出 **FuseBack**：显式建立"融合→编码器"反馈路径，第 ℓ 层融合共识经 FGA 回灌第 ℓ+1 层模态特异编码器，逐层校正特征提取；单次前向完成，无测试时迭代、循环展开、教师网络或蒸馏损失。
- 提出 **SSP**：融合前对两模态分别做频域全局噪声滤波 + 语义域局部杂波抑制，再通道门控融合，为反馈提供更干净的语义。
- 提出 **MDFF**：把表示解耦为共享/特有分支，以 GWF（残差投影 + 可变形卷积对齐 + 分组卷积 + SE）产生融合共识，并用 FGA 把共识作为 key/value、以模态特有特征为 query 进行反馈。
- 构建 **UAV2UAV**：首个大规模几何对齐的 RGB–IR 空对空多旋翼基准，11,203 对、130 段飞行序列，全部目标 <5% 图像面积，覆盖昼夜。
- 在 LLVIP/UAV2UAV 上取得 SOTA、FLIR 上取得最佳 mAP@50，并在 YOLOv8l/Faster R-CNN/Deformable DETR 上验证可移植；表征层面证明反馈提升目标–背景区分度，且对初始较弱模态增益最大。

## 3. 方法
**总体流程**：$\{I_{\text{rgb}},I_{\text{ir}}\}$ → SSP 净化 → 五级金字塔（共享分支 + 模态特有分支）→ 第 3–5 层 GWF 融合 → 第 ℓ∈{3,4} 层 FGA 将 $F^{\text{fused}}$ 回灌到下一层特有分支 → 检测头（YOLOv5/v8，亦可接 Faster R-CNN/Deformable DETR）。训练加入 DAO 对齐损失；推理为单次前向。

**SSP（融合前净化）**：频域分支对 $I_x$ 做 DFT，并由幅度谱预测逐频点掩码：
$F_x(u,v)=\mathrm{DFT}(I_x),\quad M_x^{\text{fre}}(u,v)=\sigma\!\left(\mathrm{Conv}(|F_x(u,v)|)\right),\quad I_x^{\text{fre}}=\mathrm{IDFT}\!\left(F_x\odot M_x^{\text{fre}}\right)$
（逐元素乘频域掩码后逆变换；针对 IR 热晕、低光 RGB 传感器噪声等全局噪声）。语义分支用固定高斯基核平滑可学习显著性掩码：
$I_x^{\text{sem}}=I_x\odot\left(G*\sigma\!\left(\mathrm{Conv}(\mathrm{ResBlocks}(I_x))\right)\right)$
（抑制局部背景杂波、突出细小目标，平滑防止响应碎片化）。两路经轻量共享编码器后按通道门控自适应融合：
$\alpha_x=\sigma\!\left(W[F_x^{\text{fre}},F_x^{\text{sem}}]\right),\quad F_x^{\text{out}}=\alpha_x\odot F_x^{\text{fre}}+(1-\alpha_x)\odot F_x^{\text{sem}}$
（$W$ 为 GAP 后的两层 MLP）。图 4 报告高频能量抑制 36.8%、低频仅变 0.2%；图 7 报告 SNR：IR 8.3→9.2、RGB 8.1→8.3。

**MDFF：共享/特有解耦与 GWF**：每个模态维护共享分支（共享权重，模态不变语义）与特有分支（模态独有线索，RGB 纹理/IR 热对比），五级金字塔：
$F_{x,i}^{\text{sha}}=E_i^{\text{sha}}(F_{x,i-1}^{\text{sha}}),\quad F_{x,i}^{\text{spe}}=E_{x,i}^{\text{spe}}(F_{x,i-1}^{\text{spe}}),\ i=2,\ldots,5$
默认在 3–5 层融合。GWF 先注入共享上下文并对齐、再分组建模跨模态相关：
$F_x^{\text{cmp}}=F_x^{\text{spe}}+\mathrm{Conv}([F_x^{\text{sha}},F_x^{\text{spe}}]),\quad \tilde F_x=\mathrm{DConv}(F_x^{\text{cmp}})$
$F^{\text{gw}}=\mathrm{GWConv}(\tilde F_{\text{rgb}},\tilde F_{\text{ir}}),\quad F^{\text{fused}}=\mathrm{SE}(F^{\text{gw}})$
（DConv 处理残余几何错位；RGB–IR 对应通道成组做 GWConv；SE 建模全局通道依赖）。解耦是为避免反馈时模态异质性带来的语义歧义。

**FGA（反馈信号如何产生并回灌）**：第 ℓ 层以特有分支特征为 query、同层融合表示为 key/value：
$A_{x,\ell}=\mathrm{Attn}\!\left(F_{x,\ell}^{\text{spe}},F_{\ell}^{\text{fused}}\right),\quad \hat F_{x,\ell}=F_{x,\ell}^{\text{spe}}+\sigma(\delta)\,A_{x,\ell}$
（$\sigma(\delta)$ 为每层每模态一个可学习标量门，控制反馈强度），随后接 LN+前馈子层；$\hat F_{x,\ell}$ 替换 $F_{x,\ell}^{\text{spe}}$ 作为第 ℓ+1 层特有分支编码器的输入，而共享分支仍用未精化输入。只在 ℓ∈{3,4} 施加，ℓ=5 无后续编码阶段故省略。**反馈信号 = 同层跨模态融合共识**，不是另一模态原始特征、也不是更深同流特征；方向为高层→下层，目的是"用高水平融合语义指导下一层提取"，而非同层混合互补线索。

**损失与训练**：
$\mathcal{L}=\mathcal{L}_{\text{focal}}^{\text{cls}}+\mathcal{L}_{\text{box}}^{\text{GIoU}}+\lambda_{\text{dao}}\mathcal{L}_{\text{dao}},\quad \mathcal{L}_{\text{dao}}=\frac{1}{|D|}\sum_{\ell\in\{3,4,5\}}\sum_{j=1}^{|D|}\sum_{i<k}\left\|r_{j,\ell}^{(i)}-r_{j,\ell}^{(k)}\right\|_2$
其中 $r_{j,\ell}^{(i)}$ 是模态 $i$ 样本 $j$ 在第 ℓ 层共享分支的 GAP 向量。DAO 只作用于共享分支，故特有分支编码器不接收对齐梯度、只受检测损失驱动，避免模态特有线索被拉平；$\lambda_{\text{dao}}=0.05$（取值 $0,0.05,0.1,0.5,1.0$ 中 0.05 处 93.4/49.7 最佳）。

**训练/推理开销**：训练 100 epoch、batch 4、SGD、A100，无额外教师；**原文未给出训练时长、显存及相对基线的训练开销**。推理无测试时迭代/循环展开；YOLOv5l 版 209.0 GFLOPs、132.3M 参数，YOLOv8l 版 241.2 GFLOPs、130.1M；640×640 下 Jetson AGX Orin 21 FPS、A100 26.6 FPS。**原文未给出关闭反馈/SSP 时的 GFLOPs 对照**，故反馈本身的推理增量无法单独剥离；其开销体现为每层一次注意力 + 标量门，而非二次 backbone。

| 符号 | 含义 |
| --- | --- |
| $I_x,\ x\in\{\text{rgb},\text{ir}\}$ | 成对输入图像 |
| $M_x^{\text{fre}}$ | 由幅度谱预测的频域掩码 |
| $F_{x,i}^{\text{sha}},F_{x,i}^{\text{spe}}$ | 第 i 层共享/模态特有分支特征 |
| $F_{\ell}^{\text{fused}}$ | 第 ℓ 层 GWF 融合表示（FGA 的 key/value） |
| $A_{x,\ell}$ | FGA 注意力输出 |
| $\sigma(\delta)$ | 每层每模态可学习反馈强度门（$\delta$ 为标量） |
| $r_{j,\ell}^{(i)}$ | 共享分支 GAP 描述子，用于 DAO |
| $\lambda_{\text{dao}}$ | 对齐损失权重（0.05） |

## 4. 实验
- **数据集**：LLVIP 12,025 训练/3,463 测试对；FLIR 对齐子集 4,129/1,013 对；UAV2UAV 7,841/3,362 对（130 段序列；观测机 DJI M300 + Zenmuse H20T，RGB 2000×1500、IR 640×512，统一缩放 640×512；时间对齐阈值 20 ms，ECC 后框中心偏移 7.9±3.9 px→3.1±1.7 px）。
- **指标**：mAP@50 与 mAP@50:95，按 YOLOv5 标准评测协议；FuseBack 主结果及 UAV2UAV 上重训的 DEYOLO/Super-YOLO 取 3 个随机种子（mean±std）。
- **实现**：YOLOv5l/YOLOv8l，输入 640×640，100 epoch，SGD，momentum 0.937，weight decay $5\times10^{-4}$，lr 0.01 线性衰减至 1%，batch 4，warm-up 3 epoch，A100；Table 4 中的基线均按统一协议从零重训（WaveMamba、IGIANet 未开源，仅引用公开数字）。

| 数据集 | 方法 | mAP@50 | mAP@50:95 |
| --- | --- | --- | --- |
| LLVIP | FuseBack-YOLOv5l | 97.9±0.11 | 67.2±0.27 |
| LLVIP | FuseBack-YOLOv8l | 98.6±0.09 | 67.7±0.34 |
| LLVIP | WaveMamba†（YOLOv8） | 98.3 | 66.0 |
| FLIR | FuseBack-YOLOv5l | 85.6±0.31 | 46.1±0.33 |
| FLIR | FuseBack-YOLOv8l | 88.7±0.34 | 48.4±0.29 |
| FLIR | WaveMamba† / IGIANet† | 88.4 / 85.0 | 48.1 / 49.4 |
| UAV2UAV | FuseBack-YOLOv5l | 93.4±0.32 | 49.7±0.37 |
| UAV2UAV | FuseBack-YOLOv8l | 94.0±0.28 | 50.2±0.19 |
| UAV2UAV | DEYOLO / Super-YOLO | 90.1±0.43 / 90.9±0.37 | 47.9±0.36 / 39.8±0.54 |
| UAV2UAV | 最强单模态 IR-only（Deform. DETR） | 87.0 | 42.2 |

- **主结果解读**：LLVIP 上 YOLOv8l 版 98.6/67.7，较 WaveMamba† 仅 mAP@50 +0.3、mAP@50:95 +1.7，符合该集接近饱和的判断；FLIR 上 v8l 版 mAP@50 最佳（88.7 vs 88.4），但 mAP@50:95 仍低于 IGIANet†（48.4 vs 49.4），"best mAP@50"不等于全面领先。
- **受控比较**：UAV2UAV 上 Table 4 基线全部重训，最能支持结论：93.4/49.7 较 Super-YOLO +2.5 mAP@50、较 DEYOLO +1.8 mAP@50:95（论文称两个差距均超过 3σ），较最强单模态 IR-only（87.0/42.2）高 +6.4/+7.5；RGB-only 最好仅 81.6/38.0。
- **光照与场景**：Bright 96.1/55.4、Dark 90.3/47.3，Dark 上领先第二名 +5.3/+5.6（第二名 DEYOLO 85.0/41.7）；Bright→Dark 仅降 5.8 个点（TarDAL 87.2→69.2、RSDet 89.8→74.2）。分场景 mAP@50：Forest 96.4 最高、Sky 92.2、Urban 90.4、Mountain 83.7 最低；mAP@50:95 极差 18.7、mAP@50 极差 12.7。

| 变体（YOLOv5l，shared–specific 基线） | LLVIP AP50 / AP50:95 | UAV2UAV AP50 / AP50:95 |
| --- | --- | --- |
| Baseline | 92.4 / 61.4 | 87.4 / 44.2 |
| + GWF | 94.9 / 63.9 | 89.2 / 46.0 |
| + SSP | 95.8 / 64.9 | 90.6 / 47.3 |
| + Refine w/o Guidance | 96.4 / 65.3 | 91.5 / 47.9 |
| + FGA (Ours) | 97.9 / 67.2 | 93.4 / 49.7 |

- **反馈的净贡献（Table 7）**：无融合引导的精化只带来 +0.6/+0.9 mAP@50，FGA 带来 +2.1/+2.8，故"融合引导"本身贡献 +1.5/+1.9；该设计把"多加一个精化模块"与"融合共识回灌"分离开。协同性：从完整模型去掉 SSP 在 UAV2UAV 掉 1.8 mAP@50（大于无 FGA 时 SSP 单独带来的 +1.4），FGA 增益也从无 SSP 的 +2.4 增至有 SSP 的 +2.8。
- **解耦与 DAO（Table 9）**：Unified 95.1/65.4、Decoupled w/o DAO 96.1/66.2、+DAO 97.9/67.2（UAV：91.0/46.8 → 92.0/48.0 → 93.4/49.7）；解耦各 +1.0，DAO 加 +1.8/+1.4，二者均不可少。λ_dao 在 0.05 达峰，更大值干扰检测主目标但下降平缓。
- **SSP/GWF 拆解（Table 10–11）**：UAV2UAV 上 SSP off 91.6/48.1、freq 92.9/49.2、sem 92.6/48.8、both 93.4/49.7；freq 支路使 COCO AP_s 47.3→48.4、AP_m 54.0→55.1，说明被抑制的是背景噪声而非小目标细节；两掩码并行（93.4/49.7）优于串行（92.8/48.2）。GWF 留一：去 DConv / 去成对分组 / 去 SE 后 UAV2UAV mAP@50 为 92.5/92.7/93.0（原 93.4），错位对齐贡献最大。
- **表征诊断（Table 8）**：FGA 前后目标–背景区分度 $R_z$ 在 8 个"层×模态"组合全部提升；UAV2UAV ℓ3 IR 0.63→0.88（77.8% 图像变好）、RGB 1.50→1.62（67.4%）；LLVIP ℓ3 RGB 1.33→1.57（78.1%）、IR 1.70→1.76（58.6%）。作者据此称反馈"向初始较弱模态倾斜"，但"弱"仅由 $R_z$ 界定（见 §5）。
- **跨架构与效率**：Faster R-CNN LLVIP 94.6/54.5→95.7/56.4、UAV 83.1/38.7→88.6/43.9；Deformable DETR LLVIP 96.1/61.9→97.0/63.2、UAV 87.0/42.2→91.7/45.0，UAV 增益更大。参数 132.3M 仍少于 CALNet（195.2M）、CDC-YOLOFusion（153.6M）、RSDet（182.0M）；轻量方法（SLBAF-Net/CFT/DEYOLO）小一个量级但 UAV2UAV mAP@50 低 3.3–14.2。

## 5. 结论、局限与可迁移点
- **作者结论**：SSP 融合前净化、MDFF 解耦融合、FGA 将一层融合共识回灌下一层编码器，三者构成单次前向的反馈式 RGB–IR 检测器；LLVIP/UAV2UAV SOTA、FLIR 最佳 mAP@50，并可迁移到 YOLOv8/Faster R-CNN/Deformable DETR。
- **作者自述局限**：精度优先、非轻量；LLVIP/FLIR 多为原论文协议数字，受控比较依赖 UAV2UAV、消融与跨架构实验；UAV2UAV 单帧单目标、仅多旋翼；未利用时序/自运动线索；山地场景仍最难（83.7/40.1）。
- **观察一（反馈范围比宣称窄）**：FGA 只在 ℓ=3,4 两层生效、只改特有分支，共享分支不精化；"单次前向"意味着这是沿层的一次性 top-down 调制而非迭代闭环，第 5 层直接省略，实际闭环深度有限。
- **观察二（"弱模态"定义与单模态精度不一致）**：UAV2UAV 上 IR-only 检测器 87.0/42.2 明显强于 RGB-only 的 81.6/38.0，但 $R_z$ 显示 ℓ3 IR 仅 0.63、RGB 1.50；以 $R_z$ 定义的"初始较弱模态"并不等于单模态检测更弱的模态，该结论应限定在 $R_z$ 指标内，不能直接外推为"反馈弥补了更弱检测模态"。
- **观察三（开销证据不完整）**：论文给出绝对 GFLOPs/参数量与 FPS，却未给去掉反馈/SSP 的同配置对照，也未报告训练时长与显存，"开销可控"缺乏相对基线的直接证据。
- **观察四（公平性边界）**：消融与 $R_z$ 仅在 YOLOv5l 上做，YOLOv8l 只出现在主表；FLIR 上 mAP@50:95 仍低于 IGIANet（48.4 vs 49.4）。
- **对 IRSTD 的启发**：① 单模态红外小目标检测可借鉴"高层上下文→浅层编码器"的一次性 top-down 反馈，用可学习标量门控制强度以规避递归开销；② SSP 的频域掩码 + 语义掩码双支路可用于抑制红外背景杂波，并以 AP_s 检验小目标细节是否被误删；③ $R_z$ 这类目标–背景区分度可作小目标特征质量的表征级诊断；④ UAV2UAV 的"全部目标 <5% 面积 + 昼夜"可作小目标检测压力测试集；⑤ 共享/特有解耦 + 仅共享分支对齐（DAO）可迁移到其他异源配对任务，但须保留"对齐不拉平特有线索"的设计约束。

## 6. 引用
```bibtex
@misc{liu2026fuseback,
  title = {FuseBack: Fusion-to-Encoder Feedback for RGB-IR Object Detection},
  author = {Liu, Xianhui and Peng, Kunyu and Jiang, Siqi and Wang, Qingzhuo and Wang, Hanli and Feng, Rui},
  year = {2026},
  eprint = {2612.11157},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV}
}
```
