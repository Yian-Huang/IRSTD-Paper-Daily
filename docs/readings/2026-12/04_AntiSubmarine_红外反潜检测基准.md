# 04 · 面向水下航行器的红外反潜检测：真实基准与方法 / Infrared Anti-Submarine Detection for Underwater Vehicles: A Realistic Benchmark and Methodology

> **arXiv**：2612.10532v1 [cs.CV]（2026-12-07）｜**代码/数据**：原文承诺录用后公开 https://github.com/AVP-Group/AVP-IR-Wake-Seg（目前获取状态原文未给出）
> **作者**：Guoyi Zhang, Yanjin Du, Zhengyao Zhao, Tongsu Zhang, Guangsheng Xu, Siyang Chen, Han Wang, Xiangpeng Xu, Xiaohu Zhang（通讯作者：Xiangpeng Xu, Han Wang, Xiaohu Zhang）
> **单位**：中山大学航空航天学院飞行器视觉感知实验室（Aircraft Visual Perception (AVP) Lab, School of Aeronautics and Astronautics, Sun Yat-sen University），中国深圳 518107；致谢海军工程大学振动与噪声研究所、舰船振动与噪声全国重点实验室协助标注
> **一句话**：面向"无冷却水排放"的水下航行器，作者用三年实测数据建成 59,607 张像素级红外尾迹基准（无风训练、风浪测试），并提出"浅层 CNN 找弱涡旋 + 冻结 Hiera/ViT 做全局判别"的 LRNet，在 11 项指标上全面超过 31 个 SOD/COD/IRSTD 方法（Dice 0.7778、IoU 0.6956）。

> **英文摘要（原文照录）**：Small uncrewed underwater vehicles pose increasing challenges to conventional underwater surveillance owing to their low acoustic and magnetic signatures. Infrared anti-submarine detection exploits thermal-wake imaging as a complementary sensing approach, in which hydrodynamic displacement disturbs the naturally occurring cool-skin layer and generates detectable surface thermal signatures, even without cooling-water discharge. However, progress in this direction is hindered by the lack of pixel-wise annotated real-world datasets and dedicated segmentation methods. The weak thermal responses and spatially discontinuous structures of thermal wakes make local vortex perception difficult, while wind-driven vortices and thermal fronts can exhibit similar local appearances, requiring large-scale contextual reasoning for reliable discrimination. To facilitate research on this task, we establish AVP-IR-Wake-Seg, a large-scale real-world benchmark comprising 59,607 pixel-wise annotated infrared images collected over three years. It covers diverse underwater vehicle types, geographic locations, and environmental conditions, with an environment-aware protocol using calm, windless conditions for training and wind-wave conditions for testing. Furthermore, we propose LRNet, a human-vision-inspired network that progressively integrates fine-grained local vortex perception with global feature-correlation reasoning. Specifically, label-decoupled supervision and detail-body feature fusion facilitate faint vortex localization, while proposed LG-Adapter injects local representations into a pretrained Transformer for global wake recognition and background discrimination. Extensive experiments demonstrate that LRNet outperforms 31 state-of-the-art methods across all 11 evaluation metrics. Experiments on camouflaged object detection and infrared small target detection benchmarks further validate the effectiveness of the proposed semantic interaction mechanism. Upon acceptance, the benchmark will be publicly available at https://github.com/AVP-Group/AVP-IR-Wake-Seg.

## 1. 研究问题与动机
- **任务定义**：输入单帧真实海面红外图像 $I\in\mathbb{R}^{H\times W}$，逐像素输出航行器热尾迹二值掩膜，是**分割**而非框检测。目标形态包括连续条带、离散涡旋、点状及混合（Tab. I：Stripes / Vortices / Mixed）。作者强调：此前不存在针对"无冷却水排放"尾迹的像素级检测算法。
- **为什么尾迹可检测（物理链）**：太阳辐射与海–气热交换在海表形成天然的冷皮层（cool-skin layer）；航行器水动力位移扰动冷皮层，即使不排放冷却水，也会在海表留下高灵敏红外相机可见的热尾迹；尾迹可延伸数十倍艇长、持续数分钟（Fig. 1 图注）。
- **信号有多弱**：热像仪 NETD 为 20 mK，而尾迹温差在 millikelvin 量级；Fig. 4(e) 显示约 98% 目标 SCR < 2；Fig. 5 显示有效结构集中在低频，高频几乎全是传感器噪声（LL 子带重建误差约 $10^{-3}$，HH/HL/LH 接近 1）。
- **痛点 1（数据）**：缺少像素级真实标注。框标注内背景占绝对多数（尾迹稀疏、涡旋间有大间隙），严格划分下弱监督会严重过拟合、泛化差；SAM 等 box-to-mask 方法无法可靠勾画弱尾迹，作者只能人工逐像素标注并剔除位置模糊样本（Fig. 3）。
- **痛点 2（方法）**：单个涡旋热响应极弱且空间不连续；风生涡旋、热锋面与尾迹局部外观相似，必须借助大尺度上下文区分。IRSTD 假设点状/高斯/高频，COD 依赖颜色、纹理与高频，均与本任务（低对比、低频、非刚性、轨迹结构）失配；Tab. II 中 EVPv2、ViT-UWA、HFP-SAM 因高频只有噪声而**无法收敛**。
- **为什么现在做**：小型 UUV 声学/磁学特征低，传统面向大型潜艇的探测手段失效；红外尾迹成像是互补手段，但公开基准与专用方法均为空白。

## 2. 核心贡献
- **AVP-IR-Wake-Seg 基准**：59,607 张真实红外图像、三年采集、像素级标注，并给出"平静无风训练 / 风浪测试"的环境感知跨条件评测协议；相比母数据集 AVP-IR-Wake，新增更难的划分、深圳/珠海/天津 2025 秋补采数据与人工精标。
- **LRNet**：受人类层级视觉启发，先用浅层 CNN 定位微弱涡旋（标签解耦监督 + 细节/主体特征融合），再经 LG-Adapter 把局部表征注入冻结的 Hiera 做全局特征关联与背景判别。
- **全面评测**：在 11 项分割指标上超过 31 个 SOD/COD/IRSTD 方法，并给出组件、融合方式、注入位置、适配策略、BGR、标签解耦等系统消融。
- **跨任务验证**：不改结构直接迁移到 COD（COD10K/NC4K/CAMO）与 IRSTD（IRSTD-1K/NUDT-SIRST/NUAA-SIRST），说明"低层–高层语义交互"机制具有通用性。

## 3. 方法
### 3.1 总体流程
- 输入 352×352 红外图 → **涡旋定位阶段**（从零训练的浅层 CNN + Detail-Aware/Body-Aware 解码器，双监督）→ 低层涡旋表征 $F_L$ → **尾迹识别阶段**（冻结的预训练 Hiera + 逐阶段 LG-Adapter）→ 轻量卷积解码器 + 深监督 → 尾迹掩膜。
- 训练/推理差异：Hiera 权重冻结，仅训练 CNN、适配器与解码器；推理单次前向，22.80 FPS。作者解释虽然低于部分实时系统，但尾迹可存续数分钟至数十分钟，速度足够分析其时间演化。

### 3.2 涡旋定位阶段
- **浅层 CNN 编码器**（从零训练，4 个残差 stage）：$X'=X+\lambda_1\mathrm{Norm}_1(\mathrm{ReLU}(\mathrm{Conv}_{3\times3}(X)))$，$X''=X'+\lambda_2\mathrm{Norm}_2(\mathrm{ReLU}(\mathrm{Conv}_{3\times3}(X')))$；使用 GroupNorm 与 LayerScale 控制残差流。输出 $\{C_i\}_{i=1}^4$ 分辨率依次为 $[H,W],[H/2,W/2],[H/4,W/4],[H/8,W/8]$。因为判别信息在低频，故意不引入高频先验。
- **两个 Aware Decoder**（Detail-Aware / Body-Aware）：共享轻量 U-Net，双卷积换为残差块，$D_4=\mathrm{ResBlock}(C_4)$，$D_i=\mathrm{ResBlock}(\mathrm{Concat}(\uparrow_2(D_{i+1}),C_i))$，$Y=\mathrm{Conv}_{1\times1}(D_1)$；分别输出特征 $F_d,F_b$ 与预测 $P^{Detail},P^{Body}$。先做局部监督可避免随机初始化的 CNN 特征破坏预训练表征。
- **BGR 融合模块**：$X_0=\mathrm{Conv}_{3\times3}(F_d\odot F_b)+F_b$（细节特征作为空间注意力），再用不同尺度分解卷积 $\mathrm{Conv}_{1\times k}$ 提取多尺度表征，$F_L=\mathrm{Conv}_{1\times1}(\mathrm{Concat}(\hat X_1,\hat X_2,\hat X_3))\odot X_0+X_0$。
- **标签解耦（Label Decoupling）**：对掩膜 $M$ 做距离变换并归一化到 $[0,1]$ 得 $M'$；主体标签 $B_L=M\odot M'$，细节标签 $D_L=M\odot(1-M')$。动机：尾迹主体可感知但边界模糊，逐像素等权监督对主体强调不足。

### 3.3 尾迹识别阶段
- **Hiera 编码器**（预训练、冻结）：4 个 stage 产生 $X_s\in\mathbb{R}^{H/2^{s+1}\times W/2^{s+1}\times C_s}$，$C_s\in\{144,288,576,1152\}$。
- **LG-Adapter**：$X=X_s+P(X_s)$；$U=[\mathrm{LN}(X_s)\,\|\,\mathrm{LN}(F_L)]$；$R=\sigma(G(U))\odot M(U)$；$\hat R=X+\tanh(\alpha)\mathrm{MLP}(R)$。$P,G$ 为 1×1 卷积、$M$ 为 MLP，$\alpha$ 初始化为 0 使适配器起始为恒等映射；门控用于抑制含噪局部特征对冻结 ViT 的干扰。
- **轻量解码器 + 深监督**：每级 $O=\mathrm{ResBlock}(\mathrm{RFB}(X)+\uparrow_2(Y))$，并在解码中再次注入 $F_L$；对 3 个解码阶段施加监督。

### 3.4 损失函数
- $L_{all}=L_{body}+L_{detail}+\sum_{i=1}^{3}L^{mask}_i$，其中主/细节项用 BCE，掩膜项 $L^{mask}_i=L^{w}_{IoU}(\hat Y_i,Y)+L^{w}_{BCE}(\hat Y_i,Y)$（加权 IoU + 加权 BCE），$i\in\{1,2,3\}$ 对应深监督。主/细节损失的相对权重、训练时的早停与验证集划分**原文未给出**。

### 3.5 公式速查表
| 符号 | 含义 | 符号 | 含义 |
|---|---|---|---|
| $M$ / $M'$ | 原始掩膜 / 归一化距离变换图 | $B_L$ / $D_L$ | 主体标签 / 细节标签 |
| $F_d,F_b$ | 细节感知 / 主体感知特征 | $F_L$ | 融合后的低层涡旋表征 |
| $X_s$ | 冻结 Hiera 第 $s$ 级特征 | $P,G,M$ | 提示投影 / 门控 / 融合网络 |
| $\sigma,\odot,\Vert$ | Sigmoid、逐元素乘、通道拼接 | $\alpha$ | 可学习缩放，初始为 0 |

## 4. 实验
### 4.1 数据集与"realistic"的体现
| 项目 | 原文数值/说明 |
|---|---|
| 规模 | 59,607 张像素级标注红外图像，采集跨度三年 |
| 划分 | 训练 30,265 / 测试 29,342 |
| 地点 | 深圳、珠海、天津（Fig. 1(b) 为天津港试验场）；母集为 AVP-IR-Wake |
| 采集条件 | 真实海面/湖试，动态水面；训练用无风场景，测试以风浪场景为主 |
| 传感器 | 热像仪 NETD = 20 mK |
| 目标属性 | 条带/涡旋/混合；长宽比跨度大；约 98% 目标 SCR < 2 |
| 域差异 | 训练–测试 FID = 279.93，显著高于 COD10K、IRSTD-1K |
| 标注 | 专家人工逐像素勾画，剔除位置模糊样本；SAM 框转掩膜不可靠 |

- **"realistic" 的三层含义**：① 数据真实——真实热像仪、真实海面、三年跨多地点、多航行器类型；② 协议真实——**环境感知跨条件划分**（平静无风训练 → 风浪测试），刻意制造 FID 279.93 的分布漂移，而非随机同分布划分；③ 监督与评测真实——拒绝框标注与自动抠图，采用人工像素级标注；对比 31 个方法时全部用官方实现和原始输入分辨率重训，并用 11 项指标评测。
- **任务难度量化**：约 98% 目标 SCR < 2、高频只含噪声、训练–测试 FID 279.93，说明这是"极弱目标 + 强背景 + 跨条件"三重困难叠加的分割任务。

### 4.2 指标与实现
- **指标（11 项，PySODMetrics）**：Dice、IoU、$S_\alpha$、$E_\phi$ 的 mean/adp/max、$F^w_\beta$、$F_\beta$ 的 adp/mean/max、MAE；前 10 项越高越好，MAE 越低越好。
- **实现**：PyTorch 2.4.1，Adam，学习率 $1\times10^{-3}$ + cosine 衰减，batch size 12，20 epochs，单卡 NVIDIA A100，输入 352×352，Hiera 冻结；对比方法按各自官方配置重训。
- **集成/部署证据**：22.80 FPS；精度、显存、边缘设备部署及时间建模**原文未给出**。

### 4.3 主结果
| 方法（Venue） | Dice | IoU | $S_\alpha$ | $E_\phi^{mean}$ | $F^w_\beta$ | MAE | $E_\phi^{adp}$ | $E_\phi^{max}$ | $F_\beta^{adp}$ | $F_\beta^{mean}$ | $F_\beta^{max}$ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LRNet（本文）** | **.7778** | **.6956** | **.8599** | **.9115** | **.7528** | **.0064** | **.8944** | **.9258** | **.7388** | **.7623** | **.7914** |
| Samba（CVPR'25） | .7054 | .5851 | .8046 | .9003 | .6761 | .0078 | .8760 | .9187 | .6518 | .6799 | .7186 |
| CFRN（TIP'25） | .6701 | .5458 | .7824 | .8940 | .6350 | .0082 | .8257 | .9181 | .5927 | .6519 | .6932 |
| Dual_SAM（CVPR'24） | .6320 | .5052 | .7675 | .8732 | .5904 | .0092 | .8171 | .8944 | .5663 | .6261 | .6641 |

- **精度**：LRNet 在全部 11 项指标上最优，Dice 0.7778、IoU 0.6956，较第二名 Samba 分别高 7.24 和 11.05 个百分点；MAE 0.0064，较此前最优 0.0078 降低 17.9%。Samba 在 11 项上均为第二。
- **方法谱系**：表现较好的都是 SOD/COD 类（Samba、CFRN、CODIB、MDSAM），而点目标 IRSTD 方法（nnWNet、PConv、FDConv、DHiF 等）Dice 仅 0.01–0.03，RPCANet++、NS-FPN 也只有约 0.39–0.40；3 个依赖高频的方法直接不收敛。这说明本任务不能沿用"高频/点状目标"假设。
- **定性**：可视化覆盖高/低对比、长条带、离散涡旋与点状目标；LRNet 能抑背景并保持结构，失败案例主要是**大尺度涡旋过分割**（Fig. 12）。
- **速度**：22.80 FPS 低于部分实时系统，但作者以尾迹持续数分钟至数十分钟论证其可用于尾迹监测；该速度对应的推理硬件**原文未给出**。

### 4.4 消融
| 配置（ViT / CNN / LDS / BGR / LGA） | Dice | IoU | $F^w_\beta$ | MAE |
|---|---|---|---|---|
| ViT only（仅尾迹识别阶段） | .5930 | .4707 | .5540 | .0111 |
| CNN only（仅涡旋定位阶段） | .5703 | .4434 | .5171 | .0115 |
| ViT+CNN+LGA（无 LDS） | 不收敛 | — | — | — |
| ViT+CNN+LDS（无 LGA/BGR） | .6731 | .5489 | .6291 | .0091 |
| **完整 LRNet** | **.7778** | **.6956** | **.7528** | **.0064** |

| 其他关键消融 | Dice | IoU | 解读 |
|---|---|---|---|
| 高–高语义（DINOv2 做涡旋定位） | .6244 | .4985 | 涡旋是低对比低层结构，从零 CNN 的"低–高"组合（.7778）远好于"高–高" |
| 晚期融合（仅最终解码器融合） | .5855 | .4632 | 证明必须**早期**在 ViT 内部注入局部语义 |
| 全量微调 / LoRA / 常规 Adapter / Side-tuning / Prompt tuning | .5555 / .5584 / .5930 / .4647 / .5345 | .4308 / .4272 / .4707 / .3433 / .4124 | LG-Adapter（.7778）以冻结主干 + 轻量注入显著胜出 |
| 浅层 / 深层 / 仅解码器 / 全阶段注入 | .7443 / .6522 / .5855 / .7778 | .6850 / .5926 / .4632 / .6956 | 早期逐级注入最佳；仅解码器融合最差 |
| BGR 去门控 / 去多尺度卷积 | .7440 / .7510 | .6737 / .6828 | 门控与多尺度卷积均有贡献，完整 BGR 最好 |
| 仅整掩膜 / 仅主体 / 仅细节 / 标签解耦 | .7506 / .7680 / .7010 / .7778 | .6723 / .6855 / .6297 / .6956 | 主体监督增益最大，细节监督难学；解耦互补最优 |

- **局部与全局缺一不可**：仅 ViT 漏弱涡旋，仅 CNN 大量误报；把未约束的 CNN 特征直接注入 ViT 会不收敛，说明 LDS 不仅是"标签技巧"，更是稳定局部–全局交互的必要条件。
- **冻结基础模型的适配方式很关键**：全量微调反而只有 .5555，说明小数据/跨条件下会破坏预训练表征；LG-Adapter 的门控 + 零初始化缩放使注入可控。
- **标签解耦的收益有边界**：仅主体监督已达 .7680，仅细节监督仅 .7010，说明边界/细粒度涡旋仍是难点。

### 4.5 跨任务迁移
- **COD**：COD10K $S_\alpha$/Fβ/Eϕ = .903/.845/.948，NC4K = .908/.873/.943，CAMO = .892/.864/.932；COD10K、NC4K 三项全第一，CAMO 两项第一，且未改网络结构。
- **IRSTD**：IRSTD-1K 的 IoU/Pd/Fa = 72.76/96.03/1.13（$10^{-2}$/$10^{-2}$/$10^{-5}$ 口径），NUDT-SIRST = 95.25/99.24/1.07，NUAA-SIRST = 78.79/100.0/0.99；在 IRSTD-1K 与 NUAA-SIRST 取得最佳 IoU，NUDT-SIRST 仅落后最佳 0.01 个百分点。
- 解读：跨任务结果支持"细粒度局部感知 + 非局部背景建模"的通用性，但 COD/IRSTD 数据为公开基准，与尾迹任务的数据域差异大，只能说明机制可迁移，不能说明可直接部署。

## 5. 结论、局限与可迁移点
- **作者结论**：构建了面向无冷却水排放尾迹的大规模真实像素级基准与跨环境协议；LRNet 通过局部涡旋感知 + 全局语义推理在 11 项指标上超过 31 个方法，并在 COD/IRSTD 上验证了语义交互机制的有效性。
- **作者自述局限**：大尺度涡旋会被过度分割，源于浅层 CNN 有效感受野有限；加深网络会丢失/破坏低层特征，大卷积核又会带来过拟合与高分辨率上的计算开销，因此跨尺度精细分割仍是开放问题。
- **我观察到的局限**：① 跨条件协议只有"无风→风浪"一个方向，且测试集 29,342 张占比近半，但**未给出按风浪/平静、地点、航行器类型分层的性能分解**，无法判断性能差距究竟由哪个因素主导；② 消融全部报告在测试集上，**验证集与模型选择过程原文未给出**，存在选择性调参风险；③ 帧间时序信息未利用，而尾迹可存续数分钟，单帧分割浪费了运动一致性这一强线索；④ 22.80 FPS 的硬件口径、量化/蒸馏、机载部署均未给出；⑤ 未做跨传感器、跨水域的零样本验证，FID 279.93 只证明了内部域差；⑥ 双用途（军用）与数据采集合规未讨论。
- **对 IRSTD 研究的启发**：① 把"低层显著性注入冻结 ViT"作为通用范式，可迁移到弱目标/红外小目标、伪装目标、遥感弱小目标；② 标签解耦 + 距离变换的主体/细节双监督，适合标注边界模糊、目标呈碎片状的任务；③ 环境感知的跨条件划分比随机划分更能暴露真实泛化，可作为 IRSTD 基准的新评测规范；④ "物理先验 → 数据划分"的闭环（冷皮层、风生涡旋）值得借鉴；⑤ 高分辨率尾迹/航迹分割可与视频时序、多帧关联结合，是自然的后续方向；⑥ 本文发现的"高频只有噪声"提示：对 mK 级 NETD 热像，高频增强类 IRSTD 方法需要重新审视。

## 6. 引用
```bibtex
@misc{zhang2026infrared,
  title   = {Infrared Anti-Submarine Detection for Underwater Vehicles: A Realistic Benchmark and Methodology},
  author  = {Guoyi Zhang and Yanjin Du and Zhengyao Zhao and Tongsu Zhang and Guangsheng Xu and Siyang Chen and Han Wang and Xiangpeng Xu and Xiaohu Zhang},
  year    = {2026},
  eprint  = {2612.10532},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  note    = {arXiv preprint arXiv:2612.10532v1, 7 Dec 2026}
}
```
