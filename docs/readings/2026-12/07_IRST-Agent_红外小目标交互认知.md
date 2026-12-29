# 07 · IRST-Agent：从红外小目标视觉感知到交互式认知 / IRST-Agent: From Visual Perception to Interactive Cognition of Infrared Small Targets

> **arXiv**：2612.16212v2（2026-12-22，cs.CV；manuscript under review）｜**代码**：https://github.com/fuyimin96/IRST-Agent（"upon acceptance"，尚未开源）
> **作者**：Yimin Fu†、Songbo Wang†、Baicheng Pan、Shangke Ouyang、Zhunga Liu、Michael K. Ng（†共同一作；通讯：Michael K. Ng、Zhunga Liu）
> **单位**：香港浸会大学数学系（中国香港）；西北工业大学自动化学院（中国西安，710072）。Yimin Fu、Baicheng Pan、Shangke Ouyang、Michael K. Ng 属港浸大，Songbo Wang、Zhunga Liu 属西工大。
> **一句话**：现有 IRSTD 只能静态输出掩码、无法按指令解释目标；本文把"联合检测+描述"做成感知前端，再让 LLM 控制器调度确定性工具，实现多轮指令驱动的交互认知。在 NUAA-SIRST/IRSTD-1K/NUDT-SIRST 上检测与描述均达最优，但交互能力只有定性示例，缺成本与失败率统计。

## 1. 研究问题与动机
- 任务定义：给定红外单帧或序列 $I=\{I_t\}_{t=1}^T$，既输出目标掩码 $\hat m$ 与场景描述 $\hat c$，又要在推理时按用户指令 $\tau$ 返回文本 $A$、可视化 $V$ 或两者 $R=G(\tau,F_\theta(I))$（式 2）。
- 痛点 1：现有 IRSTD 只回答"目标在哪、什么形状"，缺乏对目标与背景上下文的语义解释；红外小目标外观不明显、信噪比低、可读语义线索少，目标级 captioning 长期缺数据集与专用方法（现有 captioning 多面向自然图像或遥感大目标）。
- 痛点 2：检测与描述都是静态输出公式（static output formulation），给定图像即固定输出形式与内容，无法对同一场景按不同需求做自适应分析（计数、方位、背景、轨迹、放大检查等）。
- 痛点 3：通用 LLM/VLM agent 直接看图做红外小目标会失败——感知错误沿推理-行动链传播（Fig. 8 中 Qwen Chat 甚至判断"没有目标"、看不出运动目标）；而行动模块中的工具是确定性的，LLM 又可直接充当认知核心。因此关键前提是把上游"视觉-语言观察"做得可靠、信息充分。
- 痛点 4：检测与描述联合训练存在空间-语义不一致导致的互相干扰，二者如何互补尚不清楚；现有注意力用固定感受野，难以适配小目标不规则形貌与不规则跨帧运动。
- 本文要回答的问题：能否构建"感知-推理-行动"闭环的红外小目标 agent，使 IRSTD 从视觉感知推进到交互认知？为什么现在做：LLM 的工具调用与规划能力已成熟，视觉语言基座（Florence-2 等）提供可复用感知组件，但红外目标 captioning 的数据与专用方法仍缺位。

## 2. 核心贡献
1. 提出 IRST-Agent：由联合感知模块、LLM 控制器、行动（工具）模块组成的 agentic 框架，把 IRSTD 从"静态输出"改为"指令驱动的自适应分析"；有效原因是观测由专用感知模块保证、规划交给 LLM、执行交给确定性工具。
2. 提出 reciprocal multi-task learning（RMTL）：共享 Florence-2-base 的 DaViT 编码器按 captioning 的语义抽象需求配置，描述分支上下文再经 CGPE 回灌检测分支，形成任务级互惠，以缓解异构双任务互相干扰。
3. 提出 deformable spatio-temporal attention（DSTA）：在高分辨率特征路径上自适应预测 9 点采样偏移并做空间/时间注意，聚合不规则目标与跨帧判别信息，提升目标-背景可分性。
4. 提出 structured reference generation：用"目标计数 + 3×3 粗位置 + 背景词表"的结构化标注，借 GPT-5.6 Sol 生成并人工校验，为三个单帧 IRSTD 数据集每图补 5 条参考描述，建立视觉-语言联合感知评测基准。

## 3. 方法
### 3.1 总体流程
- 训练：$I$（或序列）→ 共享编码器 → captioning 分支与检测分支（含 DSTA、CGPE）→ $\hat c,\hat m$；仅联合感知模块 $F_\theta$ 用 $\mathcal L_{\text{joint}}=\mathcal L_{\text{caption}}+\mathcal L_{\text{detect}}$（式 12）训练。
- 推理：$R=G(\tau,F_\theta(I))$，$G$ 分解为 $\pi=\mathrm{Plan}(\tau)$、$e=\mathrm{Exec}(\pi;\hat m,\hat c,I)$（式 20）；LLM 只做规划，工具确定性地使用 $\hat m,\hat c$；论文强调解耦"without incurring additional post-training costs"，即控制器与工具不做后训练。
- 训练/推理差异：感知模块端到端训练（captioning 用 token CE、检测用 BCE + soft Dice）；agent 部分不做额外后训练、靠指令与工具接口工作；多轮交互保留已有观测，同一场景后续指令不重复感知推理。

### 3.2 联合感知模块（perception）
- 共享编码器：Florence-2-base 的 DaViT $E(\cdot)$，输入参考帧 $I_T$，输出四层特征 $\{F_l\}_{l=1}^4$（$C=64$，式 3）；继承的预训练组件用 LoRA 微调、tokenizer 冻结，其余从零训练。
- 描述分支：$H=T_{\text{enc}}([F_4;\psi(P)])$（6 层多模态编码器，式 4），$P=$ "What does the image describe?"，$T_{\text{dec}}$ 输出 $\hat c$；损失 $\mathcal L_{\text{caption}}=-\frac1K\sum_k\log \hat p_k(c_k)$（式 5）。描述由固定 prompt 生成，不随用户指令改写。
- 检测分支：除共享特征外，用残差卷积块 $R_i(\cdot)$ 构造高分辨率通路 $S_i=R_i(I_T)$（$i=1,2$），$\hat F_l=S_l\,(l\le2)$、$\hat F_l=\mathrm{Conv}_{1\times1}(F_{l-2})\,(l>2)$（式 6–7），补回深层丢失的细节；五阶段粗到细解码 $Z_l=B_l[\mathrm{Up}(\hat F_6);\hat F_l]$，$B_l$ 为 1×1 卷积 + GELU（式 8）。
- CGPE（context-guided perceptual enhancement）：$U_l=Z_l+\mathrm{Conv}_{1\times1}(C_l)$，$C_l=\mathrm{Conv}_{1\times1}(Z_l)\odot \mathrm{Conv}_{1\times1}(\mathrm{Softmax}(Q_lK_l^\top)V_l)$（式 9–10），其中 $Q_l$ 来自检测特征 $Z_l$、$K_l,V_l$ 来自描述编码器特征 $H_l$；即让语言侧上下文参与检测特征重标定。检测损失 $\mathcal L_{\text{detect}}$ 为二元交叉熵 + soft Dice（式 11）。
- DSTA（deformable spatio-temporal attention）：对 $S_i$ 预测偏移 $\Delta X_i=\rho\tanh(\Phi_i(S_i))\in\mathbb R^{H/2^{i-1}\times W/2^{i-1}\times9\times2}$（式 13），采样邻域 $N_i(x)=\{x+r_k+\Delta X_i(x,k)\}_{k=1}^9$（式 14）；用双线性采样 $J(\cdot|N_i(x))$ 做空间注意 $u_{i,t}$（式 15–16），再对 $T$ 帧做时间 softmax 聚合 $\tilde u_i$（式 17–18），最后 $\hat S_i=S_i+\mathrm{Conv}_{1\times1}(\tilde U_i)$（式 19）并替换式 7 中的 $S_i$；动机是固定采样网格不适配小目标不规则形貌/运动。
- 设计动机：先让编码器满足 captioning 的语义抽象，再让 captioning 的语义反向增强检测，在不增加独立编码器的前提下调和"空间精细 vs 语义抽象"的冲突。

### 3.3 LLM 控制器与工具（reasoning / action）
- 控制器：论文称由 Qwen4 [80] 驱动（交互对比实验中 IRST-Agent 与 Qwen Chat "both powered by Qwen4"）；把自然语言意图翻译成结构化工具调用 $\pi$；提示词、工具 schema、可用工具全集原文未给出。
- 行动模块（确定性工具）：caption 生成、分割掩码输出、对 $\hat m$ 做连通域分析得到目标数与实例几何属性（质心、边界框）、边界框叠加、局部放大（close-up）、多帧轨迹可视化；轨迹/运动分析通过对序列逐帧调用联合感知模块实现。
- 交互认知（observation-grounded interactive cognition）的含义：不让 LLM 直接从像素"猜"目标，而以 $\hat m$（像素级定位）与 $\hat c$（语义/上下文）作为互补证据，并结合原始红外 $I$ 供工具执行；LLM 负责理解指令与规划、工具负责可验证计算与渲染；多轮共享观测，使同一场景下计数、定位、放大、轨迹等不同指令都能被回答。Fig. 3 给出单帧"场景解释/目标定位与目视检查"与多帧"运动轨迹可视化"两类场景。

### 3.4 公式速查表
| 符号/公式 | 含义 |
|---|---|
| $F_\theta(I)$ | 联合感知模块，输出 $(\hat m,\hat c)$ |
| $\mathcal L_{\text{joint}}=\mathcal L_{\text{caption}}+\mathcal L_{\text{detect}}$ | 联合训练的总体目标（两项系数均为 1，原文未说明加权） |
| $\Delta X_i$ | DSTA 自适应采样偏移（9 点、每点 2 分量） |
| $N_i(x)$ | 查询点 $x$ 的形变采样邻域 |
| $\tilde u_i(x)$ | 时空聚合后的判别表示 |
| $\pi=\mathrm{Plan}(\tau)$ | LLM 把指令转成结构化工具调用 |
| $e=\mathrm{Exec}(\pi;\hat m,\hat c,I)$ | 工具确定性执行（可用掩码、描述、原图） |
| $G(\tau,F_\theta(I))$ | 整个 agent 过程，结果 $R\in\{A,V,(A,V)\}$ |

## 4. 实验
- 数据集：5 个公开 IRSTD 数据集。单帧：NUAA-SIRST、IRSTD-1K、NUDT-SIRST；多帧：MIRSDT 与 IRDST 的一个子集。图像统一缩放至 $256\times256$。检测按文献 [4] 协议在三个单帧数据集训练集并集上训练、各自测试集分别评测；多帧 MIRSDT/IRDST 子集按 84/36、41/17 条序列划分，输入为 10 个连续帧，以最后一帧为参考帧预测掩码。
- 描述标注：单帧三数据集每张图用 structured reference generation 补 5 条参考描述，生成模型为 GPT-5.6 Sol，全部人工校验；标注内容是目标数量、3×3 网格粗位置与可见背景上下文（补充材料 Algorithm 1）。
- 指标：检测用 IoU、F1、Pd（质心匹配距离 <3 像素的检出率）、Fa（$10^{-6}$，虚警像素占比）；描述用 BLEU-1~4、METEOR、ROUGE-L、CIDEr-D；交互认知无单独定量指标，仅 Fig. 8 定性对比。
- 实现：AdamW，batch 8，单帧 300 epoch、多帧 50 epoch；Florence-2-base 继承组件 LoRA 微调（tokenizer 冻结），其余从零训练，初始学习率 $10^{-4}$，余弦调度 + 前 5% warmup；硬件 NVIDIA RTX 4090；检测分支为五阶段分层解码器。

### 4.1 单帧检测主结果（IoU / F1 / Pd / Fa，%）
| 方法（Venue） | NUAA-SIRST | IRSTD-1K | NUDT-SIRST |
|---|---|---|---|
| DNANet [10] (TIP22) | 71.70 / 83.52 / 94.68 / 10.20 | 62.18 / 76.68 / 86.73 / 11.84 | 78.58 / 88.00 / 96.83 / 19.26 |
| SCTransNet [35] (TGRS24) | 72.57 / 84.11 / 95.82 / 10.70 | 67.42 / 80.54 / 90.48 / 11.08 | 78.94 / 88.23 / 95.98 / 17.92 |
| RPCANet++ [40] (TPAMI26) | 65.13 / 78.88 / 93.54 / 28.95 | 61.56 / 76.21 / 86.73 / 34.69 | 89.17 / 94.28 / 95.87 / 15.76 |
| **IRST-Agent** | **72.82 / 84.27 / 98.48 / 8.49** | **72.04 / 83.75 / 91.16 / 5.31** | **89.23 / 94.31 / 99.05 / 9.26** |

- 解读 1：Table I 中三数据集、四指标 IRST-Agent 全部最优（Fa 也最低）；IRSTD-1K 提升最大（IoU 72.04 vs 次优 67.42），说明困难场景下"语义回灌 + 高分辨率通路"确实补回细节。
- 解读 2：三数据集汇总（Table II）IRST-Agent 为 84.02/91.32/97.40/8.37，次优 RPCANet++ 为 81.08/89.55/93.68/21.91；作者称相对 RPCANet++ 整体虚警率降到不足一半，正确检出比例提升超过 3.5%（Pd 93.68→97.40，+3.72 个百分点）。
- 解读 3：多帧结果仅以柱状图（Fig. 5）对比 DTUM/DEMNet/ADSUNet/IRST-Agent 的 Pd 与 Fa，正文未给数值表；作者称 IRDST 上 IRST-Agent 的 Pd 略高于 ADSUNet、但优势显著；Fig. 5 另给出 Fa 对比，具体数值原文未在正文列出。
- 解读 4：ROC 曲线（Fig. 4）显示在更低虚警率下取得更高检出率，阈值变化下目标-背景可分性更好；定性图（Fig. 6）称可抑制云/建筑等复杂背景与目标状虚警，并在云中飞机等难例上检出目标。

### 4.2 描述结果（Table III）
| 方法 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D |
|---|---|---|---|---|
| BLIP-Base [57] | 0.5038 | 0.4361 | 0.6657 | 0.9506 |
| Florence-2 [59] | 0.5797 | 0.4370 | 0.7088 | 2.1700 |
| FastVLM [58] | 0.5784 | 0.4347 | 0.7019 | 2.1181 |
| Qwen3-VL-2B [77] | 0.5828 | 0.4303 | 0.7002 | 2.0343 |
| Sa2VA [60] | 0.5776 | 0.4205 | 0.7004 | 1.9286 |
| **IRST-Agent** | **0.6177** | **0.4576** | **0.7341** | **2.4121** |

- 解读：IRST-Agent 在 7 项指标上全面超过 12 个描述基线（BLEU-1~3 为 0.8748/0.7799/0.6986，未列全）；作者强调 CIDEr-D 优势最明显，并称相同训练设置下联合感知优于只用描述数据微调的 Florence-2，说明检测分支也反哺了语言描述。

### 4.3 消融
| RMTL | CGPE | DSTA | IoU↑ | Pd↑ | Fa↓ | BLEU-4↑ | CIDEr-D↑ |
|---|---|---|---|---|---|---|---|
| ✘ | ✘ | ✘ | 80.90 | 97.27 | 13.49 | 0.5797 | 2.1700 |
| ✔ | ✘ | ✘ | 81.97 | 96.80 | 13.32 | 0.5890 | 2.2559 |
| ✔ | ✔ | ✘ | 83.50 | 97.07 | 8.32 | 0.6113 | 2.3618 |
| ✔ | ✘ | ✔ | 82.24 | 97.00 | 12.85 | 0.6099 | 2.3559 |
| ✔ | ✔ | ✔ | **84.02** | **97.40** | 8.37 | **0.6177** | **2.4121** |

- 解读：基线为独立训练的检测/描述分支（description 基线即 Florence-2 单任务微调）。作者认为仅加 RMTL 几乎无提升（虽省去双编码器开销；IoU 80.90→81.97）；CGPE 是主要增益来源（IoU 81.97→83.50、Fa 13.32→8.32），说明语言侧上下文对判别更关键；DSTA 单独加增益有限（IoU +0.27）但 CIDEr 提升（2.2559→2.3559）；三者合用最佳。注意完整模型 Fa 8.37 略高于 RMTL+CGPE 的 8.32，且表中缺 RMTL 为 ✘ 的 CGPE/DSTA 行，无法独立归因二者。
- 编码器消融（Table V，顺序为 IoU/Pd/Fa/BLEU-4/CIDEr-D）：BLIP-Base 82.10/96.60/13.34/0.3756/0.6674；FastVLM 79.75/95.27/21.93/0.4871/1.7178；CLIP（仅换 DaViT）82.35/96.87/13.01/0.5868/2.1748；SAM 2 81.59/96.40/16.35/0.5549/2.0185；Florence-2 84.02/97.40/8.37/0.6177/2.4121。作者据此支持"多粒度视觉-语言预训练"更适合双任务，但也承认识别导向编码器（CLIP/SAM 2）成绩有竞争力，只是仍不及。
- 交互认知（Fig. 8）：IRST-Agent 与通用 agent Qwen Chat（均由 Qwen4 驱动）比较目标计数、定位、放大、轨迹四类任务；通用 agent 的感知错误继续传播（如误判无目标、漏掉运动目标），IRST-Agent 借助 $\hat m,\hat c$ 的可靠观测保持过程一致。该对比只给案例、无指标，且基线是没有专用检测器的通用 VLM agent。

## 5. 结论、局限与可迁移点
- 作者结论：IRST-Agent 以可靠、信息充分的视觉-语言观测为基，把 LLM 规划与确定性工具执行结合，实现红外小目标的交互认知；实验证明检测与描述均优，并建立带语言标注的基准，为后续研究铺路。
- 局限（作者自述/隐含）：(1) 交互任务无定量评测（无任务成功率、规划正确率、工具调用准确率），Fig. 8 仅定性展示；(2) 多帧检测只给柱状图，多轮交互一致性也无统计；(3) 控制器/工具细节（提示词、工具集、记忆机制、是否把原图喂给 LLM）原文未给出，难以复现；(4) 代码 "upon acceptance"。
- 局限（我的观察）：(1) 交互对比的通用 agent 没有专用检测器，提升未必来自"agentic 设计"，"任一强检测器 + caption + 工具"可能也有类似效果，缺少与无 agent 固定流水线的对照；(2) 参考描述由 GPT-5.6 Sol 依掩码叠加图与 LLM 背景标签生成再人工校验，存在标注风格偏置与评测循环性风险，CIDEr 提升需谨慎看；(3) 成本不对等：感知端用 Florence-2-base 微调 300 epoch，控制器多轮调用 LLM，论文未报 GPU 时、延迟、token/API 成本，实际部署代价未知；(4) 描述分支固定 prompt，不能按指令改写描述，"交互"实际是对固定 $\hat m,\hat c$ 的选择性使用，感知错误同样会沿 agent 链传播；(5) RMTL 消融缺行、完整模型 Fa 未优于 CGPE 单加，组件归因不够干净；(6) 基线是否在完全相同的训练协议/预训练预算下复现，原文未说明；(7) 输入统一 256×256，未做分辨率/目标占比敏感性分析，极小目标的信息损失风险未知。
- 可迁移点：(1) "专用感知前端 + 冻结 LLM 规划 + 确定性工具"的解耦范式可迁移到遥感小目标、红外弱小目标、医学微小病灶的"感知-问答-可视化"任务，工具可扩展为属性测量、变化分析；(2) 结构化参考生成（计数 + 3×3 网格位置 + 背景词表）可作为低成本补齐 caption 标注的通用模板，但需控制 LLM 生成偏置；(3) DSTA 的"偏移预测 + 双线性采样 + 时间 softmax"可直接移植到多帧 IRSTD 检测器；(4) 评测空白本身是机会：交互认知需要面向任务的 ground-truth 与指标（指令级成功率、工具调用准确率、多轮一致性、幻觉率），并统一报告推理成本。

## 6. 引用
```bibtex
@article{fu2026irstagent,
  title   = {IRST-Agent: From Visual Perception to Interactive Cognition of Infrared Small Targets},
  author  = {Fu, Yimin and Wang, Songbo and Pan, Baicheng and Ouyang, Shangke and Liu, Zhunga and Ng, Michael K.},
  journal = {arXiv preprint arXiv:2612.16212},
  year    = {2026},
  note    = {v2, 22 Dec 2026; manuscript under review}
}
```
