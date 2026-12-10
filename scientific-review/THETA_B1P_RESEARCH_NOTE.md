> Public reference copy. Relative reproduction links point to the public verification path. The source digest is recorded in the provenance index.

# Theta B1P 研究说明

**探索性结果。** 在预先冻结的六个 checkpoint 上，原权重 A 的同类别 top-1 命中为 **6/6**，架构默认重初始化 B 为 **4/6**，保留共享参数的张量内置换 C-Tied 为 **2/6**。B 下的四个 BERT/ViT 查询均保持命中且类别间隔扩大，两个 Whisper 查询在 B 与 C-Tied 下均失去命中。四个间隔同时扩大的模式是在看到结果后归纳的观察。

## 研究问题与官方报告的范围

原 Candidate B 问的是：Theta 的 embedding 检索结果，在多大程度上反映训练后数值权重提供的信息，超出每次编码同时获得的结构条件？B1P 把它缩为可观察的有限对照：保持同一 checkpoint 的结构条件，在改变数值输入后，看它对固定 gallery 的同类检索如何变化。[Candidate B v2 §1](../theta-candidate-b-validation/runs/v2/PREREGISTRATION.md) · [六例方案与解释边界](../theta-exploratory-preflight/evidence/freeze/PREREGISTRATION_AMENDMENT_PROPOSAL.md)

Theta 官方技术报告 §5.1 将 50,000 个训练集合模型编码为 Theta-1B 的 128 维均值向量，再做 t-SNE。原文写道，“No labels are used for either the embedding or the projection”，并用 “drawn from the weights alone” 描述该图谱。报告的 94% 是训练集合内最近邻的**同 domain** 比例。§5.1 也定义了按 Hugging Face `model_type` 的同类最近邻指标，并列出原始 256 维权重 token 均值作为无 Theta 的基线。这个基线仍以数值权重为输入。§2.1 与 §2.3 同时披露了 token 的张量内位置，以及由张量名和形状生成、进入编码器和解码器的 LAPE 条件。B1P 的六个外部查询、Theta-200M gallery 与精确 `model_type` 指标是另一种评估设置。这组结果可用于讨论归因，无法复现或检验标题中的 94%。[Weight Space Labs 技术报告 §2.1、§2.3、§5.1](https://weightspacelabs.ai/theta/)

## 方法与实验设计

固定的六个 pinned checkpoint 包括 BERT、ViT、Whisper 各两个。每个 checkpoint 用相同的 Theta-200M 编码器与 LAPE 查找表，保持 tensor keys、形状、dtype、state-dict 次序、token 位置、mask、窗口切分和池化规则。CPU float32、确定性设置、batch 1、2,048 token 窗口、后验均值及有效 token 的平均池化，共生成 18 个 128 维 embedding、2,400 个窗口。用于平台校准的小 BERT fixture 不在六例中。[冻结配置](../theta-c-tied/authorized_pilot_20261210/FROZEN_CONFIG.json) · [封存结构与 C-Tied 核验](../darwin-runtime-3135/golden-amended/experimental.sealed/semantics.jsonl)

| Arm | 数值处理 | 仍存在的信号 |
| --- | --- | --- |
| A | 原训练 checkpoint | 训练数值与结构 |
| B | 在同一架构配置下用框架默认初始化重建 state dict，使用预定的每 repo 种子 | 初始化分布、结构、固定的 LAPE，及仍可能相同的常数参数 |
| C-Tied | 在每个非空浮点张量内部置换数值，保留其精确多重集。对真实共享参数组只置换一次并共享结果 | 逐张量数值边际、结构、固定的 LAPE、共享关系 |

B 和 C-Tied 各只取预定 seed index 0 的一次实现。两例 Whisper 各保留一个实际共享组。C-Tied 会改变张量内位置上的数值，不能与保持函数等价的跨层神经元置换相混同。[B 的原始实现](../theta-candidate-b-validation/runs/v2/b1_theta_probe.py) · [C-Tied 实验前修订](../theta-c-tied/INTERVENTION_AMENDMENT.md)

对 50,000 行固定 Theta-200M gallery 做精确余弦最近邻，float64 为主，精确平分按原始行号从小到大。Gallery 提供行 ID 和类别，没有可用于确认 query 与 gallery 同一 repo/revision 的键，因此主分析按协议保留全部行。命中定义为 top-1 的已知 `model_type` 等于 query 类型。类别间隔 `m` 为最佳同类余弦减最佳异类余弦，其中未知类计入异类。预设对照是每个 checkpoint 的 B−A 与 C-Tied−A 命中差，类别间隔是辅助诊断。C-Tied−B 是本复核补列的描述性对照。[独立评分复核](INDEPENDENT_RESULT_VERIFICATION.md)

## 结果

![六个 checkpoint 的配对命中与最近邻 ID](paired-outcomes.png)

![六个 checkpoint 的有符号类别间隔及零附近放大](paired-margins.png)

### 间隔、比值和余弦距离

表中 Δ 为有符号的绝对尺度差 `m_X − m_A`，单位为余弦分数。比值是 `m_X/m_A`，负值表示间隔翻号。距离为两个 arm 的归一化 embedding 的 `1−cos`，与类别间隔衡量不同量。数值按显示精度舍入。

| Checkpoint | m(A) | m(B) | m(C-Tied) | Δ B−A | Δ C-Tied−A | B/A | C-Tied/A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Dhrubog/approval-gate-classifier` | +.00261300 | +.02840605 | +.00941179 | +.02579305 | +.00679878 | 10.87× | 3.60× |
| `zenvex-hf/semantic-chunk-boundary-bert` | +.00007552 | +.01353210 | −.00409417 | +.01345658 | −.00416969 | 179.19× | −54.21× |
| `smrzn/gesture-music-vit-base` | +.00008329 | +.01493680 | −.00004453 | +.01485351 | −.00012783 | 179.33× | −0.53× |
| `ezejiemmanuel/vit-retina-multidisease-odir5k-384` | +.00010578 | +.01333266 | +.00024423 | +.01322688 | +.00013845 | 126.04× | 2.31× |
| `tchamna/whisper-tiny-nufi-checkpoint-10956` | +.00443462 | −.05985641 | −.06966918 | −.06429103 | −.07410381 | −13.50× | −15.71× |
| `turaco-research/turaco-asr-wes-base` | +.00959019 | −.00941146 | −.00713638 | −.01900165 | −.01672658 | −0.98× | −0.74× |

Chunk boundary、gesture music 和 retina 的 A 间隔约为 `0.8–1.1e-4`。相除会放大比值，四例 B 间隔变化的绝对量为 **+0.01323 至 +0.02579**。更重要的是，这四例 B 的**最佳同类余弦均下降**（−0.00618 至 −0.00186），最佳异类余弦下降更多（−0.02765 至 −0.01611）。因此扩大的是同类与异类之间的间隔。该结果伴随更低的同类峰值和不同的最近邻。

| Checkpoint 简称（同上顺序） | 距离 A–B | 距离 A–C-Tied | 距离 B–C-Tied | Δ C-Tied−B |
| --- | ---: | ---: | ---: | ---: |
| Approval gate | .823700 | .039513 | .752515 | −.01899426 |
| Chunk boundary | .940038 | .022537 | .903071 | −.01762626 |
| Gesture music | 1.595523 | .018683 | 1.530333 | −.01498134 |
| Retina | 1.589395 | .017584 | 1.523941 | −.01308843 |
| Nufi | .873974 | .381030 | .393634 | −.00981277 |
| Wes | .848378 | .116812 | .636016 | +.00227507 |

每个 checkpoint 的 A、B、C-Tied 获胜行三者均不同，A→B、A→C-Tied 和 B→C-Tied 各变化 **6/6**。B 下两个 BERT 与 Nufi 聚到同一个 `bert` 行 19937，两个 ViT 聚到同一个 `vit` 行 30158。B 有 4/6 类别命中，但只出现 3 个不同的 top-1 行。两个 Whisper 的 B 与 C-Tied 全部 miss，不过其获胜类别分别从 `bert` 到 `pldrllm`、从 `glm4_moe` 到 `gpt2`。[完整余弦、最近邻和配对数据](independent-scores.json)

### 分层描述与 gallery 支持

| 固定层 | A / B / C-Tied 命中 | B−A 平均类别间隔变化 | C-Tied−A 平均类别间隔变化 | 该类 gallery 行数与占比 |
| --- | --- | ---: | ---: | --- |
| BERT | 2/2、2/2、1/2 | +.01962481 | +.00131455 | 2,853 / 50,000，5.706% |
| ViT | 2/2、2/2、1/2 | +.01404020 | +.00000531 | 3,947 / 50,000，7.894% |
| Whisper | 2/2、0/2、0/2 | −.04164634 | −.04541519 | 1,903 / 50,000，3.806% |

gallery 有 8,426 个未知类别行（16.852%）。仅已知类别的 41,574 行中，BERT、ViT 与 Whisper 分别占约 6.86%、9.49% 与 4.58%。这些是固定 gallery 的类别比例，未用于推断查询的命中概率或做显著性检验。B 的两次丢失均来自 Whisper，去掉该固定层后 B−A 命中差为零。C-Tied 少四次命中，三个层均有丢失。类别比例、近邻局部密度、模型家族和 modality 在这组样本中没有独立变化，无法从分层结果识别架构效应。[全部类别计数和剔除敏感性](independent-scores.json)

### 小间隔与数值敏感性

- 类别边界最接近零的三项是 gesture music C-Tied（−4.45e-5）、chunk boundary A（+7.55e-5）和 gesture music A（+8.33e-5）。Retina A 的类别间隔为 +1.06e-4。
- 最近邻身份最接近平分的是 retina A，top-1/top-2 间隔为 `1.88e-6`，其次是 Wes A 的 `8.02e-6` 和 gesture music A 的 `1.02e-5`。这与同类对异类的间隔不同。18 个全 gallery arm 中没有精确 top-1 平分，亦无 top-1/top-2 间隔小于原预注册的 `1e-6` 诊断线。
- float32/float64 在 18/18 个 arm 的第一名、标签和前十名顺序一致。仅已知类别的敏感性亦保留 18/18 的第一名及命中，但两个 ViT A 的类别间隔加大，Wes C-Tied 的后续名次有变化。这些检验固定了同一批 embedding，无法约束重新编码后可能出现的漂移。[数值及筛选复核](INDEPENDENT_RESULT_VERIFICATION.md)

## 解释与限制

**直接观察。** 固定结构下改变数值可以改变余弦邻域。B 中有四次保留同类命中且更换最近邻，C-Tied 中四次丢失同类命中。C-Tied 下两个 Whisper 的共享组均保留，仍丢失同类命中。旧 C 的别名破坏无法解释这两次 C-Tied 结果。

**合理解释。** Tensor 名通常标记层功能或层序号，形状决定行分块、padding 和 token 数。张量排列、窗口边界及位置还保留模型布局。LAPE 将名字和形状转成编码器可见的向量。重初始化在固定这些条件时仍提供由架构和初始化规则决定的数值分布，因此已有的类别信号可能部分来自结构与数值的交互。B 的几个重复第一名也提示可检查局部 gallery 吸引结构，但从这些排名无法定位成因。

**未解决的替代解释。** B 的默认初始化、C-Tied 的逐张量置换都可能使权重组合偏离训练 checkpoint 的输入分布。C-Tied 保留逐张量值分布，但会破坏位置关联、神经元组织或跨张量关系。两种干预的 embedding 位移大小也明显不同。家族近缘、初始化规则、模型大小、标签组成和 gallery 的局部覆盖都可能共同影响结果。不同 repo 或 revision 不能建立独立预训练，也不能判定是否存在相同或相关权重进入训练集合。这些数据没有提供训练数据泄漏的证据。

**结论边界。** 试验没有执行 metadata-only baseline，也没有独立关闭或随机化 LAPE、名字、形状与次序。三臂都有数值输入。这里无法估计单独的 metadata 贡献、证明 metadata 足够，或断言数值权重信息不必要。每种干预在每个 checkpoint 仅实现一次，两个样本一层的固定六例无法推断种子平均效应、架构总体差异、全体模型表现或官方检索增益的归因。未计算 p 值或总体区间。

**跨平台。** 原 AMD–Darwin 位级闸门的 HOLD 保留。后校准、实验前修订下，两个新 Darwin golden bitwise 一致，这一个与六例无关的 BERT fixture 通过 AMD 误差上限与固定 gallery 的 top-1 稳定性界。该结果没有建立每个实验 checkpoint 或干预的跨平台等价性。[数值修订](../darwin_v1/NUMERICAL_AMENDMENT.md) · [独立 golden 与 gallery 原记录](../darwin-runtime-3135/golden-amended/gallery.sealed/payload)

## 复现已有结果

在 `Theta-B1P` 根目录使用已有 CPython 3.13.5 环境运行下面的评分复核。输出到标准输出。另存时请使用新路径。固定 gallery 不随证据 ZIP 复制，需放在冻结清单规定的本地路径。图形脚本读取本目录的独立评分 JSON，复核时无需重新编码。

```bash
python -B scientific-review/verify_scoring.py
```

[18 个封存 embedding 的清单](../darwin-runtime-3135/golden-amended/experimental.sealed/payload) · [独立评分脚本](verify_scoring.py) · [公开复现说明](../REPRODUCTION.md)

## 给 Theta 维护者的问题

针对 §5.1 的最近邻实验，如果要衡量 LAPE 与 token 结构本身所提供的检索信息，在保留相同编码器和 gallery 的前提下，你们认为哪个匹配的结构-only 对照最能隔离训练后数值权重的增量？
