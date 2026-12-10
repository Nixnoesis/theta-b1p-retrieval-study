> Historical verification report. This public copy retains the original 18-arm verification results. The public package supplies 12 raw vectors, and its verifier accepts the other six from a reader-supplied archived embedding directory.

# Theta B1P 独立评分复核

**独立复核通过。** 从固定 gallery 和 18 个封存 embedding 重算，float64 主结果、float32 敏感性和仅保留已知类别的 float64 敏感性均复现已封存结果。三组命中数分别为 A **6/6**、B **4/6**、C-Tied **2/6**。复核只读取现有输出与 gallery。

## 输入与独立方法

- 固定配置 SHA-256 为 `48e3dbedeab52e9ad0ad45c6d2a67255b0be39b77e69ed715253f06d976bb26b`。gallery SHA-256 为 `24aadaaf8aa2603dd56f5b01d0825d96ac303ca1848fb2def62e52ed08f41d7e`，与配置中的归档值相同。读取 Parquet 的 50,000 行，按物理行顺序关联 embedding、`model_idx`、`model_type`、`domain` 和 `task_group`。行号与 `model_idx` 在本表恰好逐行相同，验证器分别核对两者，并确认 ID 唯一。空类别按 `unknown` 处理。
- 按冻结 cohort 的序号、repo ID、arm、配置摘要和窗口数核验 18 份 embedding 收据，核对 36 个 embedding 与收据文件的封存摘要。18 个向量均为有限、非零的 128 维 float32，合计 2,400 个窗口。复核前后检查了配置、embedding、收据、原评分 JSON 和 NPZ 的摘要。
- [独立实现](verify_scoring.py) 用 `einsum` 先算内积和平方和，再除以两个 L2 范数的乘积。在 float64 与 float32 各做一次。原评分先归一化再矩阵乘。独立排序使用稳定降序，沿用原始行顺序来处理精确平分，完全相等时选较小原始行号。在已知类别敏感性中先排除 `unknown`，排序政策相同。
- 对封存分数数组另外用独立排序做零容差核对。再用重算数组核对 top-1 行与标签、最佳同类和异类行、类别间隔、top-1/top-2 间隔、前十名与精确平分数。类别间隔为最佳同类余弦减去最佳异类余弦，包含未知类别的主分析将未知类别计入异类。使用算术容差只比较浮点数值，排名和标签比较保持离散精确。

## 复核结果

| 检查 | 结果 |
| --- | --- |
| 归档与重算的完整余弦数组 | 36/36，每份 50,000 个分数。最大绝对差为 float64 `9.99e-16`、float32 `4.17e-7` |
| 54 组排名记录 | 主 float64、float32、已知类 float64 各 18/18。top-1、前十名及精确平分数均复现各自归档结果 |
| 分数与间隔 | 类别间隔最大绝对差为 float64 `7.77e-16`、float32 `2.98e-7`。top-1/top-2 间隔最大绝对差分别为 `5.55e-16`、`4.17e-7` |
| 跨精度 | 18/18 top-1 行、类别、命中与前十名顺序一致 |
| 仅保留已知类型 | 保留 41,574 行，18/18 top-1 行、类别及命中保持一致。18/18 的类别间隔符号保持一致 |
| 配对 | 12/12 个预设 A–B、A–C-Tied 对照复现，包括命中差、余弦距离、单位向量扰动界、逐层计数、等层均值与两类剔除敏感性。另计算 6 个 C-Tied 对 B 描述性对照 |
| 验证器对照 | 5/5 通过。已知余弦、精确并列时的行号政策、已知类筛选各通过一例。故意改错获胜行和间隔的两例均被拒绝 |

数组比较绝对容差为 float64 `5e-14`、float32 `2e-6`，间隔允许两项分数误差累加。实际最大误差见表。原始分数中两种精度下均无 top-1 精确平分。原始执行证据的 171 项归档完整性已有 G 独立核验，本轮覆盖评分链条及其直接输入。

### 已知类敏感性的可见变化

排除 8,426 个 `unknown` 行后，gesture-music A 的类别间隔从 `8.3293e-5` 变为 `3.7862e-4`，retina A 从 `1.0578e-4` 变为 `2.9728e-4`。这两个 A 的最佳异类候选原先是未知类。Wes 的 C-Tied 在前十名移除了原第 4 名未知类行 `9555`，第 11 名补入。其余 17 个 arm 的前十名不变。

### 命中配对敏感性

| 对照方向 | BERT 两个差值 | ViT 两个差值 | Whisper 两个差值 | 等层均值 | 留一 checkpoint 范围 | 去 BERT / ViT / Whisper |
| --- | --- | --- | --- | ---: | ---: | --- |
| B−A | 0, 0 | 0, 0 | −1, −1 | −1/3 | [−1/3, −1/3] | −1/2 / −1/2 / 0 |
| C-Tied−A | 0, −1 | −1, 0 | −1, −1 | −2/3 | [−5/6, −1/2] | −3/4 / −3/4 / −1/2 |
| C-Tied−B（描述性） | 0, −1 | −1, 0 | 0, 0 | −1/3 | [−1/2, −1/6] | −1/4 / −1/4 / −1/2 |

留一 checkpoint 后仍先对每个剩余层分别求均值，再令各层等权。因此删除一个 Whisper 后，B−A 的各层均值仍为 0、0、−1。上表用于固定样本影响诊断。

## 重现

从 `Theta-B1P` 根目录运行以下只读命令。它使用已安装的 NumPy 与 PyArrow，无需导入原 scorer、Theta 或模型权重。预期退出码 0，输出中的 `vectors=18`、`windows=2400`，两种 dtype 的 `verified_arrays` 均为 18。行、标签、摘要、超容差分数或配对对照有误时会抛出带位置的异常。

```bash
python -B scientific-review/verify_scoring.py
```

[独立完整输出及 gallery 类别计数](independent-scores.json) · [原封存评分](../darwin-runtime-3135/golden-amended/score.sealed/retrieval.json) · [科学研究说明](THETA_B1P_RESEARCH_NOTE.md)
