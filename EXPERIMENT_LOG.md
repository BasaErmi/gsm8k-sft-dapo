# Experiment Log: Post-Training Adaptation — Qwen3-1.7B-Base on GSM8K

## 方案演进

### v1 (2026-03-19): Qwen3-4B/1.7B post-trained + GSM8K
- Post-trained 模型 baseline 过高（1.7B: 80.9%, 4B: 90%）
- GSM8K 原始 CoT 格式压缩导致 SFT 损害推理能力

### v2 (2026-03-20): Qwen3-4B + NuminaMath-CoT + MATH
- NuminaMath 竞赛题对 1.7B 太难（8% 准确率）

### v3 (2026-03-21~22): Qwen3-1.7B-Base + OpenMathInstruct-2 + GSM8K（最终方案）
- Base 模型 + 405B CoT + 纯文本格式 + DAPO RL
- **最终成绩: 86.1%，超越官方 80% 和 Stanford 83.55%**

---

## 最终结果

| # | 方法 | GSM8K Accuracy | Avg Tokens | 停止正常 |
|---|------|:-:|:-:|:-:|
| 1 | Zero-shot (Base) | 43.4% (572/1319) | 292 | 是 |
| 2 | CoT prompting | 62.4% (823/1319) | 286 | 是 |
| 3 | SFT Plan B (epoch 1) | 77.0% (1016/1319) | 133 | 是 |
| **4** | **SFT + DAPO (epoch 3)** | **86.1% (1135/1319)** | **186** | **是** |
| ref | Qwen3-1.7B post-trained (官方) | ~80% | — | 是 |
| ref | Stanford CS224R (GRPO) | 83.55% | — | — |

提升曲线: 43.4% → 62.4% → 77.0% → **86.1%**

---

## 详细实验记录

### 数据准备

**SFT 数据: OpenMathInstruct-2 augmented_gsm8k**
- 来源: nvidia/OpenMathInstruct-2, train_1M, problem_source=augmented_gsm8k
- 原始: 138,547 条, 73,643 唯一题目
- 去重: 每题取最短正确解答
- 最终: Train 67,000 / Val 3,000 = 70,000 条
- 格式: 纯文本 prompt-completion + <|endoftext|>（Plan B）

**DAPO 数据: GSM8K train 预筛选**
- 原始: 7,473 题
- 预筛选: 用 SFT 模型对每题 rollout 8 次，按正确率分级
- 筛选结果: 62% 全对（排除）, 35% 部分对（保留）, 3% 全错（保留）
- 最终: 2,840 题（全部有学习信号）
- 效率提升: ~2.6 倍（手动 Dynamic Sampling）

### Baseline 评测

**Zero-shot** (Base 模型直接回答):
| 指标 | 值 |
|------|-----|
| Accuracy | 43.4% (572/1319) |
| Truncated | 364 (27.6%) |
| Avg tokens | 292 |

**CoT prompting** ("Let's think step by step"):
| 指标 | 值 |
|------|-----|
| Accuracy | 62.4% (823/1319) |
| Truncated | 170 (12.9%) |
| Avg tokens | 286 |

### SFT 训练 (Plan B)

**EOS 停止问题与解决**:
- 方案 A (chat format): 75.8%~77.5% 但模型不停止生成（100% 截断）
- 根因: Base 模型 eos=<|endoftext|>(151643), chat template 用 <|im_end|>(151645), 模型无法学会新停止信号
- 方案 B (纯文本): 不用 chat template, 末尾 <|endoftext|> 对齐 Base 模型原生 EOS, completion_only_loss=True
- 结果: 停止问题完全解决（truncated 0.5%）

**SFT 训练配置**:
| 参数 | 值 |
|------|-----|
| 数据 | 67K train / 3K val (prompt-completion) |
| LoRA | r=32, alpha=128, dropout=0.05 |
| Batch | 8 × 4 = 32 (effective) |
| Epochs | 1（epoch 2 开始过拟合: eval_loss 0.275→0.279→0.287） |
| LR | 2e-4, cosine, warmup=0.05 |
| Train loss | 0.2867 |
| Best eval loss | 0.2750 |
| 训练时间 | 80 min |
| Peak VRAM | 19.97 GB |

**SFT 评测**:
| 指标 | 值 |
|------|-----|
| Accuracy | 77.0% (1016/1319) |
| Truncated | 7 (0.5%) |
| No extract | 0 |
| Avg tokens | 133 |
| boxed 格式遵循率 | 99.2% (1308/1319) |

### DAPO 训练

**训练配置**:
| 参数 | 值 |
|------|-----|
| 基座 | Base + SFT merged, 新 LoRA 训练 |
| 数据 | 2,840 题（预筛选，全有信号） |
| loss_type | dapo |
| beta (KL) | 0.0（无 KL） |
| epsilon / epsilon_high | 0.2 / 0.28（非对称 clip） |
| mask_truncated | True |
| num_generations | 16 |
| per_device_train_batch_size | 4 |
| gradient_accumulation | 8 |
| LR | 5e-6, cosine, warmup=0.1 |
| max_completion_length | 512 |
| temperature | 0.7 |
| Epochs | 3（epoch 4 未训练） |
| Total steps | 4260 |
| 训练时间 | ~14.4 小时 |
| Peak VRAM | ~15 GB |
| 脚本 | src/grpo_train.py |

**DAPO 训练观察**:
- frac_reward_zero_std: 初期 ~0（信号充足）→ 后期 ~0.5-0.7（模型学饱）
- reward_mean: 从 ~0.55 上升到 ~0.85
- entropy: 从 ~0.25 下降到 ~0.07
- completion_length: 从 ~130 增长到 ~200
- clip_ratio: 始终 0.0（lr 较小，未触发 clip 边界）

**DAPO 逐 epoch 评测 (GSM8K test 1319 题)**:

| Epoch | Accuracy | Correct | Truncated | Avg Tokens | boxed |
|:-----:|:--------:|:-------:|:---------:|:----------:|:-----:|
| 1 | 84.8% | 1119 | 66 (5.0%) | 228 | 1257 |
| 2 | 85.7% | 1130 | 36 (2.7%) | 192 | 1282 |
| **3** | **86.1%** | **1135** | **41 (3.1%)** | **186** | **1277** |

Epoch 3 为最优: 准确率最高，生成最简洁。

**数据预筛选效果验证**:
- 筛选前（DAPO 试跑 47 步）: frac_reward_zero_std 经常 0.5-1.0, 53% 的步无信号
- 筛选后（正式训练）: frac_reward_zero_std 初期全为 0.0, 100% 的步有效学习
- 训练效率提升约 2.6 倍

---

## 关键技术决策总结

1. **SFT 数据选择**: OpenMathInstruct-2 (405B CoT) >> GSM8K 原始解答（压缩格式损害推理）
2. **纯文本格式 (Plan B)**: 解决 Base 模型 chat format EOS 停止问题的关键
3. **SFT 1 epoch 即最优**: 70K 高质量数据, epoch 2 开始过拟合
4. **DAPO 数据预筛选**: 手动 Dynamic Sampling, 排除 62% 无信号题, 训练效率 ×2.6
5. **DAPO epoch 3 最优**: 86.1%, 超越官方 6.1pp, 超越 Stanford 2.55pp


---

## 数据文件索引

| 文件 | 内容 |
|------|------|
| results/gsm8k_baseline/base_zeroshot_results.json | Zero-shot 评测每题详情 |
| results/gsm8k_baseline/base_cot_results.json | CoT 评测每题详情 |
| results/gsm8k_baseline/sft_planb_r32_ep1_results.json | SFT Plan B 评测每题详情 |
| results/gsm8k_baseline/dapo_ep{1,2,3}_results.json | DAPO 各 epoch 评测每题详情 |
| results/gsm8k_baseline/*_metrics.json | 各评测汇总指标 |
| results/sft_gsm8k/planb_r32/train_log.csv | SFT 训练实时 loss 记录 |
| results/sft_gsm8k/planb_r32/log_history.json | SFT 完整训练 log |
| results/grpo/dapo_g16/train_log.csv | DAPO 训练实时记录（loss, reward, frac_zero_std, entropy, lr） |
| results/grpo/dapo_g16/log_history.json | DAPO 完整训练 log（含所有 TRL 指标） |
| data/grpo_filtered/filter_results.json | 7,473 题的 8-rollout 正确率详情 |

---

## 附录：历史实验摘要 (v1/v2)

以下实验在最终方案确定前进行，记录供参考。

### Qwen3-1.7B post-trained LoRA rank 消融 (v1, GSM8K 原始数据)

| Rank | 参数量 | Best Eval Loss | SFT Accuracy |
|:----:|:------:|:--------------:|:------------:|
| r=4 | 4.4M | 0.5403 | 59.5% |
| r=8 | 8.7M | 0.5326 | 61.0% |
| r=16 | 17.4M | 0.5261 | 61.3% |
| r=32 | 34.9M | 0.5249 | 61.3% |
| r=64 | 69.7M | 0.5314 | 59.8% |

结论: SFT 反而损害了 post-trained 模型的推理能力（80.9% → ~60%）。

### Qwen3-4B MATH Baseline (v2)

| 指标 | 值 |
|------|-----|
| Accuracy | 64.9% (649/1000) |
| 被截断 | 90 题（全部因 max_new_tokens=2048） |
| By level | L1=92%, L2=80%, L3=76%, L4=68.3%, L5=51.5% |

### Qwen3-1.7B 在 NuminaMath 数据上 (v2)

| 数据集 | Accuracy |
|--------|:--------:|
| MATH L3-5 (60题) | 60.0% |
| NuminaMath amc_aime (20题) | 25.0% |
| NuminaMath SFT train (50题) | 8.0% |

结论: 竞赛题对 1.7B 太难，不适合作为训练数据。
