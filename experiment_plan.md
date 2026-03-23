# Assignment 2: Post-Training Adaptation — 实验方案 v3

## 一、任务概述

| 项目 | 选择 |
|---|---|
| 任务类型 | 数学推理（Reasoning Task） |
| 模型 | Qwen3-1.7B-Base（纯预训练，无后训练） |
| 训练方法 | SFT -> RL（GRPO） |
| 评测基准 | GSM8K test set（1,319 题） |
| 硬件 | 单卡 RTX 4090 24GB |
| 框架 | Transformers + TRL（SFTTrainer + GRPOTrainer）+ PEFT |

### 核心叙事

Qwen3-1.7B 官方 post-trained 模型在 GSM8K 上约 **80%**，经过四阶段大规模训练（万亿 token + 大规模 RL）。我们仅用单卡 4090 + 数小时训练，通过 task-specific SFT + GRPO，目标超过官方模型，展示 post-training adaptation 的高效性。

---

## 二、Baseline 对比设计

| # | 方法 | 做法 | 预期 GSM8K |
|---|---|---|---|
| 1 | Zero-shot | Base 模型直接回答 | ~44%（实测中） |
| 2 | CoT prompting | 加 "Let's think step by step" | ~50-55%（待测） |
| 3 | **SFT** | LoRA fine-tune on augmented GSM8K | ~60-70% |
| 4 | **SFT + GRPO** | 在 SFT checkpoint 上做 RL | ~75-83%+ |
| ref | Qwen3-1.7B post-trained (官方) | 官方四阶段后训练 | ~80% |

---

## 三、数据

### 3.1 SFT 数据：OpenMathInstruct-2 (augmented_gsm8k)

- **来源**: nvidia/OpenMathInstruct-2, train_1M split, problem_source=augmented_gsm8k
- **解答生成**: Llama-3.1-405B-Instruct（高质量 CoT）
- **去重**: 每题取最短正确 solution（boxed 答案验证）
- **规模**: Train 67,000 / Val 3,000（共 70K，73,643 唯一题目中取 70K）
- **Token 分布**: Solution mean=160, P99=425, max=1155, >512 仅 0.5%
- **License**: CC-BY-4.0
- **数据路径**: data/processed_gsm8k_sft/sft_train.jsonl, sft_val.jsonl
- **为什么不用 GSM8K 原始解答**: 原始解答格式为计算步骤+####答案，跳步严重，之前实验 SFT 后模型能力反降

### 3.2 RL 数据（待定）

- **题目**: GSM8K train set 原始题目（~7.5K，只用题目不用解答）
- **Reward**: 答案正确性 — 提取模型输出中 \boxed{} 或 #### 后数字，与 ground truth 比较
- **数据量**: 待定，初步计划 7.5K（对齐 Stanford 论文）

### 3.3 评测数据

- **GSM8K test set**: 1,319 题，greedy decode，计算准确率
- **可选**: MATH-500 跑一下看泛化性（加分项）

---

## 四、训练配置

### 4.1 SFT 阶段

```yaml
model: Qwen3-1.7B-Base (bf16)
framework: TRL SFTTrainer + PEFT
method: LoRA
  rank: 32
  alpha: 128  # 4xr
  targets: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
  dropout: 0.05

max_seq_length: 1024
batch_size: 16
gradient_accumulation: 2  # effective batch = 32
epochs: 4
learning_rate: 2e-4
lr_scheduler: cosine
warmup_ratio: 0.10
bf16: true
gradient_checkpointing: true
```

预估:
- 总 steps: ~8,375 (67000/32*4)
- 训练时长: ~5-7 小时
- 峰值显存: ~10-13 GB

### 4.2 RL 阶段（GRPO）— 待定

```yaml
base: SFT checkpoint
framework: TRL GRPOTrainer + PEFT
method: GRPO + LoRA
rollout_per_question: 8-16
max_new_tokens: 512
kl_coefficient: 0.04
epochs: 2-4
learning_rate: 5e-6
reward: answer_correctness (binary)
data: GSM8K train ~7.5K (待定)
```

参考:
- Stanford CS224R 论文（Qwen3-1.7B-Base + GRPO on GSM8K, 83.55%）
- TRL GRPOTrainer 文档

---

## 五、评测方案

| 评测项 | 方法 |
|---|---|
| 主评测 | GSM8K test set 准确率（greedy decode） |
| 多方法对比 | Zero-shot / CoT / SFT / SFT+GRPO |
| 参考对比 | Qwen3-1.7B post-trained 官方模型 (~80%) |
| 可选加分 | MATH-500 泛化性测试 |

---

## 六、分析维度（报告 Analysis 部分）

### 必做
1. **多方法对比表 + 柱状图**: 清晰展示每步提升
2. **训练曲线**: SFT 和 GRPO 各 epoch 的 GSM8K 准确率变化
3. **效率对比表**: 我们 vs 官方模型的数据量 / 训练成本 / 性能

### 选做（加分）
4. **生成长度对比**: RL 模型 vs SFT 模型的平均 completion length
5. **定性分析**: 挑 2-3 道题展示 Base / SFT / RL 三个模型的输出差异
6. **L2 距离分析**: 复现 Stanford 论文的权重漂移分析（SFT 漂移大，RL 漂移小）

---

## 七、时间估算（单卡 4090）

| 阶段 | 预计时间 |
|---|---|
| 数据准备 | 已完成 |
| Baseline 评测（Zero-shot） | ~55 分钟（进行中） |
| Baseline 评测（CoT） | ~55 分钟（待定） |
| SFT 训练 (70K data, 4 epochs) | ~5-7 小时 |
| SFT 评测 | ~30 分钟 |
| GRPO 训练 | ~8-12 小时 |
| GRPO 评测 | ~30 分钟 |
| **总训练+评测** | **~16-22 小时** |

---

## 八、关键参考

| 参考 | 用途 |
|---|---|
| Stanford CS224R: RL on Internal Representations | 同模型同任务，Qwen3-1.7B-Base + GRPO 达 83.55% |
| OpenMathInstruct-2 (arXiv:2410.01560) | SFT 数据来源，405B 生成 CoT |
| Qwen3 Technical Report (arXiv:2505.09388) | 模型架构、官方后训练 pipeline |
| AMD Instella-3B-Math | 3B 模型 SFT+GRPO 实践案例 |
| TRL Documentation | SFTTrainer + GRPOTrainer 框架参考 |

---

## 九、风险与应对

| 风险 | 应对方案 |
|---|---|
| SFT 后 GSM8K 准确率不到 60% | 增加 epochs；调整 lr；检查数据格式 |
| GRPO 训练不稳定（reward collapse） | 加 KL 正则 (0.04)；减小 lr；参考 Stanford 论文 |
| GRPO 后未超过 80% | 增加 rollout 数量至 16；延长 epoch；诚实讨论 |
| 显存不足 | 减小 batch_size；降低 rollout 数量 |
