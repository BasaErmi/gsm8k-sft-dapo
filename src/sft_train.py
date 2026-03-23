"""LoRA SFT training script for GSM8K.

Usage:
    # Default: r=8 with Qwen3-4B
    python src/sft_train.py

    # Specify model and LoRA rank
    python src/sft_train.py --model_path ./models/Qwen3-1.7B --lora_r 8

    # Ablation with r=32
    python src/sft_train.py --lora_r 32 --lora_alpha 64

    # Disable wandb
    python src/sft_train.py --no_wandb
"""

import argparse
import json
import os
import sys
import time

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer, SFTConfig

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ---------- Paths ----------
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "Qwen3-4B")
TRAIN_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "sft_train.jsonl")
VAL_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "sft_val.jsonl")


def load_jsonl(path: str) -> Dataset:
    """Load JSONL file into a HuggingFace Dataset."""
    with open(path) as f:
        data = [json.loads(line) for line in f]
    return Dataset.from_list(data)


def main():
    parser = argparse.ArgumentParser(description="GSM8K LoRA SFT Training")
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH,
                        help="Path to base model")
    parser.add_argument("--lora_r", type=int, default=8,
                        help="LoRA rank (default: 8)")
    parser.add_argument("--lora_alpha", type=int, default=None,
                        help="LoRA alpha (default: 4 * lora_r)")
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--num_epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Per-device train batch size")
    parser.add_argument("--grad_accum", type=int, default=4,
                        help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_seq_length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full_finetune", action="store_true",
                        help="Full parameter fine-tuning instead of LoRA")
    parser.add_argument("--train_data", type=str, default=TRAIN_DATA_PATH, help="Path to training JSONL")
    parser.add_argument("--val_data", type=str, default=VAL_DATA_PATH, help="Path to validation JSONL")
    parser.add_argument("--no_wandb", action="store_true",
                        help="Disable wandb logging")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (default: results/sft/{model}_{method})")
    args = parser.parse_args()

    # Defaults
    if args.lora_alpha is None:
        args.lora_alpha = args.lora_r * 4
    model_short = os.path.basename(args.model_path.rstrip("/")).replace("Qwen3-", "")
    if args.output_dir is None:
        if args.full_finetune:
            args.output_dir = os.path.join(PROJECT_ROOT, "results", "sft", f"{model_short}_full")
        else:
            args.output_dir = os.path.join(PROJECT_ROOT, "results", "sft", f"{model_short}_r{args.lora_r}")

    # Full finetune uses smaller LR
    if args.full_finetune and args.lr == 1e-4:
        args.lr = 2e-5  # standard full finetune LR

    method_str = "Full Fine-tune" if args.full_finetune else f"LoRA r={args.lora_r}, alpha={args.lora_alpha}, dropout={args.lora_dropout}"

    print("=" * 60)
    print("  GSM8K SFT Training")
    print("=" * 60)
    print(f"  Model:         {args.model_path}")
    print(f"  Method:        {method_str}")
    print(f"  Epochs:        {args.num_epochs}")
    print(f"  Batch size:    {args.batch_size} x {args.grad_accum} = {args.batch_size * args.grad_accum}")
    print(f"  LR:            {args.lr}")
    print(f"  Max seq len:   {args.max_seq_length}")
    print(f"  Output:        {args.output_dir}")
    print(f"  Seed:          {args.seed}")
    print(f"  Wandb:         {'off' if args.no_wandb else 'on'}")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    train_data = load_jsonl(args.train_data)
    val_data = load_jsonl(args.val_data)
    print(f"  Train: {len(train_data)}, Val: {len(val_data)}")

    # Load model
    print(f"\nLoading model from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="auto",
    )

    # Align EOS config with post-trained model (Base model defaults to <|endoftext|>,
    # but chat template uses <|im_end|> as stop signal)
    tokenizer.eos_token = "<|im_end|>"
    tokenizer.eos_token_id = 151645
    tokenizer.pad_token = "<|endoftext|>"
    tokenizer.pad_token_id = 151643
    model.config.eos_token_id = 151645
    model.generation_config.eos_token_id = [151645, 151643]
    model.generation_config.pad_token_id = 151643

    print(f"  Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
    print(f"  VRAM after load: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    # LoRA config (None for full finetune)
    lora_config = None
    if not args.full_finetune:
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            task_type=TaskType.CAUSAL_LM,
        )

    # Training config
    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        max_length=args.max_seq_length,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        logging_first_step=True,
        include_tokens_per_second=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=4,
        seed=args.seed,
        report_to="none" if args.no_wandb else "wandb",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
    )

    # Trainer
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        peft_config=lora_config,  # None = full finetune
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\n  Trainable params: {trainable / 1e6:.1f}M / {total / 1e9:.2f}B ({trainable/total*100:.2f}%)")

    # Train
    print("\nStarting training...")
    t_start = time.time()
    train_result = trainer.train()
    t_elapsed = time.time() - t_start

    # Save final model
    final_dir = os.path.join(args.output_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"\nModel saved to {final_dir}")

    # Save training summary
    peak_vram = torch.cuda.max_memory_allocated() / 1e9
    summary = {
        # System info
        "gpu": torch.cuda.get_device_name(0),
        "gpu_vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        "cuda_version": torch.version.cuda,
        "pytorch_version": torch.__version__,
        # Model
        "model_path": args.model_path,
        "method": "full_finetune" if args.full_finetune else "lora",
        "lora_r": None if args.full_finetune else args.lora_r,
        "lora_alpha": None if args.full_finetune else args.lora_alpha,
        "lora_dropout": None if args.full_finetune else args.lora_dropout,
        "trainable_params_M": round(trainable / 1e6, 1),
        "total_params_B": round(total / 1e9, 2),
        "trainable_pct": round(trainable / total * 100, 2),
        # Hyperparameters
        "num_epochs": args.num_epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler": "cosine",
        "warmup_ratio": 0.05,
        "max_seq_length": args.max_seq_length,
        "seed": args.seed,
        # Results
        "train_loss": round(train_result.metrics.get("train_loss", 0), 4),
        "train_runtime_s": round(t_elapsed, 1),
        "train_runtime_min": round(t_elapsed / 60, 1),
        "peak_vram_gb": round(peak_vram, 2),
        "train_samples_per_second": round(train_result.metrics.get("train_samples_per_second", 0), 2),
        "total_steps": trainer.state.global_step,
        "best_eval_loss": round(trainer.state.best_metric, 4) if trainer.state.best_metric else None,
        "output_dir": args.output_dir,
    }

    summary_path = os.path.join(args.output_dir, "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Save full training log history (step-by-step metrics for plotting)
    # Contains: loss, learning_rate, grad_norm, epoch, eval_loss, tokens_per_second
    log_history_path = os.path.join(args.output_dir, "log_history.json")
    with open(log_history_path, "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)

    # Save complete training args for reproducibility
    training_args_path = os.path.join(args.output_dir, "training_args.json")
    with open(training_args_path, "w") as f:
        json.dump(training_args.to_dict(), f, indent=2, default=str)

    print(f"Saved: training_summary.json, log_history.json, training_args.json")

    print("\n" + "=" * 60)
    print("  Training Complete!")
    print("=" * 60)
    print(f"  Train loss:      {summary['train_loss']}")
    print(f"  Training time:   {summary['train_runtime_min']} min")
    print(f"  Peak VRAM:       {summary['peak_vram_gb']} GB")
    print(f"  Trainable:       {summary['trainable_params_M']}M params")
    print(f"  Output:          {final_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
