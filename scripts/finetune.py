"""
QLoRA Fine-tuning Script — ValoBrain Coach
Uses Unsloth for 2–5x faster training + 70% less VRAM vs standard LoRA.

Requirements:
- GPU with 12GB+ VRAM (RTX 3060 / 4060 or better)
- Run: pip install "unsloth[colab-new]" trl peft bitsandbytes

Usage:
  python scripts/finetune.py
  python scripts/finetune.py --model mistralai/Mistral-7B-Instruct-v0.3 --epochs 3
"""

import os
import json
import typer
from pathlib import Path
from loguru import logger

app = typer.Typer()

SAMPLE_TRAINING_DATA = [
    {
        "instruction": "A Valorant player has 12% headshot rate, negative damage delta, and 52% win rate. Give coaching advice.",
        "response": "Your 12% headshot rate is the clearest area to fix first. This tells me your crosshair isn't at head level — you're probably aiming at chest or ground level by default. Drill this: before every round, consciously position your crosshair at the corner you expect enemies to peek from, at exact head height. For Ascent A site, that's the lip of A lobby. Your negative damage delta means you're losing more health per round than you deal — peek only when you have information, and default to holding angles rather than creating them. Two changes: fix crosshair placement, and take fewer blind peeks."
    },
    {
        "instruction": "Player has 28% headshot rate, positive damage delta of +35, but only 44% win rate. What's the issue?",
        "response": "Your individual mechanics are excellent — 28% HS rate and +35 damage delta are strong numbers. Your win rate problem is almost certainly team-level decision making. With stats like yours, you're winning your individual duels but losing the round anyway. Focus on: (1) callouts — are you communicating what you learn from winning duels? (2) Trade setup — are your teammates positioned to trade you if you die taking that first contact? (3) Rotating — when you win your duel and your team's site defense is elsewhere, are you rotating to help? Your aim is not the problem. Your game sense and impact multiplication is."
    },
    {
        "instruction": "Valorant player has been stuck in Gold for 3 weeks. They main Jett and have 55% win rate but low ACS of 160.",
        "response": "Your win rate is healthy at 55%, which tells me your team impact is positive, but your ACS of 160 on Jett is leaving rank points on the table. Jett's kit demands entry fragging — if you're not first through, you're misusing her. Specifically: your Tailwind dash exists to extend duelists. Use it to take the first contact on site entry, not to escape bad situations. Two drills: (1) Range practice — aim for 85%+ accuracy on the Vandal before queuing, (2) Entry consistency — commit to being the first contact on every execute in practice mode. Your win rate proves you have game sense. Raise the ACS and your rank will follow your actual skill."
    },
    {
        "instruction": "Player asks: how do I stop dying first so much? Their first death rate is 35%.",
        "response": "35% first death rate means you're the sacrificial lamb in more than 1 in 3 rounds — that's costing you massively. The fix is almost always one of three things: you're holding a wide angle (gives attacker choice of timing), you're peeking on instinct rather than information, or you're in a predictable default position. Concrete fix: go defensive on your angles. Instead of holding from peak position where they can see you, hold slightly back so they have to fully commit before you engage. This gives you time to react rather than needing to pre-aim perfectly. Also: if you've died first on the same corner two rounds in a row, move. Predictability kills."
    },
]


@app.command()
def finetune(
    model: str = typer.Option("mistralai/Mistral-7B-Instruct-v0.3", "--model"),
    epochs: int = typer.Option(3, "--epochs"),
    batch_size: int = typer.Option(2, "--batch-size"),
    output_dir: str = typer.Option("./data/models/valobrain-coach", "--output"),
    data_path: str = typer.Option("./data/processed/training_data.json", "--data"),
):
    """Fine-tune Mistral-7B with QLoRA via Unsloth for Valorant coaching."""

    logger.info("Starting QLoRA fine-tuning with Unsloth")
    logger.info(f"Model: {model} | Epochs: {epochs} | Output: {output_dir}")

    # ── Import GPU libraries ─────────────────────────────────────────────────
    try:
        from unsloth import FastLanguageModel
        from trl import SFTTrainer
        from transformers import TrainingArguments
        from datasets import Dataset
        import torch
    except ImportError as e:
        logger.error(
            f"Missing GPU dependencies: {e}\n"
            "Install with: pip install 'unsloth[colab-new]' trl datasets\n"
            "Requires CUDA GPU. Without GPU, use Ollama backend instead."
        )
        raise typer.Exit(1)

    # ── Load training data ───────────────────────────────────────────────────
    data_file = Path(data_path)
    if data_file.exists():
        with open(data_file) as f:
            training_data = json.load(f)
        logger.info(f"Loaded {len(training_data)} training examples from {data_path}")
    else:
        logger.warning(f"No training data at {data_path}. Using {len(SAMPLE_TRAINING_DATA)} built-in examples.")
        logger.warning("Run scripts/generate_training_data.py to create more examples from real matches.")
        training_data = SAMPLE_TRAINING_DATA

    # ── Format for Mistral Instruct ─────────────────────────────────────────
    def format_prompt(example):
        return {
            "text": (
                f"<s>[INST] You are ValoBrain, an expert Valorant AI coach. "
                f"Give specific, actionable coaching based on the player's stats.\n\n"
                f"{example['instruction']} [/INST] "
                f"{example['response']}</s>"
            )
        }

    dataset = Dataset.from_list(training_data).map(format_prompt)

    # ── Load model with Unsloth (4-bit QLoRA) ───────────────────────────────
    logger.info("Loading model with 4-bit quantization via Unsloth...")
    model_obj, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model,
        max_seq_length=2048,
        dtype=None,           # Auto-detect (float16 on Ampere+)
        load_in_4bit=True,    # QLoRA — 4x memory reduction
    )

    # ── Add LoRA adapters ────────────────────────────────────────────────────
    model_obj = FastLanguageModel.get_peft_model(
        model_obj,
        r=16,               # LoRA rank — higher = more capacity, more VRAM
        target_modules=[    # Which layers to adapt
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing=True,  # Saves VRAM
        random_state=42,
    )

    logger.info(f"LoRA adapters added. Trainable params: {sum(p.numel() for p in model_obj.parameters() if p.requires_grad):,}")

    # ── Training ─────────────────────────────────────────────────────────────
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    trainer = SFTTrainer(
        model=model_obj,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=2048,
        dataset_num_proc=2,
        args=TrainingArguments(
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=4,
            warmup_steps=5,
            num_train_epochs=epochs,
            learning_rate=2e-4,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=42,
            output_dir=output_dir,
            save_strategy="epoch",
            report_to="none",
        ),
    )

    logger.info("Training started...")
    trainer_stats = trainer.train()
    logger.info(f"Training complete! Loss: {trainer_stats.training_loss:.4f}")

    # ── Save ─────────────────────────────────────────────────────────────────
    model_obj.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.success(f"Model saved to {output_dir}")
    logger.info(f"To use: set LLM_BACKEND=finetuned and FINE_TUNED_MODEL_PATH={output_dir} in .env")


if __name__ == "__main__":
    app()
