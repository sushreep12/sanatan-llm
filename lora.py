from peft import LoraConfig, get_peft_model, TaskType
from transformers import Trainer, TrainingArguments

# LoRA configuration
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=4,
    lora_alpha=16,
    target_modules=["c_attn"],  # attention layers
    lora_dropout=0.05
)

model = get_peft_model(model, lora_config)

# Training arguments
training_args = TrainingArguments(
    output_dir="./sanatan_llm",
    per_device_train_batch_size=1,
    num_train_epochs=1,  # keep small
    logging_steps=1,
    save_steps=5,
    save_total_limit=2,
    fp16=False,  # CPU-friendly
    report_to="none"
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset
)

trainer.train()
