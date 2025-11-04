# sanatan_llm_final_ready.py
# -------------------------
# Tiny Sanatan LLM demo (CPU-friendly, fully fixed)
# -------------------------

from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType
import torch

# ---------------- Step 1: Load tokenizer and base model ----------------
model_name = "distilgpt2"  # Tiny, CPU-friendly
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# ---------------- Fix padding issue for GPT-2 ----------------
tokenizer.pad_token = tokenizer.eos_token  # Use EOS as PAD

# ---------------- Step 2: Prepare your dataset ----------------
# Make sure sanatan_text.txt exists in the same folder
dataset = load_dataset('text', data_files={'train': 'gita.txt'})

# Tokenization with labels for GPT-2 causal LM
def tokenize(batch):
    tokens = tokenizer(batch['text'], truncation=True, padding='max_length', max_length=64)
    tokens["labels"] = tokens["input_ids"].copy()  # Required for GPT-2 loss
    return tokens

tokenized_dataset = dataset.map(tokenize, batched=True, remove_columns=['text'])

# ---------------- Step 3: LoRA fine-tuning ----------------
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=4,
    lora_alpha=16,
    target_modules=["c_attn"],
    lora_dropout=0.05
)

model = get_peft_model(model, lora_config)

training_args = TrainingArguments(
    output_dir="./sanatan_llm",
    per_device_train_batch_size=1,
    num_train_epochs=1,   # Keep 1 for tiny dataset
    logging_steps=1,
    save_steps=5,
    save_total_limit=2,
    fp16=False,
    report_to="none"
)

# ✅ Important fix: select the 'train' split
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset['train']
)

print("Training started... (tiny dataset, 1 epoch)")
trainer.train()
print("Training completed!")

# ---------------- Step 4: Test the model ----------------
prompt = "Explain Bhagavad Gita 2.47 in simple words:"
inputs = tokenizer(prompt, return_tensors="pt")

# Generate text
outputs = model.generate(
    **inputs,
    max_new_tokens=50,
    do_sample=True,
    top_p=0.9,
    temperature=0.8,
    pad_token_id=tokenizer.pad_token_id
)

print("\n=== AI Output ===")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

# ---------------- Step 5: Save your fine-tuned model ----------------
model.save_pretrained("./sanatan_llm")
tokenizer.save_pretrained("./sanatan_llm")  # Correct method
print("\nModel and tokenizer saved to ./sanatan_llm")
