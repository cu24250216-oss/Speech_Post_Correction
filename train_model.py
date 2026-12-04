
import pandas as pd
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer
)
from datasets import Dataset

# Load training dataset
df = pd.read_csv("data/asr_correction_train.csv")

df = df.dropna(subset=["input_text", "target_text"])

# Load pretrained T5
model_name = "vennify/t5-base-grammar-correction"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# Prepare dataset
dataset = Dataset.from_pandas(df[["input_text", "target_text"]])

def preprocess(batch):
    inputs = tokenizer(
        ["correct Indian English ASR: " + x for x in batch["input_text"]],
        max_length=256,
        truncation=True
    )

    targets = tokenizer(
        text_target=batch["target_text"],
        max_length=256,
        truncation=True
    )

    inputs["labels"] = targets["input_ids"]
    return inputs

tokenized_dataset = dataset.map(
    preprocess,
    batched=True,
    remove_columns=dataset.column_names
)

# Training settings
training_args = Seq2SeqTrainingArguments(
    output_dir="./t5_indian_english",
    num_train_epochs=3,
    per_device_train_batch_size=1,
    learning_rate=2e-5,
    save_strategy="epoch",
    logging_steps=1,
    report_to="none"
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

# Train model
trainer.train()

# Save model
trainer.save_model("./t5_indian_english")
tokenizer.save_pretrained("./t5_indian_english")

print("Model training completed!")
