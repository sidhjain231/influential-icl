import torch
from datasets import load_dataset
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import TrainingArguments, Trainer
from transformers import DataCollatorWithPadding
from transformers import EarlyStoppingCallback
from utils import compute_metrics, plot_confusion_matrix_paws
import os

torch.manual_seed(111)

root_dir = "/home/anurag/nas/exemplers/subhradeep/finetune_datasets_tracin_new/"
data_name = "paws"
data_files = {
    "train": f"{root_dir}/{data_name}_train_sample.csv",  
    "valid": f"{root_dir}/{data_name}_val_sample.csv",
    "test": f"{root_dir}/{data_name}_test_sample.csv"
}
dataset = load_dataset("csv", data_files=data_files)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
output_dir = f"/home/anurag/nas/exemplers/subhradeep/tracin_checkpoints/bert-{data_name}-finetuned_new"
os.makedirs(output_dir, exist_ok=True)
model_name = "google-bert/bert-base-uncased"

tokenizer = BertTokenizer.from_pretrained(model_name)
tokenize_function = lambda data: tokenizer(data['text1'], data['text2'], padding=False, truncation=True, max_length=512)
tokenized_dataset = dataset.map(tokenize_function, batched=True)
num_labels = len(set(dataset['test']['label']))

model = BertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
for param in model.bert.embeddings.parameters():
    param.requires_grad = False

# Freeze encoder layers 0 to 6
for layer in model.bert.encoder.layer[:6]:
    for param in layer.parameters():
        param.requires_grad = False

# Keep encoder layers 6–11 and classifier trainable
for layer in model.bert.encoder.layer[6:]:
    for param in layer.parameters():
        param.requires_grad = True

for param in model.classifier.parameters():
    param.requires_grad = True

training_args = TrainingArguments(
    output_dir=output_dir,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=5e-5,
    num_train_epochs=10,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=16,
    weight_decay=0.01,
    seed=111,
    load_best_model_at_end=True,
    lr_scheduler_type="cosine",
    greater_is_better=True,
    fp16=True,
)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset['train'],
    eval_dataset=tokenized_dataset['valid'],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
)

print("Starting Training...")
trainer.train()
print("\nEvaluating on test set...")
test_results = trainer.evaluate(tokenized_dataset["test"])
print(f"Test results: {test_results}")

print("Training completed!")

cm = plot_confusion_matrix_paws(trainer, tokenized_dataset["test"])
        
# Save model and tokenizer
trainer.save_model()
tokenizer.save_pretrained(output_dir)