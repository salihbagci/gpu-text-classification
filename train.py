import torch
import copy
from transformers import set_seed
set_seed(42)
from torch.utils.data import DataLoader
from torch.optim import AdamW
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm


# 1. Device (GPU/CPU) setup

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")


# 2. Load dataset

dataset = load_dataset("imdb")

# For faster homework experiments, you can optionally reduce dataset size.
# Remove these lines if you want to use the full dataset.
train_dataset = dataset["train"].shuffle(seed=42).select(range(5000))
test_dataset = dataset["test"].shuffle(seed=42).select(range(2000))

# Split train into train + validation
split_dataset = train_dataset.train_test_split(test_size=0.2, seed=42)
train_dataset = split_dataset["train"]
val_dataset = split_dataset["test"]


# 3. Tokenizer

model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

train_dataset = train_dataset.map(tokenize_function, batched=True)
val_dataset = val_dataset.map(tokenize_function, batched=True)
test_dataset = test_dataset.map(tokenize_function, batched=True)

# Keep only required columns
train_dataset = train_dataset.rename_column("label", "labels")
val_dataset = val_dataset.rename_column("label", "labels")
test_dataset = test_dataset.rename_column("label", "labels")

train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
val_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
test_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])


# 4. DataLoaders

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8)
test_loader = DataLoader(test_dataset, batch_size=8)


# 5. Model

model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
model.to(device)


# 6. Optimizer

optimizer = AdamW(model.parameters(), lr=2e-5)


# 7. Training / Evaluation functions

def evaluate(model, data_loader):
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss
            logits = outputs.logits

            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(data_loader)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc, all_labels, all_preds


def train(model, train_loader, val_loader, optimizer, epochs=3):
    log_lines = []
    best_loss = float('inf')
    best_state = None
    stale = 0

    for epoch in range(epochs):
        model.train()
        total_train_loss = 0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")

        for batch in progress_bar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss
            total_train_loss += loss.item()

            loss.backward()
            optimizer.step()

            progress_bar.set_postfix(loss=loss.item())

        avg_train_loss = total_train_loss / len(train_loader)
        val_loss, val_acc, _, _ = evaluate(model, val_loader)

        log_line = (
            f"Epoch {epoch+1}/{epochs} - "
            f"Train Loss: {avg_train_loss:.4f} - "
            f"Val Loss: {val_loss:.4f} - "
            f"Val Accuracy: {val_acc:.4f}"
        )

        print(log_line)
        log_lines.append(log_line)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            stale = 0
        else:
            stale += 1
            if stale >= 2:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return log_lines


# 8. Train

training_logs = train(model, train_loader, val_loader, optimizer, epochs=3)

# Save training logs
with open("training_log_latest.txt", "w", encoding="utf-8") as f:
    for line in training_logs:
        f.write(line + "\n")


# 9. Test Evaluation

test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader)

print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")

report = classification_report(
    y_true,
    y_pred,
    target_names=["negative", "positive"]
)

print("\nClassification Report:\n")
print(report)

with open("training_log_latest.txt", "a", encoding="utf-8") as f:
    f.write(f"\nTest Loss: {test_loss:.4f}\n")
    f.write(f"Test Accuracy: {test_acc:.4f}\n")
    f.write("\nClassification Report:\n")
    f.write(report)


# 10. Inference function

label_map = {
    0: "negative",
    1: "positive"
}

def predict_text(text):
    model.eval()

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=128
    )

    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        logits = outputs.logits
        pred = torch.argmax(logits, dim=1).item()

    return label_map[pred]

# 10.5 Save model and tokenizer

save_directory = "saved_model"
model.save_pretrained(save_directory)
tokenizer.save_pretrained(save_directory)

print(f"\nModel and tokenizer saved to '{save_directory}'")

# 11. Example inference

examples = [
    "This movie was fantastic and I loved every second of it.",
    "It was boring, slow, and a complete waste of time.",
    "The acting was great but the story was weak.",
    "One of the best films I have ever seen.",
    "I would never recommend this movie to anyone."
]

print("\nInference Examples:")
for text in examples:
    prediction = predict_text(text)
    print(f"Text: {text}")
    print(f"Prediction: {prediction}")
    print("-" * 50)
