
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    get_linear_schedule_with_warmup
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from model import (
    DualHeadDistilBERT,
    MODEL_NAME,
    get_device,
    count_parameters
)


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("experiments/results")
FIGURES_DIR = Path("experiments/figures")
CHECKPOINT_DIR = Path("checkpoints/distilbert")


def parse_args():
    """Configure training through command-line arguments."""

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")

    return parser.parse_args()


def set_seed(seed):
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


# ============================================================
# DATASET AND TOKENIZATION
# ============================================================

class CustomerIntentDataset(Dataset):
    """PyTorch dataset for customer category and intent labels."""

    def __init__(self, dataframe):

        self.texts = dataframe["instruction"].tolist()

        self.category_labels = (
            dataframe["category_label"].tolist()
        )

        self.intent_labels = (
            dataframe["intent_label"].tolist()
        )

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        return {
            "text": self.texts[index],
            "category_labels": self.category_labels[index],
            "intent_labels": self.intent_labels[index]
        }


def create_collate_fn(tokenizer, max_length):
    """Tokenize batches using dynamic padding."""

    def collate_fn(batch):

        texts = [item["text"] for item in batch]

        # DistilBERT does not use token_type_ids
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_token_type_ids=False,
            return_tensors="pt"
        )

        # Return only arguments accepted by our model
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],

            "category_labels": torch.tensor(
                [item["category_labels"] for item in batch],
                dtype=torch.long
            ),

            "intent_labels": torch.tensor(
                [item["intent_labels"] for item in batch],
                dtype=torch.long
            )
        }

    return collate_fn


def move_batch_to_device(batch, device):

    return {
        key: value.to(device)
        for key, value in batch.items()
    }


# ============================================================
# EVALUATION METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):
    """Calculate classification performance metrics."""

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        )
    }


# ============================================================
# MODEL TRAINING
# ============================================================

def train_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    device,
    epoch
):
    """Train the model for one epoch."""

    model.train()

    total_loss = 0.0
    total_category_loss = 0.0
    total_intent_loss = 0.0
    total_examples = 0

    start_time = time.perf_counter()

    for step, batch in enumerate(loader, start=1):

        batch = move_batch_to_device(batch, device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(**batch)

        loss = outputs["loss"]

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()
        scheduler.step()

        batch_size = batch["input_ids"].size(0)

        total_examples += batch_size

        total_loss += loss.item() * batch_size

        total_category_loss += (
            outputs["category_loss"].item() * batch_size
        )

        total_intent_loss += (
            outputs["intent_loss"].item() * batch_size
        )

        if step % 100 == 0 or step == len(loader):

            elapsed = time.perf_counter() - start_time

            print(
                f"Epoch {epoch} | "
                f"Batch {step}/{len(loader)} | "
                f"Loss: {total_loss / total_examples:.4f} | "
                f"Elapsed: {elapsed:.1f}s",
                flush=True
            )

    return {
        "loss": total_loss / total_examples,

        "category_loss": (
            total_category_loss / total_examples
        ),

        "intent_loss": (
            total_intent_loss / total_examples
        ),

        "training_seconds": (
            time.perf_counter() - start_time
        )
    }


# ============================================================
# MODEL EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(model, loader, device):
    """Evaluate category and intent predictions."""

    model.eval()

    total_loss = 0.0
    total_examples = 0

    category_true = []
    category_pred = []

    intent_true = []
    intent_pred = []

    for batch in loader:

        batch = move_batch_to_device(batch, device)

        outputs = model(**batch)

        batch_size = batch["input_ids"].size(0)

        total_examples += batch_size

        total_loss += (
            outputs["loss"].item() * batch_size
        )

        category_predictions = torch.argmax(
            outputs["category_logits"],
            dim=1
        )

        intent_predictions = torch.argmax(
            outputs["intent_logits"],
            dim=1
        )

        category_true.extend(
            batch["category_labels"].cpu().tolist()
        )

        category_pred.extend(
            category_predictions.cpu().tolist()
        )

        intent_true.extend(
            batch["intent_labels"].cpu().tolist()
        )

        intent_pred.extend(
            intent_predictions.cpu().tolist()
        )

    return {
        "loss": total_loss / total_examples,

        "category": calculate_metrics(
            category_true,
            category_pred
        ),

        "intent": calculate_metrics(
            intent_true,
            intent_pred
        ),

        "category_true": category_true,
        "category_pred": category_pred,
        "intent_true": intent_true,
        "intent_pred": intent_pred
    }


# ============================================================
# TRAINING VISUALIZATIONS
# ============================================================

def save_training_curves(history):
    """Save loss and validation F1 figures."""

    epochs = [item["epoch"] for item in history]

    train_loss = [
        item["training"]["loss"]
        for item in history
    ]

    val_loss = [
        item["validation"]["loss"]
        for item in history
    ]

    # Figure 1: Training and validation loss
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        train_loss,
        marker="o",
        label="Training loss"
    )

    plt.plot(
        epochs,
        val_loss,
        marker="o",
        label="Validation loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Combined cross-entropy loss")
    plt.title("DistilBERT Training and Validation Loss")
    plt.xticks(epochs)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "distilbert_training_loss.png",
        dpi=200
    )

    plt.close()

    # Figure 2: Validation macro-F1
    plt.figure(figsize=(8, 5))

    for task in ["category", "intent"]:

        scores = [
            item["validation"][task]["macro_f1"]
            for item in history
        ]

        plt.plot(
            epochs,
            scores,
            marker="o",
            label=f"{task.capitalize()} Macro-F1"
        )

    plt.xlabel("Epoch")
    plt.ylabel("Validation Macro-F1")
    plt.title("DistilBERT Validation Performance")
    plt.xticks(epochs)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "distilbert_validation_f1.png",
        dpi=200
    )

    plt.close()


def save_task_results(
    y_true,
    y_pred,
    label_mapping,
    task
):
    """Save classification reports and confusion matrices."""

    labels = sorted(
        label_mapping,
        key=label_mapping.get
    )

    label_ids = list(range(len(labels)))

    report = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=labels,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        RESULTS_DIR /
        f"distilbert_{task}_classification_report.csv"
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=label_ids
    )

    size = 18 if task == "intent" else 10

    plt.figure(figsize=(size, size * 0.8))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        annot_kws={"size": 7}
    )

    plt.title(
        f"DistilBERT: "
        f"{task.capitalize()} Confusion Matrix"
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR /
        f"distilbert_{task}_confusion_matrix.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def main():

    args = parse_args()

    set_seed(args.seed)

    device = get_device()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # Load processed datasets
    train_df = pd.read_csv(DATA_DIR / "train.csv")

    val_df = pd.read_csv(DATA_DIR / "validation.csv")

    with open(DATA_DIR / "label_mappings.json") as f:
        label_mappings = json.load(f)

    # Small development run without touching the test set
    if args.smoke_test:

        train_df = train_df.sample(
            n=min(256, len(train_df)),
            random_state=args.seed
        )

        val_df = val_df.sample(
            n=min(128, len(val_df)),
            random_state=args.seed
        )

        args.epochs = 1

    print("\nTRAINING CONFIGURATION")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Model: {MODEL_NAME}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Maximum sequence length: {args.max_length}")
    print(f"Dropout: {args.dropout}")
    print(f"Random seed: {args.seed}")
    print(f"Training records: {len(train_df):,}")
    print(f"Validation records: {len(val_df):,}")
    print(f"Smoke test: {args.smoke_test}")

    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    collate_fn = create_collate_fn(
        tokenizer,
        args.max_length
    )

    # Create data loaders
    train_loader = DataLoader(
        CustomerIntentDataset(train_df),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0
    )

    val_loader = DataLoader(
        CustomerIntentDataset(val_df),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )

    # Initialize dual-head DistilBERT
    model = DualHeadDistilBERT(
        num_categories=len(label_mappings["category"]),
        num_intents=len(label_mappings["intent"]),
        dropout=args.dropout
    ).to(device)

    total_params, trainable_params = (
        count_parameters(model)
    )

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Initialize optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=0.01
    )

    total_steps = len(train_loader) * args.epochs

    warmup_steps = int(0.10 * total_steps)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    best_val_f1 = -1.0
    best_epoch = None
    history = []

    checkpoint_path = (
        CHECKPOINT_DIR / "best_model.pt"
    )

    total_start_time = time.perf_counter()

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(1, args.epochs + 1):

        print(f"\nEPOCH {epoch}/{args.epochs}")
        print("=" * 60)

        training_results = train_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            epoch
        )

        validation_results = evaluate(
            model,
            val_loader,
            device
        )

        val_summary = {
            "loss": validation_results["loss"],
            "category": validation_results["category"],
            "intent": validation_results["intent"]
        }

        history.append({
            "epoch": epoch,
            "training": training_results,
            "validation": val_summary
        })

        current_f1 = (
            val_summary["intent"]["macro_f1"]
        )

        print("\nEPOCH SUMMARY")
        print("=" * 60)

        print(
            f"Training loss: "
            f"{training_results['loss']:.4f}"
        )

        print(
            f"Validation loss: "
            f"{val_summary['loss']:.4f}"
        )

        print(
            f"Validation category Macro-F1: "
            f"{val_summary['category']['macro_f1']:.4f}"
        )

        print(
            f"Validation intent Macro-F1: "
            f"{current_f1:.4f}"
        )

        # Select checkpoint using validation intent F1
        if current_f1 > best_val_f1:

            best_val_f1 = current_f1
            best_epoch = epoch

            if not args.smoke_test:

                torch.save(
                    model.state_dict(),
                    checkpoint_path
                )

                print("New best model checkpoint saved.")

    # Stop here during smoke testing
    if args.smoke_test:

        print("\nSMOKE TEST PASSED")
        print("=" * 60)
        print("Training and validation completed.")
        print("Test dataset was not evaluated.")
        print("No experiment results were overwritten.")

        return

    training_time = (
        time.perf_counter() - total_start_time
    )

    # Save training history
    with open(
        RESULTS_DIR / "distilbert_training_history.json",
        "w"
    ) as f:

        json.dump(history, f, indent=4)

    save_training_curves(history)

    # Save tokenizer and model configuration
    tokenizer.save_pretrained(
        CHECKPOINT_DIR / "tokenizer"
    )

    with open(
        CHECKPOINT_DIR / "model_config.json",
        "w"
    ) as f:

        json.dump(
            {
                "model_name": MODEL_NAME,
                "num_categories": len(
                    label_mappings["category"]
                ),
                "num_intents": len(
                    label_mappings["intent"]
                ),
                "dropout": args.dropout,
                "max_length": args.max_length,
                "label_mappings": label_mappings
            },
            f,
            indent=4
        )

    # ========================================================
    # FINAL TEST EVALUATION
    # ========================================================

    # Restore the checkpoint selected on validation data
    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )
    )

    model.to(device)

    # Load held-out test dataset
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    test_loader = DataLoader(
        CustomerIntentDataset(test_df),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )

    test_results = evaluate(
        model,
        test_loader,
        device
    )

    results = {
        "model": "Dual-head DistilBERT",
        "pretrained_model": MODEL_NAME,
        "device": str(device),
        "configuration": vars(args),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "training_records": len(train_df),
        "validation_records": len(val_df),
        "testing_records": len(test_df),
        "training_seconds": training_time,
        "best_epoch": best_epoch,
        "best_validation_intent_macro_f1": best_val_f1,
        "weight_decay": 0.01,
        "warmup_steps": warmup_steps,
        "category_loss_weight": 0.5,
        "intent_loss_weight": 0.5,
        "test_loss": test_results["loss"]
    }

    predictions_df = test_df.copy()

    for task in ["category", "intent"]:

        results[task] = {
            "test": test_results[task]
        }

        inverse_mapping = {
            value: key
            for key, value in label_mappings[task].items()
        }

        predictions_df[f"predicted_{task}"] = [
            inverse_mapping[label]
            for label in test_results[f"{task}_pred"]
        ]

        save_task_results(
            test_results[f"{task}_true"],
            test_results[f"{task}_pred"],
            label_mappings[task],
            task
        )

    # Save test predictions
    predictions_df.to_csv(
        RESULTS_DIR / "distilbert_test_predictions.csv",
        index=False
    )

    # Save evaluation metrics
    with open(
        RESULTS_DIR / "distilbert_metrics.json",
        "w"
    ) as f:

        json.dump(results, f, indent=4)

    print("\nFINAL DISTILBERT TEST RESULTS")
    print("=" * 60)

    for task in ["category", "intent"]:

        print(f"\n{task.capitalize()} Classification")

        for metric, value in test_results[task].items():

            print(f"{metric}: {value:.4f}")

    print(f"\nBest epoch: {best_epoch}")
    print(f"Training time: {training_time:.2f}s")

    # ========================================================
    # BASELINE COMPARISON AND CLAIM EVALUATION
    # ========================================================

    baseline_path = RESULTS_DIR / "baseline_metrics.json"

    if baseline_path.exists():

        with open(baseline_path) as f:
            baseline_results = json.load(f)

        baseline_f1 = (
            baseline_results["intent"]["test"]["macro_f1"]
        )

        distilbert_f1 = (
            test_results["intent"]["macro_f1"]
        )

        improvement = distilbert_f1 - baseline_f1

        print("\nCLAIM EVALUATION")
        print("=" * 60)

        print(
            f"Baseline Intent Macro-F1: "
            f"{baseline_f1:.4f}"
        )

        print(
            f"DistilBERT Intent Macro-F1: "
            f"{distilbert_f1:.4f}"
        )

        print(
            f"Improvement: "
            f"{improvement * 100:.2f} percentage points"
        )

        if improvement >= 0.05:
            print("Claim supported.")
        else:
            print("Claim not supported.")

    print("\nDISTILBERT TRAINING COMPLETE")
    print("=" * 60)
    print(f"Results saved to: {RESULTS_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")
    print(f"Checkpoint saved to: {checkpoint_path}")


if __name__ == "__main__":
    main()
