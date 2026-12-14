
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

from transformers import AutoTokenizer


# Project paths

ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR / "src"))

from model import DualHeadDistilBERT, get_device


DATA_PATH = (
    ROOT_DIR
    / "experiments/perturbation_data/perturbation_sample.csv"
)

TEST_PATH = ROOT_DIR / "data/processed/test.csv"

BASELINE_DIR = ROOT_DIR / "models/baseline"

CHECKPOINT_DIR = ROOT_DIR / "checkpoints/distilbert"

RESULTS_DIR = ROOT_DIR / "experiments/results"

FIGURES_DIR = ROOT_DIR / "experiments/figures"

BATCH_SIZE = 16


# Dataset validation

def load_dataset():

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "sample_id",
        "original_instruction",
        "perturbed_instruction",
        "category",
        "intent",
        "category_label",
        "intent_label",
        "review_status",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    assert len(df) == 270
    assert df["sample_id"].is_unique
    assert df["intent"].nunique() == 27
    assert df["category"].nunique() == 11

    assert (
        df.groupby("intent").size() == 10
    ).all()

    for column in [
        "original_instruction",
        "perturbed_instruction",
    ]:

        assert df[column].notna().all()

        assert (
            df[column].str.strip() != ""
        ).all()

    original_normalized = (
        df["original_instruction"]
        .str.lower()
        .str.strip()
    )

    perturbed_normalized = (
        df["perturbed_instruction"]
        .str.lower()
        .str.strip()
    )

    assert (
        original_normalized != perturbed_normalized
    ).all(), "Unchanged paraphrases detected."

    # Verify that sampled messages and labels
    # belong to the original held-out test set.

    test_df = pd.read_csv(TEST_PATH)

    test_keys = set(
        zip(
            test_df["instruction"],
            test_df["category"],
            test_df["intent"],
            test_df["category_label"],
            test_df["intent_label"],
        )
    )

    sample_keys = set(
        zip(
            df["original_instruction"],
            df["category"],
            df["intent"],
            df["category_label"],
            df["intent_label"],
        )
    )

    assert sample_keys.issubset(test_keys), (
        "Sample contains records or labels "
        "not found in the original test set."
    )

    print("Dataset validation successful.")
    print(f"Total records: {len(df)}")
    print(f"Intent classes: {df['intent'].nunique()}")
    print(f"Category classes: {df['category'].nunique()}")

    print("\nParaphrase review status:")

    print(
        df["review_status"]
        .value_counts(dropna=False)
        .to_string()
    )

    if not (
        df["review_status"] == "approved"
    ).all():

        print(
            "\nWARNING: Not all paraphrases have "
            "been independently approved. "
            "Treat results as provisional."
        )

    return df


# Evaluation metrics

def calculate_metrics(y_true, y_pred):

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
    }


# Load trained baseline models

def load_baseline():

    print("\nLoading TF-IDF baseline models...")

    vectorizer = joblib.load(
        BASELINE_DIR / "tfidf_vectorizer.joblib"
    )

    category_classifier = joblib.load(
        BASELINE_DIR / "category_classifier.joblib"
    )

    intent_classifier = joblib.load(
        BASELINE_DIR / "intent_classifier.joblib"
    )

    return (
        vectorizer,
        category_classifier,
        intent_classifier,
    )


def predict_baseline(texts, baseline):

    vectorizer, category_model, intent_model = baseline

    features = vectorizer.transform(texts)

    category_predictions = category_model.predict(
        features
    )

    intent_predictions = intent_model.predict(
        features
    )

    return {
        "category": category_predictions.tolist(),
        "intent": intent_predictions.tolist(),
    }


# Load trained DistilBERT model

def load_distilbert():

    print("\nLoading trained DistilBERT checkpoint...")

    device = get_device()

    config_path = (
        CHECKPOINT_DIR / "model_config.json"
    )

    with open(config_path) as file:
        config = json.load(file)

    tokenizer = AutoTokenizer.from_pretrained(
        str(CHECKPOINT_DIR / "tokenizer")
    )

    model = DualHeadDistilBERT(
        num_categories=config["num_categories"],
        num_intents=config["num_intents"],
        dropout=config["dropout"],
        model_name=config["model_name"],
    )

    state_dict = torch.load(
        CHECKPOINT_DIR / "best_model.pt",
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict)

    model.to(device)

    model.eval()

    category_mapping = {
        int(value): key
        for key, value in
        config["label_mappings"]["category"].items()
    }

    intent_mapping = {
        int(value): key
        for key, value in
        config["label_mappings"]["intent"].items()
    }

    print(f"Device: {device}")

    print("DistilBERT checkpoint loaded successfully.")

    return (
        model,
        tokenizer,
        device,
        config,
        category_mapping,
        intent_mapping,
    )


# DistilBERT inference

@torch.inference_mode()
def predict_distilbert(texts, components):

    (
        model,
        tokenizer,
        device,
        config,
        category_mapping,
        intent_mapping,
    ) = components

    category_predictions = []
    intent_predictions = []

    for start in range(0, len(texts), BATCH_SIZE):

        batch = texts[start:start + BATCH_SIZE]

        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=config["max_length"],
            return_tensors="pt",
            return_token_type_ids=False,
        )

        outputs = model(
            input_ids=encoded["input_ids"].to(device),
            attention_mask=encoded[
                "attention_mask"
            ].to(device),
        )

        category_ids = (
            outputs["category_logits"]
            .argmax(dim=1)
            .cpu()
            .tolist()
        )

        intent_ids = (
            outputs["intent_logits"]
            .argmax(dim=1)
            .cpu()
            .tolist()
        )

        category_predictions.extend(
            category_mapping[index]
            for index in category_ids
        )

        intent_predictions.extend(
            intent_mapping[index]
            for index in intent_ids
        )

    return {
        "category": category_predictions,
        "intent": intent_predictions,
    }


# Evaluate a model on both input conditions

def evaluate_model(
    model_name,
    predictor,
    components,
    df,
):

    print("\n" + "=" * 60)
    print(f"EVALUATING {model_name.upper()}")
    print("=" * 60)

    results = {}

    conditions = {
        "original": "original_instruction",
        "perturbed": "perturbed_instruction",
    }

    for condition, column in conditions.items():

        start_time = time.perf_counter()

        predictions = predictor(
            df[column].tolist(),
            components,
        )

        elapsed = time.perf_counter() - start_time

        results[condition] = {
            "inference_seconds": elapsed
        }

        print(f"\nCondition: {condition}")

        for task in ["category", "intent"]:

            true_labels = df[task].tolist()

            predicted_labels = predictions[task]

            prediction_column = (
                f"{model_name}_{condition}_{task}"
            )

            df[prediction_column] = predicted_labels

            metrics = calculate_metrics(
                true_labels,
                predicted_labels,
            )

            results[condition][task] = metrics

            print(f"\n{task.title()} classification")

            for metric, value in metrics.items():

                print(f"{metric}: {value:.4f}")

            report = classification_report(
                true_labels,
                predicted_labels,
                output_dict=True,
                zero_division=0,
            )

            report_df = pd.DataFrame(report).transpose()

            report_df.to_csv(
                RESULTS_DIR
                / (
                    f"perturbation_{model_name}_"
                    f"{condition}_{task}_report.csv"
                )
            )

    # Positive degradation means performance decreased.

    results["degradation"] = {}

    for task in ["category", "intent"]:

        original_f1 = results[
            "original"
        ][task]["macro_f1"]

        perturbed_f1 = results[
            "perturbed"
        ][task]["macro_f1"]

        original_accuracy = results[
            "original"
        ][task]["accuracy"]

        perturbed_accuracy = results[
            "perturbed"
        ][task]["accuracy"]

        original_correct = (
            df[f"{model_name}_original_{task}"]
            == df[task]
        )

        perturbed_correct = (
            df[f"{model_name}_perturbed_{task}"]
            == df[task]
        )

        results["degradation"][task] = {

            "macro_f1_drop_pp": (
                original_f1 - perturbed_f1
            ) * 100,

            "accuracy_drop_pp": (
                original_accuracy
                - perturbed_accuracy
            ) * 100,

            "correct_to_incorrect": int(
                (
                    original_correct
                    & ~perturbed_correct
                ).sum()
            ),

            "incorrect_to_correct": int(
                (
                    ~original_correct
                    & perturbed_correct
                ).sum()
            ),

            "prediction_changes": int(
                (
                    df[f"{model_name}_original_{task}"]
                    != df[f"{model_name}_perturbed_{task}"]
                ).sum()
            ),
        }

    return results


# Create comparison table

def create_summary(results):

    rows = []

    for model_name in ["baseline", "distilbert"]:

        for task in ["category", "intent"]:

            original = results[
                model_name
            ]["original"][task]

            perturbed = results[
                model_name
            ]["perturbed"][task]

            degradation = results[
                model_name
            ]["degradation"][task]

            rows.append({

                "model": model_name,

                "task": task,

                "original_accuracy": (
                    original["accuracy"]
                ),

                "perturbed_accuracy": (
                    perturbed["accuracy"]
                ),

                "original_macro_f1": (
                    original["macro_f1"]
                ),

                "perturbed_macro_f1": (
                    perturbed["macro_f1"]
                ),

                "macro_f1_drop_pp": (
                    degradation["macro_f1_drop_pp"]
                ),

                "correct_to_incorrect": (
                    degradation["correct_to_incorrect"]
                ),

                "incorrect_to_correct": (
                    degradation["incorrect_to_correct"]
                ),
            })

    summary = pd.DataFrame(rows)

    summary.to_csv(
        RESULTS_DIR / "perturbation_summary.csv",
        index=False,
    )

    return summary


# Per-intent performance analysis

def create_per_intent_results(df):

    rows = []

    for intent, group in df.groupby("intent"):

        for model_name in [
            "baseline",
            "distilbert",
        ]:

            original_accuracy = accuracy_score(
                group["intent"],
                group[f"{model_name}_original_intent"],
            )

            perturbed_accuracy = accuracy_score(
                group["intent"],
                group[f"{model_name}_perturbed_intent"],
            )

            rows.append({

                "intent": intent,

                "model": model_name,

                "sample_count": len(group),

                "original_accuracy": original_accuracy,

                "perturbed_accuracy": perturbed_accuracy,

                "accuracy_drop_pp": (
                    original_accuracy
                    - perturbed_accuracy
                ) * 100,
            })

    per_intent = pd.DataFrame(rows)

    per_intent.to_csv(
        RESULTS_DIR / "perturbation_per_intent.csv",
        index=False,
    )

    return per_intent


# Generate visualizations

def create_figures(summary, per_intent):

    sns.set_theme(style="whitegrid")

    model_labels = {
        "baseline": "TF-IDF + LR",
        "distilbert": "DistilBERT",
    }

    # Figure 1: Original versus perturbed F1

    for task in ["intent", "category"]:

        subset = summary[
            summary["task"] == task
        ].copy()

        x = np.arange(len(subset))

        width = 0.32

        fig, ax = plt.subplots(figsize=(8, 5))

        original_bars = ax.bar(
            x - width / 2,
            subset["original_macro_f1"] * 100,
            width,
            label="Original",
            color="#64748b",
        )

        perturbed_bars = ax.bar(
            x + width / 2,
            subset["perturbed_macro_f1"] * 100,
            width,
            label="Paraphrased",
            color="#2563eb",
        )

        ax.bar_label(
            original_bars,
            fmt="%.2f",
            padding=3,
        )

        ax.bar_label(
            perturbed_bars,
            fmt="%.2f",
            padding=3,
        )

        ax.set_xticks(x)

        ax.set_xticklabels(
            subset["model"].map(model_labels)
        )

        ax.set_ylim(0, 110)

        ax.set_ylabel("Macro F1 (%)")

        ax.set_title(
            f"{task.title()} Classification: "
            "Original vs. Paraphrased"
        )

        ax.legend(loc="lower right")

        fig.tight_layout()

        fig.savefig(
            FIGURES_DIR
            / f"perturbation_{task}_comparison.png",
            dpi=200,
            bbox_inches="tight",
        )

        plt.close(fig)

    # Figure 2: Performance degradation

    plot_df = summary.copy()

    plot_df["model"] = (
        plot_df["model"].map(model_labels)
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.barplot(
        data=plot_df,
        x="task",
        y="macro_f1_drop_pp",
        hue="model",
        ax=ax,
    )

    ax.axhline(
        0,
        color="black",
        linewidth=0.8,
    )

    ax.set_xlabel("Classification task")

    ax.set_ylabel("Macro F1 drop (percentage points)")

    ax.set_title("Performance Degradation After Paraphrasing")

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "perturbation_f1_degradation.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Figure 3: Per-intent paraphrased accuracy

    heatmap_data = per_intent.pivot(
        index="intent",
        columns="model",
        values="perturbed_accuracy",
    ) * 100

    heatmap_data = heatmap_data.rename(
        columns=model_labels
    )

    fig, ax = plt.subplots(figsize=(8, 13))

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".0f",
        cmap="Blues",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        cbar_kws={"label": "Accuracy (%)"},
        ax=ax,
    )

    ax.set_title(
        "Paraphrased Accuracy by Customer Intent"
    )

    ax.set_xlabel("Model")

    ax.set_ylabel("Intent")

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "perturbation_per_intent_heatmap.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


# Save misclassified examples

def save_errors(df):

    for model_name in ["baseline", "distilbert"]:

        prediction_column = (
            f"{model_name}_perturbed_intent"
        )

        errors = df[
            df[prediction_column] != df["intent"]
        ].copy()

        errors = errors[
            [
                "sample_id",
                "original_instruction",
                "perturbed_instruction",
                "intent",
                f"{model_name}_original_intent",
                prediction_column,
                "review_status",
            ]
        ]

        errors.to_csv(
            RESULTS_DIR
            / f"perturbation_{model_name}_errors.csv",
            index=False,
        )

        print(
            f"{model_name} paraphrased intent errors: "
            f"{len(errors)}"
        )


# Main experiment

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 60)
    print("CUSTOMER INTENT PERTURBATION STUDY")
    print("=" * 60)

    start_time = time.perf_counter()

    df = load_dataset()

    baseline = load_baseline()

    distilbert = load_distilbert()

    results = {

        "experiment": "Meaning-preserving paraphrasing",

        "sample_size": len(df),

        "intent_classes": int(
            df["intent"].nunique()
        ),

        "category_classes": int(
            df["category"].nunique()
        ),

        "samples_per_intent": 10,

        "retraining": False,

        "paraphrase_source": "ChatGPT",

        "device": str(distilbert[2]),

        "review_status_counts": {
            str(key): int(value)
            for key, value in
            df["review_status"]
            .value_counts(dropna=False)
            .items()
        },
    }

    results["baseline"] = evaluate_model(
        "baseline",
        predict_baseline,
        baseline,
        df,
    )

    results["distilbert"] = evaluate_model(
        "distilbert",
        predict_distilbert,
        distilbert,
        df,
    )

    summary = create_summary(results)

    per_intent = create_per_intent_results(df)

    create_figures(summary, per_intent)

    save_errors(df)

    baseline_drop = results[
        "baseline"
    ]["degradation"]["intent"]["macro_f1_drop_pp"]

    distilbert_drop = results[
        "distilbert"
    ]["degradation"]["intent"]["macro_f1_drop_pp"]

    baseline_perturbed_f1 = results[
        "baseline"
    ]["perturbed"]["intent"]["macro_f1"]

    distilbert_perturbed_f1 = results[
        "distilbert"
    ]["perturbed"]["intent"]["macro_f1"]

    results["robustness_comparison"] = {

        "baseline_intent_f1_drop_pp": baseline_drop,

        "distilbert_intent_f1_drop_pp": distilbert_drop,

        "distilbert_robustness_advantage_pp": (
            baseline_drop - distilbert_drop
        ),

        "distilbert_perturbed_f1_advantage_pp": (
            distilbert_perturbed_f1
            - baseline_perturbed_f1
        ) * 100,
    }

    results["total_runtime_seconds"] = (
        time.perf_counter() - start_time
    )

    with open(
        RESULTS_DIR / "perturbation_metrics.json",
        "w",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
        )

    df.to_csv(
        RESULTS_DIR / "perturbation_predictions.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("PERTURBATION STUDY SUMMARY")
    print("=" * 60)

    print(
        summary.round(4).to_string(index=False)
    )

    print("\nINTENT ROBUSTNESS COMPARISON")
    print("=" * 60)

    print(
        f"Baseline F1 degradation: "
        f"{baseline_drop:.2f} percentage points"
    )

    print(
        f"DistilBERT F1 degradation: "
        f"{distilbert_drop:.2f} percentage points"
    )

    print(
        f"DistilBERT robustness advantage: "
        f"{baseline_drop - distilbert_drop:.2f} "
        "percentage points"
    )

    print(
        f"DistilBERT paraphrased F1 advantage: "
        f"{(distilbert_perturbed_f1 - baseline_perturbed_f1) * 100:.2f} "
        "percentage points"
    )

    if baseline_drop > distilbert_drop:

        print(
            "\nDistilBERT experienced less F1 degradation."
        )

    elif baseline_drop < distilbert_drop:

        print(
            "\nThe baseline experienced less F1 degradation."
        )

    else:

        print(
            "\nBoth models experienced equal F1 degradation."
        )

    print(
        f"\nTotal runtime: "
        f"{results['total_runtime_seconds']:.2f}s"
    )

    print("\nPERTURBATION STUDY COMPLETE")

    print(f"Results saved to: {RESULTS_DIR}")

    print(f"Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
