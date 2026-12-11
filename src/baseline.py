
import json
import time
from pathlib import Path

import joblib
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# Project configuration
SEED = 42

DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("experiments/results")
FIGURES_DIR = Path("experiments/figures")
MODELS_DIR = Path("models/baseline")


def load_data():
    """Load the processed dataset splits."""

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "validation.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    print("\nDATASET LOADED")
    print("=" * 60)
    print(f"Training records: {len(train_df):,}")
    print(f"Validation records: {len(val_df):,}")
    print(f"Testing records: {len(test_df):,}")

    return train_df, val_df, test_df


def vectorize_data(train_df, val_df, test_df):
    """Convert customer messages into TF-IDF features."""

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=30000,
        min_df=2,
        sublinear_tf=True
    )

    # Learn vocabulary from training data only
    X_train = vectorizer.fit_transform(
        train_df["instruction"]
    )

    X_val = vectorizer.transform(
        val_df["instruction"]
    )

    X_test = vectorizer.transform(
        test_df["instruction"]
    )

    print("\nTF-IDF VECTORIZATION")
    print("=" * 60)
    print(f"Training matrix: {X_train.shape}")
    print(f"Validation matrix: {X_val.shape}")
    print(f"Testing matrix: {X_test.shape}")
    print(
        f"Vocabulary size: "
        f"{len(vectorizer.vocabulary_):,}"
    )

    return vectorizer, X_train, X_val, X_test


def calculate_metrics(y_true, y_pred):
    """Calculate classification evaluation metrics."""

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


def train_classifier(X_train, y_train, X_val, y_val):
    """Select regularization strength using validation F1."""

    best_model = None
    best_score = -1
    best_c = None
    tuning_results = []

    start_time = time.perf_counter()

    for c in [0.1, 1.0, 10.0]:

        model = LogisticRegression(
            C=c,
            max_iter=2000,
            solver="lbfgs",
            random_state=SEED
        )

        model.fit(X_train, y_train)

        val_predictions = model.predict(X_val)

        score = f1_score(
            y_val,
            val_predictions,
            average="macro",
            zero_division=0
        )

        tuning_results.append({
            "C": c,
            "validation_macro_f1": float(score)
        })

        print(
            f"C = {c:<5} | "
            f"Validation Macro-F1 = {score:.4f}"
        )

        if score > best_score:
            best_score = score
            best_model = model
            best_c = c

    elapsed_time = time.perf_counter() - start_time

    print(f"Selected C: {best_c}")
    print(f"Tuning and training time: {elapsed_time:.2f}s")

    return best_model, best_c, elapsed_time, tuning_results


def save_confusion_matrix(
    y_true,
    y_pred,
    labels,
    task
):
    """Generate and save a confusion matrix."""

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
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
        f"TF-IDF + Logistic Regression: "
        f"{task.capitalize()} Confusion Matrix"
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / f"baseline_{task}_confusion_matrix.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = load_data()

    vectorizer, X_train, X_val, X_test = vectorize_data(
        train_df,
        val_df,
        test_df
    )

    results = {
        "model": "TF-IDF + Logistic Regression",
        "seed": SEED,
        "training_records": len(train_df),
        "validation_records": len(val_df),
        "testing_records": len(test_df),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "tfidf_parameters": {
            "ngram_range": [1, 2],
            "max_features": 30000,
            "min_df": 2,
            "sublinear_tf": True
        }
    }

    predictions_df = test_df.copy()

    # Train independent category and intent classifiers
    for task in ["category", "intent"]:

        print(f"\nTRAINING {task.upper()} CLASSIFIER")
        print("=" * 60)

        y_train = train_df[task]
        y_val = val_df[task]
        y_test = test_df[task]

        model, best_c, training_time, tuning_results = (
            train_classifier(
                X_train,
                y_train,
                X_val,
                y_val
            )
        )

        val_predictions = model.predict(X_val)
        test_predictions = model.predict(X_test)

        val_metrics = calculate_metrics(
            y_val,
            val_predictions
        )

        test_metrics = calculate_metrics(
            y_test,
            test_predictions
        )

        results[task] = {
            "best_C": best_c,
            "tuning_and_training_seconds": training_time,
            "tuning_results": tuning_results,
            "validation": val_metrics,
            "test": test_metrics
        }

        print(f"\n{task.upper()} TEST RESULTS")
        print("=" * 60)

        for metric, value in test_metrics.items():
            print(f"{metric}: {value:.4f}")

        report = classification_report(
            y_test,
            test_predictions,
            output_dict=True,
            zero_division=0
        )

        report_df = pd.DataFrame(report).transpose()

        report_df.to_csv(
            RESULTS_DIR /
            f"baseline_{task}_classification_report.csv"
        )

        labels = sorted(train_df[task].unique())

        save_confusion_matrix(
            y_test,
            test_predictions,
            labels,
            task
        )

        predictions_df[f"predicted_{task}"] = (
            test_predictions
        )

        joblib.dump(
            model,
            MODELS_DIR / f"{task}_classifier.joblib"
        )

    # Save the shared TF-IDF vectorizer
    joblib.dump(
        vectorizer,
        MODELS_DIR / "tfidf_vectorizer.joblib"
    )

    # Save test predictions
    predictions_df.to_csv(
        RESULTS_DIR / "baseline_test_predictions.csv",
        index=False
    )

    # Save evaluation results
    with open(
        RESULTS_DIR / "baseline_metrics.json",
        "w"
    ) as f:
        json.dump(results, f, indent=4)

    print("\nFINAL BASELINE SUMMARY")
    print("=" * 60)

    for task in ["category", "intent"]:

        metrics = results[task]["test"]

        print(f"\n{task.capitalize()} Classification")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Macro-F1: {metrics['macro_f1']:.4f}")
        print(
            f"Macro-Precision: "
            f"{metrics['macro_precision']:.4f}"
        )
        print(
            f"Macro-Recall: "
            f"{metrics['macro_recall']:.4f}"
        )

    baseline_f1 = results["intent"]["test"]["macro_f1"]

    required_f1 = baseline_f1 + 0.05

    print("\nCLAIM THRESHOLD")
    print("=" * 60)
    print(f"Baseline Intent Macro-F1: {baseline_f1:.4f}")
    print(f"Required DistilBERT Macro-F1: {required_f1:.4f}")

    if required_f1 > 1.0:
        print(
            "The required five-percentage-point improvement "
            "exceeds the maximum possible F1-score."
        )

    print("\nBASELINE TRAINING COMPLETE")
    print("=" * 60)
    print(f"Results saved to: {RESULTS_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")
    print(f"Models saved to: {MODELS_DIR}")


if __name__ == "__main__":
    main()
