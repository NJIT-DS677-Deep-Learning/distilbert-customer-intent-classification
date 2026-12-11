
import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# Project configuration
DATASET_NAME = (
    "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
)

SEED = 42
OUTPUT_DIR = Path("data/processed")


def load_customer_dataset():
    """Load the Bitext customer support dataset."""
    dataset = load_dataset(DATASET_NAME)
    return dataset


def explore_dataset(dataset):
    """Inspect dataset structure and label distributions."""

    print("\nDATASET STRUCTURE")
    print("=" * 60)
    print(dataset)

    df = dataset["train"].to_pandas()

    print("\nDATASET DIMENSIONS")
    print("=" * 60)
    print(f"Total records: {len(df):,}")
    print(f"Columns: {df.columns.tolist()}")

    print("\nSAMPLE RECORDS")
    print("=" * 60)
    print(
        df[["instruction", "category", "intent"]]
        .head()
        .to_string(index=False)
    )

    print("\nMISSING VALUES")
    print("=" * 60)
    print(df.isnull().sum())

    print("\nDUPLICATE RECORDS")
    print("=" * 60)
    print(df.duplicated().sum())

    print("\nCATEGORY DISTRIBUTION")
    print("=" * 60)
    print(df["category"].value_counts())
    print(f"\nUnique categories: {df['category'].nunique()}")

    print("\nINTENT DISTRIBUTION")
    print("=" * 60)
    print(df["intent"].value_counts())
    print(f"\nUnique intents: {df['intent'].nunique()}")

    return df


def preprocess_dataset(df):
    """Clean customer messages and encode classification labels."""

    # Retain only the fields needed for classification
    df = df[["instruction", "category", "intent"]].copy()

    original_size = len(df)

    # Remove missing values
    df = df.dropna().copy()

    # Normalize whitespace
    df["instruction"] = (
        df["instruction"]
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    # Create a normalized key for duplicate detection
    df["duplicate_key"] = df["instruction"].str.lower()

    # Remove empty instructions
    df = df[df["duplicate_key"] != ""].copy()

    # Identify identical messages with conflicting labels
    conflicts = df.groupby("duplicate_key")[
        ["category", "intent"]
    ].nunique()

    conflicting_keys = conflicts[
        (conflicts["category"] > 1)
        | (conflicts["intent"] > 1)
    ].index

    print(f"\nConflicting messages: {len(conflicting_keys)}")

    # Remove messages with conflicting labels
    df = df[
        ~df["duplicate_key"].isin(conflicting_keys)
    ].copy()

    # Remove duplicate customer messages
    df = df.drop_duplicates(subset="duplicate_key")
    df = df.drop(columns="duplicate_key")
    df = df.reset_index(drop=True)

    # Initialize label encoders
    category_encoder = LabelEncoder()
    intent_encoder = LabelEncoder()

    # Convert text labels into numerical labels
    df["category_label"] = category_encoder.fit_transform(
        df["category"]
    )

    df["intent_label"] = intent_encoder.fit_transform(
        df["intent"]
    )

    # Create label mappings
    label_mappings = {
        "category": {
            label: int(i)
            for i, label in enumerate(category_encoder.classes_)
        },
        "intent": {
            label: int(i)
            for i, label in enumerate(intent_encoder.classes_)
        }
    }

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save label mappings
    with open(OUTPUT_DIR / "label_mappings.json", "w") as f:
        json.dump(label_mappings, f, indent=4)

    print("\nPREPROCESSING SUMMARY")
    print("=" * 60)
    print(f"Original records: {original_size:,}")
    print(f"Cleaned records: {len(df):,}")
    print(f"Removed records: {original_size - len(df):,}")
    print(f"Categories: {df['category_label'].nunique()}")
    print(f"Intents: {df['intent_label'].nunique()}")

    return df


def split_dataset(df):
    """Create reproducible stratified data splits."""

    # 80% training, 20% temporary
    train_df, temp_df = train_test_split(
        df,
        test_size=0.20,
        random_state=SEED,
        stratify=df["intent_label"]
    )

    # Divide temporary set into 10% validation and 10% testing
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_df["intent_label"]
    )

    # Verify no identical normalized messages overlap
    train_texts = set(train_df["instruction"].str.lower())
    val_texts = set(val_df["instruction"].str.lower())
    test_texts = set(test_df["instruction"].str.lower())

    assert not train_texts.intersection(val_texts)
    assert not train_texts.intersection(test_texts)
    assert not val_texts.intersection(test_texts)

    # Save processed datasets
    train_df.to_csv(
        OUTPUT_DIR / "train.csv", index=False
    )

    val_df.to_csv(
        OUTPUT_DIR / "validation.csv", index=False
    )

    test_df.to_csv(
        OUTPUT_DIR / "test.csv", index=False
    )

    print("\nDATASET SPLITS")
    print("=" * 60)

    for name, split in [
        ("Training", train_df),
        ("Validation", val_df),
        ("Testing", test_df)
    ]:
        print(
            f"{name}: {len(split):,} records "
            f"({len(split) / len(df):.1%})"
        )

        print(
            f"  Categories: {split['category'].nunique()}"
        )

        print(
            f"  Intents: {split['intent'].nunique()}"
        )

    print("\nNo identical message overlap between splits.")
    print(f"Processed datasets saved to: {OUTPUT_DIR}")

    return train_df, val_df, test_df


if __name__ == "__main__":

    dataset = load_customer_dataset()

    df = explore_dataset(dataset)

    cleaned_df = preprocess_dataset(df)

    train_df, val_df, test_df = split_dataset(cleaned_df)

    print("\nDATA PREPROCESSING COMPLETE")
    print("=" * 60)
