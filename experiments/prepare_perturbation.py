import json
from pathlib import Path

import pandas as pd


SEED = 42
SAMPLES_PER_INTENT = 10

DATA_PATH = Path("data/processed/test.csv")
OUTPUT_DIR = Path("experiments/perturbation_data")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(DATA_PATH)

    required_columns = [
        "instruction",
        "category",
        "intent",
        "category_label",
        "intent_label",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in test_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("=" * 60)
    print("PERTURBATION DATASET PREPARATION")
    print("=" * 60)

    print(f"Original test records: {len(test_df):,}")
    print(f"Intent classes: {test_df['intent'].nunique()}")
    print(f"Samples per intent: {SAMPLES_PER_INTENT}")
    print(f"Random seed: {SEED}")

    sampled_groups = []

    for intent, group in test_df.groupby(
        "intent", sort=True
    ):
        if len(group) < SAMPLES_PER_INTENT:
            raise ValueError(
                f"Insufficient samples for intent: {intent}"
            )

        sampled = group.sample(
            n=SAMPLES_PER_INTENT,
            random_state=SEED,
        )

        sampled_groups.append(sampled)

    sample_df = pd.concat(
        sampled_groups,
        ignore_index=True,
    )

    sample_df = sample_df.sort_values(
        ["intent", "instruction"]
    ).reset_index(drop=True)

    sample_df = sample_df.rename(
        columns={"instruction": "original_instruction"}
    )

    sample_df.insert(
        0,
        "sample_id",
        [
            f"P{i:03d}"
            for i in range(1, len(sample_df) + 1)
        ],
    )

    sample_df["perturbed_instruction"] = ""
    sample_df["review_status"] = "pending"

    sample_df = sample_df[
        [
            "sample_id",
            "original_instruction",
            "perturbed_instruction",
            "category",
            "intent",
            "category_label",
            "intent_label",
            "review_status",
        ]
    ]

    expected_size = (
        test_df["intent"].nunique()
        * SAMPLES_PER_INTENT
    )

    assert len(sample_df) == expected_size

    assert sample_df[
        "original_instruction"
    ].is_unique

    assert (
        sample_df.groupby("intent").size()
        == SAMPLES_PER_INTENT
    ).all()

    output_path = (
        OUTPUT_DIR / "perturbation_sample.csv"
    )

    if output_path.exists():
        raise FileExistsError(
            f"{output_path} already exists. "
            "Refusing to overwrite existing paraphrases."
        )

    sample_df.to_csv(output_path, index=False)

    metadata = {
        "source": str(DATA_PATH),
        "random_seed": SEED,
        "original_test_records": len(test_df),
        "sample_records": len(sample_df),
        "samples_per_intent": SAMPLES_PER_INTENT,
        "intent_classes": int(
            sample_df["intent"].nunique()
        ),
        "category_classes": int(
            sample_df["category"].nunique()
        ),
        "perturbation_type": (
            "Meaning-preserving paraphrasing"
        ),
        "intent_distribution": {
            str(key): int(value)
            for key, value in sample_df[
                "intent"
            ].value_counts().sort_index().items()
        },
    }

    metadata_path = (
        OUTPUT_DIR / "sample_metadata.json"
    )

    with open(metadata_path, "w") as file:
        json.dump(metadata, file, indent=4)

    print("\nSAMPLE DISTRIBUTION")
    print("=" * 60)

    print(
        sample_df["intent"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nSAMPLE PREVIEW")
    print("=" * 60)

    print(
        sample_df[
            [
                "sample_id",
                "original_instruction",
                "intent",
            ]
        ].head(10).to_string(index=False)
    )

    print("\nPREPARATION COMPLETE")
    print("=" * 60)
    print(f"Total sampled records: {len(sample_df)}")
    print(f"Dataset saved to: {output_path}")
    print(f"Metadata saved to: {metadata_path}")


if __name__ == "__main__":
    main()
