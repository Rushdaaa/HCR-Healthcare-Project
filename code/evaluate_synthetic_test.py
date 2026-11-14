
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from evaluate_healthcare_threshold import (
    TAGS,
    EMBEDDING_MODEL,
    load_original_model,
    predict_hcr_probabilities,
    calculate_metrics,
)

HERE = Path(__file__).resolve().parent
SYNTHETIC_PATH = HERE.parent / "datasets" / "healthcare" / "supplemental_synthetic_test.xlsx"
RESULTS_DIR = HERE.parent / "results" / "subcategory" / "B"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
# Selected using CCHIT validation only.
SELECTED_THRESHOLD = 0.80

# Primary metric for supplemental synthetic healthcare test.
SYNTHETIC_PRIMARY_TAGS = ["AC", "FA", "IN"]


def main():
    df = pd.read_excel(SYNTHETIC_PATH)

    # Validate the dataset before running predictions.
    required_columns = ["content"] + TAGS

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if df[required_columns].isna().any().any():
        raise ValueError("Dataset contains missing values.")

    if not df[TAGS].isin([0, 1]).all().all():
        raise ValueError("HCR labels must contain only 0 or 1.")

    texts = df["content"].astype(str).tolist()
    y_true = df[TAGS].to_numpy(dtype=int)

    print(f"Synthetic test samples: {len(df)}")
    print(f"Evaluation threshold: {SELECTED_THRESHOLD}")

    model = load_original_model()
    encoder = SentenceTransformer(EMBEDDING_MODEL)

    probabilities = predict_hcr_probabilities(
        model, encoder, texts
    )

    metrics = calculate_metrics(
        y_true, probabilities, SELECTED_THRESHOLD
    )

    metrics.to_csv(
        RESULTS_DIR / "synthetic_test_metrics_B.csv",
        index=False
    )

    primary_metrics = metrics[
        metrics["Tag"].isin(SYNTHETIC_PRIMARY_TAGS)
    ]

    macro = primary_metrics[
        ["Precision", "Recall", "F1"]
    ].mean()

    summary = pd.DataFrame([{
        "Experiment": "B",
        "Dataset": "Synthetic Healthcare Test",
        "Threshold": SELECTED_THRESHOLD,
        "Macro_Precision_AC_FA_IN": macro["Precision"],
        "Macro_Recall_AC_FA_IN": macro["Recall"],
        "Macro_F1_AC_FA_IN": macro["F1"],
    }])

    summary.to_csv(
        RESULTS_DIR / "synthetic_primary_metrics_B.csv",
        index=False
    )

    predictions = df.copy()

    for i, tag in enumerate(TAGS):
        predictions[f"{tag}_probability"] = probabilities[:, i]
        predictions[f"{tag}_predicted"] = (
            probabilities[:, i] >= SELECTED_THRESHOLD
        ).astype(int)

    predictions.to_csv(
        RESULTS_DIR / "synthetic_predictions_B.csv",
        index=False
    )

    print("\nIndividual category metrics:")
    print(metrics.to_string(index=False))

    print("\nPrimary AC/FA/IN summary:")
    print(summary.to_string(index=False))

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()
