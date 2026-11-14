
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from evaluate_healthcare_threshold import (
    TAGS,
    EMBEDDING_MODEL,
    load_original_model,
    load_healthcare_data,
    predict_hcr_probabilities,
    select_best_threshold,
    calculate_metrics,
)

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE.parent / "results" / "subcategory" / "B"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def main():
    # Select threshold using validation data only.
    val_df, val_texts, y_val = load_healthcare_data(
        HERE.parent / "datasets" / "healthcare" / "cchit_validation.csv"
    )
    test_df, test_texts, y_test = load_healthcare_data(
        HERE.parent / "datasets" / "healthcare" / "cchit_test.csv"
    )

    model = load_original_model()
    encoder = SentenceTransformer(EMBEDDING_MODEL)

    val_probs = predict_hcr_probabilities(
        model, encoder, val_texts
    )

    best_threshold, _ = select_best_threshold(
        y_val, val_probs
    )

    # The test set is never used for threshold selection.
    test_probs = predict_hcr_probabilities(
        model, encoder, test_texts
    )

    predictions = (test_probs >= best_threshold).astype(int)

    output = test_df.copy()

    for i, tag in enumerate(TAGS):
        output[f"{tag}_probability"] = test_probs[:, i]
        output[f"{tag}_predicted"] = predictions[:, i]

    output["Experiment"] = "B"
    output["Threshold"] = best_threshold

    output.to_csv(
        RESULTS_DIR / "experiment_B_cchit_predictions.csv",
        index=False
    )

    metrics = calculate_metrics(
        y_test, test_probs, best_threshold
    )

    metrics.to_csv(
        RESULTS_DIR / "experiment_B_cchit_metrics.csv",
        index=False
    )

    print(f"Selected threshold: {best_threshold:.2f}")
    print(f"Test samples: {len(test_df)}")
    print("\nPer-category metrics:")
    print(metrics.to_string(index=False))
    print("\nExperiment B predictions saved successfully.")


if __name__ == "__main__":
    main()
